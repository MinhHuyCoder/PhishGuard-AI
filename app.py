import os
import html
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from features import extract_features, full_analysis

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "best_model.pkl")
DATA_PATH = os.path.join(BASE, "dataset.csv")

st.set_page_config(
    page_title="PhishGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------- STYLE -------------------------
st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp { background: #0b1220; color: #e5e7eb; }
[data-testid="stHeader"] { background: rgba(11,18,32,0.85); }
[data-testid="stSidebar"] { background: #101a2c; border-right: 1px solid #243247; }
.block-container { padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1450px; }
h1,h2,h3 { color: #f8fafc !important; }
p, label, .stMarkdown { color: #cbd5e1; }
.pg-hero {
  padding: 1.35rem 1.5rem; border: 1px solid #263750; border-radius: 16px;
  background: linear-gradient(120deg,#14243b 0%,#101a2c 65%,#162b40 100%);
  margin-bottom: 1.2rem;
}
.pg-kicker { color:#38bdf8; font-size:.78rem; font-weight:700; letter-spacing:.13em; }
.pg-title { color:#f8fafc; font-size:2rem; font-weight:800; margin:.25rem 0; }
.pg-sub { color:#9fb0c5; font-size:.95rem; }
.pg-card {
  background:#111d30; border:1px solid #263750; border-radius:14px;
  padding:1rem 1.1rem; min-height:108px;
}
.pg-label { color:#91a4bc; font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; }
.pg-value { color:#f8fafc; font-size:1.55rem; font-weight:750; margin-top:.35rem; }
.pg-muted { color:#91a4bc; font-size:.82rem; }
.pg-pill { display:inline-block; padding:.25rem .65rem; border-radius:999px; font-size:.78rem; font-weight:700; }
.pg-danger { background:#451d2a; color:#fda4af; border:1px solid #7f1d35; }
.pg-safe { background:#12372e; color:#86efac; border:1px solid #166534; }
.pg-warn { background:#443018; color:#fcd34d; border:1px solid #854d0e; }
div.stButton > button[kind="primary"] {
  background:linear-gradient(90deg,#0284c7,#2563eb); border:0; border-radius:10px;
  color:white; font-weight:700; min-height:2.8rem;
}
div[data-testid="stMetric"] {
  background:#111d30; border:1px solid #263750; padding:1rem; border-radius:12px;
}
hr { border-color:#263750 !important; }
[data-testid="stDataFrame"] { border:1px solid #263750; border-radius:10px; }
</style>
""", unsafe_allow_html=True)


# ------------------------- MODEL / DATA -------------------------
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_training_data(feature_cols):
    if not os.path.exists(DATA_PATH):
        return None
    try:
        df = pd.read_csv(DATA_PATH, usecols=feature_cols)
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        if len(df) > 5000:
            df = df.sample(5000, random_state=42)
        return df.values
    except Exception:
        return None


@st.cache_resource
def evaluate_random_forest():
    """
    Danh gia Random Forest tren tap test 20%, tach stratify va random_state=42
    theo quy trinh trong notebook goc.
    """
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("Khong tim thay dataset.csv")

    df = pd.read_csv(DATA_PATH)
    feature_cols = load_model()["feature_cols"]
    required = feature_cols + ["label"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Dataset thieu cot: " + ", ".join(missing))

    df = df[required].replace([np.inf, -np.inf], np.nan).dropna()
    X = df[feature_cols]
    y = df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Tham so Random Forest theo notebook huan luyen goc.
    model = RandomForestClassifier(
        n_estimators=100, max_depth=15, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "matrix": confusion_matrix(y_test, predictions, labels=[0, 1]),
        "train_count": len(X_train),
        "test_count": len(X_test),
        "total_count": len(df),
    }


def get_phishing_probability(model, X):
    probabilities = model.predict_proba(X)[0]
    classes = list(getattr(model, "classes_", range(len(probabilities))))
    phishing_index = classes.index(1) if 1 in classes else len(probabilities) - 1
    return float(probabilities[phishing_index]), probabilities, classes


def make_shap_figure(model, X, feature_cols):
    import shap

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X, check_additivity=False)

    # SHAP versions return either a list per class or a 3D array.
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    values = np.asarray(values)
    if values.ndim == 3:
        class_index = 1 if values.shape[-1] > 1 else 0
        values = values[:, :, class_index]

    row_values = np.asarray(values[0]).reshape(-1)
    order = np.argsort(np.abs(row_values))[-10:]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#fb7185" if row_values[i] > 0 else "#38bdf8" for i in order]
    ax.barh([feature_cols[i] for i in order], row_values[order], color=colors)
    ax.axvline(0, color="#94a3b8", linewidth=0.8, linestyle="--")
    ax.set_title("SHAP | Feature contributions", color="#e2e8f0")
    ax.set_xlabel("Contribution (direction depends on model output)", color="#cbd5e1")
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax.set_facecolor("#111d30")
    fig.patch.set_facecolor("#111d30")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    return fig


def make_lime_figure(model, X, feature_cols, X_train):
    from lime.lime_tabular import LimeTabularExplainer

    explainer = LimeTabularExplainer(
        training_data=np.asarray(X_train),
        feature_names=feature_cols,
        class_names=["Legitimate", "Phishing"],
        mode="classification",
        discretize_continuous=True,
        random_state=42,
    )
    explanation = explainer.explain_instance(
        np.asarray(X.iloc[0]), model.predict_proba, num_features=8
    )
    fig = explanation.as_pyplot_figure()
    fig.set_size_inches(8, 4.5)

    fig.patch.set_facecolor("#111d30")

    ax = fig.axes[0]
    ax.set_facecolor("#111d30")

    ax.tick_params(colors="#cbd5e1")
    ax.xaxis.label.set_color("#cbd5e1")
    ax.yaxis.label.set_color("#cbd5e1")
    ax.title.set_color("#e2e8f0")

    for spine in ax.spines.values():
        spine.set_color("#334155")

    fig.tight_layout()
    return fig


def risk_badge(level):
    mapping = {
        "High": ("pg-danger", "Cao"),
        "Elevated": ("pg-warn", "Tăng cao"),
        "Medium": ("pg-warn", "Trung bình"),
        "Low": ("pg-safe", "Thấp"),
        "Neutral": ("pg-safe", "Trung tính"),
    }
    css, label = mapping.get(level, ("pg-warn", str(level)))
    return f'<span class="pg-pill {css}">{label}</span>'


def card(label, value, note=""):
    st.markdown(
        f'<div class="pg-card"><div class="pg-label">{label}</div>'
        f'<div class="pg-value">{value}</div><div class="pg-muted">{note}</div></div>',
        unsafe_allow_html=True,
    )


def add_history(url, verdict, probability, threat_score):
    if "scan_history" not in st.session_state:
        st.session_state.scan_history = []
    st.session_state.scan_history.insert(0, {
        "Thời gian": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
        "URL": url,
        "Kết quả ML": verdict,
        "Xác suất phishing": f"{probability:.1%}",
        "Threat Score": threat_score,
    })
    st.session_state.scan_history = st.session_state.scan_history[:100]


# ------------------------- APP -------------------------
def main():
    art = load_model()

    with st.sidebar:
        st.markdown("## 🛡️ PhishGuard AI")
        st.caption("Machine Learning · Explainable AI")
        page = st.radio(
            "ĐIỀU HƯỚNG",
            ["Tổng quan", "Quét URL", "Đánh giá mô hình", "Lịch sử phân tích", "Thông tin mô hình"],
            label_visibility="visible",
        )
        st.divider()
        if art:
            st.success(f"Model: {art.get('model_name', 'Loaded')}")
            st.caption(f"Thuật toán: {type(art['model']).__name__}")
            st.caption(f"Số đặc trưng: {len(art['feature_cols'])}")
        else:
            st.error("Không tìm thấy best_model.pkl")
            st.caption("Đặt file model cạnh app.py.")

    st.markdown("""
    <div class="pg-hero">
      <div class="pg-kicker">CYBERSECURITY · URL INTELLIGENCE</div>
      <div class="pg-title">PhishGuard AI</div>
      <div class="pg-sub">Hệ thống phát hiện URL phishing bằng Machine Learning
      kết hợp Explainable AI.</div>
    </div>
    """, unsafe_allow_html=True)

    if page == "Tổng quan":
        st.subheader("Tổng quan hệ thống")
        st.write("PhishGuard AI phân tích đặc trưng của URL và sử dụng mô hình học máy để dự đoán khả năng URL thuộc nhóm phishing.")
        c1, c2, c3 = st.columns(3)
        with c1:
            card("MÔ HÌNH", "Random Forest" if art else "Chưa tải", "Bộ phân loại được lưu trong best_model.pkl")
        with c2:
            card("ĐẶC TRƯNG", str(len(art["feature_cols"])) if art else "—", "Các đặc trưng được trích xuất từ URL")
        with c3:
            card("GIẢI THÍCH", "SHAP + LIME", "Giải thích đóng góp của đặc trưng vào dự đoán")
        st.markdown("### Quy trình xử lý")
        st.markdown("""
        1. **Nhập URL:** người dùng cung cấp địa chỉ cần kiểm tra.
        2. **Trích xuất đặc trưng:** đo độ dài, ký tự, cấu trúc domain, từ khóa đáng ngờ...
        3. **Dự đoán ML:** Random Forest phân loại URL.
        4. **Giải thích:** SHAP và LIME hỗ trợ diễn giải quyết định của mô hình.
        """)
        st.info("Phân tích hiện tại dựa trên chuỗi URL, không truy cập website, không xác minh chứng chỉ SSL hoặc truy vấn DNS thực tế.")
        st.markdown("### Bắt đầu")
        if st.button("Mở công cụ quét URL", type="primary"):
            st.session_state["navigation_hint"] = True
            st.info("Chọn **Quét URL** ở thanh điều hướng bên trái.")

    elif page == "Quét URL":
        st.subheader("Phân tích URL")
        st.caption("Nhập URL cần kiểm tra. Ví dụ: https://example.com/login")
        with st.form("scan_form"):
            url_input = st.text_input(
                "Địa chỉ URL",
                placeholder="https://example.com/login",
                max_chars=2048,
            )
            submitted = st.form_submit_button("🔍 Phân tích URL", type="primary", use_container_width=True)

        if submitted:
            url = url_input.strip()
            if not url:
                st.warning("Vui lòng nhập URL trước khi phân tích.")
                return
            if len(url) > 2048:
                st.error("URL quá dài.")
                return
            if not art:
                st.error("Không tải được model. Kiểm tra best_model.pkl.")
                return

            try:
                feature_dict = extract_features(url)
                cols = art["feature_cols"]
                missing = [col for col in cols if col not in feature_dict]
                if missing:
                    st.error(f"Thiếu đặc trưng đầu vào: {', '.join(missing)}")
                    return

                X = pd.DataFrame([[feature_dict[col] for col in cols]], columns=cols)
                model = art["model"]
                prediction = int(model.predict(X)[0])
                probability, _, _ = get_phishing_probability(model, X)
                is_phishing = prediction == 1
                verdict = "Phishing" if is_phishing else "Legitimate"

                analysis = full_analysis(url)
                threat = analysis["threat"]
                add_history(url, verdict, probability, threat["score"])

                st.session_state["last_scan"] = {
                    "url": url, "X": X, "feature_dict": feature_dict,
                    "verdict": verdict, "probability": probability,
                    "analysis": analysis,
                }
            except Exception as exc:
                st.error(f"Không thể phân tích URL: {exc}")
                return

        result = st.session_state.get("last_scan")
        if not result:
            st.info("Nhập URL và nhấn **Phân tích URL** để xem kết quả.")
            return

        url = result["url"]
        analysis = result["analysis"]
        threat = analysis["threat"]
        st.markdown("### Kết quả phân tích")
        st.code(url, language=None)

        r1, r2, r3 = st.columns(3)
        with r1:
            verdict_text = "PHISHING" if result["verdict"] == "Phishing" else "LEGITIMATE"
            card("KẾT LUẬN MACHINE LEARNING", verdict_text, "Dự đoán từ mô hình Random Forest")
        with r2:
            card("XÁC SUẤT PHISHING", f"{result['probability']:.1%}", "predict_proba, lớp phishing")
        with r3:
            card("THREAT SCORE", f"{threat['score']}/100", f"Mức heuristic: {threat['level']}")

        if result["verdict"] == "Phishing":
            st.error("Mô hình phân loại URL này là PHISHING. Không nên cung cấp thông tin cá nhân hoặc đăng nhập.")
        else:
            st.success("Mô hình phân loại URL này là LEGITIMATE. Kết quả không đảm bảo website tuyệt đối an toàn.")

        st.markdown("### Dấu hiệu rủi ro từ phân tích URL")
        a1, a2, a3, a4 = st.columns(4)
        with a1:
            st.markdown(f'<div class="pg-card"><div class="pg-label">SSL theo scheme</div><b>{html.escape(analysis["ssl"]["verdict"])}</b><br>{risk_badge(analysis["ssl"]["risk"])}</div>', unsafe_allow_html=True)
        with a2:
            st.markdown(f'<div class="pg-card"><div class="pg-label">TLD / Subdomain</div><b>{html.escape(analysis["dns"]["tld"])}</b><br><span class="pg-muted">{analysis["dns"]["num_subdomains"]} subdomain</span><br>{risk_badge(analysis["dns"]["risk"])}</div>', unsafe_allow_html=True)
        with a3:
            st.markdown(f'<div class="pg-card"><div class="pg-label">Khu vực suy luận</div><b>{html.escape(analysis["geo"]["inferred_region"])}</b><br>{risk_badge(analysis["geo"]["risk"])}</div>', unsafe_allow_html=True)
        with a4:
            tokens = ", ".join(analysis["tokens"]["suspicious_tokens"][:4]) or "Không phát hiện"
            st.markdown(f'<div class="pg-card"><div class="pg-label">Từ khóa đáng ngờ</div><b>{html.escape(tokens)}</b><br>{risk_badge(analysis["tokens"]["risk"])}</div>', unsafe_allow_html=True)

        if threat["reasons"]:
            with st.expander("Xem chi tiết cách tính Threat Score"):
                for points, reason in threat["reasons"]:
                    st.write(f"+{points} điểm · {reason}")
                st.caption("Threat Score là thang điểm heuristic do chương trình tự xây dựng, không phải xác suất phishing của mô hình ML.")

        st.markdown("### Explainable AI")
        x1, x2 = st.columns(2)
        with x1:
            st.markdown("#### SHAP")
            try:
                fig = make_shap_figure(art["model"], result["X"], art["feature_cols"])
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
                st.caption("SHAP ước lượng mức đóng góp của các đặc trưng vào đầu ra mô hình.")
            except Exception as exc:
                st.warning(f"Không tạo được biểu đồ SHAP: {exc}")
        with x2:
            st.markdown("#### LIME")
            X_train = load_training_data(art["feature_cols"])
            if X_train is None or len(X_train) < 2:
                st.info("Không đọc được dữ liệu đặc trưng từ dataset.csv để tạo LIME.")
            else:
                try:
                    fig = make_lime_figure(art["model"], result["X"], art["feature_cols"], X_train)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                    st.caption("LIME tạo lời giải thích cục bộ cho URL đang được phân tích.")
                except Exception as exc:
                    st.warning(f"Không tạo được biểu đồ LIME: {exc}")

        with st.expander("Xem 30 đặc trưng đầu vào"):
            feature_table = pd.DataFrame(
                list(result["feature_dict"].items()),
                columns=["Đặc trưng", "Giá trị"],
            )
            st.dataframe(feature_table, use_container_width=True, hide_index=True)

        st.caption("Giới hạn: hệ thống chỉ phân tích chuỗi URL. HTTPS, TLD và khu vực là suy luận từ URL, không phải kết quả kiểm tra trực tiếp website.")

    elif page == "Đánh giá mô hình":
        st.subheader("Đánh giá mô hình Random Forest")
        st.write(
            "Mô hình được đánh giá trên tập test riêng, chiếm 20% dữ liệu. "
            "Dữ liệu được chia theo tỷ lệ 80/20, stratify theo nhãn và random_state=42."
        )
        if not os.path.exists(DATA_PATH):
            st.error("Không tìm thấy dataset.csv trong thư mục project.")
            return

        try:
            with st.spinner("Đang huấn luyện và đánh giá Random Forest trên tập test..."):
                result = evaluate_random_forest()

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("Accuracy", f"{result['accuracy']:.2%}")
            with m2:
                st.metric("Precision", f"{result['precision']:.2%}")
            with m3:
                st.metric("Recall", f"{result['recall']:.2%}")
            with m4:
                st.metric("F1-score", f"{result['f1']:.2%}")

            st.markdown("### Phân chia dữ liệu")
            d1, d2, d3 = st.columns(3)
            d1.metric("Tổng số mẫu", f"{result['total_count']:,}")
            d2.metric("Tập huấn luyện (80%)", f"{result['train_count']:,}")
            d3.metric("Tập kiểm thử (20%)", f"{result['test_count']:,}")

            st.markdown("### Confusion Matrix")
            cm = result["matrix"]
            fig, ax = plt.subplots(figsize=(6, 4))
            fig.patch.set_facecolor("#111d30")
            ax.set_facecolor("#111d30")
            image = ax.imshow(cm, cmap="Blues")
            ax.set_xticks([0, 1], labels=["Legitimate", "Phishing"])
            ax.set_yticks([0, 1], labels=["Legitimate", "Phishing"])
            ax.set_xlabel("Nhãn dự đoán", color="#cbd5e1")
            ax.set_ylabel("Nhãn thực tế", color="#cbd5e1")
            ax.set_title("Confusion Matrix", color="#e2e8f0")
            ax.tick_params(colors="#cbd5e1")
            threshold = cm.max() / 2 if cm.max() else 0
            for row in range(2):
                for col in range(2):
                    ax.text(
                        col, row, f"{cm[row, col]:,}",
                        ha="center", va="center",
                        color="white" if cm[row, col] > threshold else "#0f172a",
                        fontsize=13, fontweight="bold"
                    )
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=False)
            plt.close(fig)

            st.markdown("### Ý nghĩa các chỉ số")
            st.write("- **Accuracy:** tỷ lệ dự đoán đúng trên tổng số mẫu kiểm thử.")
            st.write("- **Precision:** trong các URL được dự đoán là phishing, có bao nhiêu URL thực sự phishing.")
            st.write("- **Recall:** trong tất cả URL phishing, mô hình phát hiện được bao nhiêu.")
            st.write("- **F1-score:** trung bình điều hòa giữa Precision và Recall.")
            st.info(
                "Các chỉ số trên được tính bằng cách huấn luyện lại Random Forest "
                "với tham số trong notebook và đánh giá trên tập test 20%. "
                "Đây là kết quả đánh giá thực nghiệm, không phải số liệu tự đặt."
            )
        except Exception as exc:
            st.error(f"Không thể đánh giá mô hình: {exc}")

    elif page == "Lịch sử phân tích":
        st.subheader("Lịch sử quét trong phiên hiện tại")
        history = st.session_state.get("scan_history", [])
        if history:
            st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
            csv = pd.DataFrame(history).to_csv(index=False).encode("utf-8-sig")
            st.download_button("Tải lịch sử CSV", csv, "phishguard_scan_history.csv", "text/csv")
            if st.button("Xóa lịch sử"):
                st.session_state.scan_history = []
                st.rerun()
        else:
            st.info("Chưa có URL nào được phân tích trong phiên này. Lịch sử hiện lưu trong session, chưa lưu vào cơ sở dữ liệu.")

    elif page == "Thông tin mô hình":
        st.subheader("Thông tin mô hình Machine Learning")
        if not art:
            st.error("Không tìm thấy model.")
            return
        model = art["model"]
        st.write(f"**Tên mô hình:** {art.get('model_name', 'Không xác định')}")
        st.write(f"**Thuật toán:** `{type(model).__name__}`")
        st.write(f"**Số lượng đặc trưng:** {len(art['feature_cols'])}")
        st.markdown("#### Danh sách đặc trưng")
        st.dataframe(pd.DataFrame({"Feature": art["feature_cols"]}), use_container_width=True, hide_index=True)
        st.markdown("#### Phương pháp giải thích")
        st.write("- **SHAP:** giải thích đóng góp đặc trưng dựa trên Shapley values.")
        st.write("- **LIME:** xây dựng lời giải thích cục bộ quanh một mẫu đầu vào.")
        st.info(
    "Kết quả đánh giá mô hình được trình bày trong mục "
    "'Đánh giá mô hình'. Các chỉ số được tính trên tập kiểm thử "
    "riêng sau khi huấn luyện mô hình theo quy trình đã chọn."
)

    st.divider()
    st.caption("PhishGuard AI · Machine Learning & Explainable AI · Educational research prototype")


if __name__ == "__main__":
    main()
