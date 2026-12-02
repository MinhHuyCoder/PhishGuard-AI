# PhishGuard AI – Phishing Website Detection

Đồ án sinh viên: xây dựng ứng dụng phát hiện URL có dấu hiệu lừa đảo (phishing) bằng Machine Learning và giải thích kết quả bằng Explainable AI.

## 1. Giới thiệu

PhishGuard AI nhận một URL do người dùng nhập, trích xuất các đặc trưng từ chuỗi URL và sử dụng mô hình Random Forest để phân loại URL thành hai nhóm:

- **Legitimate:** URL được mô hình dự đoán là hợp lệ.
- **Phishing:** URL được mô hình dự đoán có khả năng là lừa đảo.

Ứng dụng được xây dựng bằng Python và Streamlit. Ngoài kết quả dự đoán, hệ thống còn hiển thị một số dấu hiệu rủi ro, Threat Score và phần giải thích dự đoán bằng SHAP, LIME.

> **Lưu ý:** Đây là đồ án học tập, không phải công cụ bảo mật có thể đảm bảo phát hiện mọi website lừa đảo. Kết quả dự đoán chỉ mang tính tham khảo.

## 2. Chức năng

- Nhập URL để phân tích.
- Trích xuất 30 đặc trưng từ chuỗi URL.
- Phân loại URL bằng mô hình Random Forest đã lưu trong `best_model.pkl`.
- Hiển thị xác suất dự đoán phishing từ `predict_proba`.
- Hiển thị Threat Score dựa trên các luật phân tích URL.
- Hiển thị giải thích dự đoán bằng SHAP và LIME.
- Lưu lịch sử quét trong phiên sử dụng Streamlit.
- Đánh giá mô hình bằng Accuracy, Precision, Recall, F1-score và Confusion Matrix.

**Phân biệt hai loại điểm:**

- Xác suất phishing là đầu ra xác suất của mô hình Random Forest.
- Threat Score là điểm heuristic do chương trình tính từ một số dấu hiệu URL. Đây không phải xác suất do mô hình dự đoán.

## 3. Công nghệ sử dụng

- Python
- Pandas, NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- SHAP
- LIME

## 4. Cấu trúc thư mục

```text
phishing-url-detection/
├── app.py
├── features.py
├── best_model.pkl
├── dataset.csv
├── requirements.txt
└── README.md
```

Tên hoặc số lượng file có thể khác tùy phiên bản project. Các file dữ liệu và model cần được đặt đúng đường dẫn mà ứng dụng sử dụng.

## 5. Cài đặt và chạy trên Windows

### Bước 1: Mở thư mục project

Mở thư mục project bằng VS Code, sau đó mở Terminal tại thư mục chứa `app.py`.

### Bước 2: Tạo môi trường ảo

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Bước 3: Cài thư viện

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install scikit-learn==1.6.1
```

Model pickle trong project được lưu bằng Scikit-learn 1.6.1. Vì vậy nên dùng đúng phiên bản này để hạn chế cảnh báo không tương thích khi tải model.

### Bước 4: Chạy ứng dụng

```powershell
streamlit run app.py
```

Mở địa chỉ được Streamlit hiển thị trong Terminal, thường là:

```text
http://localhost:8501
```

## 6. Cách sử dụng

1. Chọn mục **Quét URL** ở thanh điều hướng.
2. Nhập URL cần kiểm tra.
3. Nhấn **Phân tích URL**.
4. Xem kết quả phân loại, xác suất phishing và Threat Score.
5. Xem các dấu hiệu phân tích URL.
6. Xem biểu đồ SHAP và LIME để tham khảo những đặc trưng ảnh hưởng đến dự đoán.
7. Chọn **Lịch sử phân tích** để xem các URL đã quét trong phiên hiện tại.
8. Chọn **Đánh giá mô hình** để xem các chỉ số đánh giá và Confusion Matrix.

## 7. Dữ liệu và mô hình

Project sử dụng `dataset.csv` với 120.000 mẫu, gồm 30 đặc trưng và cột nhãn `label`. Theo mô tả của project gốc, tập dữ liệu đã xử lý gồm 60.000 mẫu phishing và 60.000 mẫu legitimate.

File `best_model.pkl` chứa mô hình Random Forest đã huấn luyện, tên mô hình và thứ tự các đặc trưng đầu vào.

Trang đánh giá mô hình trong ứng dụng thực hiện chia dữ liệu theo tỷ lệ 80/20, dùng `stratify` và `random_state=42`, sau đó huấn luyện Random Forest với các tham số được ghi trong mã nguồn để tính các chỉ số trên tập kiểm thử. Vì vậy, kết quả ở trang này là kết quả của lần huấn luyện đánh giá đó, không nên mặc định là chỉ số được tính trực tiếp từ file `best_model.pkl`.

## 8. Giới hạn của hệ thống

- Hệ thống phân tích chuỗi URL, không truy cập website đích.
- Các thông tin SSL, DNS và khu vực hiển thị trên giao diện được suy luận từ URL, không phải kết quả kiểm tra trực tiếp qua mạng.
- SHAP và LIME giải thích ảnh hưởng của các đặc trưng đối với dự đoán của mô hình; các biểu đồ này không chứng minh một website chắc chắn là lừa đảo.
- Lịch sử phân tích hiện được lưu trong phiên Streamlit, chưa lưu vào cơ sở dữ liệu lâu dài.
- Hiệu quả thực tế có thể thay đổi tùy theo dữ liệu, cách thu thập dữ liệu và các loại URL mới xuất hiện.

**PhishGuard AI** – Đồ án học tập về Machine Learning và Explainable AI.
