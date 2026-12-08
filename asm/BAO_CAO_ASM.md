# BÁO CÁO ASSIGNMENT - DỰ BÁO KHÁCH HÀNG RỜI MẠNG

## 1. Giới thiệu

Mục tiêu của dự án là dự báo khả năng khách hàng rời bỏ dịch vụ viễn thông. Đây là bài toán phân loại nhị phân:

- `0`: khách hàng ở lại.
- `1`: khách hàng rời mạng.

Dữ liệu Telco Customer Churn gồm 7.043 dòng và 21 cột gốc.

---

## 2. Khám phá và làm sạch dữ liệu (Giai đoạn 1)

- Kiểm tra `shape`, `info()` và `describe()`.
- Loại bỏ `customerID` vì không mang giá trị dự đoán.
- Chuyển `TotalCharges` sang kiểu số (`float`) và điền `0.0` cho 11 dòng có khoảng trắng (tương ứng khách hàng mới ký hợp đồng `tenure = 0`).
- Phát hiện ngoại lệ bằng Boxplot và ngưỡng IQR (fit trên tập Train) cho `tenure`, `MonthlyCharges`, `TotalCharges` (lần chạy thực tế phát hiện 0 điểm vượt ngưỡng).
- Chia tập 80% Train (5.634 mẫu) và 20% Test (1.409 mẫu) bằng `train_test_split(..., stratify=y, random_state=42)`.
- Chuẩn hóa dữ liệu bằng `StandardScaler` chỉ fit trên Train (chống Data Leakage), đồng thời xuất tập dữ liệu sạch tại `asm/data/telco_churn_preprocessed.csv` (7.043 dòng × 31 cột).

---

## 3. Mã hóa dữ liệu

- Mã hóa nhị phân cho biến mục tiêu (`Churn`: No → 0, Yes → 1) và các cột nhị phân (`gender`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`).
- Mã hóa 10 biến danh mục bằng One-Hot Encoding với `drop_first=True`.
- Sau xử lý, dữ liệu có 30 đặc trưng và 1 cột mục tiêu (`Churn`).

---

## 4. Mô hình cơ sở (Baseline - Giai đoạn 1)

Mô hình cơ sở là `LogisticRegression` (max_iter=1000):

- **Accuracy**: **80.62%**
- **Precision**: **0.6593**
- **Recall**: **0.5588**
- **F1-Score**: **0.6049**
- **ROC-AUC**: **0.8422**

Đánh giá lại qua 5-Fold Stratified Cross-Validation trên tập Train (sử dụng `Pipeline` với `ColumnTransformer` chỉ chuẩn hóa 3 biến số trong từng Fold): **Accuracy trung bình = 0.8028**.

---

## 5. Mô hình nâng cao, Pipeline và GridSearchCV (Giai đoạn 2)

Các mô hình được đưa vào `Pipeline` (`ColumnTransformer` chuẩn hóa `num_cols` → Mô hình phân loại) trên dữ liệu chưa scale (`X_train_clipped`) nhằm tránh Data Leakage và tránh Double-Scaling. Dùng `GridSearchCV` kết hợp 5-Fold Stratified Cross-Validation để tinh chỉnh siêu tham số:

| Mô hình | Tham số tối ưu (`GridSearchCV`) | Accuracy CV (5-Fold) | Accuracy Test | ROC-AUC Test |
|---|---|---:|---:|---:|
| Logistic Regression (Baseline) | Mặc định (`C=1.0`) | 0.8028 | 0.8062 | 0.8422 |
| KNN | `n_neighbors=21, weights='uniform'` | 0.7961 | 0.7835 | 0.8260 |
| Decision Tree | `criterion='gini', max_depth=5, min_samples_split=10` | 0.7898 | 0.7942 | 0.8267 |
| **Random Forest** | `n_estimators=200, max_depth=10, min_samples_leaf=5` | **0.8048** | 0.8020 | **0.8443** |

**Random Forest** được chọn làm mô hình cuối cùng dựa trên tiêu chí **5-Fold Cross-Validation Accuracy cao nhất (`0.8048`)** (tránh nhìn trộm tập Test khi chọn mô hình), đồng thời đạt **ROC-AUC cao nhất trên tập Test (`0.8443`)**.

---

## 6. Kết quả mô hình cuối trên tập Test

- **Accuracy**: **80.20%** (`(937 + 193) / 1409`)
- **Precision (lớp Rời mạng)**: **0.6632**
- **Recall (lớp Rời mạng)**: **0.5160**
- **F1-Score (lớp Rời mạng)**: **0.5805**
- **ROC-AUC**: **0.8443**

**Nhận xét & Đề xuất thực tế:** Mô hình Random Forest đạt khả năng phân tách tổng thể tốt (`ROC-AUC = 0.8443`) và độ chuẩn xác (`Precision = 0.6632`) cao hơn Baseline. Tuy nhiên, Recall lớp rời mạng (`0.5160`) vẫn ở mức trung bình do dữ liệu gốc mất cân bằng (`73.46%` vs `26.54%`). Khi triển khai thực tế, có thể hạ ngưỡng xác suất dự đoán (ví dụ `0.35–0.40` thay vì `0.50`) hoặc áp dụng kỹ thuật tái lấy mẫu (`SMOTE`) để phát hiện được nhiều khách hàng sắp rời bỏ hơn.

---

## 7. Sản phẩm đã đóng gói

- **Mã nguồn hoàn chỉnh:** `asm/tien_xu_ly_telco.py`
- **Dữ liệu đã tiền xử lý:** `asm/data/telco_churn_preprocessed.csv`
- **Mô hình Pipeline tối ưu:** `asm/models/telco_churn_best_model.pkl` (đã nạp lại bằng `joblib.load()` và dự đoán thử thành công trên 5 mẫu chưa scale)
- **Báo cáo Word (file gốc):** `asm/BAO_CAO_ASM_HOAN_CHINH.docx`
- **Biểu đồ trực quan:** `asm/images/` (bao gồm `so_sanh_model_va_confusion_matrix.png`, `ket_qua_chay_tien_xu_ly.png`, `duong_cong_roc_auc.png`, và bộ biểu đồ EDA)
