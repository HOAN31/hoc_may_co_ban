# BÀI TẬP LỚN / ASSIGNMENT HOÀN CHỈNH (GIAI ĐOẠN 1 & 2)
## MÔN: HỌC MÁY CƠ BẢN (ITA202) - FPT POLYTECHNIC


### 1. Giới thiệu bài toán & Dữ liệu
- **Bài toán:** Dự báo nguy cơ khách hàng hủy dịch vụ viễn thông (`Churn: Yes/No`).
- **Dữ liệu gốc:** 7.043 dòng x 21 cột (1 mã định danh `customerID`, 4 thông tin nhân khẩu học, 9 dịch vụ viễn thông, 6 thông tin hợp đồng & thanh toán, 1 biến mục tiêu `Churn`).
- **Tỷ lệ phân phối mục tiêu:**
  - `No` (Ở lại): 5.174 khách hàng (~73.46%)
  - `Yes` (Rời mạng): 1.869 khách hàng (~26.54%)

---

### 2. Các bước tiền xử lý dữ liệu đã thực hiện
1. **Khám phá dữ liệu (EDA):** Kiểm tra `shape`, `info()` và `describe()`; thống kê phân phối nhãn Churn.
2. **Loại bỏ thuộc tính không cần thiết:** Drop cột `customerID` (mã ngẫu nhiên không có giá trị học máy).
3. **Phát hiện & xử lý dữ liệu khuyết thiếu / sai kiểu:**
   - Cột `TotalCharges` có 11 dòng mang chuỗi khoảng trắng `' '`.
   - Toàn bộ 11 dòng này đều có `tenure = 0` (khách hàng mới đăng ký trong tháng đầu tiên).
   - Chuyển sang dạng `float` và điền giá trị `0.0`.
4. **Phát hiện & xử lý ngoại lệ:** Dùng Boxplot để khảo sát và ngưỡng IQR (1.5 × IQR) học từ Train cho `tenure`, `MonthlyCharges`, `TotalCharges`. Lần chạy hiện tại không có điểm nào vượt ngưỡng nên không làm thay đổi giá trị hay loại bỏ khách hàng; code vẫn chặn giá trị ngoài ngưỡng nếu phát sinh.
5. **Mã hóa biến mục tiêu và biến nhị phân:**
   - `Churn`: 'No' -> 0, 'Yes' -> 1
   - `gender`: 'Female' -> 0, 'Male' -> 1
   - `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`: 'No' -> 0, 'Yes' -> 1
6. **Mã hóa các biến danh mục (One-Hot Encoding):** Áp dụng `pd.get_dummies(..., drop_first=True)` cho 10 biến phân loại nhằm chống bẫy biến giả (Dummy Variable Trap).
7. **Chia tập và chuẩn hóa:** Chia Train/Test theo tỷ lệ 80:20 (`random_state=42`, stratify theo Churn); ngưỡng IQR và `StandardScaler` chỉ fit trên Train.
8. **Xuất file dữ liệu sạch:** Lưu tại `asm/data/telco_churn_preprocessed.csv` (7.043 dòng x 31 cột), áp dụng cùng ngưỡng IQR và scaler học từ Train.

---

### 3. Kết quả đánh giá mô hình cơ sở (Baseline Logistic Regression)
- **Độ chính xác (Accuracy):** **80.62%**
- **Precision:** 0.6593
- **Recall:** 0.5588
- **F1-Score:** 0.6049
- **ROC-AUC Score:** **0.8422**

---

### 4. Hình ảnh minh chứng kết quả chạy thực nghiệm

#### Dashboard kết quả tiền xử lý (Link 3):
![Kết quả chạy tiền xử lý](images/ket_qua_chay_tien_xu_ly.png)

#### Phân phối nhãn mục tiêu Churn:
![Phân phối Churn](images/eda_churn_distribution.png)

#### Boxplot thâm niên (tenure) và cước phí tháng theo nhãn Churn:
![Phân tích cước phí và thâm niên](images/eda_charges_tenure.png)

---

### 5. Kết luận Giai đoạn 1
- Đã hoàn thành EDA, làm sạch dữ liệu, mã hóa, chuẩn hóa và chia tập dữ liệu.
- Đã huấn luyện và đánh giá mô hình baseline Logistic Regression bằng các chỉ số Accuracy, Precision, Recall, F1-Score và ROC-AUC.
- Dữ liệu sau xử lý và các biểu đồ minh chứng đã sẵn sàng để nộp.

---

## 6. Giai đoạn 2 - Tối ưu hóa và Đóng gói

### 6.1. Kiểm tra mô hình cơ sở bằng Cross-Validation
- Xây dựng Pipeline sử dụng `ColumnTransformer` chỉ chuẩn hóa 3 đặc trưng số (`tenure`, `MonthlyCharges`, `TotalCharges`) trên dữ liệu chưa scale (`X_train_clipped`) để tránh Data Leakage và Double-Scaling.
- Đánh giá `LogisticRegression` bằng 5-Fold Stratified Cross-Validation: Accuracy trung bình **0.8028**, Accuracy Test **0.8062** (khớp hoàn toàn Giai đoạn 1).

### 6.2. Mô hình nâng cao & GridSearchCV
- Thử nghiệm `KNN`, `DecisionTreeClassifier` và `RandomForestClassifier` trong `Pipeline` kết hợp `GridSearchCV` (5-Fold CV).

| Mô hình | Tham số tối ưu | Accuracy 5-Fold CV | Accuracy Test | ROC-AUC Test |
|---|---|---:|---:|---:|
| Logistic Regression | Mặc định (`C=1.0`) | 0.8028 | 0.8062 | 0.8422 |
| KNN | `n_neighbors=21, weights='uniform'` | 0.7961 | 0.7835 | 0.8260 |
| Decision Tree | `criterion='gini', max_depth=5, min_samples_split=10` | 0.7898 | 0.7942 | 0.8267 |
| **Random Forest** | `n_estimators=200, max_depth=10, min_samples_leaf=5` | **0.8048** | 0.8020 | **0.8443** |

Mô hình **Random Forest** được chọn làm mô hình cuối cùng dựa trên **5-Fold CV Accuracy cao nhất (`0.8048`)** và **ROC-AUC cao nhất (`0.8443`)**:

- Accuracy Test: **80.20%**
- Precision: **0.6632**
- Recall: **0.5160**
- F1-Score: **0.5805**
- ROC-AUC: **0.8443**

### 6.3. Pipeline, Lưu mô hình & Báo cáo
- Mô hình cuối được đóng gói trọn vẹn cùng `ColumnTransformer` (`StandardScaler` cho biến số) trong một `Pipeline`.
- File mô hình: [asm/models/telco_churn_best_model.pkl](models/telco_churn_best_model.pkl)
- File báo cáo Word (bản gốc): [asm/BAO_CAO_ASM_HOAN_CHINH.docx](BAO_CAO_ASM_HOAN_CHINH.docx)
- Code đã nạp lại file `.pkl` và thử dự đoán thành công 5 mẫu chưa scale từ tập kiểm thử.
- Biểu đồ so sánh mô hình: [asm/images/so_sanh_model_va_confusion_matrix.png](images/so_sanh_model_va_confusion_matrix.png)

---

## 7. Hướng dẫn chạy

```powershell
cd C:\Users\ACER\OneDrive\Desktop\hoa_may_co_ban
.\.venv\Scripts\python.exe .\asm\tien_xu_ly_telco.py
```
