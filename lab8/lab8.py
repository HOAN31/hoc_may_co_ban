import os
import sys
import tempfile

# Ho tro hien thi tieng Viet tren Windows terminal
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8")

# Tranh loi quyen ghi khi Matplotlib tao thu muc cache
os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ==============================================================================
# BÀI 1: NẮM BẮT DỮ LIỆU VÀ TIỀN XỬ LÝ (CHURN PREDICTION GIẢ LẬP)
# ==============================================================================
print("=" * 75)
print("BÀI 1: NẮM BẮT DỮ LIỆU VÀ TIỀN XỬ LÝ (MINI PROJECT - CHURN PREDICTION)")
print("=" * 75)

# 1. Tạo tập dữ liệu giả lập bài toán Phân loại nhị phân (mô phỏng Churn Prediction)
X_raw, y_raw = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    weights=[0.7, 0.3],  # Mất cân bằng nhẹ giống bài toán Churn thực tế (70% Ở lại, 30% Rời bỏ)
    flip_y=0.03,
    random_state=42,
)

feature_names = [f"feature_{i}" for i in range(1, 11)]
df = pd.DataFrame(X_raw, columns=feature_names)
df["Churn"] = y_raw

print(f"Kích thước dữ liệu: {df.shape[0]} dòng x {df.shape[1]} cột")
print("Phân phối nhãn mục tiêu (Churn):")
print(f"  + Lớp 0 (Ở lại)  : {(df['Churn'] == 0).sum()} mẫu ({(df['Churn'] == 0).mean() * 100:.2f}%)")
print(f"  + Lớp 1 (Rời bỏ) : {(df['Churn'] == 1).sum()} mẫu ({(df['Churn'] == 1).mean() * 100:.2f}%)")
print(f"Số lượng giá trị thiếu (NaN): {df.isnull().sum().sum()}")

# 2. Chia nhỏ thành Features (X) và Labels (y)
X = df.drop(columns=["Churn"]).values
y = df["Churn"].values

# 3. Phân chia tập Train và Test theo tỉ lệ 75% - 25%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"Kích thước tập Train (75%): {X_train.shape}")
print(f"Kích thước tập Test  (25%): {X_test.shape}")


# ==============================================================================
# BÀI 2: KHỞI TẠO BASELINE MODEL VỚI PIPELINE
# ==============================================================================
print("\n" + "=" * 75)
print("BÀI 2: KHỞI TẠO BASELINE MODEL (STANDARD SCALER + LOGISTIC REGRESSION)")
print("=" * 75)

# Xây dựng Pipeline cơ bản với 2 bước: StandardScaler -> LogisticRegression
baseline_pipeline = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(random_state=42, max_iter=1000)),
    ]
)

# Huấn luyện Pipeline trên tập Train và đánh giá sơ bộ trên tập Test
baseline_pipeline.fit(X_train, y_train)
y_pred_base = baseline_pipeline.predict(X_test)
y_prob_base = baseline_pipeline.predict_proba(X_test)[:, 1]

acc_base = accuracy_score(y_test, y_pred_base)
auc_base = roc_auc_score(y_test, y_prob_base)
print(f"Accuracy (Baseline - Logistic Regression): {acc_base:.4f} ({acc_base * 100:.2f}%)")
print(f"ROC-AUC  (Baseline - Logistic Regression): {auc_base:.4f}")


# ==============================================================================
# BÀI 3: TỐI ƯU VÀ ĐÁNH GIÁ NÂNG CAO (RANDOM FOREST + GRIDSEARCHCV)
# ==============================================================================
print("\n" + "=" * 75)
print("BÀI 3: TỐI ƯU MÔ HÌNH RANDOM FOREST BẰNG GRIDSEARCHCV & ĐÁNH GIÁ NÂNG CAO")
print("=" * 75)

# Đổi mô hình trong Pipeline thành RandomForestClassifier
rf_pipeline = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(random_state=42)),
    ]
)

# Lưới siêu tham số cần tinh chỉnh
param_grid = {
    "rf__n_estimators": [50, 100, 200],
    "rf__max_depth": [None, 5, 10, 20],
    "rf__min_samples_split": [2, 5],
}

# Dùng GridSearchCV với 5-fold Cross-Validation để tìm bộ tham số tốt nhất
grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
best_params_clean = {k.replace("rf__", ""): v for k, v in grid_search.best_params_.items()}
print(f"Bộ tham số tốt nhất (best_params_): {best_params_clean}")
print(f"Độ chính xác CV tốt nhất trên Train: {grid_search.best_score_:.4f} ({grid_search.best_score_ * 100:.2f}%)")

# Dự đoán trên tập Test bằng mô hình tối ưu
y_pred_best = best_model.predict(X_test)
y_prob_best = best_model.predict_proba(X_test)[:, 1]

acc_best = accuracy_score(y_test, y_pred_best)
auc_best = roc_auc_score(y_test, y_prob_best)

print(f"\nSo sánh trên tập Test:")
print(f"  - Baseline (Logistic Regression): Accuracy = {acc_base:.4f}, ROC-AUC = {auc_base:.4f}")
print(f"  - Tối ưu (Random Forest Tuned)  : Accuracy = {acc_best:.4f}, ROC-AUC = {auc_best:.4f}")

print("\nBáo cáo phân loại chi tiết (Classification Report - Random Forest tối ưu):")
print(classification_report(y_test, y_pred_best, target_names=["Ở lại (0)", "Rời bỏ (1)"]))

# Vẽ Confusion Matrix và lưu thành file ảnh
cm = confusion_matrix(y_test, y_pred_best)
fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Ở lại (0)", "Rời bỏ (1)"])
disp.plot(cmap="Blues", ax=ax, values_format="d")
ax.set_title(f"Confusion Matrix - Random Forest Tối ưu\n(Accuracy = {acc_best * 100:.2f}%)", fontweight="bold")
plt.tight_layout()
cm_img_path = os.path.join(os.path.dirname(__file__), "bai3_confusion_matrix.png")
plt.savefig(cm_img_path, dpi=150)
plt.close()
print(f"Đã lưu biểu đồ Confusion Matrix tại: {cm_img_path}")


# ==============================================================================
# BÀI 4: CHƯƠNG TRÌNH HOÀN CHỈNH & XUẤT MÔ HÌNH VỚI JOBLIB (.PKL)
# ==============================================================================
print("\n" + "=" * 75)
print("BÀI 4: XUẤT MÔ HÌNH RA FILE .PKL BẰNG JOBLIB & NẠP LẠI DỰ ĐOÁN MẪU MỚI")
print("=" * 75)

# 1. Lưu toàn bộ Pipeline tối ưu (đã bao gồm StandardScaler + RandomForest) ra file .pkl
model_path = os.path.join(os.path.dirname(__file__), "mini_project_model.pkl")
joblib.dump(best_model, model_path)
print(f"Đã lưu mô hình Pipeline tối ưu tại: {model_path}")

# 2. Nạp lại (Load) mô hình từ file .pkl để kiểm tra triển khai thực tế
loaded_model = joblib.load(model_path)
print("Đã nạp lại mô hình từ file .pkl thành công!")

# 3. Thử dự đoán với 2 mẫu dữ liệu mới (chưa qua scaling, Pipeline sẽ tự xử lý)
new_samples = np.array([
    X_test[0],  # Lấy thử 1 mẫu đại diện từ tập kiểm thử
    np.zeros(10),  # 1 mẫu dữ liệu tổng hợp mới hoàn toàn
])
new_preds = loaded_model.predict(new_samples)
new_probs = loaded_model.predict_proba(new_samples)

print("\nKết quả dự đoán thử trên 2 mẫu dữ liệu mới:")
for idx, (pred, prob) in enumerate(zip(new_preds, new_probs), start=1):
    label_str = "Rời bỏ (1)" if pred == 1 else "Ở lại (0)"
    print(f"  + Mẫu mới #{idx}: Dự đoán = {label_str} | Xác suất [Ở lại, Rời bỏ] = [{prob[0]:.4f}, {prob[1]:.4f}]")


# ==============================================================================
# BÀI 5 (MỞ RỘNG): SO SÁNH ĐƯỜNG CONG ROC-AUC GIỮA BASELINE VÀ RANDOM FOREST
# ==============================================================================
print("\n" + "=" * 75)
print("BÀI 5 (MỞ RỘNG): TRỰC QUAN HÓA SO SÁNH ROC-AUC (BASELINE VS RANDOM FOREST)")
print("=" * 75)

fig, ax = plt.subplots(figsize=(7, 5.5))
RocCurveDisplay.from_estimator(
    baseline_pipeline, X_test, y_test, ax=ax, name="Logistic Regression"
)
RocCurveDisplay.from_estimator(
    loaded_model, X_test, y_test, ax=ax, name="Random Forest Tuned"
)
ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Ngẫu nhiên (AUC = 0.500)")
ax.set_title("So sánh đường cong ROC: Baseline vs Random Forest Tối ưu", fontweight="bold")
ax.grid(alpha=0.3)
ax.legend(loc="lower right")
plt.tight_layout()
roc_img_path = os.path.join(os.path.dirname(__file__), "bai5_roc_comparison.png")
plt.savefig(roc_img_path, dpi=150)
plt.close()
print(f"Đã lưu biểu đồ so sánh ROC-AUC tại: {roc_img_path}")

print("\nHoàn thành toàn bộ Lab 8 (Mini Project End-to-End)!")
