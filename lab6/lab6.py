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

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


# ==============================================================================
# BÀI 1: NHẬN BIẾT OVERFITTING VÀ UNDERFITTING
# ==============================================================================
print("=" * 75)
print("BÀI 1: NHẬN BIẾT OVERFITTING VÀ UNDERFITTING (POLYNOMIAL REGRESSION)")
print("=" * 75)

# 1. Tạo tập dữ liệu giả lập theo hàm sin có nhiễu
np.random.seed(42)
n_samples = 40
X = np.sort(np.random.rand(n_samples))[:, np.newaxis]
y_true_fn = lambda x: np.cos(1.5 * np.pi * x)
y = y_true_fn(X).ravel() + np.random.randn(n_samples) * 0.15

X_train_1, X_test_1, y_train_1, y_test_1 = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 2. Huấn luyện 3 mô hình với bậc 1 (Underfitting), bậc 4 (Good fit), bậc 15 (Overfitting)
degrees = [1, 4, 15]
labels = [
    "Bậc 1 - Underfitting (Bias cao)",
    "Bậc 4 - Good Fit (Vừa vặn)",
    "Bậc 15 - Overfitting (Variance cao)",
]
colors = ["#e74c3c", "#2ecc71", "#3498db"]

X_plot = np.linspace(0, 1, 200)[:, np.newaxis]

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)

for idx, (degree, label, color) in enumerate(zip(degrees, labels, colors)):
    model = Pipeline(
        steps=[
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("scaler", StandardScaler()),
            ("lr", LinearRegression()),
        ]
    )
    model.fit(X_train_1, y_train_1)

    train_mse = mean_squared_error(y_train_1, model.predict(X_train_1))
    test_mse = mean_squared_error(y_test_1, model.predict(X_test_1))
    print(f"- {label:36s} | Train MSE: {train_mse:.4f} | Test MSE: {test_mse:.4f}")

    ax = axes[idx]
    ax.scatter(X_train_1, y_train_1, color="#2c3e50", s=30, label="Dữ liệu Train")
    ax.scatter(X_test_1, y_test_1, color="#f39c12", marker="^", s=45, label="Dữ liệu Test")
    ax.plot(X_plot, y_true_fn(X_plot), color="gray", linestyle="--", label="Hàm thực tế")
    ax.plot(X_plot, model.predict(X_plot), color=color, linewidth=2.2, label=f"Dự đoán (bậc {degree})")
    ax.set_title(f"{label}\nTrain MSE={train_mse:.3f} | Test MSE={test_mse:.3f}", fontsize=10.5)
    ax.set_xlabel("X")
    if idx == 0:
        ax.set_ylabel("y")
    ax.set_ylim(-1.8, 1.8)
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)

plt.suptitle("So sánh Underfitting, Good Fit và Overfitting", fontsize=13, fontweight="bold")
plt.tight_layout()
b1_img_path = os.path.join(os.path.dirname(__file__), "bai1_overfitting_underfitting.png")
plt.savefig(b1_img_path, dpi=150)
plt.close()

print("\nGiải thích qua biểu đồ:")
print("- Bias cao (Underfitting - Bậc 1): Mô hình tuyến tính quá đơn giản, không nắm bắt")
print("  được đường cong của hàm cos/sin -> sai số (MSE) cao trên cả Train lẫn Test.")
print("- Good Fit (Bậc 4): Đường cong bám sát quy luật thực tế, không bị nhiễu chi phối")
print("  -> sai số thấp và cân bằng trên cả Train và Test.")
print("- Variance cao (Overfitting - Bậc 15): Mô hình quá phức tạp, cố gắng đi qua")
print("  từng điểm nhiễu trên Train (Train MSE rất thấp) nhưng dao động mạnh và dự đoán")
print("  kém trên Test (Test MSE tăng vọt).")
print(f"Đã lưu biểu đồ Bài 1 tại: {b1_img_path}")


# ==============================================================================
# BÀI 2: ĐÁNH GIÁ MÔ HÌNH VỚI CROSS-VALIDATION
# ==============================================================================
print("\n" + "=" * 75)
print("BÀI 2: ĐÁNH GIÁ MÔ HÌNH DECISION TREE VỚI 5-FOLD CROSS-VALIDATION")
print("=" * 75)

digits = load_digits()
dt_model = DecisionTreeClassifier(random_state=42)

cv_scores = cross_val_score(dt_model, digits.data, digits.target, cv=5, scoring="accuracy")

print(f"Kích thước tập Digits: {digits.data.shape}")
print("Kết quả Accuracy qua 5 lần chạy (5-Fold CV):")
for fold_idx, score in enumerate(cv_scores, start=1):
    print(f"  + Fold {fold_idx}: {score:.4f} ({score * 100:.2f}%)")
print(f"-> Accuracy trung bình: {cv_scores.mean():.4f} ({cv_scores.mean() * 100:.2f}%)")
print(f"-> Độ lệch chuẩn (Std): {cv_scores.std():.4f}")


# ==============================================================================
# BÀI 3: TINH CHỈNH SIÊU THAM SỐ (TUNING) VỚI GRID SEARCH
# ==============================================================================
print("\n" + "=" * 75)
print("BÀI 3: TINH CHỈNH SIÊU THAM SỐ KNN BẰNG GRIDSEARCHCV (BREAST CANCER)")
print("=" * 75)

cancer = load_breast_cancer()

# Sử dụng Pipeline để chuẩn hóa dữ liệu (bắt buộc với KNN) mà không bị Data Leakage trong CV
knn_pipe = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier()),
    ]
)

param_grid_knn = {
    "knn__n_neighbors": list(range(1, 21)),
    "knn__weights": ["uniform", "distance"],
}

grid_knn = GridSearchCV(
    estimator=knn_pipe,
    param_grid=param_grid_knn,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
)
grid_knn.fit(cancer.data, cancer.target)

best_params_clean = {
    k.replace("knn__", ""): v for k, v in grid_knn.best_params_.items()
}
print(f"Kích thước tập Breast Cancer: {cancer.data.shape}")
print(f"Bộ tham số tốt nhất (best_params_): {best_params_clean}")
print(f"Độ chính xác CV cao nhất (best_score_): {grid_knn.best_score_:.4f} ({grid_knn.best_score_ * 100:.2f}%)")


# ==============================================================================
# BÀI 4: CHƯƠNG TRÌNH HOÀN CHỈNH - XÂY DỰNG VÀ TỐI ƯU MÔ HÌNH (WINE + SVC)
# ==============================================================================
print("\n" + "=" * 75)
print("BÀI 4: QUY TRÌNH HOÀN CHỈNH - TỐI ƯU SVC TRÊN TẬP WINE")
print("=" * 75)

# 1. Tải dữ liệu wine
wine = load_wine()

# 2. Chia dữ liệu thành Train và Test set (80/20)
X_train_w, X_test_w, y_train_w, y_test_w = train_test_split(
    wine.data,
    wine.target,
    test_size=0.2,
    random_state=42,
    stratify=wine.target,
)
print(f"Tập Train: {X_train_w.shape}, Tập Test: {X_test_w.shape}")

# 3 & 4. Chuẩn hóa dữ liệu với StandardScaler và sử dụng mô hình SVC trong Pipeline
svc_pipe = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("svc", SVC(random_state=42)),
    ]
)

# 5. Dùng GridSearchCV trên tập Train để tìm tham số tốt nhất
param_grid_svc = {
    "svc__C": [0.1, 1, 10, 100],
    "svc__kernel": ["linear", "rbf", "poly"],
    "svc__gamma": ["scale", "auto"],
}

grid_svc = GridSearchCV(
    estimator=svc_pipe,
    param_grid=param_grid_svc,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
)

# 6. Huấn luyện mô hình tốt nhất bằng toàn bộ tập Train (GridSearchCV tự động refit)
grid_svc.fit(X_train_w, y_train_w)

best_svc_params = {k.replace("svc__", ""): v for k, v in grid_svc.best_params_.items()}
print(f"Tham số SVC tốt nhất trên Train CV: {best_svc_params}")
print(f"Độ chính xác CV trên Train: {grid_svc.best_score_:.4f}")

# 7. Dự đoán trên tập Test và in ra classification_report cuối cùng
y_pred_w = grid_svc.predict(X_test_w)
test_acc_w = accuracy_score(y_test_w, y_pred_w)
print(f"Độ chính xác trên tập Test: {test_acc_w:.4f} ({test_acc_w * 100:.2f}%)")
print("\nBáo cáo phân loại chi tiết (Classification Report) trên tập Test:")
print(classification_report(y_test_w, y_pred_w, target_names=wine.target_names))


# ==============================================================================
# BÀI 5 (MỞ RỘNG THEO VỞ GHI NOTE 6): TỐI ƯU ĐỘ SÂU DECISION TREE CHỐNG OVERFITTING
# ==============================================================================
print("=" * 75)
print("BÀI 5 (MỞ RỘNG): KIỂM SOÁT OVERFITTING BẰNG MAX_DEPTH TRÊN DECISION TREE")
print("=" * 75)

X_tr_d, X_te_d, y_tr_d, y_te_d = train_test_split(
    digits.data, digits.target, test_size=0.2, random_state=42, stratify=digits.target
)
dt_full = DecisionTreeClassifier(random_state=42).fit(X_tr_d, y_tr_d)
dt_pruned = DecisionTreeClassifier(max_depth=10, min_samples_leaf=3, random_state=42).fit(X_tr_d, y_tr_d)

print(f"- Decision Tree không giới hạn: Train Acc = {dt_full.score(X_tr_d, y_tr_d):.4f} | Test Acc = {dt_full.score(X_te_d, y_te_d):.4f}")
print(f"- Decision Tree (max_depth=10) : Train Acc = {dt_pruned.score(X_tr_d, y_tr_d):.4f} | Test Acc = {dt_pruned.score(X_te_d, y_te_d):.4f}")
print("\nHoàn thành toàn bộ Lab 6!")
