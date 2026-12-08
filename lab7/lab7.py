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
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_wine, make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


# ==============================================================================
# BÀI 1: SỬ DỤNG RANDOM FOREST CLASSIFIER (SO SÁNH VỚI DECISION TREE)
# ==============================================================================
print("=" * 75)
print("BÀI 1: RANDOM FOREST CLASSIFIER VS DECISION TREE TRÊN TẬP WINE")
print("=" * 75)

# 1. Tải tập dữ liệu wine
wine = load_wine()
X_w, y_w = wine.data, wine.target

# 2. Chia dữ liệu Train/Test tỷ lệ 80/20
X_train_w, X_test_w, y_train_w, y_test_w = train_test_split(
    X_w, y_w, test_size=0.2, random_state=42, stratify=y_w
)
print(f"Kích thước tập Wine: {X_w.shape} | Train: {X_train_w.shape} | Test: {X_test_w.shape}")

# 3. Khởi tạo và huấn luyện DecisionTreeClassifier và RandomForestClassifier
dt_clf = DecisionTreeClassifier(random_state=42)
rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)

dt_clf.fit(X_train_w, y_train_w)
rf_clf.fit(X_train_w, y_train_w)

# 4. Dự đoán và tính toán độ chính xác trên tập Test
y_pred_dt = dt_clf.predict(X_test_w)
y_pred_rf = rf_clf.predict(X_test_w)

acc_dt = accuracy_score(y_test_w, y_pred_dt)
acc_rf = accuracy_score(y_test_w, y_pred_rf)

print(f"- Decision Tree Accuracy : {acc_dt:.4f} ({acc_dt * 100:.2f}%)")
print(f"- Random Forest Accuracy : {acc_rf:.4f} ({acc_rf * 100:.2f}%)")

# 5. So sánh kết quả
print("\nNhận xét so sánh:")
if acc_rf > acc_dt:
    print(f"-> Random Forest đạt độ chính xác cao hơn Decision Tree (+{(acc_rf - acc_dt) * 100:.2f}%),")
elif acc_rf == acc_dt:
    print("-> Random Forest đạt độ chính xác tương đương Decision Tree trên tập Test này,")
else:
    print("-> Decision Tree nhỉnh hơn nhẹ trên lần chia này,")
print("   nhờ cơ chế học kết hợp (Ensemble - Bagging) gộp kết quả từ nhiều cây quyết định,")
print("   giúp giảm phương sai (Variance) và hạn chế Overfitting so với 1 cây đơn lẻ.")

# Vẽ biểu đồ so sánh trực quan
fig, ax = plt.subplots(figsize=(6.5, 4.5))
models_name = ["Decision Tree", "Random Forest"]
accs = [acc_dt * 100, acc_rf * 100]
bars = ax.bar(models_name, accs, color=["#e67e22", "#27ae60"], width=0.45)
ax.set_ylim(0, 110)
ax.set_ylabel("Accuracy (%)")
ax.set_title("So sánh Decision Tree và Random Forest (Tập Wine)")
ax.grid(axis="y", alpha=0.3)
for bar, val in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.2f}%", ha="center", fontweight="bold")
plt.tight_layout()
b1_img_path = os.path.join(os.path.dirname(__file__), "bai1_dt_vs_rf.png")
plt.savefig(b1_img_path, dpi=150)
plt.close()
print(f"Đã lưu biểu đồ so sánh tại: {b1_img_path}")


# ==============================================================================
# BÀI 2: XÂY DỰNG PIPELINE HOÀN CHỈNH (XỬ LÝ NaN + SCALING + RANDOM FOREST)
# ==============================================================================
print("\n" + "=" * 75)
print("BÀI 2: XÂY DỰNG PIPELINE HOÀN CHỈNH VỚI DỮ LIỆU KHUYẾT THIẾU (NaN)")
print("=" * 75)

# 1. Tạo tập dữ liệu giả lập có chứa một vài giá trị NaN
X_fake, y_fake = make_classification(
    n_samples=100, n_features=4, n_informative=3, n_redundant=0, random_state=42
)
rng = np.random.default_rng(42)
nan_mask = rng.random(X_fake.shape) < 0.1  # ~10% giá trị bị khuyết thiếu
X_fake_nan = X_fake.copy()
X_fake_nan[nan_mask] = np.nan

print(f"Số lượng giá trị NaN được tạo trong dữ liệu giả: {np.isnan(X_fake_nan).sum()}")

X_tr_f, X_te_f, y_tr_f, y_te_f = train_test_split(
    X_fake_nan, y_fake, test_size=0.2, random_state=42, stratify=y_fake
)

# 2. Xây dựng Pipeline: SimpleImputer -> StandardScaler -> RandomForestClassifier
full_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]
)

# 3. Huấn luyện Pipeline trên dữ liệu có NaN
full_pipeline.fit(X_tr_f, y_tr_f)
y_pred_f = full_pipeline.predict(X_te_f)
acc_f = accuracy_score(y_te_f, y_pred_f)
print("Đã huấn luyện Pipeline (SimpleImputer -> StandardScaler -> RandomForest) thành công!")
print(f"Độ chính xác của Pipeline trên tập Test có NaN: {acc_f:.4f} ({acc_f * 100:.2f}%)")


# ==============================================================================
# BÀI 3: CHUẨN BỊ DỮ LIỆU CHO MINI PROJECT (TITANIC TỪ URL)
# ==============================================================================
print("\n" + "=" * 75)
print("BÀI 3: CHUẨN BỊ DỮ LIỆU MINI PROJECT (TẢI TITANIC TỪ URL)")
print("=" * 75)

titanic_url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df_titanic = pd.read_csv(titanic_url)

print("1. 5 dòng đầu tiên của tập dữ liệu Titanic:")
print(df_titanic.head())

print("\n2. Thông tin cấu trúc dữ liệu (.info()):")
df_titanic.info()

print("\n3. Tóm tắt thống kê dữ liệu số (.describe()):")
print(df_titanic.describe())

print("\n4. Nhận diện các cột có giá trị khuyết thiếu (Missing Values):")
missing_counts = df_titanic.isnull().sum()
missing_cols = missing_counts[missing_counts > 0]
for col, cnt in missing_cols.items():
    pct = cnt / len(df_titanic) * 100
    print(f"  - Cột '{col}': thiếu {cnt} giá trị ({pct:.2f}%)")


# ==============================================================================
# BÀI 4: CHƯƠNG TRÌNH DEMO PIPELINE KẾT HỢP GRIDSEARCHCV (BREAST CANCER)
# ==============================================================================
print("\n" + "=" * 75)
print("BÀI 4: DEMO PIPELINE KẾT HỢP GRIDSEARCHCV TRÊN TẬP BREAST CANCER")
print("=" * 75)

cancer = load_breast_cancer()
X_c, y_c = cancer.data, cancer.target

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_c, y_c, test_size=0.2, random_state=42, stratify=y_c
)

# Sử dụng make_pipeline để tên các bước tự động là 'standardscaler' và 'randomforestclassifier'
pipe_rf = make_pipeline(
    StandardScaler(),
    RandomForestClassifier(random_state=42),
)

param_grid = {
    "randomforestclassifier__n_estimators": [50, 100, 200],
    "randomforestclassifier__max_depth": [None, 10, 20],
}

grid_search = GridSearchCV(
    estimator=pipe_rf,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
)
grid_search.fit(X_train_c, y_train_c)

print(f"Bộ tham số tốt nhất (best_params_): {grid_search.best_params_}")
print(f"Độ chính xác CV tốt nhất trên Train: {grid_search.best_score_:.4f} ({grid_search.best_score_ * 100:.2f}%)")

y_pred_c = grid_search.predict(X_test_c)
test_acc_c = accuracy_score(y_test_c, y_pred_c)
print(f"Độ chính xác trên tập Test: {test_acc_c:.4f} ({test_acc_c * 100:.2f}%)")
print("\nBáo cáo phân loại chi tiết trên tập Test (Breast Cancer):")
print(classification_report(y_test_c, y_pred_c, target_names=cancer.target_names))


# ==============================================================================
# BÀI 5 (MỞ RỘNG): PHÂN TÍCH ĐỘ QUAN TRỌNG ĐẶC TRƯNG (FEATURE IMPORTANCE)
# ==============================================================================
print("=" * 75)
print("BÀI 5 (MỞ RỘNG): TOP 5 ĐẶC TRƯNG QUAN TRỌNG NHẤT (BREAST CANCER)")
print("=" * 75)

best_rf = grid_search.best_estimator_.named_steps["randomforestclassifier"]
importances = pd.Series(best_rf.feature_importances_, index=cancer.feature_names)
top5 = importances.sort_values(ascending=False).head(5)
for feat, imp in top5.items():
    print(f"  - {feat:25s}: {imp:.4f}")

print("\nHoàn thành toàn bộ Lab 7!")
