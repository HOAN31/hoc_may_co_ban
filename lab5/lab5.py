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
from sklearn.datasets import load_iris, make_blobs
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


# ==============================================================================
# BAi 1: PHAN LOAI VOI K-NEAREST NEIGHBORS (KNN)
# ==============================================================================
print("=" * 70)
print("BAI 1: PHAN LOAI VOI K-NEAREST NEIGHBORS (KNN)")
print("=" * 70)

# 1. Tai du lieu Iris
iris = load_iris()
X = iris.data
y = iris.target

print(f"So luong mau: {X.shape[0]}, So dac trung: {X.shape[1]}")
print(f"Ten cac lop: {list(iris.target_names)}")

# 2. Chia du lieu: 70% Train, 30% Test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y,
)
print(f"Kich thuoc tap Train: {X_train.shape}")
print(f"Kich thuoc tap Test:  {X_test.shape}")

# 3. Pipeline: chuan hoa du lieu roi huan luyen KNN voi K = 5
knn_model = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=5)),
    ]
)
knn_model.fit(X_train, y_train)

# 4. Du doan va danh gia
y_pred_knn = knn_model.predict(X_test)
knn_accuracy = accuracy_score(y_test, y_pred_knn)
print(f"Do chinh xac cua KNN (k=5): {knn_accuracy:.4f} ({knn_accuracy * 100:.2f}%)")


# ==============================================================================
# BAI 2: GOM CUM VOI K-MEANS
# ==============================================================================
print("\n" + "=" * 70)
print("BAI 2: GOM CUM VOI K-MEANS")
print("=" * 70)

# 1. Tao du lieu gia lap gom 3 cum
X_blobs, y_blobs = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=1.2,
    random_state=42,
)

# 2. Ap dung K-Means gom thanh 3 cum
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_blobs)
centroids = kmeans.cluster_centers_

print("Da huan luyen K-Means voi 3 cum.")
print("Tam cua cac cum:")
for i, centroid in enumerate(centroids):
    print(f"- Cum {i}: ({centroid[0]:.4f}, {centroid[1]:.4f})")

# 3. Truc quan hoa ket qua gom cum va hien thi tam cum
plt.figure(figsize=(9, 6))
scatter = plt.scatter(
    X_blobs[:, 0],
    X_blobs[:, 1],
    c=cluster_labels,
    cmap="viridis",
    s=45,
    alpha=0.75,
)
plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    c="red",
    marker="X",
    s=220,
    edgecolors="black",
    linewidths=1,
    label="Centroids",
)
plt.title("Bai 2: K-Means gom 3 cum du lieu", fontsize=13, fontweight="bold")
plt.xlabel("Dac trung 1")
plt.ylabel("Dac trung 2")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)

kmeans_chart_path = os.path.join(os.path.dirname(__file__), "bai2_kmeans_clusters.png")
plt.savefig(kmeans_chart_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"Da luu bieu do gom cum tai: {kmeans_chart_path}")


# ==============================================================================
# BAI 3: PHAN LOAI VOI DECISION TREE
# ==============================================================================
print("\n" + "=" * 70)
print("BAI 3: PHAN LOAI VOI DECISION TREE")
print("=" * 70)

# Gioi han do sau de giam nguy co hoc vet
tree_model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42,
)
tree_model.fit(X_train, y_train)
y_pred_tree = tree_model.predict(X_test)
tree_accuracy = accuracy_score(y_test, y_pred_tree)

print(f"Do chinh xac cua Decision Tree (max_depth=3): {tree_accuracy:.4f} "
      f"({tree_accuracy * 100:.2f}%)")
print(f"So sanh KNN: {knn_accuracy:.4f} | Decision Tree: {tree_accuracy:.4f}")

print("\n--- Bao cao phan loai (Decision Tree) ---")
print(classification_report(
    y_test,
    y_pred_tree,
    target_names=iris.target_names,
))

print("Nhan xet:")
print("- KNN: du doan bang nhieu hang xom gan nhat, can chuan hoa du lieu; "
      "du doan co the cham voi du lieu lon vi phai tinh khoang cach.")
print("- Decision Tree: de hieu, kha nhanh trong du doan va khong can scaling; "
      "can gioi han do sau de tranh overfitting.")


# ==============================================================================
# BAI 4: HAM danh gia dong thoi 3 mo hinh
# ==============================================================================
print("\n" + "=" * 70)
print("BAI 4: SO SANH LOGISTIC REGRESSION, KNN VA DECISION TREE")
print("=" * 70)


def evaluate_models(X_train, X_test, y_train, y_test):
    """
    Huan luyen va danh gia dong thoi Logistic Regression, KNN va Decision Tree.
    Tra ve dict chua ten mo hinh va accuracy tren tap test.
    """
    models = {
        "Logistic Regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "KNN": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=3,
            random_state=42,
        ),
    }

    accuracies = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracies[name] = accuracy_score(y_test, y_pred)

    return accuracies


model_results = evaluate_models(X_train, X_test, y_train, y_test)
print("Bang ket qua do chinh xac:")
for name, accuracy in model_results.items():
    print(f"- {name}: {accuracy:.4f} ({accuracy * 100:.2f}%)")

best_model = max(model_results, key=model_results.get)
print(f"\nMo hinh tot nhat tren bo du lieu nay: {best_model}")

print("\n" + "=" * 70)
print("HOAN THANH!")
print("=" * 70)
