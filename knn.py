import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons, load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------
# Page Config
# --------------------------------------------------
st.set_page_config(
    page_title="KNN Extensions",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📘 K-Nearest Neighbors – Extensions (1 to 5)")
st.markdown("---")

# --------------------------------------------------
# Sidebar – Dataset Settings
# --------------------------------------------------
st.sidebar.header("⚙️ Dataset Settings")

dataset_type = st.sidebar.radio(
    "Select Dataset",
    ["Synthetic (Moons)", "Iris Dataset"]
)

samples = st.sidebar.slider("Number of Samples", 100, 1000, 500, 50)
noise = st.sidebar.slider("Noise Level", 0.0, 0.5, 0.25, 0.05)

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------
if dataset_type == "Synthetic (Moons)":
    X, y = make_moons(n_samples=samples, noise=noise, random_state=42)
else:
    iris = load_iris()
    X = iris.data[:, :2]   # Using first 2 features for visualization
    y = iris.target

scaler = StandardScaler()
X = scaler.fit_transform(X)

# --------------------------------------------------
# Dataset Visualization
# --------------------------------------------------
with st.container():
    st.subheader("📊 Dataset Visualization")

    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", s=20)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.set_title(dataset_type)

    st.pyplot(fig)

st.markdown("---")

# --------------------------------------------------
# Extension Selector
# --------------------------------------------------
extension = st.selectbox(
    "🧪 Select KNN Extension",
    [
        "Extension-1: K Sensitivity & Distance Metric",
        "Extension-2: Noise Analysis",
        "Extension-3: Train-Test Split Sensitivity",
        "Extension-4: KNN vs Logistic Regression",
        "Extension-5: Weighting & Search Algorithm"
    ]
)

# --------------------------------------------------
# Extension 1
# --------------------------------------------------
if extension == "Extension-1: K Sensitivity & Distance Metric":
    st.header("🔹 Extension-1: Hyperparameter Sensitivity Study")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    k_values = range(1, 21)
    eu_acc, man_acc = [], []

    for k in k_values:
        knn_e = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
        knn_m = KNeighborsClassifier(n_neighbors=k, metric="manhattan")

        knn_e.fit(X_train, y_train)
        knn_m.fit(X_train, y_train)

        eu_acc.append(accuracy_score(y_test, knn_e.predict(X_test)))
        man_acc.append(accuracy_score(y_test, knn_m.predict(X_test)))

    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.plot(k_values, eu_acc, marker="o", label="Euclidean")
    ax.plot(k_values, man_acc, marker="s", label="Manhattan")
    ax.set_xlabel("K Value")
    ax.set_ylabel("Accuracy")
    ax.legend()

    st.pyplot(fig)
    st.info("📌 Small K → Overfitting | Large K → Underfitting")

# --------------------------------------------------
# Extension 2
# --------------------------------------------------
elif extension == "Extension-2: Noise Analysis":
    st.header("🔹 Extension-2: Noise Impact Analysis")

    k = st.slider("Select K", 1, 15, 7)
    noise_levels = [0.05, 0.2, 0.4]

    cols = st.columns(3)

    for i, nl in enumerate(noise_levels):
        Xn, yn = make_moons(n_samples=500, noise=nl, random_state=42)
        Xn = scaler.fit_transform(Xn)

        X_train, X_test, y_train, y_test = train_test_split(Xn, yn, test_size=0.3)
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)
        acc = accuracy_score(y_test, knn.predict(X_test))

        fig, ax = plt.subplots(figsize=(3.8, 3))
        ax.scatter(Xn[:, 0], Xn[:, 1], c=yn, cmap="coolwarm", s=15)
        ax.set_title(f"Noise={nl} | Acc={acc:.2f}")

        cols[i].pyplot(fig)

    st.warning("⚠️ Higher noise reduces KNN stability.")

# --------------------------------------------------
# Extension 3
# --------------------------------------------------
elif extension == "Extension-3: Train-Test Split Sensitivity":
    st.header("🔹 Extension-3: Train–Test Split Sensitivity")

    k = st.slider("Select K", 1, 15, 7)
    splits = [0.4, 0.3, 0.2]

    for ts in splits:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=ts, random_state=42
        )
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)
        acc = accuracy_score(y_test, knn.predict(X_test))

        st.success(f"Test Size {int(ts*100)}% → Accuracy: {acc:.3f}")

# --------------------------------------------------
# Extension 4
# --------------------------------------------------
elif extension == "Extension-4: KNN vs Logistic Regression":
    st.header("🔹 Extension-4: Model Comparison")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    k = st.slider("Select K", 1, 15, 7)

    knn = KNeighborsClassifier(n_neighbors=k)
    lr = LogisticRegression()

    knn.fit(X_train, y_train)
    lr.fit(X_train, y_train)

    col1, col2 = st.columns(2)
    col1.metric("KNN Accuracy", f"{accuracy_score(y_test, knn.predict(X_test)):.3f}")
    col2.metric("Logistic Regression Accuracy", f"{accuracy_score(y_test, lr.predict(X_test)):.3f}")

# --------------------------------------------------
# Extension 5
# --------------------------------------------------
elif extension == "Extension-5: Weighting & Search Algorithm":
    st.header("🔹 Extension-5: Weighting & Neighbor Search")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    k = st.slider("Select K", 1, 15, 7)

    knn_u = KNeighborsClassifier(n_neighbors=k, weights="uniform")
    knn_d = KNeighborsClassifier(n_neighbors=k, weights="distance")

    knn_u.fit(X_train, y_train)
    knn_d.fit(X_train, y_train)

    st.write("✅ Uniform Weights Accuracy:", accuracy_score(y_test, knn_u.predict(X_test)))
    st.write("✅ Distance Weights Accuracy:", accuracy_score(y_test, knn_d.predict(X_test)))

    st.subheader("🔍 Search Algorithms")

    for algo in ["auto", "kd_tree", "ball_tree", "brute"]:
        knn = KNeighborsClassifier(n_neighbors=k, algorithm=algo)
        knn.fit(X_train, y_train)
        acc = accuracy_score(y_test, knn.predict(X_test))
        st.write(f"**{algo.upper()} → Accuracy: {acc:.3f}**")