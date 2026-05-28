import os
import pickle

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =========================================
# PAGE CONFIG
# =========================================

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🎯",
    layout="wide"
)

# =========================================
# CUSTOM CSS
# =========================================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
    color: white;
}

h1, h2, h3 {
    color: #ff4b6e;
}

.stButton>button {
    background-color: #ff4b6e;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

.stSlider > div > div > div > div {
    background-color: #ff4b6e;
}

.prediction-box {
    padding: 25px;
    border-radius: 12px;
    background-color: #111827;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
    color: white;
    margin-top: 20px;
}

</style>
""", unsafe_allow_html=True)

# =========================================
# TITLE
# =========================================

st.title("🎯 Predict Breast Cancer")

st.markdown("---")

# =========================================
# LOAD DATASET
# =========================================

df = pd.read_csv("data/data.csv")

# =========================================
# DROP UNNECESSARY COLUMNS
# =========================================

if "id" in df.columns:
    df.drop("id", axis=1, inplace=True)

if "Unnamed: 32" in df.columns:
    df.drop("Unnamed: 32", axis=1, inplace=True)

# =========================================
# ENCODE TARGET COLUMN
# =========================================

df["diagnosis"] = df["diagnosis"].map({
    "M": 1,
    "B": 0
})

# =========================================
# DATA PREVIEW
# =========================================

st.subheader("📊 Dataset Preview")

st.dataframe(df.head())

# =========================================
# DATASET STATISTICS
# =========================================

st.subheader("📋 Dataset Statistics")

st.dataframe(df.describe())

# =========================================
# CHECK NULL VALUES
# =========================================

st.subheader("🔍 Missing Values")

st.write(df.isnull().sum())

# =========================================
# SIDEBAR HYPERPARAMETERS
# =========================================

st.sidebar.header("⚙️ Hyperparameters")

n_estimators = st.sidebar.slider(
    "Number of Trees",
    10,
    500,
    100
)

max_depth = st.sidebar.slider(
    "Max Depth",
    1,
    50,
    10
)

min_samples_split = st.sidebar.slider(
    "Min Samples Split",
    2,
    10,
    2
)

min_samples_leaf = st.sidebar.slider(
    "Min Samples Leaf",
    1,
    10,
    1
)

criterion = st.sidebar.selectbox(
    "Criterion",
    ["gini", "entropy"]
)

test_size = st.sidebar.slider(
    "Test Size",
    0.1,
    0.4,
    0.2
)

random_state = st.sidebar.slider(
    "Random State",
    1,
    100,
    42
)

# =========================================
# FEATURES & TARGET
# =========================================

x = df.drop(
    "diagnosis",
    axis=1
)

y = df["diagnosis"]

# =========================================
# TRAIN TEST SPLIT
# =========================================

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=test_size,
    random_state=random_state
)

# =========================================
# MODEL
# =========================================

model = RandomForestClassifier(

    n_estimators=n_estimators,

    max_depth=max_depth,

    min_samples_split=min_samples_split,

    min_samples_leaf=min_samples_leaf,

    criterion=criterion,

    random_state=random_state
)

# =========================================
# TRAIN MODEL
# =========================================

model.fit(
    x_train,
    y_train
)

# =========================================
# SAVE MODEL
# =========================================

os.makedirs(
    "models",
    exist_ok=True
)

with open(
    "models/random_forest_classifier.pkl",
    "wb"
) as f:

    pickle.dump(model, f)

# =========================================
# LOAD MODEL
# =========================================

with open(
    "models/random_forest_classifier.pkl",
    "rb"
) as f:

    loaded_model = pickle.load(f)

# =========================================
# PREDICTIONS
# =========================================

y_pred = loaded_model.predict(
    x_test
)

# =========================================
# MODEL PERFORMANCE
# =========================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

st.subheader("📊 Model Performance")

c1, c2 = st.columns(2)

c1.metric(
    "Accuracy",
    f"{accuracy:.4f}"
)

c2.metric(
    "Features",
    x.shape[1]
)

# =========================================
# CORRELATION HEATMAP
# =========================================

st.subheader("🔥 Correlation Heatmap")

numeric_df = df.select_dtypes(
    include=np.number
)

fig_corr, ax_corr = plt.subplots(
    figsize=(14,10)
)

sns.heatmap(
    numeric_df.corr(),
    cmap="coolwarm",
    ax=ax_corr
)

st.pyplot(fig_corr)

# =========================================
# FEATURE IMPORTANCE
# =========================================

st.subheader("🌟 Feature Importance")

importance = pd.DataFrame({

    "Feature": x.columns,

    "Importance": loaded_model.feature_importances_

})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

fig_imp, ax_imp = plt.subplots(
    figsize=(10,8)
)

sns.barplot(
    data=importance.head(10),
    x="Importance",
    y="Feature",
    ax=ax_imp
)

st.pyplot(fig_imp)

# =========================================
# CONFUSION MATRIX
# =========================================

st.subheader("🧩 Confusion Matrix")

cm = confusion_matrix(
    y_test,
    y_pred
)

fig_cm, ax_cm = plt.subplots(
    figsize=(5,4)
)

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    ax=ax_cm
)

ax_cm.set_xlabel("Predicted")
ax_cm.set_ylabel("Actual")

st.pyplot(fig_cm)

# =========================================
# CLASSIFICATION REPORT
# =========================================

st.subheader("📄 Classification Report")

report = classification_report(
    y_test,
    y_pred
)

st.text(report)

# =========================================
# ACTUAL VS PREDICTED
# =========================================

st.subheader("📉 Actual vs Predicted")

fig_ap, ax_ap = plt.subplots(
    figsize=(6,4)
)

ax_ap.scatter(
    y_test,
    y_pred,
    alpha=0.6
)

ax_ap.set_xlabel("Actual")
ax_ap.set_ylabel("Predicted")

st.pyplot(fig_ap)
# =========================================
# PREDICTION SECTION
# =========================================

st.markdown("---")

st.subheader("📝 Predict Cancer")

# =========================================
# IMPORTANT FEATURES
# =========================================

radius_mean = st.slider(
    "Radius Mean",
    float(x["radius_mean"].min()),
    float(x["radius_mean"].max()),
    14.0
)

texture_mean = st.slider(
    "Texture Mean",
    float(x["texture_mean"].min()),
    float(x["texture_mean"].max()),
    20.0
)

perimeter_mean = st.slider(
    "Perimeter Mean",
    float(x["perimeter_mean"].min()),
    float(x["perimeter_mean"].max()),
    90.0
)

area_mean = st.slider(
    "Area Mean",
    float(x["area_mean"].min()),
    float(x["area_mean"].max()),
    600.0
)

smoothness_mean = st.slider(
    "Smoothness Mean",
    float(x["smoothness_mean"].min()),
    float(x["smoothness_mean"].max()),
    0.1
)

# =========================================
# INPUT DATA
# =========================================

input_data = {}

for col in x.columns:

    if col == "radius_mean":
        input_data[col] = radius_mean

    elif col == "texture_mean":
        input_data[col] = texture_mean

    elif col == "perimeter_mean":
        input_data[col] = perimeter_mean

    elif col == "area_mean":
        input_data[col] = area_mean

    elif col == "smoothness_mean":
        input_data[col] = smoothness_mean

    else:
        input_data[col] = float(
            x[col].mean()
        )

input_df = pd.DataFrame(
    [input_data]
)

# =========================================
# PREDICT BUTTON
# =========================================

if st.button("Predict Cancer"):

    prediction = loaded_model.predict(
        input_df
    )[0]

    probability = loaded_model.predict_proba(
        input_df
    )[0]

    st.markdown("---")

    if prediction == 1:

        st.markdown(f"""
        <div class="prediction-box">
            ⚠️ Malignant Cancer Detected
            <br><br>
            Probability : {probability[1]*100:.2f}%
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown(f"""
        <div class="prediction-box">
            ✅ Benign Cancer Detected
            <br><br>
            Probability : {probability[0]*100:.2f}%
        </div>
        """, unsafe_allow_html=True)