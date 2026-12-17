# =============================================================================
# Bank Customer Churn Prediction - Streamlit App
# Programming for Data Science - Term Project
# Author: Uğur Hayat Gedioğlu
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -----------------------------------------------------------------------------
# 1) Genel ayarlar ve sabitler
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Bank Customer Churn Predictor", page_icon="🏦", layout="wide")

DATA_PATH = "data/Churn_Modelling.csv"          # goreli yol (deploy icin onemli)
DATASET_URL = "https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling"
TARGET = "Exited"                                # hedef degisken: 1 = ayrildi, 0 = kaldi
ID_COLUMNS = ["RowNumber", "CustomerId", "Surname"]   # kimlik bilgisi -> modele girmez
CATEGORICAL = ["Geography", "Gender"]
NUMERIC = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
           "HasCrCard", "IsActiveMember", "EstimatedSalary"]
FEATURES = CATEGORICAL + NUMERIC
RANDOM_STATE = 42


# -----------------------------------------------------------------------------
# 2) Veriyi yukleme (cache: her etkilesimde yeniden okunmaz)
# -----------------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=ID_COLUMNS)  # ID ve soyad tahmin icin anlamsiz + veri etigi
    return df


# -----------------------------------------------------------------------------
# 3) Baslik ve sekmeler
# -----------------------------------------------------------------------------
df = load_data()

st.title("🏦 Bank Customer Churn Predictor")
st.write("Predicting which bank customers are likely to leave, so that the bank can act before they go.")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. Data Overview", "2. Data Visualization", "3. Pre-processing",
    "4. Feature Importance", "5. Model", "6. Make a Prediction",
])

# ============================== TAB 1 =========================================
with tab1:
    st.header("Data Overview")
    st.subheader("Why does this problem matter?")
    st.write(
        "Customer churn means that a customer stops working with the bank. "
        "Winning a new customer usually costs a bank much more than keeping an existing one, "
        "and with digital banking and fintech apps, switching banks now takes only a few minutes. "
        "A model that flags customers with a high risk of leaving helps the customer relationship "
        "and marketing teams contact the right customers in time with targeted offers."
    )
    st.markdown(f"**Dataset:** Churn Modelling (Kaggle) – [source link]({DATASET_URL})")
    st.markdown(
        "- **Each row** represents one customer of a European bank.\n"
        f"- **Target variable:** `{TARGET}` (1 = the customer left the bank, 0 = stayed).\n"
        f"- **Predictive variables ({len(FEATURES)}):** " + ", ".join(f"`{c}`" for c in FEATURES) + ".\n"
        "- **Removed columns:** `RowNumber`, `CustomerId` and `Surname` are only identifiers; "
        "they carry no meaningful information for prediction and removing them also protects privacy."
    )

    st.subheader("Data preview")
    st.dataframe(df.head(10))
    c1, c2 = st.columns(2)
    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])

    st.subheader("Data types")
    st.dataframe(df.dtypes.astype(str).rename("dtype"))
    st.subheader("Summary statistics")
    st.dataframe(df.describe().T)

    st.subheader("Class distribution of the target")
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(["Stayed (0)", "Exited (1)"], counts.values, color=["#4C72B0", "#DD8452"])
    ax.set_ylabel("Number of customers")
    ax.set_title("Target distribution")
    st.pyplot(fig)
    st.write(
        f"{counts[0]} customers stayed ({counts[0] / len(df):.1%}) and {counts[1]} left "
        f"({counts[1] / len(df):.1%}). The classes are **imbalanced**, so accuracy must be "
        "compared with the baseline shown in the sidebar."
    )


# Diger sekmeler sonraki asamalarda doldurulacak
for t in (tab2, tab3, tab4, tab5, tab6):
    with t:
        st.info("Coming soon...")
