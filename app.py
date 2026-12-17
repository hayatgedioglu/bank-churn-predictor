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


# ============================== TAB 2 =========================================
with tab2:
    st.header("Data Visualization")
    plot_df = df.copy()
    plot_df["Status"] = plot_df[TARGET].map({0: "Stayed", 1: "Exited"})

    # --- Grafik 1: Histogram ---
    st.subheader("Histogram – distribution of a numeric variable by class")
    hist_col = st.selectbox("Choose a numeric variable:", ["Age", "CreditScore", "Balance", "EstimatedSalary"])
    left, right = st.columns([3, 2])
    with left:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(data=plot_df, x=hist_col, hue="Status", bins=30, ax=ax)
        ax.set_title(f"Distribution of {hist_col} by churn status")
        ax.set_xlabel(hist_col)
        ax.set_ylabel("Number of customers")
        st.pyplot(fig)
    with right:
        st.markdown("**Explanation**")
        hist_explanations = {
            "Age": (
                "The histogram shows how many customers fall into each age group, separately for "
                "customers who stayed and customers who left. Churned customers are clearly older: "
                "most of them are between 40 and 60 (mean age 44.8), while customers who stayed are "
                "concentrated around 30-40 (mean age 37.4). The distribution is right-skewed, with "
                "few customers above 70. Age is therefore likely to be a strong predictor of churn."
            ),
            "CreditScore": (
                "Credit scores of both groups follow a similar, roughly bell-shaped distribution "
                "centred around 650. The two classes overlap almost completely (mean 645 for churned "
                "vs. 652 for retained customers), so CreditScore alone separates them only weakly. "
                "Only the very low scores (below 400) belong almost entirely to churned customers."
            ),
            "Balance": (
                "The most striking feature is the large spike at a balance of 0: many customers keep "
                "no money in their account, and most of them stayed. Apart from this spike, balances "
                "form a bell shape around 100,000-150,000. Customers with a positive balance churn "
                "more often (24%) than customers with a zero balance (14%), so Balance carries some "
                "useful information for the model."
            ),
            "EstimatedSalary": (
                "Estimated salary is spread almost evenly between about 0 and 200,000 (a uniform "
                "distribution), and the two classes look nearly identical (median about 100,000 in "
                "both). Salary does not seem to separate customers who leave from those who stay, so "
                "we expect it to be one of the less important variables."
            ),
        }
        st.write(hist_explanations[hist_col])

    # --- Grafik 2: Box plot ---
    st.subheader("Box plot – comparing a numeric variable across the classes")
    box_col = st.selectbox("Choose a numeric variable:", ["Age", "Balance", "CreditScore", "EstimatedSalary"], key="box")
    left, right = st.columns([3, 2])
    with left:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=plot_df, x="Status", y=box_col, ax=ax)
        ax.set_title(f"{box_col} for customers who stayed vs. exited")
        ax.set_xlabel("Churn status")
        ax.set_ylabel(box_col)
        st.pyplot(fig)
    with right:
        st.markdown("**Explanation**")
        box_explanations = {
            "Age": (
                "The box plot compares the age of the two groups. The median age of churned customers "
                "(45) is about 9 years higher than that of customers who stayed (36), and their whole "
                "box is shifted upwards. The dots above the 'Stayed' box are older customers who are "
                "outliers for that group. The clear gap between the boxes confirms that Age is an "
                "important variable."
            ),
            "Balance": (
                "Churned customers have a higher median balance (about 109,000) than customers who "
                "stayed (about 92,000). The lower part of the 'Stayed' box reaches 0 because many of "
                "these customers have an empty account. Customers who keep more money in the bank are "
                "therefore not necessarily more loyal; balance is a moderately useful predictor."
            ),
            "CreditScore": (
                "The two boxes are almost at the same height (medians 646 and 653) and have a similar "
                "spread. The few outliers with very low scores appear in the 'Exited' group. Overall, "
                "CreditScore shows only a small difference between the classes."
            ),
            "EstimatedSalary": (
                "Both boxes cover nearly the same range with almost identical medians (about 100,000), "
                "and there are no outliers because salaries are spread evenly. Estimated salary does "
                "not distinguish the two groups."
            ),
        }
        st.write(box_explanations[box_col])

    # --- Grafik 3: Scatter plot ---
    st.subheader("Scatter plot – two numeric variables coloured by class")
    left, right = st.columns([3, 2])
    with left:
        sample = plot_df.sample(2000, random_state=RANDOM_STATE)  # okunabilirlik icin ornek
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=sample, x="Age", y="Balance", hue="Status", alpha=0.5, s=15, ax=ax)
        ax.set_title("Age vs. Balance (random sample of 2,000 customers)")
        ax.set_xlabel("Age")
        ax.set_ylabel("Balance")
        st.pyplot(fig)
    with right:
        st.markdown("**Explanation**")
        st.write(
            "Each point is one customer, placed by age (x-axis) and balance (y-axis), and coloured by "
            "churn status. Churned customers (orange) are concentrated in the 40-60 age band at all "
            "balance levels, while younger customers are mostly blue. The horizontal line of points at "
            "a balance of 0 shows the many empty accounts. The plot suggests that Age separates the "
            "classes much better than Balance, and that combining variables (as a Random Forest does) "
            "can help the model."
        )

    # --- Kategorik degiskenlere gore ayrilma orani (destekleyici tablo) ---
    st.subheader("Churn rate by categorical / binary variables")
    group_col = st.selectbox("Group by:", ["Geography", "Gender", "IsActiveMember", "NumOfProducts", "HasCrCard"])
    rate = df.groupby(group_col)[TARGET].mean().rename("Churn rate")
    st.dataframe(rate.map("{:.1%}".format))

# Diger sekmeler sonraki asamalarda doldurulacak
for t in (tab3, tab4, tab5, tab6):
    with t:
        st.info("Coming soon...")
