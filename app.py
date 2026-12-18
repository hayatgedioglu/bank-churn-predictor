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
from sklearn.inspection import permutation_importance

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
    # ID ve soyad tahmin icin anlamsiz + veri etigi. Repodaki CSV'de bu sutunlar zaten
    # cikarilmis durumda; errors="ignore" sayesinde orijinal Kaggle dosyasiyla da calisir.
    df = df.drop(columns=ID_COLUMNS, errors="ignore")
    return df


# -----------------------------------------------------------------------------
# 3) Egitim / test ayrimi (sabit random_state ve stratify ile)
# -----------------------------------------------------------------------------
@st.cache_data
def split_data(df):
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)


# -----------------------------------------------------------------------------
# 4) Model: Pipeline = on isleme + Random Forest (veri sizintisi yok)
# -----------------------------------------------------------------------------
# Kaynak: Pipeline + ColumnTransformer yapisi ders yonergesindeki ornekten ve scikit-learn
# dokumantasyonundan uyarlandi (https://scikit-learn.org/stable/modules/compose.html)
def build_pipeline():
    preprocessor = ColumnTransformer([
        # Kategorikler egitim setinde ogrenilir; yeni kategori gelirse hata vermez
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        # Sayisallar oldugu gibi gecer: Random Forest olcekten etkilenmez
        ("num", "passthrough", NUMERIC),
    ])
    return Pipeline([
        ("preprocess", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)),
    ])


@st.cache_resource
def train_model(X_train, y_train):
    model = build_pipeline()
    model.fit(X_train, y_train)  # her sey SADECE egitim setinden ogrenilir
    return model


# Kaynak: scikit-learn permutation_importance dokumantasyonu
# (https://scikit-learn.org/stable/modules/permutation_importance.html)
@st.cache_data
def permutation_table(X_train, y_train):
    # Egitim setini bir kez daha bol: %75 modeli kurmak, %25 dogrulama (test seti HIC kullanilmaz)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.25, random_state=RANDOM_STATE, stratify=y_train)
    helper_model = build_pipeline().fit(X_fit, y_fit)
    result = permutation_importance(helper_model, X_val, y_val, n_repeats=5,
                                    random_state=RANDOM_STATE, scoring="accuracy")
    return (pd.DataFrame({"Feature": FEATURES, "Accuracy drop": result.importances_mean})
            .sort_values("Accuracy drop", ascending=False).reset_index(drop=True))


df = load_data()
X_train, X_test, y_train, y_test = split_data(df)
model = train_model(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
error_rate = 1 - accuracy
baseline = (y_test == 0).mean()  # herkese "kalir" diyen modelin dogrulugu

# -----------------------------------------------------------------------------
# 5) Sidebar: model performansi her sekmede gorunur
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("📊 Model Performance")
    st.caption("Random Forest, evaluated on the test set (20% of the data)")
    st.metric("Accuracy", f"{accuracy:.2%}")
    st.metric("Error rate", f"{error_rate:.2%}")
    st.metric("Baseline (always 'stays')", f"{baseline:.2%}")
    st.caption("The baseline is the accuracy of a model that predicts that every "
               "customer stays. Our model should beat it to be useful.")

# -----------------------------------------------------------------------------
# 6) Baslik ve sekmeler
# -----------------------------------------------------------------------------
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
        "they carry no meaningful information for prediction. To protect privacy, they were also "
        "removed from the CSV file stored in this project's repository."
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

# ============================== TAB 3 =========================================
with tab3:
    st.header("Data Pre-processing")
    st.info("Exploration on this tab uses the whole dataset. For the model, every step that learns "
            "from the data is fitted on the training set only, inside a scikit-learn Pipeline (Tab 5).")

    # --- Teknik 1: Eksik deger kontrolu ---
    st.subheader("1) Missing value detection")
    missing = df.isnull().sum().rename("Missing values")
    st.dataframe(missing)
    if missing.sum() == 0:
        st.write("The dataset has **no missing values**, so no imputation is needed.")
    else:
        st.write(f"There are {missing.sum()} missing values; they would be imputed inside the Pipeline.")

    # --- Teknik 2: Kategorik kodlama (One-Hot Encoding) ---
    st.subheader("2) Encoding of categorical variables (One-Hot Encoding)")
    st.write("Random Forest in scikit-learn needs numeric input, so `Geography` and `Gender` must be "
             "converted to numbers. We use One-Hot Encoding instead of simple label numbers "
             "(e.g. France=0, Spain=1, Germany=2), because there is no natural order between countries.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Before**")
        st.dataframe(df[CATEGORICAL].head())
    with c2:
        st.markdown("**After**")
        st.dataframe(pd.get_dummies(df[CATEGORICAL].head(), dtype=int))
    st.caption("This before/after table is only a demonstration. In the model, the OneHotEncoder is "
               "fitted on the training set with handle_unknown='ignore'.")

    # --- Teknik 3: Korelasyon analizi ---
    st.subheader("3) Correlation analysis of numeric variables")
    corr = df[NUMERIC + [TARGET]].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation heatmap (numeric variables and target)")
    st.pyplot(fig)
    pairs = corr.loc[NUMERIC, NUMERIC].abs().where(~np.eye(len(NUMERIC), dtype=bool)).stack()
    strongest = pairs.sort_values(ascending=False).iloc[0]
    strongest_pair = pairs.sort_values(ascending=False).index[0]
    st.write(f"The strongest relationship between two predictors is `{strongest_pair[0]}` – "
             f"`{strongest_pair[1]}` with |r| = {strongest:.2f}.")
    st.write(
        "**Interpretation:** No pair of predictors is strongly correlated (all |r| are well below 0.7), "
        "so there are no redundant variables and we keep all of them. The only noticeable pair is "
        "`Balance` and `NumOfProducts` (r ≈ -0.30): customers with more products tend to keep a lower "
        "balance. Looking at the last row, `Age` has the strongest linear relationship with `Exited` "
        "(r ≈ 0.29), followed by `IsActiveMember` (r ≈ -0.16, active members leave less) and `Balance` "
        "(r ≈ 0.12). Correlation only measures *linear* relationships: `NumOfProducts` has a correlation "
        "close to 0, although Tab 2 shows that customers with 3 or 4 products leave very often. "
        "This is one reason to use a non-linear model such as Random Forest."
    )

    # --- Olcek kontrolu ---
    st.subheader("Scale check")
    st.dataframe(df[NUMERIC].describe().T[["min", "max", "mean", "std"]])
    st.write(
        "The numeric variables have very different ranges: `Balance` goes up to about 250,000 while "
        "`Tenure` is between 0 and 10. **Decision: no normalization.** Our model is a Random Forest, "
        "which splits on one variable at a time using thresholds, so it is not affected by the scale "
        "of the variables. Normalization would be necessary for a distance-based model such as kNN."
    )

# ============================== TAB 4 =========================================
with tab4:
    st.header("Feature Importance & Selection")
    st.write("We use two techniques, both computed on the **training set only** (the test set is never used here):")
    st.markdown(
        "1. **Random Forest feature importance** (`feature_importances_`): how much each variable "
        "reduces impurity in the trees of our model. It works with numeric and one-hot encoded variables.\n"
        "2. **Permutation importance**: the training set is split once more into a fitting part (75%) and a "
        "validation part (25%). We shuffle one variable at a time in the validation part and measure how "
        "much the accuracy drops. A large drop means the model really relies on that variable."
    )

    feature_names = model.named_steps["preprocess"].get_feature_names_out()
    feature_names = [n.split("__", 1)[1] for n in feature_names]  # "cat__Geography_France" -> "Geography_France"
    importances = model.named_steps["classifier"].feature_importances_
    imp_df = (pd.DataFrame({"Feature": feature_names, "Importance": importances})
              .sort_values("Importance", ascending=False).reset_index(drop=True))

    left, right = st.columns([2, 3])
    with left:
        st.dataframe(imp_df.style.format({"Importance": "{:.3f}"}))
    with right:
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.barplot(data=imp_df, x="Importance", y="Feature", color="#4C72B0", ax=ax)
        ax.set_title("Random Forest feature importance (training set)")
        st.pyplot(fig)

    st.subheader("Permutation importance (validation part of the training set)")
    perm_df = permutation_table(X_train, y_train)
    left, right = st.columns([2, 3])
    with left:
        st.dataframe(perm_df.style.format({"Accuracy drop": "{:.4f}"}))
    with right:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(data=perm_df, x="Accuracy drop", y="Feature", color="#DD8452", ax=ax)
        ax.set_title("Permutation importance (drop in validation accuracy)")
        st.pyplot(fig)

    st.subheader("Comparison: correlation with the target (training set)")
    train_df = X_train.copy()
    train_df[TARGET] = y_train
    target_corr = (train_df[NUMERIC + [TARGET]].corr()[TARGET].drop(TARGET)
                   .sort_values(key=abs, ascending=False).rename("Correlation with Exited"))
    st.dataframe(target_corr.map("{:.3f}".format))

    st.subheader("Interpretation")
    st.write(
        "**Age** is the most important variable in both techniques, which matches Tab 2: churned "
        "customers are clearly older. Permutation importance then ranks **NumOfProducts**, "
        "**IsActiveMember** and **Geography** (mainly Germany) highly; this also makes sense, since "
        "customers with 3-4 products, inactive members and German customers leave much more often."
    )
    st.write(
        "The two techniques disagree on `EstimatedSalary` and `CreditScore`: the built-in Random Forest "
        "importance ranks them high, while permutation importance shows that shuffling them barely changes "
        "the accuracy. The built-in importance is known to favour continuous variables with many different "
        "values, because the trees can split on them many times. Tab 2 also showed almost no difference "
        "in salary or credit score between the two classes, so we trust the permutation result more. "
        "`HasCrCard`, `Tenure` and `Gender` are the least useful variables. We still keep all variables "
        "in the model, because Random Forest is robust to weak variables and the dataset is small enough."
    )

# ============================== TAB 5 =========================================
with tab5:
    st.header("Classification Model")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Train / test split")
        st.write(f"The data is split 80/20 with `random_state={RANDOM_STATE}` and `stratify=y`, so both sets "
                 "keep the same share of churned customers.")
        st.write(f"Training set: **{len(X_train)}** rows – Test set: **{len(X_test)}** rows.")

        st.subheader("Why Random Forest?")
        st.write(
            "- It handles a mix of numeric and categorical (encoded) variables well.\n"
            "- It does not need normalization (see the scale check in Tab 3).\n"
            "- It captures non-linear relationships, e.g. churn rising with age only after a certain age.\n"
            "- It provides feature importances, which we used in Tab 4."
        )

        st.subheader("No data leakage")
        st.write("All pre-processing (One-Hot Encoding) and the classifier are combined in one scikit-learn "
                 "`Pipeline`. The Pipeline is fitted on the training set only; the test set and the user's "
                 "input in Tab 6 are transformed with exactly the same fitted steps.")
        st.code(
            'Pipeline([\n'
            '    ("preprocess", ColumnTransformer([\n'
            '        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),\n'
            '        ("num", "passthrough", NUMERIC)])),\n'
            '    ("classifier", RandomForestClassifier(n_estimators=200, random_state=42))\n'
            '])', language="python")

    with right:
        st.subheader("Test set performance")
        st.metric("Accuracy", f"{accuracy:.2%}")
        st.metric("Error rate (1 - accuracy)", f"{error_rate:.2%}")
        st.metric("Baseline (always 'stays')", f"{baseline:.2%}")

        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(4, 3.5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Stayed", "Exited"], yticklabels=["Stayed", "Exited"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion matrix (test set)")
        st.pyplot(fig)

    st.subheader("Detailed report")
    report = pd.DataFrame(classification_report(y_test, y_pred, target_names=["Stayed", "Exited"],
                                                output_dict=True)).T
    st.dataframe(report.style.format("{:.2f}"))
    cm_tn, cm_fp, cm_fn, cm_tp = cm.ravel()
    st.write(
        f"**Interpretation:** The model reaches an accuracy of **{accuracy:.1%}**, which is "
        f"{(accuracy - baseline) * 100:.1f} percentage points above the baseline of {baseline:.1%} "
        "(predicting that every customer stays). So the model has learned real patterns, but the "
        "improvement is smaller than the accuracy alone suggests, because the classes are imbalanced."
    )
    st.write(
        f"Out of {cm_fn + cm_tp} customers in the test set who actually left, the model correctly "
        f"identifies **{cm_tp}** (recall {cm_tp / (cm_tp + cm_fn):.0%}) and misses {cm_fn}. When it predicts "
        f"that a customer will leave, it is right in {cm_tp / (cm_tp + cm_fp):.0%} of the cases (precision). "
        "For a bank this means the flagged customers are mostly correct, but more than half of the "
        "leaving customers are not detected. A possible improvement would be to use class weights or a "
        "lower decision threshold, trading some precision for a higher recall."
    )

# ============================== TAB 6 =========================================
with tab6:
    st.header("Make a Prediction")
    left, right = st.columns([3, 2])
    with left:
        with st.form("prediction_form"):
            c1, c2 = st.columns(2)
            with c1:
                geography = st.selectbox("Geography", sorted(df["Geography"].unique()))
                gender = st.selectbox("Gender", sorted(df["Gender"].unique()))
                age = st.slider("Age", 18, 92, 40)
                tenure = st.slider("Tenure (years with the bank)", 0, 10, 5)
                num_products = st.selectbox("Number of products", [1, 2, 3, 4])
            with c2:
                credit_score = st.slider("Credit score", 350, 850, 650)
                balance = st.number_input("Balance", min_value=0.0, max_value=300000.0, value=50000.0, step=1000.0)
                salary = st.number_input("Estimated salary", min_value=0.0, max_value=250000.0, value=100000.0, step=1000.0)
                has_card = st.radio("Has a credit card?", ["Yes", "No"], horizontal=True)
                is_active = st.radio("Active member?", ["Yes", "No"], horizontal=True)
            submitted = st.form_submit_button("Predict churn")

    with right:
        st.metric("Model accuracy", f"{accuracy:.2%}")
        st.metric("Error rate", f"{error_rate:.2%}")
        if submitted:
            # Kullanicinin girdisi egitim verisiyle AYNI sutun yapisinda bir tabloya cevrilir
            customer = pd.DataFrame([{
                "Geography": geography, "Gender": gender, "CreditScore": credit_score,
                "Age": age, "Tenure": tenure, "Balance": balance, "NumOfProducts": num_products,
                "HasCrCard": 1 if has_card == "Yes" else 0,
                "IsActiveMember": 1 if is_active == "Yes" else 0,
                "EstimatedSalary": salary,
            }])[FEATURES]
            # Ayni Pipeline -> ayni on isleme + ayni model
            prediction = model.predict(customer)[0]
            probability = model.predict_proba(customer)[0][1]
            if prediction == 1:
                st.error(f"⚠️ High churn risk – this customer is likely to **leave** ({probability:.0%}).")
            else:
                st.success(f"✅ Low churn risk – this customer is likely to **stay** "
                           f"(probability of leaving: {probability:.0%}).")
            st.progress(float(probability), text="Probability of leaving")
