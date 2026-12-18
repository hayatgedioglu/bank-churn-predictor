# 🏦 Bank Customer Churn Predictor

A Streamlit web application that predicts whether a bank customer is likely to leave the bank (churn), using a Random Forest classifier.

- **Live app:** https://bank-churn-predictor-hg.streamlit.app/
- **Student:** Uğur Hayat Gedioğlu – Student number: 0515220021
- **Course:** Programming for Data Science – Term Project

## The problem

Customer churn means that a customer stops working with the bank. Keeping an existing customer is usually much cheaper than winning a new one, and digital banking makes switching banks easy. The app helps a bank identify customers with a high risk of leaving, so that the customer relationship team can contact them in time.

## Dataset

- **Name:** Churn Modelling
- **Owner / source:** uploaded to Kaggle by user *shrutimechlearn* – https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling
- **License:** Not specified on Kaggle (shown as "Unknown"). The data is used here only for non-commercial, educational purposes, with full credit to the source.
- **Size:** 10,000 rows (one row = one customer of a European bank), 14 columns
- **Target variable:** `Exited` (1 = the customer left the bank, 0 = stayed)
- **Predictive variables (10):** `CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`
- **Removed columns:** `RowNumber`, `CustomerId`, `Surname` (identifiers only). To protect privacy, these columns were removed from the CSV file stored in `data/` as well; all other values are unchanged.

## App structure

| Tab | Content |
|---|---|
| 1. Data Overview | Topic, source, preview, data types, summary statistics, class distribution |
| 2. Data Visualization | Histogram, box plot and scatter plot with explanations, churn rate by group |
| 3. Pre-processing | Missing value check, One-Hot Encoding (before/after), correlation heatmap, scale check |
| 4. Feature Importance | Random Forest feature importance and permutation importance (training set only) |
| 5. Model | 80/20 stratified split, Pipeline + Random Forest, accuracy, error rate, confusion matrix |
| 6. Make a Prediction | Form for a new customer, prediction and probability of leaving |

All pre-processing steps are inside a scikit-learn `Pipeline` that is fitted on the training set only, so there is no data leakage.

## How to run locally

```bash
git clone https://github.com/hayatgedioglu/bank-churn-predictor.git
cd bank-churn-predictor
pip install -r requirements.txt
streamlit run app.py
```

## References

1. Churn Modelling dataset (shrutimechlearn), Kaggle: https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling
2. Streamlit documentation: https://docs.streamlit.io
3. pandas documentation: https://pandas.pydata.org/docs/
4. seaborn documentation: https://seaborn.pydata.org
5. scikit-learn documentation – Pipeline, ColumnTransformer, OneHotEncoder, RandomForestClassifier, permutation_importance: https://scikit-learn.org/stable/
6. scikit-learn permutation importance guide: https://scikit-learn.org/stable/modules/permutation_importance.html
7. Course materials – Programming for Data Science (project instructions, Pipeline example)

## AI Use Statement


I used Claude (Anthropic) as an assistant during this project. I used it to:
- plan the structure of the app and get explanations of Streamlit and scikit-learn functions,
- get draft code for the tabs, which I ran locally step by step and checked against the outputs,
- get draft texts for the chart and result interpretations, which I compared with the charts and the numbers in the app and edited where needed.

I chose the dataset and the topic, set up the environment, ran and tested the app locally, deployed it on Streamlit Community Cloud, and I can explain every part of the code.
