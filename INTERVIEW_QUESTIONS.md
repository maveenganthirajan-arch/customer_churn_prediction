# Customer Churn Project – Interview Preparation

## 1. Explain your project in 60–90 seconds
"I built a Customer Churn Prediction System to estimate whether a telecom customer may leave. I used Python and Pandas for data preparation, SQLite for SQL analysis, and Scikit-learn to train Logistic Regression and Random Forest classification models. I compared them using precision, recall, F1-score and ROC-AUC, then created a Streamlit dashboard to explore churn patterns and estimate an individual customer's churn probability. The included dataset is synthetic, so I describe it as a learning portfolio project rather than real business deployment."

## 2. Common questions
1. What is customer churn?
2. Why is churn prediction useful to a business?
3. What is the target variable in your project?
4. Why did you remove customer_id from the model features?
5. How did you handle missing values?
6. Why do categorical columns need encoding?
7. What is the difference between Logistic Regression and Random Forest?
8. Why is this a classification problem?
9. What is a train/test split and why did you use stratification?
10. Explain accuracy, precision, recall and F1-score.
11. Why can accuracy be misleading on imbalanced data?
12. What is ROC-AUC?
13. What is overfitting?
14. What is data leakage?
15. Why might recall be important for churn?
16. What does a predicted probability of 0.78 mean?
17. Why is a 0.50 threshold not always optimal?
18. How would the company use the prediction?
19. What are the limitations of your dataset?
20. How would you improve the project?
21. How does your app handle an uploaded CSV that is missing columns, has blanks or uses different capitalisation?
22. Why does the model fail or behave unpredictably if the uploaded data does not match the training columns?
23. Why should you not judge accuracy on customers that were in the training data?

## 3. Key answers
- **Churn:** A customer stops using or paying for a service.
- **Target:** `churn`, with Yes as the positive class.
- **Classification:** The model predicts a category (churn / no churn).
- **Precision:** Of customers predicted to churn, how many actually churned?
- **Recall:** Of all customers who churned, how many did the model identify?
- **F1-score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Measures how well the model ranks positive cases above negative cases across thresholds.
- **Overfitting:** A model learns training-specific patterns and performs poorly on unseen data.
- **Data leakage:** Information unavailable at prediction time accidentally enters model training.
- **Probability:** A model estimate, not a guarantee that the customer will leave.
- **Batch prediction:** The uploaded file is validated, cleaned the same way as the training data (same columns, same categories), and passed through the saved scikit-learn pipeline. The pipeline reapplies the exact imputation, scaling and one-hot encoding learned during training, which prevents training/serving mismatch.
- **Limitations:** Synthetic data, simplified business context, and no real retention intervention outcomes.

## 4. SQL questions to practice
Use `sql/analysis_queries.sql` and then write your own:
- Find the top 10 customers by monthly charges.
- Calculate churn percentage for each contract type.
- Find average tenure by churn status.
- Count customers by payment method.
- Find customers with tenure below 6 months.

## 5. Be honest in interviews
State that you generated synthetic data for this version. If you later rebuild it with a public telecom dataset, cite that dataset and explain the changes. Never invent model scores, business savings or deployment results.
