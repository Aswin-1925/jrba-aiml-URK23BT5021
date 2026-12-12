# What model does

This project builds machine learning models to predict whether a Malligai Fibernet customer may churn. Four models were evaluated: a majority-class baseline, Logistic Regression, balanced Logistic Regression, and a Decision Tree. The balanced Logistic Regression model is considered the preferred candidate because it identifies more customers who actually churn.

# Data

The model uses 600 cleaned customer records with 13 original columns. The target is `churned`. Input features include tenure, monthly fee, average speed, outages, support calls, late payments, plan, and payment mode. Customer ID, area, area type, and final bill information are excluded from the normal predictive model. Missing numerical values are imputed using the training data median, and categorical variables are one-hot encoded.

# Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.800 | 0.750 | 0.375 | 0.500 |
| Balanced Logistic Regression | 0.680 | 0.429 | 0.600 | 0.500 |
| Decision Tree | 0.747 | 0.571 | 0.200 | 0.296 |

Balanced Logistic Regression achieved a cross-validation F1 score of 0.527 ± 0.055. It identified 24 of the 40 actual churners in the test set.

# Fairness check

The balanced Logistic Regression model was evaluated separately by area type. Rural customers had a recall of 0.500, while urban customers had a recall of 0.682. This difference requires further investigation. Area type was not used as a predictive feature. Excluding it does not automatically guarantee fairness.

# Limitations and safe use

The dataset is limited in size and may not represent all customers or future behaviour. Model predictions are estimates, not confirmed reasons for leaving. The model should support human review and customer retention decisions, not automatically cancel services, deny service, or make decisions that unfairly disadvantage customers. The `final_bill_raised` leakage experiment produced unusually high metrics because this information is associated with events occurring after churn; it must not be used in the normal predictive model.