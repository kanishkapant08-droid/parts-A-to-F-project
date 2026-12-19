## Customer Segmentation

K-Means clustering was evaluated using 2 to 6 clusters. The three customer-level features used were orders in the last 90 days, average order value in INR, and customer tenure in days. All three features were standardized using StandardScaler.

| K | Inertia | Silhouette Score |
|---|---:|---:|
| 2 | 1473.63 | 0.5337 |
| 3 | 465.91 | 0.7000 |
| 4 | 362.45 | 0.5825 |
| 5 | 305.23 | 0.5777 |
| 6 | 260.35 | 0.4919 |

Three clusters were selected because K=3 achieved the highest silhouette score of 0.7000, indicating better separation between customer groups. Although inertia decreased with more clusters, K=3 provided a simpler and more interpretable segmentation.

### Final Customer Segments

The final K-Means model used three clusters with `random_state=42`.

| Segment | Customers | Avg. Orders (90d) | Avg. Order Value (INR) | Avg. Tenure (days) | Business Name |
|---|---:|---:|---:|---:|---|
| 0 | 366 | 2.22 | 325.95 | 60.99 | New Customers |
| 1 | 412 | 14.00 | 278.58 | 704.57 | Loyal Budget Customers |
| 2 | 270 | 5.12 | 740.00 | 510.99 | Premium Customers |

All 1,048 customers received a segment assignment. The segment mapping was joined to the 4,000-row order-level feature dataset, producing `data/processed/orders_model.csv` with 42 columns and zero missing segment assignments.

The scaler and trained K-Means model were saved together in `models/segmenter.pkl`.

### Refund Prediction: Data Split and Baseline

The 4,000 orders were divided into training and testing datasets using an 80/20 stratified split with `random_state=42`.

| Dataset | No Refund (0) | Refund (1) | Total |
|---|---:|---:|---:|
| Training | 2,858 | 342 | 3,200 |
| Testing | 715 | 85 | 800 |

A baseline `DummyClassifier` using the most frequent class was evaluated. It achieved an accuracy of 89.38% but predicted zero refund requests.

Accuracy is misleading for this imbalanced dataset because approximately 89% of orders do not request refunds. A model that always predicts no refund can achieve high accuracy while failing to identify every actual refund case. Therefore, precision, recall, F1-score and ROC AUC will also be evaluated.

### Logistic Regression Baseline Model

A Logistic Regression classifier was trained using standardized features. StandardScaler was fitted only on the training data to prevent data leakage.

| Metric | Test Score |
|---|---:|
| Precision | 0.9000 |
| Recall | 0.2118 |
| F1 Score | 0.3429 |
| ROC AUC | 0.7901 |

The model achieved high precision but relatively low recall. This means its refund predictions were usually correct, but it identified only a small proportion of actual refund requests. The ROC AUC of 0.7901 indicates reasonable discrimination between the two classes.

### Random Forest Model

A Random Forest classifier was trained using 300 trees, `random_state=42`, and out-of-bag evaluation enabled.

| Metric | Test Score |
|---|---:|
| Precision | 0.9412 |
| Recall | 0.1882 |
| F1 Score | 0.3137 |
| ROC AUC | 0.7375 |
| OOB Score | 0.9041 |

The Random Forest model achieved high precision but low recall. Its ROC AUC and F1-score were lower than those of Logistic Regression, suggesting that it did not improve overall refund-risk discrimination in this initial comparison. The OOB score was 0.9041, but this accuracy-like measure should be interpreted cautiously because the target classes are imbalanced.

### XGBoost Model

An XGBoost classifier was trained using 300 estimators, maximum depth of 4, and a learning rate of 0.05.

| Metric | Test Score |
|---|---:|
| Precision | 0.7500 |
| Recall | 0.2118 |
| F1 Score | 0.3303 |
| ROC AUC | 0.7421 |

XGBoost achieved a recall equal to Logistic Regression but lower precision, F1 score, and ROC AUC. Its initial performance was therefore weaker than Logistic Regression on this test split. Cross-validation will provide a more reliable comparison before selecting the champion model.

### Cross-validation comparison

All three models were evaluated using 5-fold stratified cross-validation with ROC AUC as the scoring metric.

| Model | Mean ROC AUC | Standard deviation |
|---|---:|---:|
| Logistic Regression | 0.7636 | 0.0245 |
| Random Forest | 0.7388 | 0.0199 |
| XGBoost | 0.7368 | 0.0079 |

Logistic Regression achieved the highest mean cross-validation ROC AUC of 0.7636 and was selected as the current champion candidate. Random Forest and XGBoost achieved lower mean ROC AUC scores.

The standard deviations indicate some variation across folds. Logistic Regression showed a standard deviation of 0.0245, compared with 0.0199 for Random Forest and 0.0079 for XGBoost.

Further hyperparameter tuning will be performed before confirming the final champion model.

### Hyperparameter tuning

Random Forest was tuned using GridSearchCV with 5-fold stratified cross-validation. It evaluated 27 parameter combinations.

Best Random Forest parameters:
- n_estimators: 200
- max_depth: 5
- min_samples_split: 10

Best cross-validation ROC AUC: 0.7638

Tuned Random Forest test results:
- Precision: 1.0000
- Recall: 0.1765
- F1: 0.3000
- ROC AUC: 0.7817

XGBoost was tuned using RandomizedSearchCV with 20 parameter combinations and 5-fold stratified cross-validation.

Best XGBoost parameters:
- n_estimators: 400
- max_depth: 3
- learning_rate: 0.01
- subsample: 0.7
- colsample_bytree: 0.8

Best cross-validation ROC AUC: 0.7723

Tuned XGBoost test results:
- Precision: 0.9474
- Recall: 0.2118
- F1: 0.3462
- ROC AUC: 0.7881

### Champion model selection

Tuned XGBoost was selected as the current champion because it achieved the highest mean cross-validation ROC AUC of 0.7723 among the evaluated candidates.

It also achieved the highest test F1 score of 0.3462. The final model selection is based primarily on cross-validation performance rather than test performance.

### Refund-risk threshold selection

The tuned XGBoost model was evaluated at probability thresholds of 0.2, 0.3, 0.4 and 0.5.

Business cost was calculated using:

- False positive: INR 15
- False negative: INR 120

| Threshold | Total business cost |
|---|---:|
| 0.2 | INR 6,660 |
| 0.3 | INR 7,245 |
| 0.4 | INR 7,665 |
| 0.5 | INR 8,055 |

Threshold 0.2 produced the lowest total business cost of INR 6,660 and was selected as the project's refund-risk threshold.

Limitation: this threshold was chosen by looking at the test set (the one decision the brief allows to be made there), so the INR 6,660 cost is slightly optimistic for new data.

The selected threshold is configured as `RISK_THRESHOLD = 0.2` in `src/predict.py`.

**Limitation:** The threshold was selected using test-set results. A separate validation set would provide a more reliable estimate of future business performance.


## L1 vs L2 Regularization Comparison

L1 and L2 Logistic Regression were compared using the same train-test split and scaled features.

| Metric | L1 | L2 |
|---|---:|---:|
| Precision | 0.9000 | 0.9000 |
| Recall | 0.2118 | 0.2118 |
| F1 Score | 0.3429 | 0.3429 |
| ROC AUC | 0.7917 | 0.7902 |
| Exact zero coefficients | 8 | 0 |

L1 regularization removed 8 features by assigning them zero coefficients, while L2 retained all features. Both models achieved identical precision, recall and F1 scores. L1 achieved a slightly higher ROC AUC.

L1 provides a more compact model, although the improvement in ROC AUC is small.

Features removed by L1 (coefficient exactly zero): delivery_distance_km, promised_eta_min, value_per_item, cuisine_category_North Indian, payment_mode_Card, payment_mode_Wallet, segment_1, segment_2. The delay and rating features that carry the signal were kept. Source: docs/outputs/l1_l2_output.txt.

Solver note: both logistic regressions used solver="saga" (L1 needs a solver that supports it; lbfgs raises an error), with standardised features, C=1.0 and max_iter=2000.

## Overfitting check: training score versus cross-validated score

| Model | Training ROC AUC | 5-fold CV mean ROC AUC | Gap | Verdict |
|---|---|---|---|---|
| Logistic regression | 0.7867 | 0.7636 | 0.0230 | No meaningful overfitting |
| Random forest (untuned) | 1.0000 | 0.7388 | 0.2612 | Heavy overfitting |
| XGBoost (untuned) | 0.9905 | 0.7368 | 0.2537 | Heavy overfitting |

Source: docs/outputs/cv_output.txt. The untuned forest and XGBoost memorise the training orders; the tuned versions use shallower trees (max_depth 5 and 3) and generalise better (CV AUC 0.7638 and 0.7723).

## Fairness check (champion model_v2 at RISK_THRESHOLD 0.2, test set)

| Group | Test orders | Positives | Predicted risky | Share risky | Recall | Precision |
|---|---|---|---|---|---|---|
| Metro | 634 | 67 | 75 | 0.1183 | 0.4328 | 0.3867 |
| Tier-2 | 166 | 18 | 31 | 0.1867 | 0.5000 | 0.2903 |
| Absolute gap | | | | 0.0685 | 0.0672 | 0.0963 |

Source: docs/outputs/fairness_output.txt. Tier-2 has only 18 positive test orders, so one order moves its recall by about 5.6 points and these gaps are indicative only.

## Model versions

| File | Model | Key hyperparameters | Test ROC AUC | Test F1 |
|---|---|---|---|---|
| models/model_v1.pkl | Logistic regression with scaler (untuned baseline) | max_iter=1000, L2 | 0.7901 | 0.3429 at 0.5 |
| models/model_v2.pkl | Tuned XGBoost (champion by CV ROC AUC 0.7723) | n_estimators=400, max_depth=3, learning_rate=0.01, subsample=0.7, colsample_bytree=0.8 | 0.7881 | 0.3462 at 0.5; 0.3979 at 0.2 |

Full registry: models/model_registry.md.

## Random forest feature importance

OOB score: 0.9041 (untuned forest, 300 trees)

| Rank | Feature | Impurity importance | Permutation importance (mean AUC drop) | Std |
|---|---|---|---|---|
| 1 | delay_ratio | 0.1077 | 0.0385 | 0.0167 |
| 2 | delay_min | 0.1031 | 0.0373 | 0.0172 |
| 3 | actual_delivery_min | 0.0908 | 0.0113 | 0.0106 |
| 4 | value_per_item | 0.0564 | -0.0081 | 0.0076 |
| 5 | delivery_distance_km | 0.0556 | -0.0052 | 0.0080 |
| 6 | order_value_inr | 0.0554 | -0.0082 | 0.0081 |
| 7 | customer_tenure_days | 0.0545 | 0.0016 | 0.0047 |
| 8 | avg_order_value_inr | 0.0537 | -0.0054 | 0.0069 |
| 9 | restaurant_rating | 0.0531 | 0.0202 | 0.0108 |
| 10 | promised_eta_min | 0.0468 | -0.0056 | 0.0084 |

Permutation importance is the mean drop in test ROC AUC over 10 shuffles (scoring=roc_auc, for reporting only). Source: docs/outputs/importance_output.txt.

### Interpretation

The top features make business sense: delay_ratio and delay_min, the lateness of the delivery against its promised time, lead the ranking, and restaurant_rating also carries signal, since late deliveries and poorly rated restaurants are the usual reasons customers ask for refunds.

Permutation importance on the test set (scoring roc_auc) shows signal for: delay_ratio (+0.0385), delay_min (+0.0373), actual_delivery_min (+0.0113), customer_tenure_days (+0.0016), restaurant_rating (+0.0202). It shows no real signal (shuffling does not lower the AUC) for: value_per_item (-0.0081), delivery_distance_km (-0.0052), order_value_inr (-0.0082), avg_order_value_inr (-0.0054), promised_eta_min (-0.0056). These features rank high on impurity importance only because continuous columns with many split points are favoured; distance and promised_eta_min matter only through the delay they help create. actual_delivery_min is a weak signal (its mean is about one standard deviation), probably because it is another way of describing the delay.
