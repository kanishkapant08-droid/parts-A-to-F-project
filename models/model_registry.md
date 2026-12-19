# Model registry

| File | Training data | Model type | Key hyperparameters | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---|---|---|
| model_v1.pkl | data/processed/orders_model.csv | Logistic regression (scaler + model, untuned) | max_iter=1000, L2 default | 0.7901 | 0.3429 (threshold 0.5) | 2026-12-19 |
| model_v2.pkl | data/processed/orders_model.csv | XGBoost (RandomizedSearchCV champion) | {'subsample': 0.7, 'n_estimators': 400, 'max_depth': 3, 'learning_rate': 0.01, 'colsample_bytree': 0.8} | 0.7881 | 0.3462 (threshold 0.5), 0.3979 (threshold 0.2) | 2026-12-19 |
