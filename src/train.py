from sklearn.ensemble import RandomForestClassifier

import pandas as pd
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV,
    RandomizedSearchCV
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    accuracy_score
)


def prepare_data(path="data/processed/orders_model.csv"):
    """Prepare features and split data into training and testing sets."""

    df = pd.read_csv(path)

    # One-hot encode customer segments
    segment_dummies = pd.get_dummies(
        df["segment"],
        prefix="segment",
        dtype=int
    )

    # Remove identifiers and redundant text columns
    columns_to_drop = [
        "order_id",
        "customer_id",
        "order_date",
        "city",
        "membership_level",
        "distance_band",
        "segment_name",
        "segment",
        "refund_requested"
    ]

    X = df.drop(columns=columns_to_drop)
    X = pd.concat([X, segment_dummies], axis=1)

    y = df["refund_requested"]

    # Stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


def train_logistic_regression():
    """Train and evaluate Logistic Regression."""

    X_train, X_test, y_train, y_test = prepare_data()

    # Standardize using training data only
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)
    probabilities = model.predict_proba(X_test_scaled)[:, 1]

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("Precision:", round(precision_score(y_test, predictions, zero_division=0), 4))
    print("Recall:", round(recall_score(y_test, predictions, zero_division=0), 4))
    print("F1 Score:", round(f1_score(y_test, predictions, zero_division=0), 4))
    print("ROC AUC:", round(roc_auc_score(y_test, probabilities), 4))

    return model, scaler


if __name__ == "__main__":
    train_logistic_regression()
def train_random_forest():
    """Train and evaluate a Random Forest model."""

    X_train, X_test, y_train, y_test = prepare_data()

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        oob_score=True,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("\nRANDOM FOREST RESULTS")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("Precision:", round(precision_score(y_test, predictions, zero_division=0), 4))
    print("Recall:", round(recall_score(y_test, predictions, zero_division=0), 4))
    print("F1 Score:", round(f1_score(y_test, predictions, zero_division=0), 4))
    print("ROC AUC:", round(roc_auc_score(y_test, probabilities), 4))
    print("OOB Score:", round(model.oob_score_, 4))

    return model
train_random_forest()


def train_xgboost():
    """Train and evaluate an XGBoost model."""

    X_train, X_test, y_train, y_test = prepare_data()

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("\nXGBOOST RESULTS")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("Precision:", round(precision_score(y_test, predictions, zero_division=0), 4))
    print("Recall:", round(recall_score(y_test, predictions, zero_division=0), 4))
    print("F1 Score:", round(f1_score(y_test, predictions, zero_division=0), 4))
    print("ROC AUC:", round(roc_auc_score(y_test, probabilities), 4))

    return model


def compare_cross_validation():
    """Compare all three models using 5-fold ROC AUC."""

    X_train, X_test, y_train, y_test = prepare_data()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=42))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            oob_score=True,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric="logloss",
            n_jobs=-1
        )
    }

    for name, model in models.items():
        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1
        )

        print(f"\n{name}")
        print("Fold scores:", scores.round(4))
        print("Mean ROC AUC:", round(scores.mean(), 4))
        print("Standard deviation:", round(scores.std(), 4))
        model.fit(X_train, y_train)
        train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
        print("Training ROC AUC:", round(train_auc, 4))
        print("Train minus CV gap:", round(train_auc - scores.mean(), 4))

def tune_random_forest():
    X_train, X_test, y_train, y_test = prepare_data()

    model = RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    )

    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [5, 10, 20],
        "min_samples_split": [2, 5, 10]
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    print("\nBest Parameters:", grid_search.best_params_)
    print("Best CV ROC AUC:", grid_search.best_score_)

    best_model = grid_search.best_estimator_

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    print("\nTuned Random Forest Test Results")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1:", f1_score(y_test, y_pred))
    print("ROC AUC:", roc_auc_score(y_test, y_prob))

    return best_model

def tune_xgboost():
    X_train, X_test, y_train, y_test = prepare_data()

    model = XGBClassifier(
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    )

    param_distributions = {
        "n_estimators": [100, 200, 300, 400],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.7, 0.8, 0.9],
        "colsample_bytree": [0.7, 0.8, 0.9]
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    random_search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=20,
        scoring="roc_auc",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    random_search.fit(X_train, y_train)

    print("\nBest Parameters:", random_search.best_params_)
    print("Best CV ROC AUC:", random_search.best_score_)

    best_model = random_search.best_estimator_

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    print("\nTuned XGBoost Test Results")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1:", f1_score(y_test, y_pred))
    print("ROC AUC:", roc_auc_score(y_test, y_prob))

    return best_model

def evaluate_thresholds():
    X_train, X_test, y_train, y_test = prepare_data()

    model = tune_xgboost()

    probabilities = model.predict_proba(X_test)[:, 1]

    thresholds = [0.2, 0.3, 0.4, 0.5]
    costs = {}

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test, predictions
        ).ravel()

        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        total_cost = (fp * 15) + (fn * 120)

        print(f"\nThreshold: {threshold}")
        print(f"TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1: {f1:.4f}")
        print(f"Total Cost: INR {total_cost}")
        costs[threshold] = total_cost

    best_threshold = min(costs, key=costs.get)
    print(f"\nCheapest threshold: {best_threshold} (INR {costs[best_threshold]})")
    return best_threshold
    
def compare_l1_l2():
    X_train, X_test, y_train, y_test = prepare_data()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "L1": LogisticRegression(
            solver="saga",
            l1_ratio=1.0,
            C=1.0,
            max_iter=2000,
            random_state=42
        ),
        "L2": LogisticRegression(
            solver="saga",
            l1_ratio=0.0,
            C=1.0,
            max_iter=2000,
            random_state=42
        )
    }

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)

        predictions = model.predict(X_test_scaled)
        coefficients = model.coef_[0]

        zero_count = (coefficients == 0).sum()

        removed_features = [
            feature
            for feature, coef in zip(X_train.columns, coefficients)
            if coef == 0
        ]

        print(f"\n{name} Logistic Regression")
        print("Precision:", precision_score(y_test, predictions))
        print("Recall:", recall_score(y_test, predictions))
        print("F1:", f1_score(y_test, predictions))
        print(
            "ROC AUC:",
            roc_auc_score(
                y_test,
                model.predict_proba(X_test_scaled)[:, 1]
            )
        )
        print("Exact zero coefficients:", zero_count)
        print("Features removed:", removed_features)


def save_models():
    """Save v1 (untuned logistic regression) and v2 (tuned XGBoost champion) with joblib."""
    import json
    import os
    from datetime import date

    import joblib

    os.makedirs("models", exist_ok=True)
    X_train, X_test, y_train, y_test = prepare_data()

    # v1: best untuned baseline, scaler bundled so raw features can be scored directly
    v1 = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    v1.fit(X_train, y_train)
    p1 = v1.predict_proba(X_test)[:, 1]

    # v2: champion chosen by cross-validated ROC AUC (tuned XGBoost)
    search = tune_xgboost()
    v2 = getattr(search, "best_estimator_", search)
    p2 = v2.predict_proba(X_test)[:, 1]

    joblib.dump(v1, "models/model_v1.pkl")
    joblib.dump(v2, "models/model_v2.pkl")
    with open("models/feature_columns.json", "w") as f:
        json.dump(list(X_train.columns), f)

    auc1 = roc_auc_score(y_test, p1)
    f1_1 = f1_score(y_test, (p1 >= 0.5).astype(int), zero_division=0)
    auc2 = roc_auc_score(y_test, p2)
    f1_2 = f1_score(y_test, (p2 >= 0.5).astype(int), zero_division=0)
    f1_2t = f1_score(y_test, (p2 >= 0.2).astype(int), zero_division=0)
    keys = ("n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree")
    params2 = {k: v2.get_params()[k] for k in keys}

    today = date.today().isoformat()
    with open("models/model_registry.md", "w") as f:
        f.write("# Model registry\n\n")
        f.write("| File | Training data | Model type | Key hyperparameters | Test ROC AUC | Test F1 | Date |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        f.write(f"| model_v1.pkl | data/processed/orders_model.csv | Logistic regression (scaler + model, untuned) | max_iter=1000, L2 default | {auc1:.4f} | {f1_1:.4f} (threshold 0.5) | {today} |\n")
        f.write(f"| model_v2.pkl | data/processed/orders_model.csv | XGBoost (RandomizedSearchCV champion) | {params2} | {auc2:.4f} | {f1_2:.4f} (threshold 0.5), {f1_2t:.4f} (threshold 0.2) | {today} |\n")

    print("v1 test ROC AUC:", round(auc1, 4), "F1@0.5:", round(f1_1, 4))
    print("v2 test ROC AUC:", round(auc2, 4), "F1@0.5:", round(f1_2, 4), "F1@0.2:", round(f1_2t, 4))
    print("Saved models/model_v1.pkl, models/model_v2.pkl, models/feature_columns.json, models/model_registry.md")


def feature_importance_report():
    """Random forest OOB score, top-10 impurity importance and test-set permutation importance."""
    from sklearn.inspection import permutation_importance

    X_train, X_test, y_train, y_test = prepare_data()
    rf = RandomForestClassifier(
        n_estimators=300, random_state=42, oob_score=True, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    print("OOB score:", round(rf.oob_score_, 4))

    imp = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    top10 = imp.head(10).index.tolist()

    perm = permutation_importance(
        rf, X_test, y_test, scoring="roc_auc",
        n_repeats=10, random_state=42, n_jobs=1
    )
    perm_mean = pd.Series(perm.importances_mean, index=X_test.columns)
    perm_std = pd.Series(perm.importances_std, index=X_test.columns)

    print("\n| Rank | Feature | Impurity importance | Permutation importance (mean AUC drop) | Std |")
    print("|---|---|---|---|---|")
    for rank, name in enumerate(top10, start=1):
        print(f"| {rank} | {name} | {imp[name]:.4f} | {perm_mean[name]:.4f} | {perm_std[name]:.4f} |")


def fairness_check():
    """Champion (model_v2) at RISK_THRESHOLD, compared across Metro and Tier-2 on the test set."""
    import joblib
    from src.predict import RISK_THRESHOLD

    X_train, X_test, y_train, y_test = prepare_data()
    model = joblib.load("models/model_v2.pkl")
    probs = model.predict_proba(X_test)[:, 1]
    pred = (probs >= RISK_THRESHOLD).astype(int)
    y = y_test.to_numpy()

    groups = {
        "Metro": (X_test["city_tier_Metro"] == 1).to_numpy(),
        "Tier-2": (X_test["city_tier_Tier-2"] == 1).to_numpy(),
    }
    results = {}
    print(f"Threshold used: {RISK_THRESHOLD}")
    print("\n| Group | Test orders | Positives | Predicted risky | Share risky | Recall | Precision |")
    print("|---|---|---|---|---|---|---|")
    for name, mask in groups.items():
        yt, yp = y[mask], pred[mask]
        n, pos, flagged = len(yt), int(yt.sum()), int(yp.sum())
        tp = int(((yp == 1) & (yt == 1)).sum())
        share = flagged / n
        recall = tp / pos if pos else float("nan")
        precision = tp / flagged if flagged else float("nan")
        results[name] = (share, recall, precision)
        print(f"| {name} | {n} | {pos} | {flagged} | {share:.4f} | {recall:.4f} | {precision:.4f} |")

    print("\nAbsolute gaps (Metro vs Tier-2):")
    print(f"Share predicted risky: {abs(results['Metro'][0] - results['Tier-2'][0]):.4f}")
    print(f"Recall: {abs(results['Metro'][1] - results['Tier-2'][1]):.4f}")
    print(f"Precision: {abs(results['Metro'][2] - results['Tier-2'][2]):.4f}")
