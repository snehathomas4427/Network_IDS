import joblib
import numpy as np
import time
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

# LOAD TEST DATA
X_test = joblib.load("../data/processed/X_test.pkl")
y_test = joblib.load("../data/processed/y_test.pkl")

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

# LOAD TRAINED MODEL
model = joblib.load("../models/xgboost.pkl")

print("\nModel loaded successfully.")

# MAKE PREDICTIONS
print("\nMaking predictions on test set...")
start_time = time.time()
y_pred = model.predict(X_test)
prediction_time = time.time() - start_time
accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)
# Calculate F1 for EACH class; each class's F1 comes from its precision and recall; then average all of those
f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

y_proba = model.predict_proba(X_test)

roc_auc = roc_auc_score(
    y_test,
    y_proba,
    multi_class="ovr",
    average="macro"
)

# PRINT RESULTS

print("\n" + "=" * 60)
print("XGBOOST TEST RESULTS")

print(f"Accuracy:          {accuracy:.6f}")
print(f"Macro Precision:   {precision:.6f}")
print(f"Macro Recall:      {recall:.6f}")
print(f"Macro F1:          {f1:.6f}")
print(f"Macro ROC-AUC:     {roc_auc:.6f}")
print(f"Prediction Time:   {prediction_time:.2f} seconds")


# ============================================================
# CLASSIFICATION REPORT

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# ============================================================
# SAVE TEST RESULTS

test_results = {
    "model": "XGBClassifier",
    "accuracy":
        accuracy,
    "precision_macro":
        precision,
    "recall_macro":
        recall,
    "f1_macro":
        f1,
    "roc_auc_macro":
        roc_auc,
    "prediction_time_sec":
        prediction_time
}

results_path = "../models/xgboost_test_results.pkl"

joblib.dump(
    test_results,
    results_path
)

print("\nTest results:")
print(test_results)

print("\nTest results saved to:")
print(results_path)

print("\nXGBoost testing complete!")
