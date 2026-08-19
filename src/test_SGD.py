# Evaluate the final trained SGD classifier on the untouched test set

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
model = joblib.load("../models/sgd_log_loss.pkl")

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

# ROC-AUC. because the model uses loss="log_loss", it can produce probability estimates
# loss="log_loss" allows SGDClassifier to produce probability estimates using predict_proba()
# Since this is multiclass classification, use:
#   one-vs-rest (OvR)
#   macro averaging

# print("\nCalculating ROC-AUC...")

y_proba = model.predict_proba(X_test)

roc_auc = roc_auc_score(
    y_test,
    y_proba,
    multi_class="ovr",
    average="macro"
)

print("FINAL TEST SET PERFORMANCE")

print(f"Accuracy:   {accuracy:.4f}")
print(f"Precision:  {precision:.4f}")
print(f"Recall:     {recall:.4f}")
print(f"F1 (macro): {f1:.4f}")
print(f"ROC-AUC:    {roc_auc:.4f}")

print("CLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# ============================================================
# SAVE RESULTS

results = {
    "model": "SGDClassifier",
    "loss": "log_loss",
    "accuracy": accuracy,
    "precision_macro": precision,
    "recall_macro": recall,
    "f1_macro": f1,
    "roc_auc_macro": roc_auc,
    "prediction_time_sec": prediction_time
}

joblib.dump(
    results,
    "../models/sgd_log_loss_test_results.pkl"
)

print("\nTesting results dictionary:")
print(results)

print("\nTest results saved to:")
print("../models/sgd_log_loss_test_results.pkl")