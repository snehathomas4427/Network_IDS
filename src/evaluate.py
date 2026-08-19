#eval all the diff ml models you trained
# Confusion Matrix, ROC Curve, Precision-Recall Curve, Classification Report
import joblib
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)
from sklearn.preprocessing import label_binarize

X_test = joblib.load("../data/processed/X_test.pkl")
y_test = joblib.load("../data/processed/y_test.pkl")
label_encoder = joblib.load("../models/label_encoder.pkl")

models = {
    "SGD Logistic Regression":
        joblib.load("../models/sgd_log_loss.pkl"),
    "Random Forest":
        joblib.load("../models/random_forest.pkl"),
    "XGBoost":
        joblib.load("../models/xgboost.pkl")
}

all_reports = []
results = {}
classes = np.unique(y_test)
class_names = label_encoder.inverse_transform(classes)
y_test_binary = label_binarize(
    y_test,
    classes=classes)

# eval the models
for name, model in models.items():
    print(name)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    # metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred,
        average="macro",
        zero_division=0)
    
    recall = recall_score(
        y_test, y_pred,
        average="macro",
        zero_division=0)
    
    f1 = f1_score(
        y_test, y_pred,
        average="macro",
        zero_division=0)
    
    roc_auc = roc_auc_score(
        y_test,
        y_prob,
        multi_class="ovr",
        average="macro")

    results[name] = {
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "roc_auc_macro": roc_auc
    }
    
    # --------------------------------------------------------
    # CLASSIFICATION REPORT

    report = classification_report(
    y_test,
    y_pred,
    target_names=class_names,
    zero_division=0,
    output_dict=True
)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        zero_division=0
    ))

    # Add model name to each row
    report_df = pd.DataFrame(report).transpose()
    report_df["Model"] = name
    report_df["Class"] = report_df.index

    all_reports.append(report_df)

    # --------------------------------------------------------
    # CONFUSION MATRIX

    cm = confusion_matrix(y_test, y_pred, normalize="true")

    plt.figure(figsize=(10, 8))
    plt.imshow(cm)
    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.colorbar()
    plt.xticks(classes, class_names, rotation=90)
    plt.yticks(classes, class_names)
    plt.tight_layout()
    
    plt.savefig(
        f"../models/eval/{name.replace(' ', '_')}_confusion_matrix.png")

    plt.show()

    # --------------------------------------------------------
    # MULTICLASS ROC CURVE

    plt.figure(figsize=(10, 8))

    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(
            y_test_binary[:, i],
            y_prob[:, i])
        plt.plot(
            fpr,
            tpr,
            label=class_names[i])

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--")

    plt.title(f"{name} - ROC Curves")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(fontsize=8)
    plt.tight_layout()

    plt.savefig(
        f"../models/eval/{name.replace(' ', '_')}_roc_curve.png")

    plt.show()

    # --------------------------------------------------------
    # MULTICLASS PRECISION-RECALL CURVE

    plt.figure(figsize=(10, 8))

    for i, cls in enumerate(classes):
        precision_curve, recall_curve, _ = (
            precision_recall_curve(
                y_test_binary[:, i],
                y_prob[:, i]))

        plt.plot(
            recall_curve,
            precision_curve,
            label=class_names[i])

    plt.title(f"{name} - Precision-Recall Curves")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend(fontsize=8)
    plt.tight_layout()

    plt.savefig(
        f"../models/eval/{name.replace(' ', '_')}_precision_recall_curve.png")

    plt.show()

# ============================================================
# SAVE ALL CLASSIFICATION REPORTS

all_reports_df = pd.concat(all_reports, ignore_index=True)

all_reports_df = all_reports_df[
    ["Model", "Class", "precision", "recall", "f1-score", "support"]
]

all_reports_df.to_csv(
    "../models/eval/all_classification_reports.csv",
    index=False
)

print("\nClassification reports saved to:")
print("../models/eval/all_classification_reports.csv")

# ============================================================
# MODEL COMPARISON

print("\n" + "=" * 60)
print("MODEL COMPARISON")

for name, metrics in results.items():
    print(f"\n{name}")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.6f}")

# ============================================================
# BEST MODEL

best_model = max(
    results,
    key=lambda name: results[name]["f1_macro"])

print("\n" + "=" * 60)
print("BEST MODEL")
print(f"Model: {best_model}")
print(
    f"Macro F1: "
    f"{results[best_model]['f1_macro']:.6f}")

# save results
joblib.dump(
    results,
    "../models/model_comparison.pkl")

print("\nResults saved to:")
print("../models/model_comparison.pkl")