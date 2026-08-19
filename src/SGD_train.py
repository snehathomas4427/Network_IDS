# logistic-loss linear classifier using SGD (Stochastic gradient descent) for scalability
# records accuracy, precision, recall, F1, ROC-AUC, and training time
# uses 3-fold cross-validation for hyperparameter tuning

import time
import joblib
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split, GridSearchCV
# from sklearn.metrics import (
#     accuracy_score,
#     precision_score,
#     recall_score,
#     f1_score,
#     roc_auc_score,
#     classification_report
# )

X_train = joblib.load("../data/processed/X_train.pkl")
y_train = joblib.load("../data/processed/y_train.pkl")

print("X_train:", X_train.shape)
print("Number of classes:", len(np.unique(y_train)))

# ============================================================
# CREATE TUNING SUBSET

# using a 300,000-row tuning subset instead of running
# cross-validation on all 2 million training rows.
#
# but some attack classes are extremely rare:
#
# Heartbleed       = 9 training examples
# SQL Injection    = 17 training examples
# Infiltration     = 29 training examples
#
# A normal stratified random sample could accidentally leave
# us with only 1-2 examples of these classes.
#
# Therefore, we include ALL examples from rare classes first,
# then sample the remaining rows.

TUNE_SIZE = 300000

unique, counts = np.unique(y_train, return_counts=True)

# Classes with fewer than 100 training examples
rare_classes = unique[counts < 100]

print("\nRare classes being fully included:")
print(rare_classes)

# mask for rare classes
rare_mask = np.isin(y_train, rare_classes) # list of trues and falses to determine which labels in y_train are in fact rare (found in rare_classes)

# keep ALL rare-class examples
X_rare = X_train[rare_mask] # features belonging to rare classes
y_rare = y_train[rare_mask] # labels belonging to rare classes

# gives everything that is NOT rare
normal_mask = ~rare_mask 

X_normal = X_train[normal_mask]
y_normal = y_train[normal_mask]

# number of additional samples needed
remaining_size = TUNE_SIZE - len(y_rare)

print("Rare examples included:", len(y_rare))
print("Additional normal examples needed:", remaining_size)

# randomly sample the remaining rows while preserving
# the distribution of the non-rare classes.
X_normal_sample, _, y_normal_sample, _ = train_test_split(
    X_normal,
    y_normal,
    train_size=remaining_size,
    random_state=42,
    stratify=y_normal
)

# Combine rare examples + sampled normal examples
X_tune = np.concatenate(
    [X_rare.to_numpy(), X_normal_sample.to_numpy()],
    axis=0
)

y_tune = np.concatenate(
    [y_rare, y_normal_sample],
    axis=0
)

print("\nTuning subset:", X_tune.shape)
print("Number of tuning classes:", len(np.unique(y_tune)))


# Check class counts
unique, counts = np.unique(y_tune, return_counts=True)

print("\nTuning subset class counts:")

for cls, cnt in sorted(zip(unique, counts), key=lambda x: x[1]):
    print(f"Class {cls}: {cnt} samples")


# We are using 3-fold CV.
# Every class needs at least 3 examples.

if counts.min() < 3:
    raise ValueError(
        f"Smallest class has only {counts.min()} samples. "
        "3-fold StratifiedKFold is not possible."
    )

# ============================================================
# BUILD SGD PIPELINE

# StandardScaler is inside the Pipeline; during CV the scaler is fitted separately on each training fold.

# SGDClassifier with loss="log_loss" means: SGDClassifier is using logistic regression's type of math,
# but it trains the model using a different method called stochastic gradient descent (SGD).
# loss="log_loss" → It uses logistic loss to measure how wrong its predictions are. 
# SGD → It learns the weights step-by-step, gradually adjusting them to reduce the loss.

# alpha controls regularization:
#   larger alpha  -> stronger regularization
#   smaller alpha -> weaker regularization

# baseline!!!!
sgd_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SGDClassifier(
        loss="log_loss",
        penalty="l2",
        max_iter=1000,
        tol=1e-3,
        class_weight="balanced",
        random_state=42, # makes the random parts of training more reproducible
        n_jobs=-1 #use all available cpu cores
    ))
])

# ============================================================
# CROSS-VALIDATION !!!!!!

skf = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

print("\nCross-validation configured:")
print("Number of folds:", skf.n_splits)

# ============================================================
# HYPERPARAMETER TUNING

# SGDClassifier uses alpha instead of C, which is in logistic regression
# alpha is the regularization strength.

param_grid = {
    "model__alpha": [
        0.0001,
        0.001,
        0.01,
        0.1
    ]
}

sgd_grid = GridSearchCV(
    estimator=sgd_pipeline,
    param_grid=param_grid,
    cv=skf,
    scoring="f1_macro",
    n_jobs=-1,
    verbose=2
)

print("\nStarting GridSearchCV...")
print("Alpha values:", param_grid["model__alpha"])
print("Number of folds:", skf.n_splits)
print(
    "Total model fits:",
    len(param_grid["model__alpha"]) * skf.n_splits # the total number of times the model is trained
)

start_time = time.time()

# hyperparameter tuning 
sgd_grid.fit(X_tune, y_tune)

tuning_time = time.time() - start_time

print("\nGridSearchCV finished!")
print(f"Tuning time: {tuning_time:.2f} seconds")

print(
    "Best alpha:",
    sgd_grid.best_params_["model__alpha"] # gives you the alpha value that yeilded the highest F1 macro score
)

print(
    "Best CV F1 (macro):",
    sgd_grid.best_score_
)

# ============================================================
# TRAIN FINAL MODEL ON ALL TRAINING DATA

# this is after having selected the best alpha --> train ONE final
# model using ALL ~2 mil training rows.

best_alpha = sgd_grid.best_params_["model__alpha"]

# not baseline anymore
final_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=best_alpha,
        max_iter=1000,
        tol=1e-3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

print(
    f"\nTraining final SGD model on full training data "
    f"with alpha={best_alpha}..."
)

start_time = time.time()

final_pipeline.fit(X_train, y_train)

final_training_time = time.time() - start_time

print("\nFinal model training finished!")
print(
    f"Final training time: "
    f"{final_training_time:.2f} seconds"
)


# Check how many iterations SGD needed
n_iter = final_pipeline.named_steps["model"].n_iter_

print(f"SGD iterations used: {n_iter}")

if n_iter >= 1000:
    print(
        "WARNING: max_iter was reached. "
        "Consider increasing max_iter or adjusting tol."
    )


# ============================================================
# TRAINING SUMMARY

print("\n=== Training Summary ===")

print(f"Tuning time:         {tuning_time:.2f} seconds")
print(
    f"Final training time: "
    f"{final_training_time:.2f} seconds"
)
print(f"Best alpha:          {best_alpha}")
print(f"SGD iterations:      {n_iter}")


# ============================================================
# SAVE MODEL

model_path = "../models/sgd_log_loss.pkl"

joblib.dump(
    final_pipeline,
    model_path
)

print("\nModel saved to:")
print(model_path)


# ============================================================
# SAVE RESULTS

results = {
    "model": "SGDClassifier",
    "loss": "log_loss",
    "best_alpha": best_alpha,
    # "accuracy": accuracy,
    # "precision_macro": precision,
    # "recall_macro": recall,
    # "f1_macro": f1,
    # "roc_auc_macro": roc_auc,
    "tuning_time_sec": tuning_time,
    "final_training_time_sec": final_training_time,
    "n_iter": n_iter
}

print("\nTraining results dictionary:")
print(results)