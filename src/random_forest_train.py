import time
import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    train_test_split,
    GridSearchCV
)

X_train = joblib.load("../data/processed/X_train.pkl")
y_train = joblib.load("../data/processed/y_train.pkl")

print("X_train:", X_train.shape)
print("Number of classes:", len(np.unique(y_train)))

# CREATE TUNING SUBSET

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
# BUILD RANDOM FOREST PIPELINE

# used for hyperparam tuning 
rf = RandomForestClassifier(
    class_weight="balanced",
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)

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

param_grid = {
    "n_estimators": [200, 400], # number of trees in the forest
    "max_depth": [None, 20], # maximum depth of each tree
    "min_samples_leaf": [1, 2] # minimum samples required in a leaf
}

print("\nRandom Forest hyperparameter values:")
print("n_estimators:", param_grid["n_estimators"])
print("max_depth:", param_grid["max_depth"])
print("min_samples_leaf:", param_grid["min_samples_leaf"])

number_of_combinations = (
    len(param_grid["n_estimators"])
    * len(param_grid["max_depth"])
    * len(param_grid["min_samples_leaf"])
)

total_fits = number_of_combinations * skf.n_splits

print("\nNumber of hyperparameter combinations:",
      number_of_combinations)

print("Number of CV folds:", skf.n_splits)

print("Total model fits:", total_fits) # the total number of times the model is trained

rf_grid = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=skf,
    scoring="f1_macro",
    n_jobs=-1,
    verbose=2
)

print("\nStarting RF GridSearchCV...")

start_time = time.time()

# hyperparameter tuning 
rf_grid.fit(X_tune, y_tune)

tuning_time = time.time() - start_time

print("\nRF GridSearchCV finished!")
print(f"Tuning time: {tuning_time:.2f} seconds")

print(
    "Best params:",
    rf_grid.best_params_ # gives the hyperparameter combo that yielded the highest mean macro F1 across the CV folds
)

print(
    "Best CV F1 (macro):",
    rf_grid.best_score_
)

# ============================================================
# TRAIN FINAL MODEL ON ALL TRAINING DATA

# this is after selecting the best hyperparams --> train ONE final
# model using ALL ~2 mil training rows.

best_params = rf_grid.best_params_

# the model you actually use (not for hyperparam tuning like rf above)  
final_rf = RandomForestClassifier(
    n_estimators=best_params["n_estimators"],
    max_depth=best_params["max_depth"],
    min_samples_leaf=best_params["min_samples_leaf"],
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print(
    f"\nTraining FINAL Random Forest on full training data"
    f"with params={best_params}..."
)

start_time = time.time()

final_rf.fit(X_train, y_train)

final_training_time = time.time() - start_time

print("\nFinal model training finished!")
print(
    f"Final training time: "
    f"{final_training_time:.2f} seconds"
)
print(f"Tuning time:         {tuning_time:.2f} seconds")
print(f"Best params:          {best_params}")

# ============================================================
# SAVE MODEL

model_path = "../models/random_forest.pkl"

joblib.dump(
    final_rf,
    model_path
)

print("\nModel saved to:")
print(model_path)

# ============================================================
# SAVE RESULTS

results = {
    "model": "RandomForestClassifier",

    "best_params": best_params,

    "best_cv_f1_macro":
        rf_grid.best_score_,

    "tuning_time_sec":
        tuning_time,

    "final_training_time_sec":
        final_training_time,

    "tuning_subset_size":
        len(y_tune),

    "full_training_size":
        len(y_train),

    "n_classes":
        len(np.unique(y_train))
}


results_path = "../models/random_forest_training_results.pkl"

joblib.dump(
    results,
    results_path
)

print("\nTraining results:")
print(results)

print("\nTraining results saved to:")
print(results_path)

print("\nRandom Forest training complete!")