import time
import joblib
import numpy as np

from xgboost import XGBClassifier # Scikit-learn-compatible API so you can use GridSearchCV

from sklearn.model_selection import (
    StratifiedKFold,
    train_test_split,
    GridSearchCV
)

# ============================================================
# LOAD TRAINING DATA

X_train = joblib.load("../data/processed/X_train.pkl")
y_train = joblib.load("../data/processed/y_train.pkl")

print("X_train:", X_train.shape)
print("Number of classes:", len(np.unique(y_train)))

# ============================================================
# CREATE TUNING SUBSET

TUNE_SIZE = 300000

unique, counts = np.unique(y_train, return_counts=True)

# Classes with fewer than 100 training examples
rare_classes = unique[counts < 100]

print("\nRare classes being fully included:")
print(rare_classes)


# Mask for rare classes
rare_mask = np.isin(y_train, rare_classes)  # list of trues and falses

# Keep ALL rare-class examples
X_rare = X_train[rare_mask]
y_rare = y_train[rare_mask]

# Everything that is NOT rare
normal_mask = ~rare_mask

X_normal = X_train[normal_mask]
y_normal = y_train[normal_mask]

# Number of additional samples needed
remaining_size = TUNE_SIZE - len(y_rare)

print("Rare examples included:", len(y_rare))
print("Additional normal examples needed:", remaining_size)


# Randomly sample remaining rows while preserving
# the distribution of the non-rare classes
X_normal_sample, _, y_normal_sample, _ = train_test_split(
    X_normal,
    y_normal,
    train_size=remaining_size,
    random_state=42,
    stratify=y_normal
)


# Combine all rare samples + sampled normal samples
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


# ============================================================
# CHECK CLASS COUNTS

unique, counts = np.unique(y_tune, return_counts=True)

print("\nTuning subset class counts:")

for cls, cnt in sorted(zip(unique, counts), key=lambda x: x[1]):
    print(f"Class {cls}: {cnt} samples")


# 3-fold CV requires at least 3 examples per class

if counts.min() < 3:
    raise ValueError(
        f"Smallest class has only {counts.min()} samples. "
        "3-fold StratifiedKFold is not possible."
    )


# ============================================================
# BUILD XGBOOST MODEL

xgb = XGBClassifier(
    # tells XGBoost what kind of prediction problem ur solving. multi = multiclass, softprob = output probabilities for every class
    objective="multi:softprob",
    num_class=len(np.unique(y_train)),

    subsample=0.8,  # each tree gets to use 80% of the training data (rows)
    # randomly use 80% of the features when building each tree (cols)
    colsample_bytree=0.8,

    # histogram-based tree building method using bins; much faster and more memory-efficient
    tree_method="hist",

    n_jobs=-1,
    random_state=42,  # makes the random parts of training more reproducible

    # tells XGBoost what metric to use to evaluate the model during training/eval: multiclass log loss
    eval_metric="mlogloss"
)


# ============================================================
# CROSS-VALIDATION

skf = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

print("\nCross-validation configured:")
print("Number of folds:", skf.n_splits)


# ============================================================
# HYPERPARAMETER TUNING

# keeping this grid small because XGBoost can be expensive

param_grid = {
    "n_estimators": [100, 200],  # number of boosting trees
    "max_depth": [4, 6],  # max depth of each tree
    # controls how much each new tree contributes to the overall model. smaller learning_rate = make smaller corrections with each tree
    "learning_rate": [0.1]
}


print("\nXGBoost hyperparameter values:")
print("n_estimators:", param_grid["n_estimators"])
print("max_depth:", param_grid["max_depth"])
print("learning_rate:", param_grid["learning_rate"])


number_of_combinations = (
    len(param_grid["n_estimators"])
    * len(param_grid["max_depth"])
    * len(param_grid["learning_rate"])
)

total_fits = number_of_combinations * skf.n_splits

print("\nNumber of hyperparameter combinations:",
      number_of_combinations)

print("Number of CV folds:", skf.n_splits)

print("Total model fits:", total_fits)


# ============================================================
# GRID SEARCH

xgb_grid = GridSearchCV(
    estimator=xgb,
    param_grid=param_grid,
    cv=skf,
    scoring="f1_macro",
    n_jobs=-1,
    verbose=2
)


print("\nStarting XGBoost GridSearchCV...")

start_time = time.time()

xgb_grid.fit(X_tune, y_tune)

tuning_time = time.time() - start_time


print("\nXGBoost GridSearchCV finished!")
print(f"Tuning time: {tuning_time:.2f} seconds")


print(
    "Best params:",
    xgb_grid.best_params_
)

print(
    "Best CV F1 (macro):",
    xgb_grid.best_score_
)


# ============================================================
# TRAIN FINAL MODEL ON ALL TRAINING DATA

best_params = xgb_grid.best_params_


final_xgb = XGBClassifier(
    objective="multi:softprob",
    num_class=len(np.unique(y_train)),

    n_estimators=best_params["n_estimators"],
    max_depth=best_params["max_depth"],
    learning_rate=best_params["learning_rate"],

    subsample=0.8,
    colsample_bytree=0.8,

    tree_method="hist",

    n_jobs=-1,
    random_state=42,

    eval_metric="mlogloss"
)


print(
    f"\nTraining FINAL XGBoost on full training data "
    f"with params={best_params}..."
)


start_time = time.time()

final_xgb.fit(X_train, y_train) # train the final XGBoost model 

final_training_time = time.time() - start_time


print("\nFinal model training finished!")

print(
    f"Final training time: "
    f"{final_training_time:.2f} seconds"
)

print(f"Tuning time: {tuning_time:.2f} seconds")
print(f"Best params: {best_params}")


# ============================================================
# SAVE MODEL

model_path = "../models/xgboost.pkl"

joblib.dump(
    final_xgb,
    model_path
)

print("\nModel saved to:")
print(model_path)


# ============================================================
# SAVE TRAINING RESULTS

results = {
    "model": "XGBClassifier",

    "best_params": best_params,

    "best_cv_f1_macro":
        xgb_grid.best_score_,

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


results_path = "../models/xgboost_training_results.pkl"

joblib.dump(
    results,
    results_path
)


print("\nTraining results:")
print(results)

print("\nTraining results saved to:")
print(results_path)

print("\nXGBoost training complete!")
