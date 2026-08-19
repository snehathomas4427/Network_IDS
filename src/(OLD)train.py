# # start with logistic regression
# # record Accuracy Precision Recall F1 ROC-AUC Training time
# # CROSS-VALIDATION!!!!!!
# import time
# import joblib
# from sklearn.preprocessing import StandardScaler
# from sklearn.pipeline import Pipeline
# from sklearn.linear_model import LogisticRegression
# from sklearn.model_selection import StratifiedKFold
# from sklearn.model_selection import train_test_split
# from sklearn.model_selection import GridSearchCV

# # X_train and y_train go together and X_test and y_test go together
# X_train = joblib.load("../data/processed/X_train.pkl")
# X_test = joblib.load("../data/processed/X_test.pkl")
# y_train = joblib.load("../data/processed/y_train.pkl")
# y_test = joblib.load("../data/processed/y_test.pkl")

# # print("X_train:", X_train.shape)
# # print("X_test:", X_test.shape)
# # print("y_train:", y_train.shape)
# # print("y_test:", y_test.shape)

# # X_tune, _, y_tune, _ = train_test_split(
# #     X_train,
# #     y_train,
# #     train_size=100000,
# #     random_state=42,
# #     stratify=y_train
# # )

# print("Subset shape:", X_train.shape) 
# print("Number of classes:", len(set(y_train)))

# # BASELINE model pipeline — makes sure the scaler doesn't accidentally learn from validation/test data.
# lr_pipeline = Pipeline([
#     ("scaler", StandardScaler()),
#     ("model", LogisticRegression(
#         C=1.0, #just for baseline
#         max_iter=1000,
#         class_weight="balanced", # makes the model give more importance to classes with fewer training examples
#         solver="saga", # optimization algorithm for finding weights
#         random_state=42
#     ))
# ])

# # TRAIN BASELINE !!!
# lr_pipeline.fit(X_train, y_train) # baseline

# # print("\nStarting Logistic Regression baseline...") 
# # start_time = time.time() 
# # lr_pipeline.fit(X_tune, y_tune) 
# # baseline_time = time.time() - start_time 
# # print("Baseline finished!") 
# # print(f"Baseline training time: {baseline_time:.2f} seconds")

# # cross-validation
# skf = StratifiedKFold(
#     n_splits=5,
#     shuffle=True,
#     random_state=42
# )

# # TUNING SUBSET !!!
# # Use a representative subset (200,000) to figure out which hyperparameters are promising.
# # Once the hyperparameters are chosen, I'll train the final model using all of X_train.
# # or else thats about 5 folds × 6 C values = 30 Logistic Regression trainings on millions of rows; extremely slow
# X_tune, _, y_tune, _ = train_test_split(
#     X_train,
#     y_train,
#     train_size=100000,
#     random_state=42,
#     stratify=y_train
# )

# # Tune C
# param_grid = {
#     "model__C": [0.01, 0.1, 1, 10]
# }

# lr_grid = GridSearchCV(
#     estimator=lr_pipeline,
#     param_grid=param_grid,
#     cv=skf,
#     scoring="f1_macro",
#     n_jobs=-1,
#     verbose=2
# )

# print("Tuning subset:", X_tune.shape)
# print("Number of tuning classes:", len(set(y_tune)))
# print("Starting GridSearchCV...")

# lr_grid.fit(X_tune, y_tune)

# print("GridSearchCV finished!")
# print("Best C:", lr_grid.best_params_)
# print("Best CV F1:", lr_grid.best_score_)


classy = ["Bot", "DoS Hulk"]

# change the class to see how different features affect the model's prediction of that class
for i in classy:
    class_idx = list(label_encoder.classes_).index(i)
    shap_class = shap_values.values[:, :, class_idx]

    # calc feature importance specifically for this class
    class_importance = np.abs(shap_class).mean(axis=0)

    feature_importance_class = pd.DataFrame({
        "feature": X_shap.columns,
        "importance": class_importance
    }).sort_values("importance", ascending=False)

    # get top 3 features for this class
    top_features = feature_importance_class.head(3)["feature"]

    # print(f"\nTop features for {i}:")
    # print(top_features)

    # create a dependence plot for each top feature
    for feature in top_features:
        shap.dependence_plot(
            feature,
            shap_class,
            X_shap,
            show=False
        )

        plt.title(f"SHAP Dependence Plot — {feature} — {i}")
        plt.tight_layout()
        plt.show()