import joblib

model1 = joblib.load("../models/sgd_log_loss_test_results.pkl")
print(model1)
print("\n=================================================================================\n")
model2 = joblib.load("../models/rf_test_results.pkl")
print(model2)
print("\n=================================================================================\n")
model3 = joblib.load("../models/xgboost_test_results.pkl")
print(model3)