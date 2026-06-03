import mlflow.xgboost
import joblib

# load model from MLflow
model = mlflow.xgboost.load_model("runs:/e5639aedc38a45e18322c063d7f29f6a/xgboost_model")

# save as pickle file
joblib.dump(model, "model.pkl")

print("Model exported as model.pkl")