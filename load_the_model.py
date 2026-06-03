import mlflow
import mlflow.xgboost
import pandas as pd

model = mlflow.xgboost.load_model("runs:/e5639aedc38a45e18322c063d7f29f6a/xgboost_model")

pred = model.predict([[4,10]])

print("Prediction:", pred)