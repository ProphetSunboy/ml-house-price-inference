import pandas as pd
import joblib

MODEL_PATH = "models/model.pkl"
DATA_PATH = "data/inference.csv"

model = joblib.load(MODEL_PATH)

X_new = pd.read_csv(DATA_PATH)

preds = model.predict(X_new)

print("Predictions:")
print(preds)
