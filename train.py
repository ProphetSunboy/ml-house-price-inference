import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib
import os

DATA_PATH = "data/train.csv"
MODEL_PATH = "models/model.pkl"

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["SalePrice"])
y = df["SalePrice"]

num_cols = X.select_dtypes(include="number").columns
cat_cols = X.select_dtypes(exclude="number").columns

num_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median"))])

cat_pipeline = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    [("num", num_pipeline, num_cols), ("cat", cat_pipeline, cat_cols)]
)

model = RandomForestRegressor(n_estimators=100, random_state=42)

pipeline = Pipeline([("preprocessing", preprocessor), ("model", model)])

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline.fit(X_train, y_train)

preds = pipeline.predict(X_val)
print(y_val[:5])
print(preds[:5])
rmse = mean_squared_error(y_val, preds)

print(f"RMSE: {rmse:.2f}")

os.makedirs("models", exist_ok=True)
joblib.dump(pipeline, MODEL_PATH)

print(f"Model saved to {MODEL_PATH}")
