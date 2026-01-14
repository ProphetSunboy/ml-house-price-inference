from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

MODEL_PATH = "models/model.pkl"

app = FastAPI()

model = joblib.load(MODEL_PATH)


class InputData(BaseModel):
    data: list[dict]


@app.post("/predict")
def predict(input_data: InputData):
    df = pd.DataFrame(input_data.data)
    preds = model.predict(df)
    return {"predictions": preds.tolist()}
