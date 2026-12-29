
import joblib
import pandas as pd

from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# Model path
MODEL_PATH = Path(__file__).with_name("iris-model.joblib")

FEATURES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]


# Load trained model
@asynccontextmanager
async def lifespan(app: FastAPI):

    if not MODEL_PATH.exists():
        raise RuntimeError("Trained Iris model not found!")

    app.state.model = joblib.load(MODEL_PATH)

    print("Iris model loaded successfully!")
    print("Available species:", app.state.model.classes_)

    yield


app = FastAPI(
    title="IRIS Flower Prediction API",
    description="API for predicting Iris flower species",
    version="1.0",
    lifespan=lifespan
)


# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# Input validation
class IrisInput(BaseModel):

    sepal_length: float = Field(gt=0)
    sepal_width: float = Field(gt=0)
    petal_length: float = Field(gt=0)
    petal_width: float = Field(gt=0)


class BatchInput(BaseModel):

    items: list[IrisInput] = Field(
        min_length=1,
        max_length=100
    )


# Prediction function
def make_prediction(items):

    model = app.state.model

    data = pd.DataFrame(
        [item.model_dump() for item in items],
        columns=FEATURES
    )

    # Predict species
    predictions = model.predict(data)

    # Calculate probabilities
    probabilities = model.predict_proba(data)

    results = []

    for prediction, probability in zip(
        predictions, probabilities
    ):

        results.append({
            "prediction": str(prediction),

            "probabilities": {
                str(species): round(float(score), 4)
                for species, score in zip(
                    model.classes_,
                    probability
                )
            }
        })

    return results


# Health check
@app.get("/health")
def health():

    return {
        "status": "ok",
        "message": "Iris API is running"
    }


# Single prediction
@app.post("/predict")
def predict(data: IrisInput):

    try:
        result = make_prediction([data])[0]

        print("Input:", data.model_dump())
        print("Prediction:", result)

        return result

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# Batch prediction
@app.post("/batch_predict")
def batch_predict(data: BatchInput):

    try:

        return {
            "predictions": make_prediction(data.items)
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
