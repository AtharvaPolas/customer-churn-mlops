
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal
import pandas as pd
import joblib
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting telecom customer churn",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model
model = joblib.load("models/best_model_tuned.pkl")


# Define customer input structure
class CustomerData(BaseModel):

    gender: Literal["Male", "Female"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0)

    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]

    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]

    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]

    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]

    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running!"
    }


# Health endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


# Prediction endpoint
@app.post("/predict")
def predict_churn(customer: CustomerData):

    # Convert customer input into DataFrame
    input_data = pd.DataFrame([customer.model_dump()])

    # Generate prediction
    prediction = model.predict(input_data)[0]

    # Get churn probability
    yes_index = list(model.named_steps["classifier"].classes_).index("Yes")

    probability = model.predict_proba(input_data)[0][yes_index]

    return {
        "churn_prediction": prediction,
        "churn_probability": round(float(probability), 4)
    }
