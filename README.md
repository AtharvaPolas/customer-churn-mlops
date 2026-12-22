# Customer Churn Prediction

An end-to-end machine learning demo that estimates whether a telecom customer is likely to leave. Enter a customer's account, service, and billing details in the web app to get a churn prediction and probability.

The project includes a trained scikit-learn model, a FastAPI prediction API, a static HTML/CSS/JavaScript frontend, Docker Compose configuration, and scripts for data preparation, model training, tuning, and evaluation.

## Screenshots

### Customer form

![Customer churn prediction form](<screenshots/Screenshot 2026-12-22 at 10.48.49 AM.png>)

![Customer services and billing fields](<screenshots/Screenshot 2026-12-22 at 10.49.04 AM.png>)

### Example prediction

![Example churn prediction result](<screenshots/Screenshot 2026-12-22 at 10.49.19 AM.png>)

### API documentation

![FastAPI Swagger documentation](<screenshots/Screenshot 2026-12-22 at 10.49.43 AM.png>)

## Quick start

### Run the complete app with Docker

You need Docker with the Compose plugin. From the project root, run:

```bash
docker compose up --build
```

Open these URLs:

- **Web app:** http://localhost:5500
- **API docs:** http://localhost:8000/docs
- **API health check:** http://localhost:8000/health

Stop the services with `Ctrl+C`. To remove the stopped containers, run `docker compose down`.

The backend image includes `models/best_model_tuned.pkl`; training is not needed to run predictions.

### Run the API locally

Use Python 3.13 and install the API dependencies:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements-docker.txt
uvicorn api.main:app --reload
```

The API will be available at http://localhost:8000. To run the frontend in this setup, serve the `app` directory with a static web server and configure its `/api/` proxy to forward to `http://localhost:8000/`. The checked-in Nginx proxy is configured for the Docker Compose service name `backend`.

## API

`POST /predict` accepts customer features and returns the predicted class (`Yes` or `No`) plus the probability of churn.

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.0,
    "TotalCharges": 840.0
  }'
```

Example response:

```json
{
  "churn_prediction": "Yes",
  "churn_probability": 0.6282
}
```

The response value depends on the supplied customer data. The API validates fields and allowed category values using the `CustomerData` schema.

## Model and data workflow

The saved model is a scikit-learn pipeline that handles missing values, scales numeric features, one-hot encodes categorical features, and applies a tuned classifier. The training scripts use the Telco Customer Churn dataset included under `data/`.

Several scripts expect the project root as the working directory. The main workflow scripts are:

| Script | Purpose |
| --- | --- |
| `src/eda.py` | Explore raw data and generate churn plots |
| `src/data_preprocessing.py` | Clean the raw dataset |
| `src/split_data.py` | Create train and test splits |
| `src/train.py` | Train and compare baseline models |
| `src/tune_hyperparameters.py` | Tune the classifier and save `models/best_model_tuned.pkl` |
| `src/evaluate_final_model.py` | Evaluate the tuned model |
| `src/train_with_mlflow.py` | Train models while tracking runs with MLflow |

Example commands, run from the project root:

```bash
python src/eda.py
python src/data_preprocessing.py
python src/split_data.py
python src/train.py
```

The tuning script uses `data/processed/train_v2.csv` and `data/processed/validation.csv`, which are already included in this repository:

```bash
python src/tune_hyperparameters.py
```

That script overwrites `models/best_model_tuned.pkl`, the model loaded by the API. Install the full project dependencies from `requirements.txt` if you plan to run the analysis, training, or MLflow scripts.

## Project layout

```text
api/                 FastAPI application
app/                 Static frontend and Nginx configuration
data/raw/            Source dataset
data/processed/      Cleaned data, splits, and analysis plots
models/              Serialized trained models
screenshots/         App and API screenshots
src/                 Data, training, tuning, and evaluation scripts
tests/               API tests
docker-compose.yml   Frontend and backend services
```

## Tech stack

- Python, pandas, scikit-learn, and joblib
- FastAPI and Uvicorn
- HTML, CSS, JavaScript, and Nginx
- Docker Compose
- MLflow for experiment tracking in the training workflow
