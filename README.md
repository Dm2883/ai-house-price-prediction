# House Price Prediction

A production-ready house price forecasting system built with Python, Streamlit, and FastAPI.

## Project Overview

This repository includes:

- A modular data pipeline for cleaning and feature engineering
- Multiple model candidates with hyperparameter tuning
- Automated model selection and evaluation
- Streamlit-based frontend for prediction and explainability
- FastAPI backend to serve prediction requests
- Deployment-ready project structure and documentation

## Tech Stack

- Python 3.10+
- Pandas, NumPy
- Scikit-learn, XGBoost
- Streamlit
- FastAPI, Uvicorn
- SHAP / feature importance

## How to run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Train the model:

```bash
python src/train_model.py
```

3. Start the Streamlit app:

```bash
streamlit run app/app.py
```

4. Start the API service:

```bash
uvicorn app.api:app --reload --port 8000
```

## Available endpoints

- Streamlit UI: `http://localhost:8501`
- API health: `http://localhost:8000/`
- Prediction API: `http://localhost:8000/predict`

## Folder structure

- `app/` – Streamlit UI and FastAPI backend
- `src/` – data, feature, and model code
- `data/raw/` – sample raw dataset
- `data/processed/` – generated processed dataset
- `models/` – trained model artifacts
- `tests/` – validation tests

## Future improvements

- Add a full property map view and ZIP code heatmap
- Add automated retraining using live data
- Add user authentication for API access
- Add a deployment pipeline for Render / Streamlit Cloud

## Screenshot

![Placeholder screenshot](screenshots/screenshot.png)

> This project is structured for fast iteration and real-world deployment.
