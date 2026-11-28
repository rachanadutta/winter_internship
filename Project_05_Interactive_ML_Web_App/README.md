# Project 05 - Streamlit Interactive ML Web App

## Overview
A Streamlit application that loads a trained Random Forest regression model and lets users change property inputs with sliders to receive an estimated house price. It also displays model evaluation metrics and a small sample of the training data.

## Project structure
- `src/` or project root: source code
- `data/`: dataset used by the project
- `outputs/`: generated charts, reports and evaluation results
- `requirements.txt`: Python dependencies

## Setup
```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

## Run
```bash
streamlit run app.py
```

## Dataset and model
`data/house_prices.csv` and `models/house_price_model.joblib` are included. The dataset is synthetic and generated for demonstration. It is not a source of real property valuations. The model predicts a simulated price from area, bedrooms, bathrooms, property age and distance to the city centre.

## App features
- Interactive sliders for five input features.
- Estimated price in Indian rupees.
- Input summary and model evaluation metrics.
- Sample training data preview.

## Run and deploy
Run locally with the command above. For deployment, push this folder to a GitHub repository and create a Streamlit Community Cloud app pointing to `app.py`. Keep `requirements.txt` in the repository root. See the official Streamlit deployment and dependency guides.

## Important
Read the source and README before submission. These are complete starter implementations; run them on your machine, inspect the generated outputs, and make sure you can explain the workflow and results in your own words.
