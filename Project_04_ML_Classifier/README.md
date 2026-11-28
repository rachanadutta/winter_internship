# Project 04 - First Machine Learning Classifier

## Overview
Train and evaluate a Decision Tree classifier with scikit-learn on the Wisconsin Diagnostic Breast Cancer dataset. The project uses a stratified train/test split, reports accuracy, precision, recall and F1-score, displays a confusion matrix, and saves the trained model. The dataset is bundled as CSV.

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
python train.py
```

## Dataset
`data/breast_cancer.csv` is exported from scikit-learn's built-in Wisconsin Diagnostic Breast Cancer dataset. It contains diagnostic measurements and a binary target (malignant or benign). This is a learning exercise, not a medical diagnostic tool.

## Outputs
- `outputs/classification_report.txt`
- `outputs/confusion_matrix.png`
- `outputs/feature_importance.png`
- `models/decision_tree.joblib`

## Model evaluation
The script uses a stratified 80/20 split with a fixed random seed. Metrics are measured on the held-out test set.

## Important
Read the source and README before submission. These are complete starter implementations; run them on your machine, inspect the generated outputs, and make sure you can explain the workflow and results in your own words.
