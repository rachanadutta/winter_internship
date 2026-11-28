# Project 03 - Customer Churn and Sales Trend Analysis

## Overview
Perform an end-to-end analysis of an e-commerce dataset. The workflow combines order-level sales data with customer-level information, extracts date features, calculates revenue and order trends, builds pivot tables, identifies customer segments with higher churn, and ends with practical business recommendations.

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
python main.py
```

## Dataset
Both CSV files are included:
- `data/orders.csv`: order-level transactions.
- `data/customers.csv`: customer profile, recency, order count, spending and a churn label.

**Data note:** This is a reproducible synthetic teaching dataset generated with a fixed random seed. It does not represent a real company or actual customers. The churn definition used here is `days_since_last_order > 90` as of 31 October 2026.

## Outputs
The script creates monthly sales, category revenue, regional revenue and churn charts, plus CSV pivot tables and a text report in `outputs/`.

## Important
Read the source and README before submission. These are complete starter implementations; run them on your machine, inspect the generated outputs, and make sure you can explain the workflow and results in your own words.
