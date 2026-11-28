# Project 01 - Exploratory Data Analysis on Titanic

## Overview
Explore the classic Titanic passenger dataset with Pandas. The workflow covers loading and inspecting data, missing-value handling, duplicate checks, grouping and aggregation, survival-rate analysis, and chart generation. The project downloads the public seaborn-data Titanic CSV on first run because a network connection is required for the initial download.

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
The script downloads the Titanic example dataset from the seaborn-data repository:
`https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv`

The dataset is not fabricated. If the download fails, check your internet connection and rerun the script. The downloaded file is saved to `data/titanic.csv`.

## Outputs
The script saves:
- `outputs/eda_summary.txt`
- `outputs/survival_by_class.png`
- `outputs/survival_by_gender.png`
- `outputs/age_distribution.png`
- `outputs/fare_by_class.png`
- `outputs/survival_pivot.csv`

## Important
Read the source and README before submission. These are complete starter implementations; run them on your machine, inspect the generated outputs, and make sure you can explain the workflow and results in your own words.
