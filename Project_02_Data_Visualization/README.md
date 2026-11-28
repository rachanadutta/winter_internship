# Project 02 - Data Visualization with Matplotlib and Seaborn

## Overview
Create clear charts from the real scikit-learn Wine recognition dataset. The project includes categorical comparisons, scatter plots, histograms, box plots and a correlation heatmap. It also demonstrates chart titles, axis labels, legends and saving figures to disk.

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
`data/wine_dataset.csv` is exported from scikit-learn's built-in Wine recognition dataset (178 observations, 13 numeric features and 3 classes). It is included so the project runs without downloading data.

## Outputs
PNG charts are saved in `outputs/`: class distribution, alcohol distribution, alcohol-vs-color-intensity scatter plot, feature correlation heatmap and feature box plots.

## Important
Read the source and README before submission. These are complete starter implementations; run them on your machine, inspect the generated outputs, and make sure you can explain the workflow and results in your own words.
