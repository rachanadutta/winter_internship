from pathlib import Path
import requests
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)
DATA_PATH = DATA_DIR / "titanic.csv"
DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"

def load_data():
    if not DATA_PATH.exists():
        print("Downloading the public Titanic dataset...")
        response = requests.get(DATA_URL, timeout=30)
        response.raise_for_status()
        DATA_PATH.write_bytes(response.content)
    return pd.read_csv(DATA_PATH)

def main():
    df = load_data()

    # 1. Basic inspection
    summary = [
        "TITANIC DATASET - EDA SUMMARY",
        "=" * 34,
        f"Rows: {df.shape[0]}",
        f"Columns: {df.shape[1]}",
        "",
        "Column data types:",
        df.dtypes.to_string(),
        "",
        "Missing values:",
        df.isna().sum().to_string(),
        "",
        f"Duplicate rows: {df.duplicated().sum()}",
        "",
        "Numeric description:",
        df.describe(include="all").transpose().to_string(),
    ]

    # 2. Data quality checks and feature engineering
    df["age"] = df["age"].fillna(df["age"].median())
    df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])
    df["family_size"] = df["sibsp"] + df["parch"] + 1
    df["is_alone"] = (df["family_size"] == 1).astype(int)

    # 3. Grouping and aggregation
    survival_by_class = df.groupby("pclass", as_index=False)["survived"].mean()
    survival_by_sex = df.groupby("sex", as_index=False)["survived"].mean()
    survival_by_embark = df.groupby("embarked", as_index=False)["survived"].mean()
    pivot = pd.pivot_table(
        df, values="survived", index="sex", columns="pclass",
        aggfunc="mean", margins=True
    )
    pivot.to_csv(OUT_DIR / "survival_pivot.csv")

    summary += [
        "", "Survival rate by passenger class:",
        survival_by_class.to_string(index=False),
        "", "Survival rate by sex:",
        survival_by_sex.to_string(index=False),
        "", "Survival rate by embarkation port:",
        survival_by_embark.to_string(index=False),
        "", "Survival pivot table:",
        pivot.to_string(),
    ]
    (OUT_DIR / "eda_summary.txt").write_text("\n".join(summary), encoding="utf-8")

    # 4. Visualisations
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(survival_by_class["pclass"].astype(str), survival_by_class["survived"])
    ax.set(title="Survival Rate by Passenger Class", xlabel="Passenger class", ylabel="Survival rate")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "survival_by_class.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(survival_by_sex["sex"], survival_by_sex["survived"])
    ax.set(title="Survival Rate by Sex", xlabel="Sex", ylabel="Survival rate")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "survival_by_gender.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["age"], bins=25, edgecolor="black", alpha=0.75)
    ax.set(title="Passenger Age Distribution", xlabel="Age", ylabel="Passenger count")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "age_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    fare_groups = [df.loc[df["pclass"] == cls, "fare"].dropna().values for cls in sorted(df["pclass"].unique())]
    ax.boxplot(fare_groups, tick_labels=[str(cls) for cls in sorted(df["pclass"].unique())])
    ax.set(title="Fare Distribution by Passenger Class", xlabel="Passenger class", ylabel="Fare")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fare_by_class.png", dpi=160)
    plt.close(fig)

    print("EDA complete. Review the summary and charts in the outputs/ folder.")
    print(f"Dataset shape: {df.shape}")
    print(f"Overall survival rate: {df['survived'].mean():.1%}")

if __name__ == "__main__":
    main()
