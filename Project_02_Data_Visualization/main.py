
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "wine_dataset.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def save(fig, filename):
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=160, bbox_inches="tight")
    plt.close(fig)

def main():
    df = pd.read_csv(DATA)
    print("Dataset shape:", df.shape)
    print(df.head())
    print("\nClass counts:\n", df["target_name"].value_counts())

    # Bar chart: class distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    df["target_name"].value_counts().sort_index().plot(kind="bar", ax=ax)
    ax.set(title="Number of Samples by Wine Class", xlabel="Wine class", ylabel="Count")
    ax.tick_params(axis="x", rotation=0)
    save(fig, "class_distribution.png")

    # Histogram: alcohol distribution by class
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, group in df.groupby("target_name"):
        ax.hist(group["alcohol"], bins=12, alpha=0.45, label=label)
    ax.set(title="Alcohol Distribution by Wine Class", xlabel="Alcohol", ylabel="Frequency")
    ax.legend(title="Class")
    save(fig, "alcohol_distribution.png")

    # Scatter plot: alcohol vs colour intensity
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, group in df.groupby("target_name"):
        ax.scatter(group["alcohol"], group["color_intensity"], alpha=0.75, label=label)
    ax.set(title="Alcohol vs Color Intensity", xlabel="Alcohol", ylabel="Color intensity")
    ax.legend(title="Class")
    save(fig, "alcohol_vs_color_intensity.png")

    # Correlation heatmap
    numeric = df.drop(columns=["target_name", "target"])
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(11, 8))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr.columns)), corr.columns)
    ax.set_title("Correlation Heatmap of Wine Features")
    fig.colorbar(image, ax=ax, label="Correlation")
    save(fig, "correlation_heatmap.png")

    # Box plots for selected features
    selected = ["alcohol", "malic_acid", "ash", "color_intensity"]
    fig, ax = plt.subplots(figsize=(10, 5))
    values = [df.loc[df["target_name"] == label, feature].values
              for feature in selected for label in sorted(df["target_name"].unique())]
    labels = [f"{feature}\n{wine_class}" for feature in selected
              for wine_class in sorted(df["target_name"].unique())]
    ax.boxplot(values, tick_labels=labels, showfliers=False)
    ax.set(title="Selected Feature Distributions by Class", ylabel="Value")
    ax.tick_params(axis="x", rotation=35)
    save(fig, "feature_boxplots.png")

    print("\nCharts saved to outputs/.")

if __name__ == "__main__":
    main()
