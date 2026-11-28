from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "breast_cancer.csv"
OUT = ROOT / "outputs"
MODELS = ROOT / "models"
OUT.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)

def main():
    df = pd.read_csv(DATA)
    X = df.drop(columns=["target"])
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = DecisionTreeClassifier(
        max_depth=4, min_samples_leaf=4, class_weight="balanced", random_state=42
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions, target_names=["malignant", "benign"], zero_division=0
    )
    summary = (
        "DECISION TREE CLASSIFIER - EVALUATION\n"
        "=====================================\n"
        f"Training rows: {len(X_train)}\n"
        f"Testing rows: {len(X_test)}\n"
        f"Accuracy: {accuracy:.4f}\n\n"
        "Classification report:\n" + report + "\n"
        "Note: This model is for learning only and must not be used for medical decisions.\n"
    )
    (OUT / "classification_report.txt").write_text(summary, encoding="utf-8")

    cm = confusion_matrix(y_test, predictions)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["malignant", "benign"],
                yticklabels=["malignant", "benign"], ax=ax)
    ax.set(title="Confusion Matrix - Decision Tree", xlabel="Predicted", ylabel="Actual")
    fig.tight_layout(); fig.savefig(OUT/"confusion_matrix.png", dpi=160); plt.close(fig)

    importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(8, 5))
    importance.sort_values().plot(kind="barh", ax=ax)
    ax.set(title="Top Feature Importances", xlabel="Importance", ylabel="Feature")
    fig.tight_layout(); fig.savefig(OUT/"feature_importance.png", dpi=160); plt.close(fig)

    joblib.dump({"model": model, "feature_names": list(X.columns)}, MODELS/"decision_tree.joblib")
    print(summary)
    print("Saved model and evaluation outputs.")

if __name__ == "__main__":
    main()
