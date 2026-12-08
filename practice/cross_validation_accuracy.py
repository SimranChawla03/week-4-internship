"""
Week 4 Practice 1: Model Evaluation with Cross-Validation (cross_val_score)
---------------------------------------------------------------------------
Covers:
- Practice Question 1: Use cross_val_score to test accuracy.
- Compares 5-fold stratified cross-validation accuracy across multiple classifiers
  on the Breast Cancer and Wine datasets using Scikit-learn Pipelines.
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def evaluate_models_cv(dataset_name: str, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Run 5-fold cross_val_score for four classifiers and return a summary DataFrame."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "Logistic Regression": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]
        ),
        "SVM (RBF Kernel)": Pipeline(
            [("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", C=1.0, random_state=42))]
        ),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    rows = []
    print(f"=== 5-Fold Cross-Validation Results: {dataset_name} ===")
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
        print(
            f"{name:<22} | Folds: {np.round(scores, 4)} | "
            f"Mean: {scores.mean():.4f} (+/- {scores.std():.4f})"
        )
        rows.append(
            {
                "Model": name,
                "Mean Accuracy": scores.mean(),
                "Std": scores.std(),
            }
        )
    print()
    return pd.DataFrame(rows)


def main() -> None:
    """Load datasets, run cross_val_score comparisons, and save summary plot."""
    base_dir = Path(__file__).resolve().parent
    output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / "cv_accuracy_comparison.png"

    bc_df = pd.read_csv(base_dir / "data" / "breast_cancer.csv")
    wine_df = pd.read_csv(base_dir / "data" / "wine.csv")

    bc_summary = evaluate_models_cv(
        "Breast Cancer Dataset (569 samples, 30 features)",
        bc_df.drop(columns=["target"]),
        bc_df["target"],
    )
    wine_summary = evaluate_models_cv(
        "Wine Dataset (178 samples, 13 features)",
        wine_df.drop(columns=["target"]),
        wine_df["target"],
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, title, summary in [
        (axes[0], "Breast Cancer (5-Fold CV Accuracy)", bc_summary),
        (axes[1], "Wine (5-Fold CV Accuracy)", wine_summary),
    ]:
        bars = ax.bar(
            summary["Model"],
            summary["Mean Accuracy"],
            yerr=summary["Std"],
            capsize=5,
            color=["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"],
            alpha=0.85,
            edgecolor="black",
        )
        ax.set_title(title)
        ax.set_ylabel("Mean Accuracy")
        ax.set_ylim(0.80, 1.03)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        for bar, acc in zip(bars, summary["Mean Accuracy"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                acc + 0.012,
                f"{acc:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    fig.suptitle("Model Accuracy Comparison via cross_val_score (5-Fold CV)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"Cross-validation comparison plot saved to: {plot_path}")


if __name__ == "__main__":
    main()
