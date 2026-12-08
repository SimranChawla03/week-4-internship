"""
Week 4 Practice 2: Hyperparameter Tuning with GridSearchCV for SVM
------------------------------------------------------------------
Covers:
- Practice Question 2: Implement GridSearchCV for SVM.
- Uses a Scikit-learn Pipeline (StandardScaler + SVC) to avoid data leakage across CV folds.
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def main() -> None:
    """Tune SVM hyperparameters with GridSearchCV and save a CV score heatmap."""
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "data" / "breast_cancer.csv"
    output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / "svm_gridsearch_heatmap.png"

    df = pd.read_csv(data_path)
    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", SVC(random_state=42)),
        ]
    )

    param_grid = [
        {
            "svm__kernel": ["rbf"],
            "svm__C": [0.1, 1, 10, 100],
            "svm__gamma": ["scale", 0.01, 0.001],
        },
        {
            "svm__kernel": ["linear"],
            "svm__C": [0.1, 1, 10, 100],
        },
    ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        return_train_score=True,
    )
    grid_search.fit(X_train, y_train)

    print("Best Hyperparameters Found:")
    print(grid_search.best_params_)
    print(f"Best 5-Fold CV Accuracy : {grid_search.best_score_:.4f}")

    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    print(f"Test Set Accuracy       : {test_acc:.4f}\n")
    print("Test Set Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Malignant (0)", "Benign (1)"]))

    # Visualize RBF grid CV mean scores as a heatmap
    cv_results = pd.DataFrame(grid_search.cv_results_)
    rbf_results = cv_results[cv_results["param_svm__kernel"] == "rbf"].copy()
    rbf_results["gamma_str"] = rbf_results["param_svm__gamma"].astype(str)
    pivot_table = rbf_results.pivot(
        index="param_svm__C", columns="gamma_str", values="mean_test_score"
    )

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        pivot_table,
        annot=True,
        fmt=".4f",
        cmap="YlGnBu",
        cbar_kws={"label": "Mean 5-Fold CV Accuracy"},
        ax=ax,
    )
    ax.set_title("GridSearchCV Mean CV Accuracy (RBF SVM on Breast Cancer)")
    ax.set_xlabel("svm__gamma")
    ax.set_ylabel("svm__C")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"GridSearchCV heatmap saved to: {plot_path}")


if __name__ == "__main__":
    main()
