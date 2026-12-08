"""
Week 4 Practice 3: Save a Trained Model Using joblib
----------------------------------------------------
Covers:
- Practice Question 3: Save trained model using joblib.
- Trains a tuned StandardScaler + SVM Pipeline on the Breast Cancer dataset,
  saves the model to outputs/svm_breast_cancer_model.joblib, and exports held-out
  test samples for Practice Question 4 (load_and_predict.py).
"""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def main() -> None:
    """Train the SVM pipeline, evaluate on test split, and save with joblib."""
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "data" / "breast_cancer.csv"
    output_dir = base_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "svm_breast_cancer_model.joblib"
    samples_path = output_dir / "unseen_test_samples.csv"

    df = pd.read_csv(data_path)
    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Build a complete preprocessing + calibrated SVM classifier pipeline
    svm_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svm",
                CalibratedClassifierCV(
                    SVC(kernel="rbf", C=10, gamma=0.01, random_state=42),
                    ensemble=False,
                ),
            ),
        ]
    )
    svm_pipeline.fit(X_train, y_train)

    test_acc = accuracy_score(y_test, svm_pipeline.predict(X_test))
    print(f"Training samples : {len(X_train)}")
    print(f"Held-out samples : {len(X_test)}")
    print(f"Test Set Accuracy: {test_acc:.4f}")

    # Persist the trained pipeline and save a 10-row sample CSV for Q4
    joblib.dump(svm_pipeline, model_path)
    sample_df = X_test.iloc[:10].copy()
    sample_df["true_target"] = y_test.iloc[:10].values
    sample_df.to_csv(samples_path, index=False)

    print(f"Saved trained SVM pipeline using joblib -> {model_path}")
    print(f"Saved 10 unseen test rows for inference  -> {samples_path}")


if __name__ == "__main__":
    main()
