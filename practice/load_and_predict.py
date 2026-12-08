"""
Week 4 Practice 4: Load Saved Model and Predict on New Data
-----------------------------------------------------------
Covers:
- Practice Question 4: Load model and predict on new data.
- Loads outputs/svm_breast_cancer_model.joblib saved by Practice 3 and predicts
  diagnoses and confidence scores on unseen data.
"""

from pathlib import Path
import joblib
import pandas as pd


def main() -> None:
    """Load the saved joblib SVM pipeline and run inference on unseen samples."""
    base_dir = Path(__file__).resolve().parent
    output_dir = base_dir / "outputs"
    model_path = output_dir / "svm_breast_cancer_model.joblib"
    samples_path = output_dir / "unseen_test_samples.csv"

    if not model_path.exists() or not samples_path.exists():
        raise FileNotFoundError(
            "Saved model or unseen samples missing. Run save_model_joblib.py first."
        )

    # 1. Load persisted pipeline (includes StandardScaler + trained SVM)
    loaded_model = joblib.load(model_path)
    print(f"Loaded model from: {model_path}")

    # 2. Load unseen test rows (strip true_target before feeding to predict)
    samples_df = pd.read_csv(samples_path)
    X_new = samples_df.drop(columns=["true_target"])
    y_true = samples_df["true_target"]

    # 3. Predict class labels and probabilities
    predictions = loaded_model.predict(X_new)
    probabilities = loaded_model.predict_proba(X_new)

    label_map = {0: "Malignant (0)", 1: "Benign (1)"}
    results = pd.DataFrame(
        {
            "Sample_Idx": range(1, len(X_new) + 1),
            "True_Label": [label_map[v] for v in y_true],
            "Predicted_Label": [label_map[v] for v in predictions],
            "Prob_Malignant": probabilities[:, 0].round(4),
            "Prob_Benign": probabilities[:, 1].round(4),
            "Match": predictions == y_true.values,
        }
    )

    print("\nPredictions on Unseen Data:")
    print(results.to_string(index=False))
    correct = int(results["Match"].sum())
    print(f"\nAccuracy on 10 unseen samples: {correct}/{len(results)} ({correct / len(results):.1%})")


if __name__ == "__main__":
    main()
