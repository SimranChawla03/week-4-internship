# Week 4 – AI & Machine Learning Internship: Model Evaluation, Hyperparameter Tuning & Capstone Project

This repository contains the complete, verified Week 4 internship deliverables: practice implementations for cross-validation, `GridSearchCV`, and `joblib` model persistence, plus the **Heart Disease Prediction** Capstone Project (**Option 1** from `notes/Week_4_Capstone_Overview.pdf`).

---

## 1. Week 4 Overview & Objectives

- **Capstone Focus:** Full ML pipeline + Documentation + Presentation
- **Practice Topics (`notes/Practice_Set.pdf`):**
  - **Cross-Validation:** Assessing generalization accuracy across stratified folds (`cross_val_score`)
  - **Hyperparameter Tuning:** Exhaustive search (`GridSearchCV`) for Support Vector Machines (`SVC`)
  - **Model Saving & Inference:** Persisting leakage-free Scikit-learn pipelines with `joblib` and predicting on unseen data
- **Capstone Selection (`notes/Week_4_Capstone_Overview.pdf` — Option 1):**
  - **Heart Disease Prediction** on the UCI Cleveland Heart Disease dataset (`303` patients)
  - Data cleaning (`?` imputation), feature scaling, Logistic Regression vs. Decision Tree training & tuning, Confusion Matrix, ROC Curve, Accuracy, Precision, Recall, F1-Score, ROC-AUC, and `joblib` export
- **Technologies Used:** Python 3, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, Joblib, Jupyter (`nbconvert`)

---

## 2. Repository Structure

```text
Week-4-ML-Internship/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notes/
│   ├── Week_4_Capstone_Overview.pdf
│   └── Practice_Set.pdf
│
├── practice/
│   ├── data/
│   │   ├── breast_cancer.csv
│   │   └── wine.csv
│   ├── outputs/
│   │   ├── cv_accuracy_comparison.png
│   │   ├── svm_breast_cancer_model.joblib
│   │   ├── svm_gridsearch_heatmap.png
│   │   └── unseen_test_samples.csv
│   ├── cross_validation_accuracy.py
│   ├── gridsearch_svm.py
│   ├── save_model_joblib.py
│   └── load_and_predict.py
│
└── major_project/
    └── heart_disease_prediction/
        ├── README.md
        ├── heart_disease_prediction.ipynb
        ├── data/
        │   └── heart_disease_uci_raw.csv
        └── outputs/
            ├── confusion_matrices.png
            ├── correlation_heatmap.png
            ├── eda_clinical_features.png
            ├── feature_importance.png
            ├── heart_disease_best_model.joblib
            ├── heart_disease_cleaned.csv
            └── roc_curves.png
```

---

## 3. Practice Questions & Verified Results

| Practice Script | Requirement Covered | Key Verified Output |
| :--- | :--- | :--- |
| [`practice/cross_validation_accuracy.py`](practice/cross_validation_accuracy.py) | Use `cross_val_score` (5-fold CV) to test accuracy | Breast Cancer: SVM `0.9772`, LogReg `0.9737`, RF `0.9561`, DT `0.9280`; Wine: LogReg `0.9833`, SVM `0.9833`, RF `0.9775`, DT `0.8932` ([`cv_accuracy_comparison.png`](practice/outputs/cv_accuracy_comparison.png)) |
| [`practice/gridsearch_svm.py`](practice/gridsearch_svm.py) | Implement `GridSearchCV` for SVM | Best params: `{'svm__C': 10, 'svm__gamma': 0.01, 'svm__kernel': 'rbf'}`; Best CV Acc: `0.9758`; Test Acc: `0.9825` ([`svm_gridsearch_heatmap.png`](practice/outputs/svm_gridsearch_heatmap.png)) |
| [`practice/save_model_joblib.py`](practice/save_model_joblib.py) | Save trained model using `joblib` | Calibrated `StandardScaler + SVC` pipeline (`Test Acc: 0.9737`) saved to [`svm_breast_cancer_model.joblib`](practice/outputs/svm_breast_cancer_model.joblib) alongside 10 held-out test samples |
| [`practice/load_and_predict.py`](practice/load_and_predict.py) | Load saved model and predict on new data | Reloaded pipeline predicts `10/10` (`100.0%`) correctly with class probabilities on [`unseen_test_samples.csv`](practice/outputs/unseen_test_samples.csv) |

---

## 4. Major Project (Capstone): Heart Disease Prediction

Located in [`major_project/heart_disease_prediction/`](major_project/heart_disease_prediction/README.md) with the fully executed notebook [`heart_disease_prediction.ipynb`](major_project/heart_disease_prediction/heart_disease_prediction.ipynb).

### Dataset Information
- **Source:** UCI Machine Learning Repository — Cleveland Heart Disease (`processed.cleveland.data`), corresponding to [Kaggle – Heart Disease UCI](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data)
- **Raw File:** [`major_project/heart_disease_prediction/data/heart_disease_uci_raw.csv`](major_project/heart_disease_prediction/data/heart_disease_uci_raw.csv) (`303` patients × `14` columns, untouched)
- **Cleaned Copy:** [`outputs/heart_disease_cleaned.csv`](major_project/heart_disease_prediction/outputs/heart_disease_cleaned.csv) (`303 × 14`, binary `target`, missing `ca` [4] & `thal` [2] imputed cleanly)

### Held-Out Test Set Results (`n = 61` patients, 80/20 stratified split)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `0.8689` | `0.8125` | `0.9286` | `0.8667` | `0.9513` |
| **Logistic Regression (Tuned, `C=0.01`)** | **`0.8852`** | **`0.8621`** | **`0.8929`** | **`0.8772`** | **`0.9610`** |
| Decision Tree (Baseline) | `0.7377` | `0.6765` | `0.8214` | `0.7419` | `0.7440` |
| Decision Tree (Tuned, `entropy`, `max_depth=4`) | `0.7869` | `0.7586` | `0.7857` | `0.7719` | `0.8598` |

- **Visualizations Generated:** [`eda_clinical_features.png`](major_project/heart_disease_prediction/outputs/eda_clinical_features.png), [`correlation_heatmap.png`](major_project/heart_disease_prediction/outputs/correlation_heatmap.png), [`confusion_matrices.png`](major_project/heart_disease_prediction/outputs/confusion_matrices.png), [`roc_curves.png`](major_project/heart_disease_prediction/outputs/roc_curves.png), and [`feature_importance.png`](major_project/heart_disease_prediction/outputs/feature_importance.png).
- **Saved Best Model:** [`heart_disease_best_model.joblib`](major_project/heart_disease_prediction/outputs/heart_disease_best_model.joblib) (verified on reload: Low-Risk Profile -> `No Disease (0)` [`0.1340` prob], High-Risk Profile -> `Heart Disease (1)` [`0.8653` prob]).

---

## 5. Setup & How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Practice Scripts
```bash
cd practice
python cross_validation_accuracy.py
python gridsearch_svm.py
python save_model_joblib.py
python load_and_predict.py
```

### 3. Execute Capstone Notebook
```bash
cd major_project/heart_disease_prediction
jupyter nbconvert --to notebook --execute --inplace heart_disease_prediction.ipynb
```

---

## 6. Key Learnings
- Wrapping `SimpleImputer` and `StandardScaler` inside a Scikit-learn `Pipeline` guarantees zero data leakage across `cross_val_score` and `GridSearchCV` folds.
- Beyond accuracy alone, clinical classifiers require evaluating **Precision**, **Recall**, **Confusion Matrices**, and **ROC-AUC** (`0.9610` for tuned Logistic Regression vs `0.8598` for tuned Decision Tree on held-out patients).
- Top predictors across both Logistic Regression coefficients and Decision Tree feature importances align clinically (`thal`, `ca`, `cp`, `oldpeak`, `exang`, and lower `thalach`).
