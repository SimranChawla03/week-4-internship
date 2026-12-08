# Week 4 Major Project (Capstone): Heart Disease Prediction

## Project Selection
Implemented **Option 1: Heart Disease Prediction** from `notes/Week_4_Capstone_Overview.pdf` ("Choose any one of these major projects").

## Dataset
- **Source:** UCI Machine Learning Repository — Cleveland Heart Disease (`processed.cleveland.data`), corresponding to [Kaggle – Heart Disease UCI](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data)
- **Raw File:** `data/heart_disease_uci_raw.csv` (`303` patients × `14` columns, kept strictly untouched)
- **Target:** `num == 0` -> `0` (No Heart Disease), `num >= 1` -> `1` (Heart Disease Present)

## Full ML Pipeline (`heart_disease_prediction.ipynb`)
1. **Data Cleaning & Leak-Free Imputation:** Convert `'?'` tokens in `ca` and `thal` to `NaN`, impute inside Scikit-learn `Pipeline` (`SimpleImputer(strategy="median")`) fitted only on `X_train`, and export `outputs/heart_disease_cleaned.csv`.
2. **Exploratory Data Analysis:** Class balance, age distribution, max heart rate (`thalach`) boxplots, and correlation heatmap.
3. **Feature Scaling & Stratified Split:** 80/20 stratified split (`242` train / `61` test) with `StandardScaler`.
4. **Model Training & Tuning:** Baseline and `GridSearchCV`-tuned **Logistic Regression** and **Decision Tree** classifiers evaluated with 5-fold `cross_val_score`.
5. **Evaluation & Visualization:** Accuracy, Precision, Recall, F1-Score, ROC-AUC, side-by-side Confusion Matrices, ROC Curves, and clinical Feature Importance plots.
6. **Model Persistence & Inference:** Export winning pipeline (`outputs/heart_disease_best_model.joblib`) using `joblib`, reload it, and verify predictions on sample patient profiles.

## How to Run
```bash
cd major_project/heart_disease_prediction
jupyter nbconvert --to notebook --execute --inplace heart_disease_prediction.ipynb
```
