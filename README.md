# Heart Disease Prediction with Logistic Regression

Predict whether a patient has heart disease from **age, sex, blood pressure (BP) and cholesterol** using logistic regression (scikit-learn), including outlier handling with IQR capping and feature scaling.

> **Disclaimer:** This is a learning project. It is not a medical tool and must not be used for diagnosis.

## Results

Held-out test set: 54 patients (20% split, `random_state=0`).

| Metric | Value |
|---|---|
| Accuracy | 64.8% |
| Precision | 60.9% |
| Recall | 58.3% |
| F1-score | 59.6% |

Confusion matrix (rows = actual, columns = predicted):

|  | Predicted no disease | Predicted disease |
|---|---|---|
| **Actual no disease** | 21 | 9 |
| **Actual disease** | 10 | 14 |

5-fold cross-validation with a scaling pipeline gives a mean accuracy of 64.4%. Always predicting "no disease" would score 55.6% on the full data, so the model is only modestly better than that baseline.

Accuracy and precision come from the notebook; recall, F1 and the cross-validation score were computed by re-running its split and model.

## Dataset

`heart_data.csv`: 270 patients, no missing values, 120 with heart disease (44%).

| Column | Description |
|---|---|
| `age` | Age in years (29 to 77) |
| `sex` | 1 = male, 0 = female |
| `BP` | Blood pressure (94 to 200) |
| `cholestrol` | Cholesterol (126 to 564); column name spelled as in the file |
| `heart disease` | Target: 1 = disease, 0 = none |

## Approach

1. Load the CSV and check for missing values (none).
2. Find outliers in BP (9 rows) and cholesterol (5 rows) with box plots and the IQR rule.
3. Cap outliers at Q1 − 1.5·IQR and Q3 + 1.5·IQR (BP: 90 to 170; cholesterol: 112.5 to 380.5).
4. Split 80/20 into 216 training and 54 test rows.
5. Scale features with `StandardScaler` so BP and cholesterol share a range with age and sex.
6. Train `LogisticRegression` and evaluate with a confusion matrix, accuracy and precision.
7. A small `heart_disease_predictor()` function returns "Heart Disease" or "No Heart Disease" (inputs must be scaled).

## Getting started

```bash
git clone https://github.com/<your-username>/heart-disease-logistic-regression.git
cd heart-disease-logistic-regression
pip install -r requirements.txt
jupyter notebook Machine_learning3.ipynb
```

Change `/content/heart_data.csv` in the notebook to `heart_data.csv` if you are not on Colab.

## Project structure

```
.
├── Machine_learning3.ipynb
├── heart_data.csv
├── Project_Report.pdf
├── assets/confusion_matrix.png
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Limitations

- Only 270 rows and four features; accuracy is modest and one split is noisy.
- Recall of 58% means 10 of 24 patients with heart disease were missed, which matters for a health use case.
- Outliers were capped, and the scaler was fitted, before or without regard to the train/test boundary (see the report for the fixes).

## Tech stack

Python · pandas · NumPy · scikit-learn · seaborn · matplotlib · Jupyter / Google Colab

## License

MIT, see [LICENSE](LICENSE).
