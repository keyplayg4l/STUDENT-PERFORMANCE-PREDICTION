[README.md](https://github.com/user-attachments/files/35724852/README.md)
# Student Academic Performance Prediction

A machine learning pipeline that predicts student academic performance, both as a
**pass/fail classification** and as a **final-grade regression**, and explains which
factors matter most.

## What it does
- **Data integrity:** imputes missing values (median for numeric, most-frequent for
  categorical) and one-hot encodes categorical variables inside a single sklearn
  `Pipeline`, so training and inference use identical preprocessing. A data-quality
  report (completeness before/after) is printed on every run.
- **Algorithm comparison:** classification (Logistic Regression, KNN, SVC, Random
  Forest, Gradient Boosting) and regression (Linear, SVR, Random Forest, Gradient
  Boosting) evaluated with 5-fold cross-validation plus a held-out test set.
- **Explainability:** permutation importance on the original features highlights the
  key drivers of performance (`outputs/feature_importance.png`).
- **Deployment-ready:** best models are saved with `joblib`; `predict_new()` loads
  the pipeline and scores new student records.

## Quick start
```bash
pip install -r requirements.txt

# Demo with synthetic data
python student_performance.py

# Real data: UCI Student Performance (student-mat.csv / student-por.csv)
python student_performance.py --data student-mat.csv --sep ";"

# Predict without prior grades G1/G2 (more realistic early-warning setting)
python student_performance.py --data student-mat.csv --sep ";" --drop-grades
```
Dataset: <https://archive.ics.uci.edu/dataset/320/student+performance>

## Outputs (`outputs/`)
`classification_results.csv`, `regression_results.csv`, `feature_importance.csv/.png`,
`confusion_matrix.png`, `summary.json`, `best_classifier.joblib`, `best_regressor.joblib`

## A note on accuracy
Reported accuracy depends on the dataset and settings. On the UCI data, including the
period grades `G1`/`G2` gives very high accuracy because they are strongly correlated
with the final grade `G3`. Use `--drop-grades` to measure performance from
background and behavioural factors alone. Always quote the number your own run produces.

## Using the saved model
```python
import pandas as pd
from student_performance import predict_new
new_students = pd.read_csv("new_students.csv")   # same columns as training (minus G3)
print(predict_new(new_students))
```
