"""
Student Academic Performance Prediction
=======================================

End-to-end ML pipeline that:
  1. Loads student data (UCI "Student Performance" format, or a synthetic demo set)
  2. Handles missing values and encodes categorical variables
  3. Compares classification (pass/fail) and regression (final grade) algorithms
  4. Saves the best model for deployment/inference
  5. Explains which factors influence academic performance the most

Usage
-----
    # Demo with synthetic data (no download needed)
    python student_performance.py

    # With the real UCI dataset (https://archive.ics.uci.edu/dataset/320/student+performance)
    python student_performance.py --data student-mat.csv --sep ";"

    # Predict early, without using the period grades G1/G2 (avoids "leakage")
    python student_performance.py --data student-mat.csv --sep ";" --drop-grades
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier

RANDOM_STATE = 42
PASS_MARK = 10  # final grade (G3, scale 0-20) >= 10 counts as "pass"
TARGET = "G3"
OUTPUT_DIR = Path("outputs")


# --------------------------------------------------------------------------- #
# 1. Data loading
# --------------------------------------------------------------------------- #
def generate_synthetic_data(n: int = 1000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Create a UCI-style student dataset with realistic relationships and some
    missing values, so the project runs end-to-end without any download."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "school": rng.choice(["GP", "MS"], n, p=[0.75, 0.25]),
            "sex": rng.choice(["F", "M"], n),
            "age": rng.integers(15, 22, n),
            "address": rng.choice(["U", "R"], n, p=[0.7, 0.3]),
            "famsize": rng.choice(["GT3", "LE3"], n, p=[0.7, 0.3]),
            "Medu": rng.integers(0, 5, n),
            "Fedu": rng.integers(0, 5, n),
            "traveltime": rng.integers(1, 5, n),
            "studytime": rng.integers(1, 5, n),
            "failures": rng.choice([0, 1, 2, 3], n, p=[0.78, 0.13, 0.05, 0.04]),
            "schoolsup": rng.choice(["yes", "no"], n, p=[0.12, 0.88]),
            "famsup": rng.choice(["yes", "no"], n, p=[0.6, 0.4]),
            "paid": rng.choice(["yes", "no"], n, p=[0.45, 0.55]),
            "activities": rng.choice(["yes", "no"], n),
            "higher": rng.choice(["yes", "no"], n, p=[0.9, 0.1]),
            "internet": rng.choice(["yes", "no"], n, p=[0.83, 0.17]),
            "romantic": rng.choice(["yes", "no"], n, p=[0.35, 0.65]),
            "famrel": rng.integers(1, 6, n),
            "freetime": rng.integers(1, 6, n),
            "goout": rng.integers(1, 6, n),
            "Dalc": rng.integers(1, 6, n),
            "Walc": rng.integers(1, 6, n),
            "health": rng.integers(1, 6, n),
            "absences": rng.poisson(5, n),
        }
    )
    ability = (
        10
        + 1.2 * (df["studytime"] - 2.5)
        - 2.0 * df["failures"]
        + 0.5 * (df["Medu"] + df["Fedu"] - 4)
        + 1.5 * (df["higher"] == "yes")
        - 0.12 * df["absences"]
        - 0.4 * (df["Dalc"] - 2)
        + rng.normal(0, 1.5, n)
    )
    df["G1"] = np.clip(np.round(ability + rng.normal(0, 1.0, n)), 0, 20).astype(int)
    df["G2"] = np.clip(np.round(ability + rng.normal(0, 1.0, n)), 0, 20).astype(int)
    df["G3"] = np.clip(np.round(ability + rng.normal(0, 0.8, n)), 0, 20).astype(int)

    # Inject ~4% missing values into random cells (excluding the target)
    for col in df.columns.drop(TARGET):
        mask = rng.random(n) < 0.04
        df.loc[mask, col] = np.nan
    return df


def load_data(path: str | None, sep: str) -> pd.DataFrame:
    if path is None:
        print("[info] No --data provided: using a synthetic demo dataset.")
        return generate_synthetic_data()
    df = pd.read_csv(path, sep=sep)
    print(f"[info] Loaded {path}: {df.shape[0]} rows x {df.shape[1]} columns")
    return df


# --------------------------------------------------------------------------- #
# 2. Data quality
# --------------------------------------------------------------------------- #
def completeness(df: pd.DataFrame) -> float:
    """Share of non-missing cells, as a percentage."""
    return 100 * (1 - df.isna().sum().sum() / df.size)


def report_data_quality(raw: pd.DataFrame, X_transformed: np.ndarray) -> dict:
    """Quantify the data-integrity gain from imputation + encoding."""
    before = completeness(raw)
    after = 100 * (1 - np.isnan(X_transformed).sum() / X_transformed.size)
    n_missing = int(raw.isna().sum().sum())
    metrics = {
        "missing_cells_before": n_missing,
        "missing_cells_after": 0,
        "completeness_before_pct": round(before, 2),
        "completeness_after_pct": round(after, 2),
        "rows_with_any_missing_before_pct": round(100 * raw.isna().any(axis=1).mean(), 2),
        "rows_with_any_missing_after_pct": 0.0,
        "categorical_columns_encoded": int(raw.select_dtypes(exclude="number").shape[1]),
    }
    print("\n=== Data quality ===")
    for k, v in metrics.items():
        print(f"  {k:<38}{v}")
    return metrics


# --------------------------------------------------------------------------- #
# 3. Preprocessing
# --------------------------------------------------------------------------- #
def build_preprocessor(X: pd.DataFrame, scale: bool = True) -> ColumnTransformer:
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()

    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))

    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )


# --------------------------------------------------------------------------- #
# 4. Model comparison
# --------------------------------------------------------------------------- #
def compare_classifiers(X_train, y_train, X_test, y_test, preprocessor_factory):
    models = {
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "SVC": SVC(kernel="rbf", random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted = [], {}
    for name, model in models.items():
        pipe = Pipeline([("prep", preprocessor_factory()), ("model", model)])
        cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy").mean()
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append(
            {
                "model": name,
                "cv_accuracy": cv_acc,
                "test_accuracy": accuracy_score(y_test, pred),
                "test_f1": f1_score(y_test, pred),
            }
        )
        fitted[name] = pipe
    return pd.DataFrame(rows).sort_values("cv_accuracy", ascending=False), fitted


def compare_regressors(X_train, y_train, X_test, y_test, preprocessor_factory):
    models = {
        "LinearRegression": LinearRegression(),
        "SVR": SVR(kernel="rbf", C=10),
        "RandomForest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }
    cv = KFold(5, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted = [], {}
    for name, model in models.items():
        pipe = Pipeline([("prep", preprocessor_factory()), ("model", model)])
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2").mean()
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append(
            {
                "model": name,
                "cv_r2": cv_r2,
                "test_r2": r2_score(y_test, pred),
                "test_mae": mean_absolute_error(y_test, pred),
                "test_rmse": root_mean_squared_error(y_test, pred),
            }
        )
        fitted[name] = pipe
    return pd.DataFrame(rows).sort_values("cv_r2", ascending=False), fitted


# --------------------------------------------------------------------------- #
# 5. Explainability
# --------------------------------------------------------------------------- #
def explain_factors(pipe, X_test, y_test, scoring: str, top_n: int = 15) -> pd.DataFrame:
    """Permutation importance on the ORIGINAL columns (so one-hot dummies are
    not split across many bars, and results are easy to interpret)."""
    result = permutation_importance(
        pipe, X_test, y_test, scoring=scoring, n_repeats=15, random_state=RANDOM_STATE, n_jobs=-1
    )
    imp = (
        pd.DataFrame(
            {"feature": X_test.columns, "importance": result.importances_mean, "std": result.importances_std}
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    top = imp.head(top_n).iloc[::-1]
    plt.figure(figsize=(8, 6))
    plt.barh(top["feature"], top["importance"], xerr=top["std"], color="#3b6ea5")
    plt.xlabel(f"Drop in {scoring} when feature is shuffled")
    plt.title("Key factors influencing academic performance")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
    plt.close()
    return imp


def plot_confusion(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Fail", "Pass"])
    ax.set_yticks([0, 1], ["Fail", "Pass"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center", color="black")
    ax.set_title("Confusion matrix (best classifier)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 6. Main
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="Student performance prediction")
    parser.add_argument("--data", default=None, help="Path to CSV (omit for synthetic demo data)")
    parser.add_argument("--sep", default=",", help='CSV separator (UCI files use ";")')
    parser.add_argument(
        "--drop-grades",
        action="store_true",
        help="Drop G1/G2 so the model predicts from background/behaviour only (no leakage).",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)
    df = load_data(args.data, args.sep)

    # --- targets -------------------------------------------------------------
    y_reg = df[TARGET].astype(float)
    y_clf = (y_reg >= PASS_MARK).astype(int)  # 1 = pass, 0 = fail
    X = df.drop(columns=[TARGET])
    if args.drop_grades:
        X = X.drop(columns=[c for c in ("G1", "G2") if c in X.columns])
        print("[info] G1/G2 dropped: predicting without prior period grades.")

    # --- data quality --------------------------------------------------------
    prep_demo = build_preprocessor(X)
    report_data_quality(X, prep_demo.fit_transform(X))

    # --- split ---------------------------------------------------------------
    X_tr, X_te, yc_tr, yc_te, yr_tr, yr_te = train_test_split(
        X, y_clf, y_reg, test_size=0.2, random_state=RANDOM_STATE, stratify=y_clf
    )
    factory = lambda: build_preprocessor(X)

    # --- classification ------------------------------------------------------
    print("\n=== Classification (pass / fail) ===")
    clf_results, clf_models = compare_classifiers(X_tr, yc_tr, X_te, yc_te, factory)
    print(clf_results.round(4).to_string(index=False))
    best_clf_name = clf_results.iloc[0]["model"]
    best_clf = clf_models[best_clf_name]
    pred = best_clf.predict(X_te)
    print(f"\nBest classifier: {best_clf_name}")
    print(classification_report(yc_te, pred, target_names=["Fail", "Pass"]))
    plot_confusion(yc_te, pred)

    # --- regression ----------------------------------------------------------
    print("=== Regression (final grade 0-20) ===")
    reg_results, reg_models = compare_regressors(X_tr, yr_tr, X_te, yr_te, factory)
    print(reg_results.round(4).to_string(index=False))
    best_reg_name = reg_results.iloc[0]["model"]
    best_reg = reg_models[best_reg_name]
    print(f"\nBest regressor: {best_reg_name}")

    # --- which approach is better? ------------------------------------------
    print(
        "\n[takeaway] Classification answers 'will the student pass?' (use for early-warning flags);\n"
        "           regression predicts the actual grade (use for targeted support & ranking)."
    )

    # --- explainability ------------------------------------------------------
    imp = explain_factors(best_clf, X_te, yc_te, scoring="accuracy")
    print("\n=== Top factors influencing performance ===")
    print(imp.head(10).round(4).to_string(index=False))
    imp.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    # --- persist -------------------------------------------------------------
    joblib.dump(best_clf, OUTPUT_DIR / "best_classifier.joblib")
    joblib.dump(best_reg, OUTPUT_DIR / "best_regressor.joblib")
    clf_results.to_csv(OUTPUT_DIR / "classification_results.csv", index=False)
    reg_results.to_csv(OUTPUT_DIR / "regression_results.csv", index=False)
    summary = {
        "best_classifier": best_clf_name,
        "test_accuracy": float(accuracy_score(yc_te, pred)),
        "best_regressor": best_reg_name,
        "test_r2": float(r2_score(yr_te, best_reg.predict(X_te))),
        "dropped_grades": args.drop_grades,
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[done] Models, metrics and plots saved to ./{OUTPUT_DIR}/")
    print(f"[done] Final test accuracy: {summary['test_accuracy']:.2%}")


# --------------------------------------------------------------------------- #
# Inference helper (for deployment)
# --------------------------------------------------------------------------- #
def predict_new(records: pd.DataFrame, model_path: str = "outputs/best_classifier.joblib") -> pd.DataFrame:
    """Load the saved pipeline and predict pass/fail for new student records.
    The pipeline handles imputation and encoding itself."""
    model = joblib.load(model_path)
    out = records.copy()
    if hasattr(model, "predict_proba"):
        out["pass_probability"] = model.predict_proba(records)[:, 1]
    out["prediction"] = np.where(model.predict(records) == 1, "Pass", "Fail")
    return out


if __name__ == "__main__":
    main()
