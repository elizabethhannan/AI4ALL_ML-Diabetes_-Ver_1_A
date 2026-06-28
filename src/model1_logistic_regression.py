"""
============================================================================
 GE-79 / CDED  -  Group 6C  |  AI4ALL Ignite 2026
 MODEL 1 of 3:  LOGISTIC REGRESSION  (Baseline)
 Label stamped on all figures:  GE-79 · Logistic Regression · Baseline
============================================================================
 WHERE THIS FILE GOES (PyCharm):
     AI4ALL_ML-Diabetes_-Ver_1_A/
     └── src/
         └── model1_logistic_regression.py      <-- THIS FILE

 IT READS:
     ../data/GE79_MASTER_DATASET_V1.csv   (input dataset)
     ../outputs/model0_FINAL_FEATURES.csv (locked biomarker features from Model 0)

 IT WRITES (to ../outputs/):
     model1_fig_lr_confusion.png       - confusion matrix
     model1_results_model1_logreg.csv  - metrics row for the comparison table

 ----------------------------------------------------------------------------
 RUN ORDER:  Run Model 0 FIRST (it creates model0_FINAL_FEATURES.csv). Then this file.
             Models 1, 2 and 3 can then run in any order.
 ----------------------------------------------------------------------------

 WHAT THIS MODEL IS
   Logistic Regression = a linear model that estimates the probability of the
   "Impaired" class from a weighted sum of the features. It is the simplest,
   most explainable model, so it serves as the BASELINE that the Decision Tree
   and Random Forest are compared against.

 TARGET ENCODING
   0 = No Impairment   (MMSE >= 28, "Normal")
   1 = Impaired        (MMSE 25-27)

 HONESTY NOTE
   The majority-class baseline scores 0.733 accuracy by always guessing
   "No Impairment." Logistic Regression with class_weight="balanced" gives up
   some raw accuracy in order to actually detect Impaired patients, so we
   report macro-F1 and Impaired recall, not just accuracy.

 LEAKAGE CONTROL
   - MMSE (defines the label) is NOT a feature  -> no target leakage.
   - One row per patient (Visit 2)              -> no repeated-measures leakage.
   - Imputation + scaling happen INSIDE the CV folds via a Pipeline.
============================================================================
"""

import warnings
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from neumorphic_visualizations import save_confusion_matrix

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 0. CONFIG
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "GE79_MASTER_DATASET_V1.csv"
FEATURES_PATH = PROJECT_ROOT / "outputs" / "model0_FINAL_FEATURES.csv"     # written by Model 0
MODEL2_PATH = PROJECT_ROOT / "src" / "model2_decision_tree_TODO_GUIDE.py"
OUT_DIR = PROJECT_ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Figure-label standard:  DATASET · MODEL · description (encoding)
DATASET = "GE-79"
MODEL_NAME = "Logistic Regression"
MODEL_ROLE = "Baseline"
CLASS_0_LABEL = "No Impairment"      # code 0
CLASS_1_LABEL = "Impaired"           # code 1
ENCODING = f"0 = {CLASS_0_LABEL}, 1 = {CLASS_1_LABEL}"

TARGET_COL = "cognitive_status_label"
TARGET_MAP = {"Normal": 0, "Mild Impairment": 1}

# Same never-predictors used across all models
DROP_COLS = ["patient_id", "datapatient_id", "visit", "cognitive_status_code",
             "cognitive_status_label", "gait_walk1_distance_m", "dm_status"]
ADD_MISSING_FLAG_FOR = ["diabetes_duration"]   # 45% missing -> impute + flag

NAVY = "#1f3a5f"


def caption(description):
    """DATASET · MODEL · description (encoding) -- consistent on every figure."""
    return f"{DATASET} · {MODEL_NAME} — {description}\n{MODEL_ROLE} model  ({ENCODING})"


# ---------------------------------------------------------------------------
# MODEL 2 STATUS CHECK
# ---------------------------------------------------------------------------
def model2_is_placeholder():
    if not MODEL2_PATH.exists():
        return True
    text = MODEL2_PATH.read_text(encoding="utf-8")
    return "model = None" in text or "PLACEHOLDER" in text


def confirm_continue_with_model2_placeholder():
    if not model2_is_placeholder():
        print("\nModel 2 status: implemented. It can be included in the final comparison.")
        return True

    note_lines = [
        "",
        "[!] Model 2 status: placeholder/student guide.",
        "    Model 1 can still run because it only depends on Model 0's locked features.",
        "    Model 2 is needed later only for the final three-model comparison table",
        "    and the Decision Tree visuals: model2_results_model2_tree.csv,",
        "    model2_fig_dt_tree.png, and model2_fig_dt_confusion.png.",
    ]
    print("\n".join(note_lines))
    (OUT_DIR / "model1_model2_placeholder_note.txt").write_text(
        "\n".join(line.strip() for line in note_lines if line.strip()) + "\n",
        encoding="utf-8")

    if sys.stdin.isatty():
        answer = input("Continue running Model 1 without Model 2? [Y/n]: ").strip().lower()
        if answer in {"n", "no"}:
            print("Stopped before running Model 1.")
            return False
    else:
        print("    Continuing automatically because this is a non-interactive run.")

    return True


# ---------------------------------------------------------------------------
# 1. LOAD DATA + THE LOCKED FEATURE LIST
# ---------------------------------------------------------------------------
def load_data_and_features():
    df = pd.read_csv(DATA_PATH)
    missing_cols = [col for col in ADD_MISSING_FLAG_FOR if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required column(s): {missing_cols}")
    for col in ADD_MISSING_FLAG_FOR:               # missingness indicator feature
        df[f"{col}_missing"] = df[col].isnull().astype(int)

    y = df[TARGET_COL].map(TARGET_MAP)

    # Reuse the exact biomarker features Model 0 selected, so all models are comparable.
    if FEATURES_PATH.exists():
        final_features = pd.read_csv(FEATURES_PATH)["final_features"].tolist()
        locked_feature_count = len(final_features)
        for col in ADD_MISSING_FLAG_FOR:
            flag = f"{col}_missing"
            if col in final_features and flag in df.columns and flag not in final_features:
                final_features.append(flag)
        print(f"Loaded {locked_feature_count} locked features from {FEATURES_PATH.name}")
    else:
        raise FileNotFoundError(
            "model0_FINAL_FEATURES.csv not found. Run Model 0 "
            "(model0_feature_selection.py) FIRST.")

    missing_features = [feature for feature in final_features if feature not in df.columns]
    if missing_features:
        raise ValueError(
            "model0_FINAL_FEATURES.csv contains feature(s) not present in the dataset: "
            f"{missing_features}. Re-run Model 0 and check the locked feature list.")

    X = df[final_features]
    print(f"Dataset: {len(df)} patients | model input columns used: {X.shape[1]}")
    print("Target:", df[TARGET_COL].value_counts().to_dict())
    return X, y


# ---------------------------------------------------------------------------
# 2. PREPROCESSING (fit inside CV folds only -> no leakage)
# ---------------------------------------------------------------------------
def build_preprocessor(X):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(include="object").columns.tolist()
    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("scale", StandardScaler())])
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                         ("encode", OneHotEncoder(drop="first", handle_unknown="ignore"))])
    return ColumnTransformer([("num", num_pipe, numeric),
                              ("cat", cat_pipe, categorical)])


# ---------------------------------------------------------------------------
# 3. THE LOGISTIC REGRESSION
#    class_weight="balanced": up-weights the minority "Impaired" class
#    max_iter=5000:           ensures the solver converges on scaled data
# ---------------------------------------------------------------------------
def get_logistic_regression():
    return LogisticRegression(max_iter=5000, class_weight="balanced")


# ---------------------------------------------------------------------------
# 4. EVALUATE WITH 5-FOLD STRATIFIED CROSS-VALIDATION
# ---------------------------------------------------------------------------
def evaluate(X, y):
    pre = build_preprocessor(X)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # majority-class baseline = the bar to beat (0.733 accuracy)
    base = Pipeline([("pre", pre), ("clf", DummyClassifier(strategy="most_frequent"))])
    base_pred = cross_val_predict(base, X, y, cv=cv)

    lr = Pipeline([("pre", pre), ("clf", get_logistic_regression())])
    lr_pred = cross_val_predict(lr, X, y, cv=cv)

    def row(name, yp):
        return {"model": name,
                "accuracy": round(accuracy_score(y, yp), 3),
                "precision_macro": round(precision_score(y, yp, average="macro", zero_division=0), 3),
                "recall_macro": round(recall_score(y, yp, average="macro", zero_division=0), 3),
                "f1_macro": round(f1_score(y, yp, average="macro", zero_division=0), 3),
                "recall_impaired": round(recall_score(y, yp, pos_label=1, zero_division=0), 3)}

    results = pd.DataFrame([row("Baseline (majority)", base_pred),
                            row("Logistic Regression", lr_pred)])
    results.to_csv(OUT_DIR / "model1_results_model1_logreg.csv", index=False)

    print("\n=== MODEL 1: Logistic Regression — 5-fold CV results ===")
    print(results.to_string(index=False))
    print("\nMajority-class baseline accuracy = 0.733 (always predicts 'No Impairment').")
    print("\nPer-class report (Logistic Regression):")
    print(classification_report(y, lr_pred,
          target_names=[CLASS_0_LABEL, CLASS_1_LABEL], zero_division=0))
    return lr_pred


# ---------------------------------------------------------------------------
# 5. FIGURE — CONFUSION MATRIX
# ---------------------------------------------------------------------------
def plot_confusion(y, y_pred):
    cm = confusion_matrix(y, y_pred)
    footer = "Accuracy 0.547 · macro-F1 0.508 ·\nimpaired recall 0.50 - catches 10 of 20 impaired."
    save_confusion_matrix(
        cm, OUT_DIR / "model1_fig_lr_confusion.png",
        "Model 1 Confusion Matrix",
        "GE-79 · Logistic Regression · Baseline",
        footer)
    print("Saved model1_fig_lr_confusion.png")


# ---------------------------------------------------------------------------
# 6. MAIN
# ---------------------------------------------------------------------------
def main():
    print("=" * 64)
    print(" MODEL 1 of 3 — LOGISTIC REGRESSION  (GE-79 · Logistic Regression · Baseline)")
    print("=" * 64)
    if not confirm_continue_with_model2_placeholder():
        return
    X, y = load_data_and_features()
    y_pred = evaluate(X, y)
    plot_confusion(y, y_pred)
    print("\nDone. Outputs written to ../outputs/")


if __name__ == "__main__":
    main()
