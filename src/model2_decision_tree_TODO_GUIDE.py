"""
============================================================================
 GE-79 / CDED  -  Group 6C  |  AI4ALL Ignite 2026
 MODEL 2 of 3:  DECISION TREE  (Interpretable)
 *** STUDENT BUILD GUIDE — fill in the TODO blocks, keep everything else ***
 Label to stamp on all figures:  GE-79 · Decision Tree · Interpretable
============================================================================
 HOW TO USE THIS FILE
   This is a guided template. Every section the other models use is already
   named and explained below. Blocks marked DONE are written for you — do not
   change them. Blocks marked  # TODO  are yours to complete. Coding clues are
   given for each. When all TODOs are filled, this file will run just like
   Model 1 and Model 3 and plug into the Phase-8 comparison automatically.

 WHERE THIS FILE GOES (PyCharm):
     AI4ALL_ML-Diabetes_-Ver_1_A/
     └── src/
         └── Model2_decision_tree.py      <-- THIS FILE

 IT MUST READ:
     ../data/GE79_MASTER_DATASET_V1.csv   (input dataset)
     ../outputs/model0_FINAL_FEATURES.csv (locked biomarker features from Model 0)

 IT MUST WRITE (to ../outputs/):
     model2_fig_dt_tree.png            - the decision-tree diagram (headline visual)
     model2_fig_dt_confusion.png       - confusion matrix
     model2_results_model2_tree.csv    - metrics row for the Phase-8 comparison table

 ----------------------------------------------------------------------------
 RUN ORDER:  Run Model 0 FIRST (it creates model0_FINAL_FEATURES.csv). Then this file.
 ----------------------------------------------------------------------------

 ============================  THE CONTRACT  ===============================
 These rules keep all three models comparable. DO NOT change them:
   * Use the SAME locked features from model0_FINAL_FEATURES.csv. Do NOT re-select.
   * Model:  DecisionTreeClassifier(max_depth=4, min_samples_leaf=5,
                                     class_weight="balanced", random_state=42)
   * Evaluate with 5-fold STRATIFIED cross-validation.
   * Target encoding:  0 = No Impairment,  1 = Impaired.
   * model2_results_model2_tree.csv MUST have these EXACT columns, in this order:
       model, accuracy, precision_macro, recall_macro, f1_macro, recall_impaired
   * Figure titles MUST follow:  GE-79 · Decision Tree · <description> (encoding)
 ==========================================================================

 ===========================  REQUIREMENTS  ===============================
 Needed for this file (and the other models) to work:
   * Python 3.10+  with: pandas, numpy, scikit-learn, matplotlib
     (install once from the repo root:  pip install -r requirements.txt)
   * Model 0 must have been run already, so ../outputs/model0_FINAL_FEATURES.csv exists.
   * The data file must be at ../data/GE79_MASTER_DATASET_V1.csv.
   * This file can run from the repo root or from src/ because paths resolve
     from the script location.
 ==========================================================================
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# CLUE: you will need these scikit-learn pieces. The tree classes are imported
# for you; the metrics/CV helpers are already used in the DONE blocks below.
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree   # <-- you'll use both

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# SECTION 0. CONFIG   (DONE — do not change)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "GE79_MASTER_DATASET_V1.csv"
FEATURES_PATH = PROJECT_ROOT / "outputs" / "model0_FINAL_FEATURES.csv"
OUT_DIR = PROJECT_ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET = "GE-79"
MODEL_NAME = "Decision Tree"
MODEL_ROLE = "Interpretable"
CLASS_0_LABEL = "No Impairment"      # code 0
CLASS_1_LABEL = "Impaired"           # code 1
ENCODING = f"0 = {CLASS_0_LABEL}, 1 = {CLASS_1_LABEL}"

TARGET_COL = "cognitive_status_label"
TARGET_MAP = {"Normal": 0, "Mild Impairment": 1}
DROP_COLS = ["patient_id", "datapatient_id", "visit", "cognitive_status_code",
             "cognitive_status_label", "gait_walk1_distance_m", "dm_status"]
ADD_MISSING_FLAG_FOR = ["diabetes_duration"]

NAVY, TEAL = "#1f3a5f", "#2a9d8f"


def caption(description):
    """Standard figure title: DATASET · MODEL · description (encoding)."""
    return f"{DATASET} · {MODEL_NAME} — {description}\n{MODEL_ROLE} model  ({ENCODING})"


# ---------------------------------------------------------------------------
# SECTION 1. LOAD DATA + LOCKED FEATURE LIST   (DONE — do not change)
#   Reads the dataset, adds the diabetes_duration missing-flag, and pulls in
#   the exact features Model 0 saved, so all models use the same inputs.
# ---------------------------------------------------------------------------
def load_data_and_features():
    df = pd.read_csv(DATA_PATH)
    missing_cols = [col for col in ADD_MISSING_FLAG_FOR if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required column(s): {missing_cols}")
    for col in ADD_MISSING_FLAG_FOR:
        df[f"{col}_missing"] = df[col].isnull().astype(int)
    y = df[TARGET_COL].map(TARGET_MAP)

    if FEATURES_PATH.exists():
        final_features = pd.read_csv(FEATURES_PATH)["final_features"].tolist()
        locked_feature_count = len(final_features)
        for col in ADD_MISSING_FLAG_FOR:
            flag = f"{col}_missing"
            if col in final_features and flag in df.columns and flag not in final_features:
                final_features.append(flag)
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
    print(f"Loaded {len(df)} patients, {locked_feature_count} locked features")
    print(f"Model 2 input columns after missingness flags: {X.shape[1]}")
    return X, y


# ---------------------------------------------------------------------------
# SECTION 2. PREPROCESSOR   (DONE — do not change)
#   Median-impute + scale numeric; mode-impute + one-hot categorical.
#   Wrapped so it is fit INSIDE cross-validation folds only (no leakage).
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
# SECTION 3. BUILD THE DECISION TREE                                  # TODO 1
# ---------------------------------------------------------------------------
#   GOAL: return a DecisionTreeClassifier with EXACTLY the contract settings.
#   CLUE: the class is already imported (DecisionTreeClassifier).
#         Fill in these four arguments:
#             max_depth=4,
#             min_samples_leaf=5,
#             class_weight="balanced",
#             random_state=RANDOM_STATE
#   EXAMPLE SHAPE:
#       return DecisionTreeClassifier(max_depth=..., min_samples_leaf=...,
#                                     class_weight=..., random_state=...)
# ---------------------------------------------------------------------------
def get_decision_tree():
    # PLACEHOLDER: replace None with the DecisionTreeClassifier described above
    model = None
    return model


# ---------------------------------------------------------------------------
# SECTION 4. EVALUATE WITH 5-FOLD STRATIFIED CV                       # TODO 2
# ---------------------------------------------------------------------------
#   GOAL: cross-validate the tree and save the metrics row.
#   STEPS / CLUES:
#     a) pre  = build_preprocessor(X)                      # reuse Section 2
#     b) pipe = Pipeline([("pre", pre), ("clf", get_decision_tree())])
#     c) cv   = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
#     d) y_pred = cross_val_predict(pipe, X, y, cv=cv)     # out-of-fold preds
#     e) build a ONE-ROW DataFrame with EXACT contract columns:
#          {"model": "Decision Tree",
#           "accuracy":         round(accuracy_score(y, y_pred), 3),
#           "precision_macro":  round(precision_score(y, y_pred, average="macro", zero_division=0), 3),
#           "recall_macro":     round(recall_score(y, y_pred, average="macro", zero_division=0), 3),
#           "f1_macro":         round(f1_score(y, y_pred, average="macro", zero_division=0), 3),
#           "recall_impaired":  round(recall_score(y, y_pred, pos_label=1, zero_division=0), 3)}
#     f) save it:  pd.DataFrame([row]).to_csv(OUT_DIR / "model2_results_model2_tree.csv", index=False)
#     g) print the row, then  return y_pred   (the confusion matrix needs it)
# ---------------------------------------------------------------------------
def evaluate(X, y):
    # PLACEHOLDER: implement steps a-g above when Model 2 is ready.
    y_pred = None
    return y_pred


# ---------------------------------------------------------------------------
# SECTION 5. FIGURE A — DECISION-TREE DIAGRAM (headline visual)       # TODO 3
# ---------------------------------------------------------------------------
#   GOAL: fit the tree on all data and save the readable tree diagram.
#   STEPS / CLUES:
#     a) pre  = build_preprocessor(X)
#     b) pipe = Pipeline([("pre", pre), ("clf", get_decision_tree())])
#        pipe.fit(X, y)
#     c) fig, ax = plt.subplots(figsize=(17, 8.5))
#     d) plot_tree(                                  # already imported for you
#            pipe.named_steps["clf"],
#            feature_names=pipe.named_steps["pre"].get_feature_names_out(),
#            class_names=[f"0:{CLASS_0_LABEL}", f"1:{CLASS_1_LABEL}"],
#            filled=True, rounded=True, fontsize=8, ax=ax)
#     e) ax.set_title(caption("Full Diagram"), fontweight="bold", fontsize=13)
#     f) plt.tight_layout()
#        plt.savefig(OUT_DIR / "model2_fig_dt_tree.png", dpi=130)
#        plt.close()
#        print("Saved model2_fig_dt_tree.png")
# ---------------------------------------------------------------------------
def plot_tree_diagram(X, y):
    # PLACEHOLDER: implement steps a-f above when Model 2 is ready.
    pass


# ---------------------------------------------------------------------------
# SECTION 6. FIGURE B — CONFUSION MATRIX   (DONE — do not change)
#   Uses the y_pred returned by evaluate().
# ---------------------------------------------------------------------------
def plot_confusion(y, y_pred):
    cm = confusion_matrix(y, y_pred)
    fig, ax = plt.subplots(figsize=(5.4, 4.9))
    ax.imshow(cm, cmap="Blues")
    lab = [f"0 · {CLASS_0_LABEL}", f"1 · {CLASS_1_LABEL}"]
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(lab); ax.set_yticklabels(lab)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=18,
                    fontweight="bold", color="white" if cm[i, j] > cm.max() / 2 else NAVY)
    ax.set_xlabel("Predicted", fontweight="bold")
    ax.set_ylabel("Actual", fontweight="bold")
    ax.set_title(caption("Confusion Matrix"), fontweight="bold", fontsize=11)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "model2_fig_dt_confusion.png", dpi=150)
    plt.close()
    print("Saved model2_fig_dt_confusion.png")


# ---------------------------------------------------------------------------
# SECTION 7. MAIN   (DONE — wired up; works once TODOs 1-3 are filled in)
# ---------------------------------------------------------------------------
def main():
    print("=" * 64)
    print(" MODEL 2 of 3 — DECISION TREE  (GE-79 · Decision Tree · Interpretable)")
    print("=" * 64)
    X, y = load_data_and_features()

    y_pred = evaluate(X, y)                       # needs TODO 2
    if y_pred is None:
        print("\n[!] Model 2 is a placeholder right now.")
        print("    Models 1 and 3 do not depend on it; complete TODOs 1-3 when the tree is ready.")
        return

    plot_tree_diagram(X, y)                        # needs TODO 3
    plot_confusion(y, y_pred)

    print("\nPer-class report (Decision Tree):")
    print(classification_report(y, y_pred,
          target_names=[CLASS_0_LABEL, CLASS_1_LABEL], zero_division=0))
    print("\nDone. Outputs written to ../outputs/")


if __name__ == "__main__":
    main()


# ===========================================================================
#  HOW TO TEST YOUR WORK  (read this — it is how you know you're finished)
# ===========================================================================
#
#  STEP 1 — Make sure Model 0 ran first.
#     Check that ../outputs/model0_FINAL_FEATURES.csv exists. If not, run
#     model0_feature_selection.py once. Without it this file raises
#     FileNotFoundError on purpose.
#
#  STEP 2 — Run THIS file (PyCharm: right-click -> Run 'Model2_decision_tree').
#     * BEFORE you finish the TODOs, it prints:
#         "[!] evaluate() is not finished yet — complete TODO 2 (and TODO 1)."
#       That is expected — it means the scaffolding works and your code is next.
#     * AFTER the TODOs are done, it should print a results table and a
#       per-class report, and end with "Done. Outputs written to ../outputs/".
#
#  STEP 3 — Confirm the three output files appeared in ../outputs/:
#         model2_results_model2_tree.csv      (the metrics row)
#         model2_fig_dt_tree.png              (the tree diagram)
#         model2_fig_dt_confusion.png         (the confusion matrix)
#
#  STEP 4 — Check the results CSV has the EXACT contract columns:
#         model, accuracy, precision_macro, recall_macro, f1_macro, recall_impaired
#     Quick check in the PyCharm Python console:
#         import pandas as pd
#         print(pd.read_csv("../outputs/model2_results_model2_tree.csv"))
#
#  STEP 5 — Sanity-check the numbers (rough expectations on this dataset):
#         * accuracy roughly 0.60-0.75
#         * recall_impaired should be GREATER THAN 0 (the tree should catch at
#           least some Impaired patients — that is the whole point of using
#           class_weight="balanced"). If recall_impaired is 0, re-check TODO 1.
#
#  STEP 6 — Open model2_fig_dt_tree.png. You should see a readable tree no deeper than
#     4 levels, with leaves labeled "0:No Impairment" / "1:Impaired".
#     If the tree is huge/unreadable, your max_depth is wrong (must be 4).
#
#  STEP 7 — Commit to GitHub once it passes:
#         Git -> Commit (select your file + the 3 new outputs) -> Push.
# ===========================================================================
