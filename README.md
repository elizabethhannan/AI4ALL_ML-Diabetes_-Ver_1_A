# GE-79 Cognitive-Status Classification — Diabetes and Cerebrovascular Biomarkers

A supervised machine-learning study that classifies cognitive status in older adults with type-2 diabetes from routinely collected diabetes and cerebrovascular biomarkers. The work implements a leakage-safe scikit-learn pipeline, stability-based feature selection, stratified cross-validation, and imbalance-aware evaluation to benchmark three classifiers under realistic small-cohort constraints — completed within the AI4ALL Ignite accelerator.

## Problem Statement

Cognitive impairment in older adults with type-2 diabetes is frequently underdiagnosed, despite these patients undergoing routine monitoring of glycemic, hemodynamic, and cerebrovascular markers. Establishing whether such biomarkers carry a discriminative signal for cognitive status would provide a low-cost screening signal to inform earlier clinical follow-up. The methodological challenge is class imbalance: in representative clinical cohorts the impaired class is the minority, so a classifier can attain high aggregate accuracy while failing to identify the at-risk population it is intended to detect. This project addresses that failure mode explicitly by optimizing and evaluating for minority-class detection rather than headline accuracy.

## Key Results

1. Curated a 75-patient cohort from the PhysioNet CDED (GE-79) dataset, reducing 46 raw fields to a locked 14-biomarker representation spanning glycemic, cardiovascular, inflammatory, cerebrovascular, and anthropometric domains. Models add a `diabetes_duration` missingness flag when that biomarker is selected.
2. Performed model-driven feature selection: Random Forest impurity-based importances were averaged across 20 random seeds to obtain a stable ranking, augmented with a set of literature-grounded anchor features to preserve clinically established predictors.
3. Trained and evaluated the active classifiers on an identical feature set under 5-fold stratified cross-validation, with Model 2 retained as a placeholder guide:
   * **Model 1 — Logistic Regression** (linear baseline): accuracy 0.547, macro-F1 0.508, impaired-class recall 0.50 (10 of 20 impaired cases detected)
   * **Model 2 — Decision Tree**: placeholder/student build guide; Models 1 and 3 do not depend on it
   * **Model 3 — Random Forest** (400-estimator ensemble): accuracy 0.747, macro-F1 0.594, impaired-class recall 0.25 (5 of 20 impaired cases detected)
4. Quantified the imbalance-accuracy trade-off: the Random Forest performed near the majority-class baseline accuracy (0.733) while recovering only 25% of impaired cases, whereas Logistic Regression sacrificed aggregate accuracy to achieve higher minority recall — empirical evidence that aggregate accuracy is an inadequate selection criterion on imbalanced clinical data.
5. Identified the dominant predictive signal as glycemic and cerebrovascular: glucose, fasting glucose, global cerebral vasoreactivity, and daytime systolic blood pressure ranked as the top four features across models, consistent with the study hypothesis.

## Methodologies

Data ingestion and preprocessing were implemented in Python with pandas. The prediction target is a binary label derived from MMSE score (0 = No Impairment, MMSE ≥ 28; 1 = Impaired, MMSE 25–27). All estimators are encapsulated in a single scikit-learn `Pipeline` (median imputation → standardization → classifier) and assessed via 5-fold stratified cross-validation, ensuring that imputation and scaling parameters are fit exclusively on training partitions and that no information from held-out folds influences preprocessing. Stratification preserves the approximate 73/27 class ratio across folds, and `class_weight='balanced'` is applied to all classifiers to counteract the prior imbalance. Feature importances were aggregated over 20 seeds to mitigate variance inherent to the small sample. Given the unreliability of accuracy under imbalance, macro-averaged F1 and minority-class recall are designated the primary evaluation metrics. The `diabetes_duration` feature (≈45% missing) is retained via median imputation accompanied by an explicit missingness indicator rather than listwise deletion, preserving sample size while flagging the imputation to downstream models.

## Data Sources

* **Primary modeling dataset — GE-79 (PhysioNet CDED 1.0.1):** [https://physionet.org/content/cded/1.0.1/](https://physionet.org/content/cded/1.0.1/)
* **Supporting reference dataset — GE-75 (Cerebral Perfusion in Diabetes 1.0.1):** [https://physionet.org/content/cerebral-perfusion-diabetes/1.0.1/](https://physionet.org/content/cerebral-perfusion-diabetes/1.0.1/) — retained as an independent raw reference for prospective external validation; excluded from the GE-79 modeling pipeline.

## Technologies Used

* Python
* pandas
* NumPy
* scikit-learn (Pipeline, SimpleImputer, StandardScaler, StratifiedKFold, LogisticRegression, DecisionTreeClassifier, RandomForestClassifier)
* Matplotlib
* Streamlit
* PyCharm
* Git / GitHub

## Authors

Developed by Group 6C as part of AI4ALL Ignite 2026:

* Elizabeth Hannan — Models 1 & 3, integration ([GitHub: elizabethhannan](https://github.com/elizabethhannan))
* Kodi
* Agastyya
* Cindy
* Clare
* Anh
* Wisdom

> Contributors: append your preferred contact email and GitHub profile beside your name prior to submission; all team members must be listed in the README per program requirements.

**Repository:** [https://github.com/elizabethhannan/ai4all-Group6C](https://github.com/elizabethhannan/ai4all-Group6C)

---

*[Ver.1A 6_27_26 EH]*
