# Hospital Cost & Outcome Dashboard

> Visual analytics and predictive modeling on real federal CMS healthcare data - joining three government datasets to find which hospitals readmit more Medicare patients than expected, and what cost and patient-mix factors go with it.

**Stack:** Python · pandas · scikit-learn · XGBoost · Matplotlib/Seaborn · Plotly Dash
**Domain:** Healthcare · Big Data · Predictive modeling · Visual analytics

![Dashboard](images/dashboard.png)

---

## Problem
Hospital readmissions are a major cost and quality signal, and CMS cuts payments to hospitals that readmit more patients than expected. CMS measures this with the **Excess Readmission Ratio (ERR)**: a hospital's predicted 30-day readmission rate divided by the rate expected for an average hospital treating the same patients. ERR > 1 means more readmissions than expected.

**Question:** can cost, utilization, patient-mix and hospital characteristics flag hospitals with ERR > 1?

## Data
Three public **CMS** datasets joined into one table of **2,842 acute care hospitals**:
- **HRRP** (Hospital Readmissions Reduction Program): ERR for 6 conditions, July 2020 - June 2023
- **Medicare Inpatient Hospitals by Provider (2023)**: discharges, payments, charges, patient demographics and chronic conditions
- **Hospital General Information**: ownership, emergency services, star rating, mortality and safety measure counts

Joined on the **6-digit CMS Certification Number (CCN)**, zero-padded to make the key consistent across sources. HRRP was averaged to one row per hospital.

## Finding and fixing target leakage
The first version of this project predicted ERR directly and reported R² of about 0.72 (linear regression) and 0.89 (random forest). Its features included the **Predicted** and **Expected Readmission Rates** - but by CMS's definition, ERR = Predicted / Expected. The model was rebuilding a division, not learning anything about hospitals.

| Features | Linear regression R² | Random forest R² |
|---|---|---|
| Cost ratios + Predicted/Expected rates (original) | 0.726 | 0.886 |
| Cost ratios only | 0.023 | -0.124 |

ERR correlates 0.97 with Predicted/Expected. Once those two columns are removed, cost ratios alone explain essentially none of the variation.

## Approach
- **Target:** binary - does the hospital readmit more than expected (ERR > 1)? The classes are balanced (49.6% above).
- **Features (no readmission data):** Medicare payment and charges per discharge, cost ratios, volume, length of stay, patient age, risk score, dual-eligible and demographic shares, chronic-condition rates, rurality, ownership, state, emergency services, and mortality and safety measure counts.
- **Kept out of the main model:** anything built from readmissions. Discharges per patient (an unadjusted repeat-admission signal) and the CMS star rating (partly built from readmission measures) are tested separately.
- **Validation:** stratified 80/20 split first. All imputation, scaling and encoding run inside scikit-learn Pipelines fit on training data only. Models are selected with 5-fold stratified CV on the training set, and the test set is used once.
- **Models:** logistic regression, random forest, histogram gradient boosting and XGBoost, compared against a majority-class baseline.
- **Interpretation:** permutation importance on the test set.

## Results
| Model (main feature set) | CV ROC-AUC | CV accuracy |
|---|---|---|
| **Random forest** | **0.699** | 0.641 |
| Logistic regression | 0.696 | 0.643 |
| XGBoost | 0.693 | 0.641 |
| Gradient boosting | 0.681 | 0.630 |
| Majority baseline | 0.500 | 0.504 |

**Held-out test set (random forest):** ROC-AUC **0.701**, PR-AUC 0.701 (baseline 0.496), accuracy **63.6%** vs 50.4% for always guessing the majority class.

![ROC curve and confusion matrix](images/model_evaluation.png)

- **There is a real but moderate signal.** What a hospital spends and who it treats only partly explains whether it readmits more than expected. That makes sense, because CMS's expected rate already adjusts for patient risk.
- **Sicker patient populations still matter.** The strongest features are the shares of Medicare patients with diabetes, stroke and dementia, the average patient risk score, and length of stay. All are higher at hospitals with ERR > 1, even after CMS's risk adjustment.
- **Borderline features add a little.** Adding discharges per patient raises CV ROC-AUC to 0.715, and adding the star rating raises it to 0.753. Both are partly derived from readmissions, so they are reported but not used.

![Feature importance](images/feature_importance.png)

## Dashboard
`project-code/app.py` is a Plotly Dash app on the real hospital data:
- Filters by state and ownership, with KPIs for hospital count, share above expected, median ERR and median Medicare payment per discharge
- A US map of the share of hospitals readmitting more than expected, by state
- A cost vs outcome scatter plot (Medicare payment per discharge vs ERR)
- **Hospital report card:** search any hospital and compare its ERR, the model's probability of ERR > 1, star rating, payments, cost ratios, length of stay and patient mix with the median hospital in its state

The model probabilities in the dashboard are out-of-fold predictions, so no hospital is scored by a model that was trained on it.

## How to run
```bash
git clone https://github.com/rmansi/hospital-cms-dashboard.git
cd hospital-cms-dashboard
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 1. Re-run the analysis (writes data/processed_data.csv, project-code/best_model.pkl and the charts in images/)
cd project-code
jupyter nbconvert --to notebook --execute --inplace main_notebook.ipynb   # or open it in Jupyter / VS Code
cd ..

# 2. Start the dashboard, then open http://127.0.0.1:8050
python project-code/app.py
```
`data/processed_data.csv` is committed, so the dashboard runs without re-running the notebook. `best_model.pkl` is not committed (16 MB); the notebook recreates it.

## Project structure
```
├── data/
│   ├── Hospital_Readmissions_Reduction_Program_Hospital.csv
│   ├── Hospital_General_Information.csv
│   ├── Medicare_IP_Hospitals_by_Provider_2023.csv
│   └── processed_data.csv          # hospital-level table used by the dashboard
├── images/                         # dashboard screenshot and model charts
├── project-code/
│   ├── main_notebook.ipynb         # join, EDA, leakage check, modeling
│   └── app.py                      # Dash dashboard
└── requirements.txt
```

## My role
Team of 3 (IMSE 586 Big Data Analytics & Visualization). Contributed to data ingestion/merging, feature engineering, modeling, and the dashboard.
