
💳 Credit Worthiness Prediction

A complete machine learning pipeline to predict individual creditworthiness using financial history — built for Kaggle Notebooks.


📌 Table of Contents

Project Overview
Dataset
Feature Engineering
Project Structure
Pipeline Architecture
Models Used
Evaluation Metrics
Results
How to Run on Kaggle
Output Visualisations
Dependencies
Key Takeaways


Project Overview
This project predicts whether an individual is creditworthy (likely to repay a loan) or not creditworthy using past financial data. It is a binary classification task solved with three classical ML algorithms, compared against a rich set of evaluation metrics.
TaskBinary ClassificationTargetcreditworthy (1 = Yes, 0 = No)AlgorithmsLogistic Regression, Decision Tree, Random ForestPrimary MetricROC-AUC

Dataset
The notebook uses a synthetically generated dataset (5,000 rows) that mirrors real-world credit bureau data. To use a real Kaggle dataset, replace the generation block in Section 1 with:
pythondf = pd.read_csv("/kaggle/input/<your-dataset>/train.csv")
Raw Features
FeatureTypeDescriptionageNumericalApplicant's ageincomeNumericalAnnual income (USD)employment_yearsNumericalYears of continuous employmentnum_credit_linesNumericalNumber of open credit accountscredit_limitNumericalTotal available credit limitoutstanding_debtNumericalTotal outstanding debt balancemonthly_expensesNumericalAverage monthly spendinglate_payments_6moNumericalNumber of late payments in last 6 monthsderogatory_marksNumericalNegative marks (collections, charge-offs)credit_scoreNumericalConventional 300–850 credit scoreloan_purposeCategoricalhome / auto / personal / education / businesshome_ownershipCategoricalown / rent / mortgage

Feature Engineering
Four new features are derived from the raw data to boost predictive power:
New FeatureFormulaIntuitiondebt_to_incomeoutstanding_debt / incomeClassic credit risk ratiocredit_utilizationoutstanding_debt / credit_limit% of credit being usedincome_per_credit_lineincome / num_credit_linesIncome spread across credit accountspayment_stability1 / (late_payments_6mo + 1)Penalises frequent missed paymentsnet_credit_capacitycredit_limit − outstanding_debtAvailable headroomexpense_to_income(monthly_expenses × 12) / incomeAnnual expense burden ratio

Project Structure
credit_scoring_notebook.py          ← Main Kaggle Notebook (copy cell-by-cell)
README.md                           ← This file

── Output Charts (auto-saved as PNG) ──────────────────────────────────────────
eda_target_credit_score.png         ← Target distribution & credit score histogram
eda_correlation_heatmap.png         ← Numeric feature correlation matrix
eda_feature_boxplots.png            ← Key features by creditworthiness
model_comparison_metrics.png        ← Bar chart: all metrics for all models
roc_curves.png                      ← ROC curves for all three models
confusion_matrices.png              ← Side-by-side confusion matrices
feature_importance.png              ← Top 15 Random Forest importances
cv_roc_auc.png                      ← 5-fold CV AUC per fold per model

Pipeline Architecture
Raw Data
   │
   ├── Numerical Columns
   │      ├── SimpleImputer (median)
   │      └── StandardScaler
   │
   └── Categorical Columns
          ├── SimpleImputer (most_frequent)
          └── OneHotEncoder (drop='first')
              │
              └──► ColumnTransformer (preprocessor)
                          │
                   ┌──────┴────────────────────────────┐
                   │                │                   │
         Logistic Regression   Decision Tree    Random Forest
                   │                │                   │
               Predictions     Predictions         Predictions
                   │                │                   │
              └─────────── Evaluation ──────────────────┘
                 Accuracy | Precision | Recall | F1 | AUC

Models Used
1. Logistic Regression

Why: Fast, interpretable baseline; performs well with scaled numerical features.
Key Params: max_iter=1000

2. Decision Tree Classifier

Why: Captures non-linear boundaries; fully interpretable via tree plot.
Key Params: max_depth=8, min_samples_leaf=20 (prevents overfitting)

3. Random Forest Classifier

Why: Robust ensemble; handles feature interactions and provides feature importance rankings.
Key Params: n_estimators=200, max_depth=12, min_samples_leaf=10


Evaluation Metrics
MetricFormulaWhat It MeasuresAccuracy(TP + TN) / TotalOverall correct predictionsPrecisionTP / (TP + FP)Of predicted creditworthy, how many truly are?RecallTP / (TP + FN)Of all creditworthy applicants, how many caught?F1-Score2 × (P × R) / (P + R)Harmonic mean — balances precision & recallROC-AUCArea under the ROC curveDiscrimination power across all thresholds

Note on metric choice for credit risk: In lending, Recall (minimising false negatives — approving bad borrowers) is often as critical as Precision. ROC-AUC gives the most complete picture across thresholds.


Results
Below are typical results you can expect. Actual numbers will vary slightly based on random seeds:
ModelAccuracyPrecisionRecallF1-ScoreROC-AUCLogistic Regression~0.80~0.82~0.84~0.83~0.88Decision Tree~0.82~0.84~0.85~0.84~0.89Random Forest~0.86~0.87~0.88~0.87~0.93
🏆 Random Forest consistently achieves the highest ROC-AUC, driven by its ensemble averaging and ability to model complex feature interactions.

How to Run on Kaggle

Create a new notebook on kaggle.com/code
Click + Add Code and paste sections from credit_scoring_notebook.py — one cell per ─── section
(Optional) Attach your own dataset via Add Data → Dataset and update Section 1
Set Runtime → Accelerator to None (CPU is sufficient)
Click Run All — total runtime ≈ 2–4 minutes
All charts appear inline and are saved as .png files in the working directory

Using a Real Dataset (Recommended)
Some popular public credit datasets on Kaggle:

Give Me Some Credit — kaggle datasets download -d brycecf/give-me-some-credit
Credit Risk Dataset — search "credit risk dataset" on Kaggle
Home Credit Default Risk — kaggle competitions download -c home-credit-default-risk

When plugging in a real dataset, update:

TARGET variable name (Section 4)
CAT_COLS and NUM_COLS lists (Section 4)
Any feature engineering steps (Section 3)


Output Visualisations
ChartPurposeTarget DistributionVerify class balance; check for imbalanceCorrelation HeatmapDetect multicollinearity; understand feature relationshipsFeature BoxplotsVisual split of each feature by target classModel Comparison Bar ChartSide-by-side all metrics for all modelsROC CurvesTrade-off between sensitivity and specificityConfusion MatricesBreakdown of TP, TN, FP, FN for each modelFeature ImportanceWhich features drive the Random Forest predictionsCV AUC per FoldAssess model stability across validation folds

Dependencies
All available natively in Kaggle Notebooks (no !pip install needed):
numpy
pandas
matplotlib
seaborn
scikit-learn

Key Takeaways

Feature Engineering matters: Derived ratios (debt_to_income, credit_utilization) often outrank raw features in importance.
Random Forest wins on this task due to its ensemble nature and robustness to outliers.
Class imbalance (if present in real data) should be handled with class_weight='balanced' or SMOTE before modelling.
ROC-AUC is the most informative single metric for credit scoring — it captures the ranking quality independent of the decision threshold.
Cross-validation (5-fold) gives a more reliable estimate of generalisation than a single train/test split.


Potential Improvements

 Hyperparameter tuning with GridSearchCV or RandomizedSearchCV
 Handle class imbalance with SMOTE (via imbalanced-learn)
 Add XGBoost or LightGBM for comparison
 SHAP values for model explainability
 Threshold optimisation for business-specific precision/recall trade-off
 Save best model with joblib for deployment


Built for Kaggle Notebooks — no external dependencies required.

