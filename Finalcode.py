import pandas as pd
import numpy as np
main_df = pd.read_csv("/content/drive/MyDrive/Colab Notebooks/ML Softec '26/train/main_df_train.csv")
main_df.shape
main_df = main_df[main_df["MONTH"].isin([-1, 12])]
main_df.shape
feature_extraction = [
    # Time & risk
    "Member_Key","YEAR","MONTH","MemberHccScore","MemberHccScoreLastYear","MemberHccScoreLastTwoYear",

    # Utilization & costs
    "ProviderVisitCount","ProviderCharges","TotalCost",
    "ERAdmisison","ERAdmisison_Cost",
    "OutpatientVisits","OutpatientVisits_Cost",
    "Inpatient","Inpatient_Cost",
    "EmergencyDepartmentVisits","EmergencyDepartmentVisits_Cost",
    "Admission","AdmissionCost","AdmissionLOS",

    # Diagnostics & imaging
    "CTEvents","CTEvents_Cost","MRIEvents","MRIEvents_Cost",
    "RadiologyEvents","RadiologyEvents_Cost",
    "OtherImagingServices","OtherImagingServices_Cost",
    "LabEventsClinicalDiagnostics","LabEventsClinicalDiagnostics_Cost",
    "LaboratoryVisit","LaboratoryCost",

    # Primary care & follow-up
    "PrimaryCareServicesTotal","PrimaryCareServicesTotal_Cost",
    "PostDischargeVisits","PostDischargeVisits_Cost",
    "OfficeVisits","OfficeCost",

    # Special categories
    "Dialysis","DialysisCost",
    "Medication","Medication_Cost",

    # Preventive care
    "AWV_Eligible","AWV_Compliant","AWVVisits","AWVStatus",

    # Physician spend
    "PhysicianVisits","PhysicianOutNetworkSpend","PhysicianPreferredSpend",
    "PhysicianPCC_Cost","PhysicianNonPCC_Cost",

    # ER professional
    "ProfessionalER_Visit","ProfessionalER_Cost",

    # Readmission & LOS
    "30dayHospitalReadmission","30DayReadmission","PercentageReadmission",
    "AdmitsLOS","ReAdmitsLOS","HomeHealthLOS","HospiceLOS",

    # Chronic conditions
    "CongestiveHeartFailure","DiabetesLongTermComplications",
    "ChronicObstructivePulmonaryDiseaseOrAsthma",
    "UncontrolledDiabetes","AmputationDiabetes",

    # Targets
    "NEXT_YEAR_COST","HighCostLabel"
]
df = main_df[feature_extraction]
df.shape
df.describe()
desc = df.describe().T
zero_cols = desc[(desc["mean"] == 0) & (desc["std"] == 0) &
                 (desc["min"] == 0) & (desc["25%"] == 0) &
                 (desc["50%"] == 0) & (desc["75%"] == 0) &
                 (desc["max"] == 0)].index.tolist()
zero_cols
df = df.drop(columns=zero_cols)
df["MONTH"] = df["MONTH"].replace(12, -1)
df["MONTH"].unique()
df = df.dropna().reset_index(drop=True)
df.shape
df['HighCostLabel'].value_counts()
df['YEAR'].value_counts()
drg_df = pd.read_csv("/content/drive/MyDrive/Colab Notebooks/ML Softec '26/train/drg_df_train.csv")
icd_df = pd.read_csv("/content/drive/MyDrive/Colab Notebooks/ML Softec '26/train/icd_df_train.csv")
dob_df = pd.read_csv("/content/drive/MyDrive/Colab Notebooks/ML Softec '26/train/dob_df.csv")
cpt_df = pd.read_csv("/content/drive/MyDrive/Colab Notebooks/ML Softec '26/train/cpt_df_train.csv")
cpt_df.sample(5)
cpt_df.duplicated().sum()
cpt_df = cpt_df.drop_duplicates()
cpt_df.shape
cpt_df["Member_Key"] = cpt_df["Member_Key"].astype(int)
cpt_df["Start_Date_Month"].unique()
cpt_df = cpt_df[cpt_df["Start_Date_Month"].isin([12])]
cpt_df = cpt_df.drop(columns="StartDate")
cpt_df.shape
cpt_df['Procedure_Code'].value_counts()
cpt_df = cpt_df.drop(columns=["Start_Date_Month"])
cpt_df = cpt_df.reset_index(drop=True)
cpt_df.sample(5)
drg_df.head()
drg_df["Member_Key"] = drg_df["Member_Key"].astype(int)
drg_df.duplicated().sum()
drg_df["Start_Date_Month"].unique()
drg_df = drg_df[drg_df["Start_Date_Month"].isin([12])]
drg_df.sample(5)
drg_df["Start_Date_Year"].unique()
drg_df = drg_df.drop(columns=["Claim_Key", "Start_Date_Year", "MemberPatientFact_Key","Start_Date_Month"])
drg_df = drg_df.reset_index(drop=True)
drg_df.shape
drg_df.sample(3)
icd_df.head()
icd_df.shape
icd_df.duplicated().sum()
icd_df = icd_df.drop_duplicates()
icd_df.shape
icd_df["Start_Date_Month"].unique()
icd_df = icd_df[icd_df["Start_Date_Month"].isin([12])]
icd_df = icd_df.drop(columns=["Start_Date","Start_Date_Month"])
icd_df.sample(3)
icd_df.shape
dob_df.head()
dob_df.duplicated().sum()
dob_df['AgeGroup_Key'].value_counts()
dob_df['Gender_Key'].value_counts()
dob_df = dob_df.drop(columns=["DOB_Key"])
dob_df.sample(5)
dob_df.shape
# --- CPT aggregation ---
cpt_agg = cpt_df.groupby("Member_Key").agg(
    CPT_Count=("Procedure_Code", "count"),
    Unique_CPT_Codes=("Procedure_Code", "nunique")
).reset_index()

# --- DRG aggregation ---
drg_agg = drg_df.groupby("Member_Key").agg(
    DRG_Count=("DiagnosisRelatedGroup_Key", "count"),
    Unique_DRG_Codes=("Code", "nunique")
).reset_index()

# --- ICD aggregation ---
icd_agg = icd_df.groupby("Member_Key").agg(
    ICD_Count=("Diagnosis_Code", "count"),
    Unique_ICD_Codes=("Diagnosis_Code", "nunique")
).reset_index()

# --- DOB ---
dob_clean = dob_df[["Member_Key", "Gender_Key", "AgeGroup_Key"]]
# --- Merge all aggregates into main_df ---
df = (
    df
    .merge(cpt_agg, on="Member_Key", how="left")
    .merge(drg_agg, on="Member_Key", how="left")
    .merge(icd_agg, on="Member_Key", how="left")
    .merge(dob_clean, on="Member_Key", how="left")
)
# Class balance
vc = df["HighCostLabel"].value_counts()
print(f"\nClass balance:\n  Low-cost  (0): {vc[0]:,}  ({vc[0]/len(df)*100:.1f}%)")
print(f"  High-cost (1): {vc[1]:,}  ({vc[1]/len(df)*100:.1f}%)")
print(f"\nNEXT_YEAR_COST statistics:")
print(df["NEXT_YEAR_COST"].describe().round(2).to_string())
cost_cols = [c for c in df.columns if "Cost" in c or "cost" in c]
neg_report = {c: (df[c] < 0).sum() for c in cost_cols if (df[c] < 0).sum() > 0}
if neg_report:
    print(f"\nNegative values in cost columns: {neg_report}")
# Top feature correlations with label
num_cols = df.select_dtypes(include="number").columns.tolist()
num_cols = [c for c in num_cols if c not in ["Member_Key", "MONTH"]]
corr = df[num_cols].corr()["HighCostLabel"].drop("HighCostLabel").abs().sort_values(ascending=False)
top_corr = corr.head(40)

plt.figure(figsize=(8, 6))
top_corr.sort_values().plot(kind="barh", color="#4C9BE8")
plt.title("Top 40 Features Correlated with HighCostLabel", fontweight="bold")
plt.xlabel("Absolute Pearson Correlation")
plt.tight_layout()
plt.show()
print("Final merged dataset shape:", df.shape)
df.reset_index(drop=True, inplace=True)
df.head(5)
#df.to_csv("final_dataset.csv", index=False)
# Drop leakage + zero-variance columns
drop_cols = [
    "AWV_Eligible",    # constant 1 (zero variance)
    "NEXT_YEAR_COST",  # direct label leakage
]
df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)
df.shape
# Encode categoricals
df["Gender_Key"]   = df["Gender_Key"].map({1: 0, 2: 1})
df["AgeGroup_Key"] = df["AgeGroup_Key"].map({4: 0, 5: 1})
df["AWVStatus"]    = (df["AWVStatus"] == "Compliant").astype(int)
df['AWVStatus'].head()
# Clip negative cost values to 0 (claim reversals/adjustments)
cost_cols = [c for c in df.columns if "Cost" in c or "cost" in c]
for c in cost_cols:
    df[c] = df[c].clip(lower=0)
# Impute missing clinical code counts with 0 (no record = no event)
impute_cols = [
    "CPT_Count", "Unique_CPT_Codes",
    "DRG_Count", "Unique_DRG_Codes",
    "ICD_Count", "Unique_ICD_Codes",
]
for c in impute_cols:
    if c in df.columns:
        df[c] = df[c].fillna(0)
df.sample(5)
# Cost ratio features
df["ER_to_Total_Ratio"]         = df["ERAdmisison_Cost"] / (df["TotalCost"] + 1)
df["Inpatient_to_Total_Ratio"]  = df["Inpatient_Cost"] / (df["TotalCost"] + 1)
df["Medication_to_Total_Ratio"] = df["Medication_Cost"] / (df["TotalCost"] + 1)
df["Outpatient_to_Total_Ratio"] = df["OutpatientVisits_Cost"] / (df["TotalCost"] + 1)
df["Lab_to_Total_Ratio"]        = df["LaboratoryCost"] / (df["TotalCost"] + 1)
# Utilization intensity
df["Avg_Cost_per_Visit"]    = df["TotalCost"] / (df["ProviderVisitCount"] + 1)
df["Avg_Cost_per_Admit"]    = df["AdmissionCost"] / (df["Admission"] + 1)
df["Avg_ER_Cost_per_Visit"] = df["EmergencyDepartmentVisits_Cost"] / (df["EmergencyDepartmentVisits"] + 1)
# Imaging aggregates
df["Total_Imaging_Events"] = (df["CTEvents"] + df["MRIEvents"] + df["RadiologyEvents"] + df["OtherImagingServices"])
df["Total_Imaging_Cost"]   = (df["CTEvents_Cost"] + df["MRIEvents_Cost"] + df["RadiologyEvents_Cost"] + df["OtherImagingServices_Cost"])
# Binary risk flags
df["HasDialysis"]    = (df["Dialysis"] > 0).astype(int)
df["HasInpatient"]   = (df["Inpatient"] > 0).astype(int)
df["HasER"]          = (df["EmergencyDepartmentVisits"] > 0).astype(int)
df["HasReadmission"] = (df["30DayReadmission"] > 0).astype(int)
# Clinical complexity score
df["Code_Diversity"] = (df["Unique_CPT_Codes"] + df["Unique_DRG_Codes"] + df["Unique_ICD_Codes"])
log_targets = [
    "TotalCost", "ProviderCharges", "ERAdmisison_Cost", "Inpatient_Cost",
    "AdmissionCost", "Medication_Cost", "Avg_Cost_per_Visit",
    "Total_Imaging_Cost", "LaboratoryCost", "OutpatientVisits_Cost",
]
for c in log_targets:
    if c in df.columns:
        df[f"log_{c}"] = np.log1p(df[c])
df.isnull().sum().sum()
df.shape
import matplotlib.pyplot as plt
import seaborn as sns
# Top feature correlations with label
num_cols = df.select_dtypes(include="number").columns.tolist()
num_cols = [c for c in num_cols if c not in ["Member_Key", "MONTH"]]
corr = df[num_cols].corr()["HighCostLabel"].drop("HighCostLabel").abs().sort_values(ascending=False)
top_corr = corr.head(50)

plt.figure(figsize=(8, 6))
top_corr.sort_values().plot(kind="barh", color="#4C9BE8")
plt.title("Top Features Correlated with HighCostLabel", fontweight="bold")
plt.xlabel("Absolute Pearson Correlation")
plt.tight_layout()
plt.show()
# --- 2. Class imbalance ---
vc = df["HighCostLabel"].value_counts()
plt.figure(figsize=(6,4))
sns.barplot(x=vc.index, y=vc.values, palette=["#4C9BE8","#E85D5D"])
plt.title("Class Imbalance: Low vs High Cost")
plt.ylabel("Count")
plt.xticks([0,1], ["Low Cost (0)", "High Cost (1)"])
plt.show()
# --- 3. Demographics vs Cost Label ---
fig, axes = plt.subplots(1,2, figsize=(12,5))
sns.countplot(x="AgeGroup_Key", hue="HighCostLabel", data=df, ax=axes[0], palette="Set2")
axes[0].set_title("Age Group Distribution by Cost Label")
sns.countplot(x="Gender_Key", hue="HighCostLabel", data=df, ax=axes[1], palette="Set1")
axes[1].set_title("Gender Distribution by Cost Label")
plt.tight_layout()
plt.show()
# --- 4. Clinical risk: HCC Score ---
plt.figure(figsize=(6,5))
sns.boxplot(x="HighCostLabel", y="MemberHccScore", data=df, palette=["#4C9BE8","#E85D5D"])
plt.title("HCC Score by Cost Label")
plt.xlabel("Cost Label")
plt.ylabel("MemberHccScore")
plt.show()
# --- 6. Correlation heatmap ---
num_cols = df.select_dtypes(include="number").columns.tolist()
corr = df[num_cols].corr()
plt.figure(figsize=(12,8))
sns.heatmap(corr, cmap="coolwarm", center=0, annot=False)
plt.title("Correlation Heatmap of Numerical Features")
plt.show()
# --- 7. Cohort analysis: Avg NEXT_YEAR_COST by Age & Gender ---
cohort = df.groupby(["AgeGroup_Key","Gender_Key"])["HighCostLabel"].mean().reset_index()
plt.figure(figsize=(8,6))
sns.barplot(x="AgeGroup_Key", y="HighCostLabel", hue="Gender_Key", data=cohort, palette="muted")
plt.title("Average HighCostLabel by Age Group & Gender")
plt.ylabel("Avg HighCostLabel")
plt.show()
!pip install optuna
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score,
    classification_report,
    RocCurveDisplay, PrecisionRecallDisplay
)
from sklearn.model_selection import GridSearchCV

FEATURES = [c for c in df.columns if c not in ["Member_Key", "YEAR", "HighCostLabel"]]
TARGET   = "HighCostLabel"
test_year= int(2023)

train = df[df["YEAR"] < test_year].copy()
test  = df[df["YEAR"] == test_year].copy()

X_train, y_train = train[FEATURES], train[TARGET]
X_test,  y_test  = test[FEATURES],  test[TARGET]
lr_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
        C=0.1
    ))
])
lr_pipe.fit(X_train, y_train)
y_pred  = lr_pipe.predict(X_test)
y_proba = lr_pipe.predict_proba(X_test)[:, 1]

metrics = {
    "F1":        round(f1_score(y_test, y_pred),                 4),
    "Precision": round(precision_score(y_test, y_pred),          4),
    "Recall":    round(recall_score(y_test, y_pred),             4),
    "ROC-AUC":   round(roc_auc_score(y_test, y_proba),           4),
    "PR-AUC":    round(average_precision_score(y_test, y_proba), 4),
}
for k, v in metrics.items():
    print(f"  {k:12s}: {v}")
print(classification_report(y_test, y_pred, target_names=["Low Cost", "High Cost"]))
# Define pipeline
lr_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
])
# Define parameter grid
param_grid = {
    "clf__C": [0.01, 0.1, 1, 10],
    "clf__penalty": ["l2"],              # l1 also possible with saga solver
    "clf__solver": ["lbfgs", "saga"]
}
# Grid search
grid_search_lr = GridSearchCV(
    lr_pipe,
    param_grid,
    cv=3,
    scoring="f1",
    n_jobs=-1,
    verbose=2
)
grid_search_lr.fit(X_train, y_train)
print("Best Logistic Regression params:", grid_search_lr.best_params_)
print("Best CV F1 score:", grid_search_lr.best_score_)
# Evaluate on test set
best_lr = grid_search_lr.best_estimator_
y_pred  = best_lr.predict(X_test)
y_proba = best_lr.predict_proba(X_test)[:, 1]
metrics = {
    "F1":        round(f1_score(y_test, y_pred),                 4),
    "Precision": round(precision_score(y_test, y_pred),          4),
    "Recall":    round(recall_score(y_test, y_pred),             4),
    "ROC-AUC":   round(roc_auc_score(y_test, y_proba),           4),
    "PR-AUC":    round(average_precision_score(y_test, y_proba), 4),
}
for k, v in metrics.items():
    print(f"  {k:12s}: {v}")
print(classification_report(y_test, y_pred, target_names=["Low Cost", "High Cost"]))
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=10,
    max_features="sqrt",
    class_weight="balanced",
    n_jobs=-1,
    random_state=42
)
cv   = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_f1 = cross_val_score(rf, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
print(f"CV F1 (5-fold): {cv_f1.mean():.4f} +/- {cv_f1.std():.4f}")
rf.fit(X_train, y_train)
y_pred  = rf.predict(X_test)
y_proba = rf.predict_proba(X_test)[:, 1]

metrics = {
    "F1":        round(f1_score(y_test, y_pred),                 4),
    "Precision": round(precision_score(y_test, y_pred),          4),
    "Recall":    round(recall_score(y_test, y_pred),             4),
    "ROC-AUC":   round(roc_auc_score(y_test, y_proba),           4),
    "PR-AUC":    round(average_precision_score(y_test, y_proba), 4),
}
for k, v in metrics.items():
    print(f"  {k:12s}: {v}")
print(classification_report(y_test, y_pred, target_names=["Low Cost", "High Cost"]))
def objective(trial):
    rf = RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 500),
        max_depth=trial.suggest_int("max_depth", 5, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 2, 20),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    score = cross_val_score(rf, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1).mean()
    return score
# Run Optuna study
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50)
print("Best Random Forest params:", study.best_params)
print("Best CV F1 score:", study.best_value)
# Train final RF with best params
rf_best = RandomForestClassifier(
    **study.best_params,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
rf_best.fit(X_train, y_train)
# Evaluate on test set
y_pred  = rf_best.predict(X_test)
y_proba = rf_best.predict_proba(X_test)[:, 1]
metrics = {
    "F1":        round(f1_score(y_test, y_pred),                 4),
    "Precision": round(precision_score(y_test, y_pred),          4),
    "Recall":    round(recall_score(y_test, y_pred),             4),
    "ROC-AUC":   round(roc_auc_score(y_test, y_proba),           4),
    "PR-AUC":    round(average_precision_score(y_test, y_proba), 4),
}
for k, v in metrics.items():
    print(f"  {k:12s}: {v}")
print(classification_report(y_test, y_pred, target_names=["Low Cost", "High Cost"]))
import pickle

# Save pipeline
with open("randomforest_enddd.pkl", "wb") as f:
    pickle.dump(rf_best, f)