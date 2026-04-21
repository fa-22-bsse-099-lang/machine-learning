import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score,
    classification_report
)
import pickle

print("Loading data from local path...")
base_dir = "D:/DOWNLOADS/softec-26-machine-learning-competition/train/train/"
main_df = pd.read_csv(f"{base_dir}main_df_train.csv")

main_df = main_df[main_df["MONTH"].isin([-1, 12])]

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
desc = df.describe().T
zero_cols = desc[(desc["mean"] == 0) & (desc["std"] == 0) &
                 (desc["min"] == 0) & (desc["25%"] == 0) &
                 (desc["50%"] == 0) & (desc["75%"] == 0) &
                 (desc["max"] == 0)].index.tolist()

df = df.drop(columns=zero_cols)
df["MONTH"] = df["MONTH"].replace(12, -1)
df = df.dropna().reset_index(drop=True)

print("Loading related tables...")
drg_df = pd.read_csv(f"{base_dir}drg_df_train.csv")
icd_df = pd.read_csv(f"{base_dir}icd_df_train.csv")
dob_df = pd.read_csv(f"{base_dir}dob_df.csv")
cpt_df = pd.read_csv(f"{base_dir}cpt_df_train.csv")

cpt_df = cpt_df.drop_duplicates()
cpt_df["Member_Key"] = cpt_df["Member_Key"].astype(int)
cpt_df = cpt_df[cpt_df["Start_Date_Month"].isin([12])]
cpt_df = cpt_df.drop(columns=["StartDate", "Start_Date_Month"])
cpt_df = cpt_df.reset_index(drop=True)

drg_df["Member_Key"] = drg_df["Member_Key"].astype(int)
drg_df = drg_df[drg_df["Start_Date_Month"].isin([12])]
drg_df = drg_df.drop(columns=["Claim_Key", "Start_Date_Year", "MemberPatientFact_Key","Start_Date_Month"], errors='ignore')
drg_df = drg_df.reset_index(drop=True)

icd_df = icd_df.drop_duplicates()
icd_df = icd_df[icd_df["Start_Date_Month"].isin([12])]
icd_df = icd_df.drop(columns=["Start_Date","Start_Date_Month"], errors='ignore')

dob_df = dob_df.drop(columns=["DOB_Key"], errors='ignore')

# --- Aggregates ---
print("Aggregating databases...")
cpt_agg = cpt_df.groupby("Member_Key").agg(
    CPT_Count=("Procedure_Code", "count"),
    Unique_CPT_Codes=("Procedure_Code", "nunique")
).reset_index()

drg_agg = drg_df.groupby("Member_Key").agg(
    DRG_Count=("DiagnosisRelatedGroup_Key", "count"),
    Unique_DRG_Codes=("Code", "nunique")
).reset_index()

icd_agg = icd_df.groupby("Member_Key").agg(
    ICD_Count=("Diagnosis_Code", "count"),
    Unique_ICD_Codes=("Diagnosis_Code", "nunique")
).reset_index()

dob_clean = dob_df[["Member_Key", "Gender_Key", "AgeGroup_Key"]]

print("Merging features...")
df = (
    df
    .merge(cpt_agg, on="Member_Key", how="left")
    .merge(drg_agg, on="Member_Key", how="left")
    .merge(icd_agg, on="Member_Key", how="left")
    .merge(dob_clean, on="Member_Key", how="left")
)

df.reset_index(drop=True, inplace=True)

drop_cols = [
    "AWV_Eligible",    # constant 1 (zero variance)
    "NEXT_YEAR_COST",  # direct label leakage
]
df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

df["Gender_Key"]   = df["Gender_Key"].map({1: 0, 2: 1})
df["AgeGroup_Key"] = df["AgeGroup_Key"].map({4: 0, 5: 1})
df["AWVStatus"]    = (df["AWVStatus"] == "Compliant").astype(int)

cost_cols = [c for c in df.columns if "Cost" in c or "cost" in c]
for c in cost_cols:
    df[c] = df[c].clip(lower=0)

impute_cols = [
    "CPT_Count", "Unique_CPT_Codes",
    "DRG_Count", "Unique_DRG_Codes",
    "ICD_Count", "Unique_ICD_Codes",
]
for c in impute_cols:
    if c in df.columns:
        df[c] = df[c].fillna(0)

# Cost ratio features
df["ER_to_Total_Ratio"]         = df["ERAdmisison_Cost"] / (df["TotalCost"] + 1)
df["Inpatient_to_Total_Ratio"]  = df["Inpatient_Cost"] / (df["TotalCost"] + 1)
df["Medication_to_Total_Ratio"] = df["Medication_Cost"] / (df["TotalCost"] + 1)
df["Outpatient_to_Total_Ratio"] = df["OutpatientVisits_Cost"] / (df["TotalCost"] + 1)
df["Lab_to_Total_Ratio"]        = df["LaboratoryCost"] / (df["TotalCost"] + 1)

df["Avg_Cost_per_Visit"]    = df["TotalCost"] / (df["ProviderVisitCount"] + 1)
df["Avg_Cost_per_Admit"]    = df["AdmissionCost"] / (df["Admission"] + 1)
df["Avg_ER_Cost_per_Visit"] = df["EmergencyDepartmentVisits_Cost"] / (df["EmergencyDepartmentVisits"] + 1)

df["Total_Imaging_Events"] = (df["CTEvents"] + df["MRIEvents"] + df["RadiologyEvents"] + df["OtherImagingServices"])
df["Total_Imaging_Cost"]   = (df["CTEvents_Cost"] + df["MRIEvents_Cost"] + df["RadiologyEvents_Cost"] + df["OtherImagingServices_Cost"])

df["HasDialysis"]    = (df["Dialysis"] > 0).astype(int)
df["HasInpatient"]   = (df["Inpatient"] > 0).astype(int)
df["HasER"]          = (df["EmergencyDepartmentVisits"] > 0).astype(int)
df["HasReadmission"] = (df["30DayReadmission"] > 0).astype(int)
df["Code_Diversity"] = (df["Unique_CPT_Codes"] + df["Unique_DRG_Codes"] + df["Unique_ICD_Codes"])

log_targets = [
    "TotalCost", "ProviderCharges", "ERAdmisison_Cost", "Inpatient_Cost",
    "AdmissionCost", "Medication_Cost", "Avg_Cost_per_Visit",
    "Total_Imaging_Cost", "LaboratoryCost", "OutpatientVisits_Cost",
]
for c in log_targets:
    if c in df.columns:
        df[f"log_{c}"] = np.log1p(df[c])

print("Data prep complete. Commencing exact CPU Random Forest modeling...")

FEATURES = [c for c in df.columns if c not in ["Member_Key", "YEAR", "HighCostLabel"]]
TARGET   = "HighCostLabel"
test_year= int(2023)

train = df[df["YEAR"] < test_year].copy()
test  = df[df["YEAR"] == test_year].copy()

train.fillna(train.median(numeric_only=True), inplace=True)
test.fillna(train.median(numeric_only=True), inplace=True)

X_train, y_train = train[FEATURES], train[TARGET]
X_test,  y_test  = test[FEATURES],  test[TARGET]

print("Training Initial Default CPU RandomForest...")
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
print(f"Base RandomForest CV F1 (5-fold): {cv_f1.mean():.4f} +/- {cv_f1.std():.4f}")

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
print("--- Base Random Forest Metrics ---")
for k, v in metrics.items():
    print(f"  {k:12s}: {v}")
print(classification_report(y_test, y_pred, target_names=["Low Cost", "High Cost"]))

print("Starting Optuna Study for CPU RandomForest (~50 trials)...")
# Note: Because this runs on CPU, and does 50 trials x 5 folds = 250 tree models, it will take significant time!
def objective(trial):
    rf_opt = RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 500),
        max_depth=trial.suggest_int("max_depth", 5, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 2, 20),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    score = cross_val_score(rf_opt, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1).mean()
    return score

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50)
print("Best Random Forest params:", study.best_params)
print("Best CV F1 score:", study.best_value)

print("Training Final Optimized CPU RandomForest...")
rf_best = RandomForestClassifier(
    **study.best_params,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
rf_best.fit(X_train, y_train)

y_pred  = rf_best.predict(X_test)
y_proba = rf_best.predict_proba(X_test)[:, 1]
metrics = {
    "F1":        round(f1_score(y_test, y_pred),                 4),
    "Precision": round(precision_score(y_test, y_pred),          4),
    "Recall":    round(recall_score(y_test, y_pred),             4),
    "ROC-AUC":   round(roc_auc_score(y_test, y_proba),           4),
    "PR-AUC":    round(average_precision_score(y_test, y_proba), 4),
}

print("--- Optimal Random Forest Metrics ---")
for k, v in metrics.items():
    print(f"  {k:12s}: {v}")
print(classification_report(y_test, y_pred, target_names=["Low Cost", "High Cost"]))

print("Saving final model...")
with open("Finalcode_CPU_randomforest_enddd.pkl", "wb") as f:
    pickle.dump(rf_best, f)

print("Done completely!")
