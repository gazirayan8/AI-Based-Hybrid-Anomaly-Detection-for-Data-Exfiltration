import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score

import xgboost as xgb
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping

# Ensure output directories exist
os.makedirs("models", exist_ok=True)
os.makedirs("static/plots", exist_ok=True)

print("Starting Hybrid IDS Training Pipeline...")

# ==========================================
# 1. LOAD DATASET
# ==========================================
parquet_path = "C:/Users/HP/.cache/kagglehub/datasets/dhoogla/nf-cse-cic-ids2018/versions/2/NF-CSE-CIC-IDS2018.parquet"
if not os.path.exists(parquet_path):
    print(f"Error: Parquet file not found at {parquet_path}. Downloading via kagglehub...")
    import kagglehub
    dataset_path = kagglehub.dataset_download("dhoogla/nf-cse-cic-ids2018")
    parquet_path = os.path.join(dataset_path, "NF-CSE-CIC-IDS2018.parquet")

print("Loading dataset from:", parquet_path)
df_raw = pd.read_parquet(parquet_path)
print(f"Original Shape: {df_raw.shape[0]} rows, {df_raw.shape[1]} columns")

# ==========================================
# 2. DATASET ANALYSIS & PREPROCESSING
# ==========================================
print("\n--- Phase 2: Preprocessing and Analysis ---")

features = [
    'L4_SRC_PORT',
    'L4_DST_PORT',
    'PROTOCOL',
    'L7_PROTO',
    'IN_BYTES',
    'OUT_BYTES',
    'IN_PKTS',
    'OUT_PKTS',
    'TCP_FLAGS',
    'FLOW_DURATION_MILLISECONDS'
]

# Basic cleaning
df_clean = df_raw[features + ['Attack']].copy()
df_clean.replace([np.inf, -np.inf], np.nan, inplace=True)
initial_len = len(df_clean)
df_clean.dropna(inplace=True)
print(f"Dropped {initial_len - len(df_clean)} rows containing NaN/Inf values. Cleaned shape: {df_clean.shape}")

# Attack Class Mapping
def map_attack(x):
    if x == "Benign":
        return "BENIGN"
    elif x == "Bot":
        return "BOTNET"
    elif "Infilteration" in str(x):
        return "INFILTRATION"
    elif "Brute" in str(x) or "SSH" in str(x) or "FTP" in str(x):
        return "BRUTE_FORCE"
    elif "DoS" in str(x) or "DDOS" in str(x) or "DDoS" in str(x):
        return "DOS_DDOS"
    else:
        return "REMOVE"

df_clean["Attack_Class"] = df_clean["Attack"].apply(map_attack)
df_clean = df_clean[df_clean["Attack_Class"] != "REMOVE"]
print("\nMapped Attack Class Distribution:")
dist = df_clean["Attack_Class"].value_counts()
print(dist)

# Plot class distribution and save it
plt.figure(figsize=(10, 5))
sns.barplot(x=dist.index, y=dist.values, palette="viridis")
plt.title("Mapped Class Distribution (NF-CSE-CIC-IDS2018)")
plt.xlabel("Attack Class")
plt.ylabel("Number of Records")
plt.yscale("log") # log scale for better visualization of minority classes
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig("static/plots/class_distribution.png", dpi=150)
plt.close()
print("Saved class distribution plot to static/plots/class_distribution.png")

# ==========================================
# 3. BALANCED SAMPLING & TRAIN-TEST SPLIT
# ==========================================
print("\n--- Phase 3: Train-Test Split ---")

# Sample 500,000 Benign and keep all attacks to balance dataset and manage training speed
benign_df = df_clean[df_clean["Attack_Class"] == "BENIGN"].sample(n=500000, random_state=42)
attack_df = df_clean[df_clean["Attack_Class"] != "BENIGN"]
balanced_df = pd.concat([benign_df, attack_df], ignore_index=True)

print(f"Sampled balanced dataset shape: {balanced_df.shape}")
print(balanced_df["Attack_Class"].value_counts())

X = balanced_df[features]
y = balanced_df["Attack_Class"]

# Fit label encoder
le = LabelEncoder()
y_encoded = le.fit_transform(y)
joblib.dump(le, "models/label_encoder.pkl")
print("\nLabel Encoding Classes:")
for idx, cls in enumerate(le.classes_):
    print(f"  {idx} -> {cls}")

# Perform 80/20 Stratified Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print(f"Train Shape: {X_train.shape[0]} samples")
print(f"Test Shape: {X_test.shape[0]} samples")

# ==========================================
# 4. SUPERVISED PIPELINE (XGBOOST)
# ==========================================
print("\n--- Phase 4: Training Supervised Pipeline (XGBoost) ---")

xgb_model = xgb.XGBClassifier(
    objective='multi:softprob',
    num_class=len(le.classes_),
    n_estimators=150,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",
    random_state=42,
    eval_metric="mlogloss"
)

print("Fitting XGBoost Classifier...")
xgb_model.fit(X_train, y_train)
joblib.dump(xgb_model, "models/xgb_model.pkl")
print("Supervised model trained and saved successfully.")

# Evaluate XGBoost
print("\nSupervised Pipeline Evaluation on Test Split:")
y_pred_xgb = xgb_model.predict(X_test)
y_prob_xgb = xgb_model.predict_proba(X_test)

report_xgb = classification_report(y_test, y_pred_xgb, target_names=le.classes_)
print(report_xgb)

# Save evaluation report to evaluation_report.txt
with open("static/plots/evaluation_report.txt", "w") as f:
    f.write("=== HYBRID IDS EVALUATION REPORT ===\n\n")
    f.write("--- XGBoost Classification Report ---\n")
    f.write(report_xgb)

# Confusion Matrix for XGBoost
cm_xgb = confusion_matrix(y_test, y_pred_xgb)
plt.figure(figsize=(8, 6))
sns.heatmap(
    cm_xgb,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=le.classes_,
    yticklabels=le.classes_
)
plt.title("XGBoost Confusion Matrix")
plt.ylabel("Actual Label")
plt.xlabel("Predicted Label")
plt.tight_layout()
plt.savefig("static/plots/xgb_cm.png", dpi=150)
plt.close()

# Feature Importance
importance = xgb_model.feature_importances_
feat_imp_df = pd.DataFrame({"Feature": features, "Importance": importance}).sort_values(by="Importance", ascending=False)
plt.figure(figsize=(10, 5))
sns.barplot(data=feat_imp_df, x="Importance", y="Feature", palette="mako")
plt.title("XGBoost Feature Importance")
plt.tight_layout()
plt.savefig("static/plots/xgb_feature_importance.png", dpi=150)
plt.close()

# ==========================================
# 5. UNSUPERVISED PIPELINE
# ==========================================
print("\n--- Phase 5: Training Unsupervised Pipeline (Benign Only) ---")

# Filter training split to keep BENIGN samples only
benign_idx = (y_train == list(le.classes_).index("BENIGN"))
X_train_benign = X_train[benign_idx]
print(f"Benign training samples for unsupervised models: {X_train_benign.shape[0]}")

# Scale features
scaler = StandardScaler()
X_train_benign_scaled = scaler.fit_transform(X_train_benign)
joblib.dump(scaler, "models/scaler.pkl")
print("Scaler fitted and saved.")

# 5.1 Isolation Forest
print("Training Isolation Forest...")
iso_model = IsolationForest(
    n_estimators=150,
    contamination=0.07,
    random_state=42,
    n_jobs=-1
)
iso_model.fit(X_train_benign_scaled)
joblib.dump(iso_model, "models/iso_forest.pkl")
print("Isolation Forest trained and saved.")

# 5.2 Deep Autoencoder
print("Building and training Deep Autoencoder...")
input_dim = len(features)
input_layer = Input(shape=(input_dim,))
encoded = Dense(32, activation='relu')(input_layer)
encoded = Dense(16, activation='relu')(encoded)
encoded = Dense(8, activation='relu')(encoded)
decoded = Dense(16, activation='relu')(encoded)
decoded = Dense(32, activation='relu')(decoded)
output_layer = Dense(input_dim, activation='linear')(decoded)

autoencoder = Model(inputs=input_layer, outputs=output_layer)
autoencoder.compile(optimizer='adam', loss='mse')

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

autoencoder.fit(
    X_train_benign_scaled,
    X_train_benign_scaled,
    epochs=15,
    batch_size=4096,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)
autoencoder.save("models/autoencoder.h5")
print("Autoencoder trained and saved.")

# Set reconstruction MSE threshold at 93rd percentile of benign training error
train_pred = autoencoder.predict(X_train_benign_scaled)
train_mse = np.mean(np.square(X_train_benign_scaled - train_pred), axis=1)
ae_threshold = np.percentile(train_mse, 93)
joblib.dump(ae_threshold, "models/ae_threshold.pkl")
print(f"Autoencoder 93rd percentile reconstruction threshold set to: {ae_threshold:.6f}")

# ==========================================
# 6. PIPELINE EVALUATION ON TEST SPLIT
# ==========================================
print("\n--- Phase 6: Evaluating Unsupervised and Hybrid Models ---")

# Scale test set features using the scaler fitted on training benign data
X_test_scaled = scaler.transform(X_test)

# Ground truth binary labels for unsupervised evaluation (0: BENIGN, 1: ANOMALY)
y_test_binary = np.where(y_test == list(le.classes_).index("BENIGN"), 0, 1)

# Isolation Forest predictions
print("Evaluating Isolation Forest...")
preds_if = iso_model.predict(X_test_scaled)
if_anomaly = np.where(preds_if == 1, 0, 1) # normal 1 -> 0, anomaly -1 -> 1
scores_if = -iso_model.decision_function(X_test_scaled)

print("IF Confusion Matrix:")
cm_if = confusion_matrix(y_test_binary, if_anomaly)
print(cm_if)
print("\nIF Classification Report:")
print(classification_report(y_test_binary, if_anomaly, target_names=["Normal", "Anomaly"]))

# Autoencoder predictions
print("Evaluating Autoencoder...")
preds_ae = autoencoder.predict(X_test_scaled)
test_mse_ae = np.mean(np.square(X_test_scaled - preds_ae), axis=1)
ae_anomaly = np.where(test_mse_ae > ae_threshold, 1, 0)

print("AE Confusion Matrix:")
cm_ae = confusion_matrix(y_test_binary, ae_anomaly)
print(cm_ae)
print("\nAE Classification Report:")
print(classification_report(y_test_binary, ae_anomaly, target_names=["Normal", "Anomaly"]))

# Save reports to evaluation_report.txt
with open("static/plots/evaluation_report.txt", "a") as f:
    f.write("\n--- Isolation Forest Binary Report ---\n")
    f.write(classification_report(y_test_binary, if_anomaly, target_names=["Normal", "Anomaly"]))
    f.write("\n--- Autoencoder Binary Report ---\n")
    f.write(classification_report(y_test_binary, ae_anomaly, target_names=["Normal", "Anomaly"]))

# ROC & PR Curves for Unsupervised Models
fpr_if, tpr_if, _ = roc_curve(y_test_binary, scores_if)
roc_auc_if = auc(fpr_if, tpr_if)
fpr_ae, tpr_ae, _ = roc_curve(y_test_binary, test_mse_ae)
roc_auc_ae = auc(fpr_ae, tpr_ae)

plt.figure(figsize=(7, 6))
plt.plot(fpr_if, tpr_if, label=f'Isolation Forest (AUC = {roc_auc_if:.3f})')
plt.plot(fpr_ae, tpr_ae, label=f'Autoencoder (AUC = {roc_auc_ae:.3f})')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves (Unsupervised Anomaly Detection)")
plt.legend()
plt.tight_layout()
plt.savefig("static/plots/unsupervised_roc.png", dpi=150)
plt.close()

# PR Curve
prec_if, rec_if, _ = precision_recall_curve(y_test_binary, scores_if)
pr_auc_if = average_precision_score(y_test_binary, scores_if)
prec_ae, rec_ae, _ = precision_recall_curve(y_test_binary, test_mse_ae)
pr_auc_ae = average_precision_score(y_test_binary, test_mse_ae)

plt.figure(figsize=(7, 6))
plt.plot(rec_if, prec_if, label=f'Isolation Forest (AUC = {pr_auc_if:.3f})')
plt.plot(rec_ae, prec_ae, label=f'Autoencoder (AUC = {pr_auc_ae:.3f})')
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curves (Unsupervised Anomaly Detection)")
plt.legend()
plt.tight_layout()
plt.savefig("static/plots/unsupervised_pr.png", dpi=150)
plt.close()

# ==========================================
# 7. DECISION ENGINE EVALUATION
# ==========================================
print("\n--- Phase 7: Evaluating Combined Decision Engine ---")

def decision_engine(attack, confidence, if_anomaly, ae_anomaly):
    if attack != "BENIGN" and confidence >= 0.90:
        return {
            "decision": "KNOWN_ATTACK",
            "attack": attack,
            "risk": "CRITICAL"
        }
    elif if_anomaly and ae_anomaly:
        return {
            "decision": "POTENTIAL_DATA_EXFILTRATION",
            "risk": "HIGH"
        }
    elif ae_anomaly:
        return {
            "decision": "SUSPICIOUS_ACTIVITY",
            "risk": "MEDIUM"
        }
    elif if_anomaly:
        return {
            "decision": "STATISTICAL_ANOMALY",
            "risk": "MEDIUM"
        }
    else:
        return {
            "decision": "NORMAL",
            "risk": "LOW"
        }

# Process test set records through the decision engine
decisions = []
for i in range(len(X_test)):
    xgb_class_idx = y_pred_xgb[i]
    xgb_class = le.classes_[xgb_class_idx]
    xgb_conf = y_prob_xgb[i, xgb_class_idx]
    
    row_if_anomaly = if_anomaly[i]
    row_ae_anomaly = ae_anomaly[i]
    
    res = decision_engine(xgb_class, xgb_conf, row_if_anomaly, row_ae_anomaly)
    decisions.append(res["decision"])

decisions = np.array(decisions)
y_test_mapped_decisions = []

# Map ground truth to expected decision:
# If ground truth is BENIGN, expected is NORMAL (or anomaly if false positive)
# If ground truth is ATTACK, expected is KNOWN_ATTACK or anomaly
for gt_idx in y_test:
    gt_class = le.classes_[gt_idx]
    if gt_class == "BENIGN":
        y_test_mapped_decisions.append("NORMAL")
    else:
        y_test_mapped_decisions.append("KNOWN_ATTACK")

y_test_mapped_decisions = np.array(y_test_mapped_decisions)

# Check decision distributions
unique_dec, counts_dec = np.unique(decisions, return_counts=True)
print("\nDecision Engine Distribution on Test Set:")
for ud, cnt in zip(unique_dec, counts_dec):
    print(f"  {ud}: {cnt}")

# Save decision engine counts to evaluation_report.txt
with open("static/plots/evaluation_report.txt", "a") as f:
    f.write("\n--- Decision Engine Output Counts ---\n")
    for ud, cnt in zip(unique_dec, counts_dec):
        f.write(f"  {ud}: {cnt}\n")

# ==========================================
# 8. GENERATING SAMPLE DATA FOR TESTING
# ==========================================
print("\n--- Phase 8: Generating Sample CSV File ---")

# Sample 200 records representing a mix of benign and different attack classes
sample_records = []
for cls in le.classes_:
    cls_idx = list(le.classes_).index(cls)
    cls_df = X_test[y_test == cls_idx]
    sample_size = min(40, len(cls_df))
    if sample_size > 0:
        cls_sample = cls_df.sample(n=sample_size, random_state=42).copy()
        cls_sample["Attack"] = cls
        sample_records.append(cls_sample)

sample_df = pd.concat(sample_records, ignore_index=True)
sample_df = sample_df.sample(frac=1, random_state=42) # Shuffle
sample_df.to_csv("sample_data.csv", index=False)
print(f"Saved sample CSV containing {len(sample_df)} records to sample_data.csv")

print("\nAll models trained and outputs saved successfully. Ready to build Flask Web App.")
