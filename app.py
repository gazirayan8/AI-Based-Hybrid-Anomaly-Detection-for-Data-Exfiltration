import os
import joblib
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template, send_file

# Initialize Flask App
app = Flask(__name__)

# Paths for models
MODELS_DIR = "models"
XGB_PATH = os.path.join(MODELS_DIR, "xgb_model.pkl")
LE_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
IF_PATH = os.path.join(MODELS_DIR, "iso_forest.pkl")
AE_PATH = os.path.join(MODELS_DIR, "autoencoder.h5")
AE_THRESHOLD_PATH = os.path.join(MODELS_DIR, "ae_threshold.pkl")

# Global variables to hold loaded models
xgb_model = None
le = None
scaler = None
iso_forest = None
autoencoder = None
ae_threshold = None

def load_models():
    global xgb_model, le, scaler, iso_forest, autoencoder, ae_threshold
    
    # Delay TensorFlow import to speed up initial startup if called elsewhere
    import tensorflow as tf
    
    print("Loading models into memory...")
    if os.path.exists(XGB_PATH):
        xgb_model = joblib.load(XGB_PATH)
        print("XGBoost model loaded.")
    if os.path.exists(LE_PATH):
        le = joblib.load(LE_PATH)
        print("Label encoder loaded.")
    if os.path.exists(SCALER_PATH):
        scaler = joblib.load(SCALER_PATH)
        print("Scaler loaded.")
    if os.path.exists(IF_PATH):
        iso_forest = joblib.load(IF_PATH)
        print("Isolation Forest loaded.")
    if os.path.exists(AE_THRESHOLD_PATH):
        ae_threshold = joblib.load(AE_THRESHOLD_PATH)
        print(f"Autoencoder threshold loaded: {ae_threshold}")
    if os.path.exists(AE_PATH):
        autoencoder = tf.keras.models.load_model(AE_PATH)
        print("Autoencoder model loaded.")

# Exact Decision Engine requested by the user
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

@app.route('/')
def index():
    # Render main dashboard page
    return render_template("index.html")

@app.route('/download_sample')
def download_sample():
    sample_path = "sample_data.csv"
    if os.path.exists(sample_path):
        return send_file(sample_path, as_attachment=True, download_name="sample_ids_data.csv")
    else:
        return jsonify({"error": "Sample data file not generated yet. Please run training first."}), 404

@app.route('/upload', methods=['POST'])
def upload_file():
    global xgb_model, le, scaler, iso_forest, autoencoder, ae_threshold
    
    # Lazy load models if they are not loaded yet
    if xgb_model is None or autoencoder is None:
        try:
            load_models()
        except Exception as e:
            return jsonify({"error": f"Failed to load trained models: {str(e)}"}), 500
            
    if 'file' not in request.files:
        print("[Upload Error] No file part in request.files")
        return jsonify({"error": "No file part in request"}), 400
        
    file = request.files['file']
    if file.filename == '':
        print("[Upload Error] Empty filename selected")
        return jsonify({"error": "No file selected"}), 400
        
    if not file.filename.lower().endswith('.csv'):
        print(f"[Upload Error] Invalid file extension: {file.filename}")
        return jsonify({"error": f"Invalid file type '{file.filename}'. Only CSV files are accepted."}), 400
        
    try:
        df = pd.read_csv(file)
        
        # Standardize column headers: strip whitespace and convert to uppercase
        df.columns = df.columns.str.strip().str.upper()
        
        # Verify required features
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
        
        missing = [f for f in features if f not in df.columns]
        if missing:
            print(f"[Upload Error] CSV missing columns: {missing}")
            return jsonify({"error": f"Uploaded CSV is missing required columns: {', '.join(missing)}"}), 400
            
        # Clean data (replace nan/inf in features)
        df_clean = df.copy()
        df_clean.replace([np.inf, -np.inf], np.nan, inplace=True)
        # We fill NaNs with 0 to keep the same number of rows as uploaded,
        # so the user gets a prediction for every row they uploaded.
        df_clean[features] = df_clean[features].fillna(0)
        
        X = df_clean[features]
        
        # 1. Supervised Pipeline (XGBoost)
        xgb_probs = xgb_model.predict_proba(X)
        xgb_pred_indices = np.argmax(xgb_probs, axis=1)
        xgb_confidences = np.max(xgb_probs, axis=1)
        xgb_pred_labels = le.classes_[xgb_pred_indices]
        
        # 2. Unsupervised Pipeline (Isolation Forest & Autoencoder)
        X_scaled = scaler.transform(X)
        
        # Isolation Forest
        if_preds = iso_forest.predict(X_scaled)
        if_anomaly = np.where(if_preds == 1, 0, 1)
        
        # Autoencoder
        ae_preds = autoencoder.predict(X_scaled)
        ae_mse = np.mean(np.square(X_scaled - ae_preds), axis=1)
        ae_anomaly = np.where(ae_mse > ae_threshold, 1, 0)
        
        # 3. Decision Engine
        results = []
        stats = {
            "total": len(df),
            "NORMAL": 0,
            "STATISTICAL_ANOMALY": 0,
            "SUSPICIOUS_ACTIVITY": 0,
            "POTENTIAL_DATA_EXFILTRATION": 0,
            "KNOWN_ATTACK": 0,
            "LOW": 0,
            "MEDIUM": 0,
            "HIGH": 0,
            "CRITICAL": 0
        }
        
        for i in range(len(df)):
            attack = str(xgb_pred_labels[i])
            confidence = float(xgb_confidences[i])
            if_anom = int(if_anomaly[i])
            ae_anom = int(ae_anomaly[i])
            
            # Execute Decision Engine
            decision_res = decision_engine(attack, confidence, if_anom, ae_anom)
            dec = decision_res["decision"]
            risk = decision_res["risk"]
            
            # Update Statistics
            stats[dec] += 1
            stats[risk] += 1
            
            # Build Row Details
            row_detail = {
                "id": i + 1,
                "L4_SRC_PORT": int(df.iloc[i]["L4_SRC_PORT"]),
                "L4_DST_PORT": int(df.iloc[i]["L4_DST_PORT"]),
                "PROTOCOL": int(df.iloc[i]["PROTOCOL"]),
                "L7_PROTO": int(df.iloc[i]["L7_PROTO"]),
                "IN_BYTES": int(df.iloc[i]["IN_BYTES"]),
                "OUT_BYTES": int(df.iloc[i]["OUT_BYTES"]),
                "IN_PKTS": int(df.iloc[i]["IN_PKTS"]),
                "OUT_PKTS": int(df.iloc[i]["OUT_PKTS"]),
                "TCP_FLAGS": int(df.iloc[i]["TCP_FLAGS"]),
                "FLOW_DURATION_MILLISECONDS": int(df.iloc[i]["FLOW_DURATION_MILLISECONDS"]),
                "supervised_attack": attack,
                "supervised_confidence": round(confidence, 4),
                "if_anomaly": bool(if_anom),
                "ae_anomaly": bool(ae_anom),
                "decision": dec,
                "risk": risk
            }
            
            # If CSV has a ground truth column 'Attack', record it for analysis
            if "Attack" in df.columns:
                row_detail["actual_attack"] = str(df.iloc[i]["Attack"])
                
            results.append(row_detail)
            
        return jsonify({
            "status": "success",
            "stats": stats,
            "results": results
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Error processing file: {str(e)}"}), 500

if __name__ == '__main__':
    # Try loading models on startup
    try:
        load_models()
    except Exception as e:
        print("Models could not be pre-loaded, will lazy load on first request. Reason:", e)
        
    print("Starting Flask web server on port 5000...")
    app.run(host="0.0.0.0", port=5000, debug=True)
