# src/predict.py
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

def load_artifacts():
    scaler = joblib.load("models/scaler.pkl")
    autoenc = tf.keras.models.load_model("models/autoencoder")
    feature_cols = joblib.load("models/feature_cols.pkl")
    kmeans = joblib.load("models/kmeans.pkl")
    return scaler, autoenc, feature_cols, kmeans

def score_window(row):
    scaler, autoenc, feature_cols, kmeans = load_artifacts()
    x = row[feature_cols].fillna(0).values.reshape(1,-1)
    xs = scaler.transform(x)
    recon = autoenc.predict(xs)
    mse = np.mean(np.square(xs - recon))
    # load df to get threshold (or recompute)
    df = pd.read_csv("data/features_with_scores.csv")
    thresh = df[df["label"]==0]["reconstruction_error"].quantile(0.95)
    cluster = kmeans.predict(encoder_predict(xs)) if False else None
    return {"mse": float(mse), "threshold": float(thresh), "is_anomaly": int(mse>thresh)}

# helper: if need encoder predictions
def encoder_predict(xs):
    autoenc = tf.keras.models.load_model("models/autoencoder")
    # encoder model wasn't saved separately in this simplified wrapper; 
    # if you saved encoder earlier, load it instead (encoder = keras.Model(...))
    # Here we just use autoencoder to get recon and compute diffs; cluster not used.
    return np.zeros((xs.shape[0],4))
