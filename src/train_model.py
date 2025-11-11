# src/train_model.py
"""
Train autoencoder on normal behavior and compute anomaly scores.
Saves scaler and autoencoder model to models/
Also computes clusters (KMeans) and t-SNE coordinates for visualization
"""
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
import joblib
import tensorflow as tf
from tensorflow import keras

os.makedirs("models", exist_ok=True)
os.makedirs("visuals", exist_ok=True)

# load features
df = pd.read_csv("data/features.csv")
print("Loaded features:", df.shape)

# select feature columns (exclude device_id, window_start, label)
exclude = ["device_id","window_start","label"]
feature_cols = [c for c in df.columns if c not in exclude]
X = df[feature_cols].fillna(0).values
y = df["label"].values

# scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, "models/scaler.pkl")
print("Scaler saved.")

# Train autoencoder on normal windows (label==0)
X_train = X_scaled[y==0]
input_dim = X_train.shape[1]
latent_dim = max(4, int(input_dim/3))

# Build autoencoder
def build_autoencoder(input_dim, latent_dim):
    inputs = keras.Input(shape=(input_dim,))
    x = keras.layers.Dense(int(input_dim*0.75), activation="relu")(inputs)
    x = keras.layers.Dense(int(input_dim*0.5), activation="relu")(x)
    latent = keras.layers.Dense(latent_dim, activation="relu")(x)
    x = keras.layers.Dense(int(input_dim*0.5), activation="relu")(latent)
    x = keras.layers.Dense(int(input_dim*0.75), activation="relu")(x)
    outputs = keras.layers.Dense(input_dim, activation="linear")(x)
    model = keras.Model(inputs, outputs, name="autoencoder")
    encoder = keras.Model(inputs, latent, name="encoder")
    model.compile(optimizer="adam", loss="mse")
    return model, encoder

autoenc, encoder = build_autoencoder(input_dim, latent_dim)
autoenc.summary()

# Train
history = autoenc.fit(X_train, X_train, epochs=25, batch_size=128, validation_split=0.1, verbose=2)
autoenc.save("models/autoencoder.keras")
print("Autoencoder saved to models/autoencoder")

# Compute reconstruction error for all windows
X_all_scaled = X_scaled
recon = autoenc.predict(X_all_scaled)
mse = np.mean(np.square(X_all_scaled - recon), axis=1)
df["reconstruction_error"] = mse
# compute anomaly threshold: e.g. 95th percentile of normal errors
threshold = np.percentile(mse[y==0], 95)
df["anomaly_pred"] = (df["reconstruction_error"] > threshold).astype(int)
print("Threshold:", threshold)
print("Anomaly counts (predicted):", df["anomaly_pred"].sum(), " true labels:", df["label"].sum())

# Clustering on encodings
encoded = encoder.predict(X_all_scaled)
k = 4
kmeans = KMeans(n_clusters=k, random_state=42)
clusters = kmeans.fit_predict(encoded)
df["cluster"] = clusters
joblib.dump(kmeans, "models/kmeans.pkl")
print("KMeans saved.")

# t-SNE for 2D visualization (may be slow)
tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=800)
tsne_coords = tsne.fit_transform(encoded)
df["tsne_0"] = tsne_coords[:,0]
df["tsne_1"] = tsne_coords[:,1]

# Save labeled df for viz
df.to_csv("data/features_with_scores.csv", index=False)
print("Saved features_with_scores.csv for visualization.")

# Save model artifacts
joblib.dump(feature_cols, "models/feature_cols.pkl")
print("Feature columns saved.")
