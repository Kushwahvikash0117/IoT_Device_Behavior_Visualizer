# app.py
import streamlit as st
import pandas as pd
import joblib
import tensorflow as tf
from src.viz_helpers import radar_chart, timeseries_plot, tsne_scatter
from datetime import datetime

st.set_page_config(page_title="IoT Device Behavior Visualizer", layout="wide")
st.title("🔍 IoT Device Behavior Visualizer — Anomaly & Clustering")

# Load precomputed data
df = pd.read_csv("data/features_with_scores.csv", parse_dates=["window_start"])
feature_cols = joblib.load("models/feature_cols.pkl")
scaler = joblib.load("models/scaler.pkl")
autoenc = tf.keras.models.load_model("models/autoencoder.keras")
kmeans = joblib.load("models/kmeans.pkl")

# Sidebar controls
st.sidebar.header("Controls")
device_list = sorted(df["device_id"].unique())
sel_device = st.sidebar.selectbox("Select device", device_list)
threshold = float(df[df["label"]==0]["reconstruction_error"].quantile(0.95))
st.sidebar.write(f"Anomaly threshold (95thpct normal): {threshold:.4f}")

# device view
st.header(f"Device: {sel_device}")
dev_df = df[df["device_id"]==sel_device].sort_values("window_start")
# show anomaly timeline
st.subheader("Anomaly Timeline")
st.write("Red = predicted anomaly (reconstruction error > threshold).")
timeline = dev_df[["window_start","reconstruction_error","label","anomaly_pred"]]
st.line_chart(timeline.set_index("window_start")["reconstruction_error"])

# show radar of latest window
st.subheader("Latest Window Radar")
latest = dev_df.sort_values("window_start").iloc[-1]
# choose small set of normalized features to show
radar_features = [
    "packet_rate_mean","bytes_sent_mean","num_ports_mean","dns_queries_mean","cpu_pct_mean","mem_pct_mean"
]
# normalize for display (0..1)
vals = []
for f in radar_features:
    vals.append(latest.get(f,0))
# create a temporary series with scaled values (normalize by max across dataset)
norm = {}
for f in radar_features:
    maxv = df[f].max() if f in df.columns else 1
    norm[f] = latest.get(f,0)/ (maxv+1e-9)
s_series = pd.Series({f: norm[f] for f in radar_features})
fig_radar = radar_chart(s_series, radar_features, title=f"{sel_device} — latest window (normalized)")
st.plotly_chart(fig_radar, use_container_width=True)

# show cluster scatter
st.subheader("Behavior Clusters (t-SNE)")
fig_tsne = tsne_scatter(df, color_col="cluster")
st.plotly_chart(fig_tsne, use_container_width=True)

# top anomalous windows table
st.subheader("Top anomalous windows (predicted)")
top_anom = df.sort_values("reconstruction_error", ascending=False).head(20)
st.dataframe(top_anom[["device_id","window_start","reconstruction_error","anomaly_pred","label"]])

st.markdown("---")
st.caption("Model: Autoencoder (trained on normal windows). Clusters: KMeans on encoder output.")
