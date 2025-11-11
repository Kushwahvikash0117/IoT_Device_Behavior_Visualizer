# src/features.py
"""
Read data/iot_telemetry.csv and produce aggregated feature windows
Saves features to data/features.csv
"""
import pandas as pd
import numpy as np
import os

os.makedirs("data", exist_ok=True)

def make_features(input_csv="data/iot_telemetry.csv", out_csv="data/features.csv", window_minutes=5):
    df = pd.read_csv(input_csv, parse_dates=["timestamp"])
    # round timestamp down to window
    df["window_start"] = df["timestamp"].dt.floor(f"{window_minutes}T")
    agg_funcs = {
        "packet_rate": ["mean","max","std","sum"],
        "bytes_sent": ["mean","max","std","sum"],
        "num_ports": ["mean","max","std"],
        "dns_queries": ["mean","max","std"],
        "cpu_pct": ["mean","max","std"],
        "mem_pct": ["mean","max","std"],
        "is_anomaly": ["max"]  # if any minute had anomaly => window anomaly
    }
    grouped = df.groupby(["device_id","window_start"]).agg(agg_funcs)
    # flatten columns
    grouped.columns = ["_".join(col).strip() for col in grouped.columns.values]
    grouped = grouped.reset_index()

    # add derived features
    grouped["packet_rate_sum_div_bytes_sum"] = grouped["packet_rate_sum"] / (grouped["bytes_sent_sum"] + 1)
    grouped["cpu_mem_ratio"] = grouped["cpu_pct_mean"] / (grouped["mem_pct_mean"] + 1)

    # rename target
    grouped = grouped.rename(columns={"is_anomaly_max": "label"})
    # label is 0/1
    grouped["label"] = grouped["label"].fillna(0).astype(int)

    grouped.to_csv(out_csv, index=False)
    print(f"Features saved to {out_csv}, shape={grouped.shape}")
    return grouped

if __name__ == "__main__":
    make_features()
