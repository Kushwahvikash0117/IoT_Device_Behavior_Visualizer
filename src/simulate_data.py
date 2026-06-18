# src/simulate_data.py
"""
Simulate IoT telemetry for multiple devices and save to data/iot_telemetry.csv
Columns: timestamp, device_id, packet_rate, bytes_sent, num_ports, dns_queries, cpu_pct, mem_pct, is_anomaly
"""
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import random

random.seed(42)
np.random.seed(42)

os.makedirs("data", exist_ok=True)

def simulate_device_series(device_id, start_time, minutes=24*60, baseline=None, anomaly_windows=[]):
    """
    Simulate minute-level telemetry for one device.
    baseline: dict of baseline means
    anomaly_windows: list of (start_minute, end_minute, anomaly_type)
    """
    t = []
    packet_rate = []
    bytes_sent = []
    num_ports = []
    dns_queries = []
    cpu = []
    mem = []
    is_anomaly = []

    for minute in range(minutes):
        ts = start_time + timedelta(minutes=minute)

        # Baseline values
        br = baseline or {
            "packet_rate": np.random.poisson(50),
            "bytes_sent": np.random.normal(2000, 300),
            "num_ports": np.random.poisson(5),
            "dns_queries": np.random.poisson(2),
            "cpu": np.clip(np.random.normal(20, 5), 1, 95),
            "mem": np.clip(np.random.normal(30, 7), 1, 95),
        }

        # Normal noise
        pr = max(0, int(np.random.normal(br["packet_rate"], br["packet_rate"]*0.1)))
        bs = max(0, int(np.random.normal(br["bytes_sent"], br["bytes_sent"]*0.15)))
        npf = max(0, int(np.random.normal(br["num_ports"], 1)))
        dq = max(0, int(np.random.normal(br["dns_queries"], 1)))
        cp = np.clip(np.random.normal(br["cpu"], 3), 0, 100)
        memu = np.clip(np.random.normal(br["mem"], 4), 0, 100)

        # Anomaly flag
        anomaly_flag = 0

        # Check anomaly windows
        for (a0, a1, a_type) in anomaly_windows:
            if a0 <= minute <= a1:
                anomaly_flag = 1
                if a_type == "ddos":
                    pr *= 5
                    bs *= 8
                    dq *= 2
                elif a_type == "scan":
                    npf *= 8
                elif a_type == "malware":
                    cp = min(100, cp + 40)
                    memu = min(100, memu + 30)
                elif a_type == "data_exfil":
                    bs *= 12
                elif a_type == "dns_amp":
                    dq *= 10

        # Append values
        t.append(ts)
        packet_rate.append(int(pr))
        bytes_sent.append(int(bs))
        num_ports.append(int(npf))
        dns_queries.append(int(dq))
        cpu.append(float(round(cp, 2)))
        mem.append(float(round(memu, 2)))
        is_anomaly.append(anomaly_flag)

    df = pd.DataFrame({
        "timestamp": t,
        "device_id": device_id,
        "packet_rate": packet_rate,
        "bytes_sent": bytes_sent,
        "num_ports": num_ports,
        "dns_queries": dns_queries,
        "cpu_pct": cpu,
        "mem_pct": mem,
        "is_anomaly": is_anomaly
    })

    return df


def main():
    N = 30
    minutes = 24 * 60
    start = datetime.now().replace(second=0, microsecond=0) - timedelta(days=1)

    dfs = []

    for i in range(N):
        device_id = f"device_{i:03d}"

        # Baseline randomization
        baseline = {
            "packet_rate": np.random.randint(20, 150),
            "bytes_sent": np.random.randint(500, 5000),
            "num_ports": np.random.randint(1, 8),
            "dns_queries": np.random.randint(0, 4),
            "cpu": np.random.uniform(5, 40),
            "mem": np.random.uniform(10, 60),
        }

        # Inject anomaly in approx 30% devices
        if np.random.rand() < 0.3:
            start_min = np.random.randint(60, minutes - 120)
            end_min = start_min + np.random.randint(5, 120)
            a_type = np.random.choice(["ddos", "scan", "malware", "data_exfil", "dns_amp"])
            anomaly_windows = [(start_min, min(end_min, minutes - 1), a_type)]
        else:
            anomaly_windows = []   # <-- FIX: use empty list instead of None

        df = simulate_device_series(
            device_id,
            start,
            minutes=minutes,
            baseline=baseline,
            anomaly_windows=anomaly_windows
        )

        dfs.append(df)

    full = pd.concat(dfs).reset_index(drop=True)
    full.to_csv("data/iot_telemetry.csv", index=False)
    print("Simulated telemetry saved to data/iot_telemetry.csv")


if __name__ == "__main__":
    main()
