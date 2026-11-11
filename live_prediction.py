from fastapi import FastAPI
import requests
import joblib
import pandas as pd
import os

print("Starting API...")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))

app = FastAPI(title="Live Fault Prediction API")

PROM_URL = "http://localhost:9090/api/v1/query"

def query_prometheus(query):
    r = requests.get(PROM_URL, params={"query": query})
    result = r.json()["data"]["result"]
    if not result:
        return 0.0
    return float(result[0]["value"][1])

@app.get("/predict")
def predict_fault():
    cpu = query_prometheus('sum(rate(container_cpu_usage_seconds_total[1m]))')
    memory = query_prometheus('sum(container_memory_working_set_bytes)')
    rx = query_prometheus('sum(rate(node_network_receive_bytes_total[1m]))')
    tx = query_prometheus('sum(rate(node_network_transmit_bytes_total[1m]))')

    df = pd.DataFrame(
        [[cpu, memory, rx, tx]],
        columns=["Cpu", "Memory", "RX_value", "TX_value"]
    )

    scaled = scaler.transform(df)
    prediction = model.predict(scaled)[0]

    return {
        "cpu": cpu,
        "memory": memory,
        "rx": rx,
        "tx": tx,
        "prediction": "FAULT" if prediction == 1 else "NORMAL"
    }
