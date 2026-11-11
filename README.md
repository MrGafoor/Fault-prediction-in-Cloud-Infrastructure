# 🚀 Kubernetes Fault Prediction Dashboard

An end-to-end Machine Learning-powered monitoring and fault prediction dashboard for Kubernetes clusters. This system monitors real-time cluster metrics via Prometheus and predicts system faults (CPU, Memory, Network RX/TX) using trained Machine Learning models (Random Forest).

---

## 📌 Features

- **Real-Time Cluster Telemetry**: Queries Prometheus API for live metrics:
  - CPU usage (`container_cpu_usage_seconds_total`)
  - Memory consumption (`container_memory_usage_bytes`)
  - Network Receive (`node_network_receive_bytes_total`)
  - Network Transmit (`node_network_transmit_bytes_total`)
- **Automated Fault Detection**: Machine Learning model trained on historical telemetry to classify status as `NORMAL` or `FAULT`.
- **Root Cause Analysis (RCA)**: Pinpoints whether faults stem from CPU, Memory, or Network bottlenecks.
- **Recommended Recovery Actions**: Suggests immediate `kubectl` remediation commands (e.g., pod restart, deployment rollout).
- **Interactive UI**: Clean Streamlit dashboard with Light/Dark mode, fault timeline history, and root cause distributions.
- **FastAPI Endpoint**: Independent REST API for live fault predictions.

---

## 🛠️ Project Structure

```text
├── ml_model.py              # ML model training and evaluation script
├── live_prediction.py       # FastAPI microservice for predictions
├── streamlit_app.py         # Streamlit interactive dashboard
├── fix_dataset.py           # Dataset preprocessing script
├── fault_model.pkl          # Trained Random Forest classifier
├── scaler.pkl               # Fitted StandardScaler
├── dataset_fixed.csv        # Preprocessed dataset
├── fault_history.csv        # Fault event log
├── run_app.bat              # Quick start launcher
├── requirements.txt         # Python dependencies
├── .env.example             # Template for environment variables
└── .gitignore               # Security & ignore rules (blocks API leaks & artifacts)
```

---

## 🚀 Getting Started

### 1. Prerequisites

- Python 3.9+
- Docker & Minikube (or any running Kubernetes cluster)
- Prometheus & Grafana installed and configured in your cluster

### 2. Installation

Clone this repository and install dependencies:

```bash
git clone <YOUR_REPOSITORY_URL>
cd major_project_data
pip install -r requirements.txt
```

### 3. Start Monitoring Infrastructure

1. **Start Grafana**:
   ```cmd
   net start Grafana
   ```
2. **Start Minikube**:
   ```cmd
   minikube start
   ```
3. **Port-forward Prometheus**:
   ```cmd
   kubectl port-forward -n monitoring svc/monitoring-kube-prometheus-prometheus 9091:9090
   ```

### 4. Run the Dashboard

Launch the Streamlit app:

```bash
python -m streamlit run streamlit_app.py
```
Or execute `run_app.bat` on Windows.

---

## 🔒 Security

- No sensitive API keys or credentials are included in this repository.
- Sensitive environment configurations should be stored in a `.env` file (see `.env.example`).
- Keep `.gitignore` updated to prevent any unintentional leak of credentials.

