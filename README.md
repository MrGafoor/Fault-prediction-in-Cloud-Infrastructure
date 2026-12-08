# Explainable Machine Learning for Multi-Class Fault Detection and Prediction in Kubernetes Using Temporal Features

An end-to-end, explainable Machine Learning monitoring and multi-class fault detection system for Kubernetes clusters. Real-time cluster telemetry (`cpu`, `memory`, `rx`, `tx`) is collected from Prometheus (`cAdvisor` + `node-exporter`), enriched into 16 rolling temporal features (`window=4` at 15 s intervals), classified across 5 states (`Normal`, `CPU`, `Memory`, `RX`, `TX`) using our primary **Random Forest** model (`fault_model.pkl`), explained via **SHAP TreeExplainer**, and visualized across **Streamlit** and **Grafana**.

---

## 1. System Architecture

```text
Minikube Cluster (cAdvisor + node-exporter, 10s scrape interval)
   │
   ▼
Prometheus (kube-prometheus-stack, port-forwarded to localhost:9091)
   │  ▲
   │  │ ServiceMonitor (monitoring/fastapi-fault-detector -> 192.168.65.254:8000/metrics, 15s)
   ▼  │
FastAPI Inference Service (live_prediction.py, port 8000)
   ├─ 16 Temporal Feature Buffer (window=4, 15s dedup, 45s gap reset)
   ├─ Random Forest Classifier (fault_model.pkl) + SHAP TreeExplainer
   └─ Endpoints: /predict, /health, /metrics (Prometheus), /grafana_status (JSON), /reset_buffer
   │
   ├──────────────────────────────┐
   ▼                              ▼
Streamlit Dashboard (:8501)    Grafana (:3000)
(streamlit_app.py)             (Datasource: prometheus @ localhost:9091, grafana_dashboard.json)
```

---

## 2. Project Files (Core)

| File | Purpose |
|---|---|
| `feature_engineering.py` | 16 temporal feature computation and `LiveTemporalFeatureBuffer` (`window=4`, `max_gap_seconds=45.0`) |
| `ml_model.py` | Group-aware ML training/evaluation pipeline (`StratifiedGroupKFold` CV, ablation, baselines, IEEE outputs) |
| `live_prediction.py` | FastAPI inference, SHAP explanation, latency breakdown, and Prometheus `/metrics` service |
| `streamlit_app.py` | Interactive Streamlit UI (Overview, Prediction + SHAP, Fault Timeline, Root Cause Analysis) |
| `grafana_dashboard.json` | Importable Grafana dashboard for CPU, Memory, RX/TX, fault status/class, confidence, and latency |
| `fault_model.pkl` / `model_metadata.json` | Frozen primary Random Forest model and metadata (`early_prediction_validated = false`) |
| `fault_model_v1.pkl` / `model_metadata_v1.json` | Frozen v1 Random Forest baseline preserved for before/after comparison |
| `final_kubernetes_dataset_v2.csv` | Merged 1,040-row training/evaluation dataset (`final_kubernetes_dataset.csv` + `supplemental_kubernetes_dataset.csv`) |
| `independent_validation_c1.csv` / `independent_validation_c2.csv` | Live Phase C1 (Normal workloads) and Phase C2 (CPU/Memory/RX/TX fault runs) validation logs |
| `requirements.txt` | Python dependencies |

---

## 3. Required Dependencies

- **System & Kubernetes:** Windows 10/11, Docker Desktop, Minikube (`v1.34.0`), `kubectl`, `kube-prometheus-stack` (`monitoring` namespace), Grafana (`v12.3.1` on port `3000`).
- **Python (3.9+):** Install via `pip install -r requirements.txt`:
  `streamlit`, `pandas`, `numpy`, `scikit-learn`, `joblib`, `requests`, `fastapi`, `uvicorn`, `matplotlib`, `seaborn`, `scipy`, `xgboost`, `shap`.

---

## 4. Exact Windows CMD Startup Commands

Run each component in its own Windows Command Prompt (`cmd.exe`) window inside the project directory:

1. **Verify Docker Desktop & start Minikube (if not already running):**
   ```cmd
   docker info
   minikube status || minikube start
   ```

2. **Verify/Start Grafana Windows service (if not already running):**
   ```cmd
   net start Grafana
   ```

3. **Port-forward Prometheus (`monitoring` namespace → `localhost:9091`):**
   ```cmd
   kubectl port-forward -n monitoring svc/monitoring-kube-prometheus-prometheus 9091:9090
   ```

4. **Start the FastAPI backend (binds `0.0.0.0:8000` so both localhost and Minikube Prometheus can reach `/metrics`):**
   ```cmd
   cd /d "c:\Users\dell\OneDrive\ドキュメント\projects\major_project_data"
   python -m uvicorn live_prediction:app --host 0.0.0.0 --port 8000
   ```

5. **Start the Streamlit dashboard (`localhost:8501`):**
   ```cmd
   cd /d "c:\Users\dell\OneDrive\ドキュメント\projects\major_project_data"
   python -m streamlit run streamlit_app.py --server.port 8501 --server.headless true
   ```

*(Optional)* To import the unified ML + telemetry dashboard into Grafana UI (`http://localhost:3000`), sign in to Grafana → **Dashboards → Import** → upload `grafana_dashboard.json`.

---

## 5. Application URLs

| Service | URL |
|---|---|
| **Streamlit Interactive Dashboard** | http://localhost:8501 |
| **FastAPI Health Check** | http://localhost:8000/health |
| **FastAPI Live Prediction & SHAP** | http://localhost:8000/predict?explain=true |
| **FastAPI Prometheus `/metrics`** | http://localhost:8000/metrics |
| **FastAPI Grafana JSON Status** | http://localhost:8000/grafana_status |
| **FastAPI Swagger API Docs** | http://localhost:8000/docs |
| **Prometheus UI** | http://localhost:9091 |
| **Grafana Dashboard** | http://localhost:3000 |

---

## 6. Dataset & Offline Random Forest Performance

- **Dataset (`final_kubernetes_dataset_v2.csv`):**
  - **1,040 raw observations** across **36 experimental runs** (`800` original observations from 28 runs in `final_kubernetes_dataset.csv` + `240` supplemental observations from 8 runs in `supplemental_kubernetes_dataset.csv`).
  - **784 supervised observations** (`516` train across 24 runs; `268` held-out test across 12 runs) and **256 unlabelled recovery observations** excluded from supervised training/evaluation.
  - Class counts (`784` labelled): `Normal = 476`, `CPU = 66`, `Memory = 66`, `RX = 88`, `TX = 88`.
  - Features (`16` total): `cpu`, `memory`, `rx`, `tx` plus 4-sample (`60 s`) rolling `*_mean`, `*_std`, and `*_diff`.
- **Offline Held-Out Evaluation (`Random Forest`, primary pre-specified model; `n_estimators=200`, `min_samples_leaf=1`, `max_depth=None`):**
  - Training 4-fold `StratifiedGroupKFold` CV Macro F1: **81.68% ± 5.59%** *(SVM RBF/Linear achieved 82.35% ± 6.55% CV Macro F1 and is retained alongside Decision Tree, Logistic Regression, XGBoost, and Threshold Baseline in comparative benchmarks)*.
  - Test Accuracy: **92.16%** | Macro Precision: **93.78%** | Macro Recall: **85.93%** | Macro F1: **89.45%** | Weighted F1: **91.94%**.
  - Normal False Alarm Rate (held-out split): **0.63%** (`1/158`); batch inference latency: **39.01 ms**.

---

## 7. Independent Live Validation Results (Preliminary)

Both frozen models (`fault_model_v1.pkl` vs `fault_model.pkl`) were evaluated on live Minikube telemetry without retraining or threshold changes:

- **Phase C1 (`independent_validation_c1.csv`, `N = 120` Normal observations across 4 workloads):**
  - Active HTTP traffic FAR dropped from **18/30 (60.00%)** (`v1`) to **2/30 (6.67%)** (`v2`).
  - Overall Normal FAR dropped from **107/120 (89.17%)** (`v1`) to **58/120 (48.33%)** (`v2`).
- **Phase C2 (`independent_validation_c2.csv`, `N = 64` observations across 1 run each of CPU, Memory, RX, TX; `4` baseline + `8` fault + `4` recovery):**
  - Labelled Phase C2 (`N = 48`): `v2` RF achieved **50.00% Accuracy**, **34.49% Macro F1**, **18.75% baseline FAR** (`3/16`), **34.38% exact-class fault recall** (`11/32`), and **75.00% any-fault detection** (`24/32`), outperforming `v1` (`37.50%` Accuracy, `26.18%` Macro F1, `50.00%` FAR, `31.25%` exact, `68.75%` any-fault).
  - Combined Labelled C1 + C2 (`N = 168`): `v2` RF achieved **51.19% Accuracy**, **24.86% Macro F1**, **44.85% FAR** (`61/136`) vs `v1` **18.45% Accuracy**, **13.14% Macro F1**, **84.56% FAR** (`115/136`).
  - Combined Mean / p95 API Latency (`N = 184`): Prometheus `53.84 / 113.67 ms`, RF inference `98.73 / 168.80 ms`, SHAP `7.06 / 13.68 ms`, End-to-End `163.61 / 264.96 ms`.

---

## 8. Known Limitations

1. **Cluster Baseline Shift Sensitivity:** Live Minikube background memory (`2.37–2.65 GB`) and idle CPU (`0.23–0.32` cores) differ from the original `CPU` (`2.13–2.20 GB`) and `Normal` (`med 0.103` cores) training distributions, causing idle-CPU→`Memory` false alarms and `CPU`→`Memory` misclassifications during Phase C live testing.
2. **TX vs. RX Confusion Under TCP Collapse:** Under 50% `eth0` egress loss on HTTP downloads, both TX and RX drop symmetrically, and `v2` flagged `7/8` fault samples as `RX` rather than `TX` (`15.4 s` anomaly detection delay).
3. **`early_prediction_validated = false`:** Horizon-specific lead-time early fault prediction remains unvalidated and disabled in live endpoints.
4. **Single-Cluster Scope:** Results reflect preliminary validation on a single local Minikube cluster (`2` vCPU, `4 GiB` RAM) with `1` run per fault class in Phase C2 and do not demonstrate cross-cluster generalization.
5. **Local HTTP Proxy Bypass:** Environments with local proxy variables (`http_proxy`/`https_proxy`) require `trust_env = False` on localhost HTTP sessions (already implemented in `live_prediction.py` and `streamlit_app.py`).

---

## 9. Shutdown Commands

Run in Windows Command Prompt (`cmd.exe`) when finished demonstrating:

```cmd
REM 1. Stop FastAPI and Streamlit (recommended: press Ctrl+C in their terminals, or run:)
powershell -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -match 'uvicorn|streamlit' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"

REM 2. Stop kubectl port-forward (press Ctrl+C in its terminal, or run:)
taskkill /F /IM kubectl.exe 2>nul

REM 3. Optional: Stop Grafana Windows service and Minikube
net stop Grafana
minikube stop
```
