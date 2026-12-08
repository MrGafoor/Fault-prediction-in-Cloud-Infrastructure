"""
FastAPI microservice for live multi-class Kubernetes fault detection and explainability.

Queries Prometheus (default localhost:9091), maintains a causal rolling temporal
feature buffer shared with offline training (`feature_engineering.py`) at a consistent
15-second sampling interval (preventing duplicate observations on repeated API calls),
runs the CV-selected multi-class classifier, and exposes REST JSON and Prometheus
exposition (`/metrics`) endpoints with separated latency measurements.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import requests
import shap
from fastapi import FastAPI, Query
from fastapi.responses import PlainTextResponse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from feature_engineering import (
    DEFAULT_WINDOW_SIZE,
    TEMPORAL_FEATURES,
    LiveTemporalFeatureBuffer,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

METADATA_PATH = os.path.join(BASE_DIR, "model_metadata.json")
MODEL_PATH = os.path.join(BASE_DIR, "fault_model.pkl")
FALLBACK_MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

with open(METADATA_PATH, "r", encoding="utf-8") as f:
    MODEL_METADATA: Dict[str, Any] = json.load(f)

CLASS_NAMES: List[str] = MODEL_METADATA.get("class_names", ["Normal", "CPU", "Memory", "RX", "TX"])
WINDOW_SIZE: int = int(MODEL_METADATA.get("window_size", DEFAULT_WINDOW_SIZE))
SAMPLE_INTERVAL_SECONDS: float = float(os.getenv("SAMPLE_INTERVAL_SECONDS", "15.0"))
EARLY_VALIDATED: bool = bool(MODEL_METADATA.get("early_prediction_validated", False))
EARLY_NOTE: str = MODEL_METADATA.get(
    "early_prediction_note",
    "Early fault warning is not validated on abrupt-injection baselines.",
)

model_file = MODEL_PATH if os.path.exists(MODEL_PATH) else FALLBACK_MODEL_PATH
model = joblib.load(model_file)


def _init_shap_explainer(loaded_model: Any, metadata: Dict[str, Any]):
    """Initialize appropriate SHAP explainer matching the selected model type."""
    scaler = None
    clf = loaded_model
    if isinstance(loaded_model, Pipeline) and "scaler" in loaded_model.named_steps:
        scaler = loaded_model.named_steps["scaler"]
        clf = loaded_model.named_steps["clf"]

    bg_data = metadata.get("shap_background_scaled")
    try:
        if isinstance(clf, (RandomForestClassifier, DecisionTreeClassifier)) or "XGBClassifier" in type(clf).__name__:
            return shap.TreeExplainer(clf), scaler, "tree"
        if isinstance(clf, LogisticRegression) and bg_data:
            return shap.LinearExplainer(clf, np.asarray(bg_data, dtype=float)), scaler, "linear"
        if hasattr(clf, "predict_proba") and bg_data:
            return shap.KernelExplainer(clf.predict_proba, np.asarray(bg_data, dtype=float)), scaler, "kernel"
    except Exception:
        pass
    return None, scaler, "none"


_shap_explainer, _model_scaler, _explainer_kind = _init_shap_explainer(model, MODEL_METADATA)

PROM_URL = os.getenv("PROMETHEUS_URL", "http://localhost:9091/api/v1/query")
_prom_session = requests.Session()
_prom_session.trust_env = False

PROM_QUERIES: Dict[str, str] = {
    "cpu": "sum(rate(container_cpu_usage_seconds_total[1m]))",
    "memory": "sum(container_memory_usage_bytes)",
    "rx": "sum(rate(node_network_receive_bytes_total[1m]))",
    "tx": "sum(rate(node_network_transmit_bytes_total[1m0s]))",
}

app = FastAPI(title="Kubernetes Multi-Class Fault Detection API", version="2.1")

_buffer_lock = threading.Lock()
_feature_buffer = LiveTemporalFeatureBuffer(window=WINDOW_SIZE)
_last_sample_mono: Optional[float] = None
_last_prom_signature: Optional[Tuple[float, ...]] = None
_last_response: Optional[Dict[str, Any]] = None

_last_status: Dict[str, Any] = {
    "status": "initializing",
    "timestamp": None,
    "detection_timestamp_epoch": 0.0,
    "prediction": "UNKNOWN",
    "fault_type": "Unknown",
    "fault_class_id": -1,
    "confidence": 0.0,
    "prometheus_query_latency_ms": 0.0,
    "inference_latency_ms": 0.0,
    "shap_explanation_latency_ms": 0.0,
    "end_to_end_latency_ms": 0.0,
    "early_warning_validated": EARLY_VALIDATED,
    "early_warning_active": False,
    "buffer_samples": 0,
    "buffer_ready": False,
}


def query_prometheus(query: str, timeout_s: float = 4.0) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    """Fetch a scalar metric from Prometheus, returning (value, prom_timestamp, error_message)."""
    try:
        resp = _prom_session.get(PROM_URL, params={"query": query}, timeout=timeout_s)
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        return None, None, f"Prometheus request failed: {exc}"
    except ValueError as exc:
        return None, None, f"Invalid Prometheus JSON response: {exc}"

    if payload.get("status") != "success":
        return None, None, f"Prometheus query returned status={payload.get('status')}"

    result = payload.get("data", {}).get("result", [])
    if not result:
        return None, None, "Prometheus returned empty result series"

    try:
        prom_ts = float(result[0]["value"][0])
        val = float(result[0]["value"][1])
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        return None, None, f"Failed to parse Prometheus metric value: {exc}"

    if not np.isfinite(val) or val < 0.0:
        return None, None, f"Invalid non-finite or negative metric value: {val}"

    return val, prom_ts, None


def _compute_lightweight_explanation(
    X_row: pd.DataFrame,
    pred_class_idx: int,
    top_k: int = 3,
) -> Tuple[List[Dict[str, Any]], float]:
    """Compute top contributing features for the predicted class and return (items, latency_ms)."""
    t0 = time.perf_counter()
    if _shap_explainer is not None:
        try:
            X_eval = (
                pd.DataFrame(_model_scaler.transform(X_row), columns=X_row.columns)
                if _model_scaler is not None
                else X_row
            )
            if _explainer_kind == "kernel":
                sv = _shap_explainer.shap_values(X_eval, nsamples=64, silent=True)
            elif _explainer_kind == "tree":
                sv = _shap_explainer.shap_values(X_eval, check_additivity=False)
            else:
                sv = _shap_explainer.shap_values(X_eval)

            if isinstance(sv, list):
                vec = np.asarray(sv[pred_class_idx])[0]
            else:
                arr = np.asarray(sv)
                if arr.ndim == 3:
                    vec = arr[0, :, pred_class_idx]
                else:
                    vec = arr[0]

            top_idx = np.argsort(np.abs(vec))[::-1][:top_k]
            items = [
                {
                    "feature": TEMPORAL_FEATURES[i],
                    "shap_contribution": round(float(vec[i]), 5),
                    "value": round(float(X_row.iloc[0, i]), 5),
                }
                for i in top_idx
            ]
            return items, float((time.perf_counter() - t0) * 1000.0)
        except Exception:
            pass

    # Fallback: standardized z-score magnitude if scaler exists, else raw feature importance
    if _model_scaler is not None:
        z = np.abs((X_row.values[0] - _model_scaler.mean_) / (_model_scaler.scale_ + 1e-12))
        top_idx = np.argsort(z)[::-1][:top_k]
        items = [
            {
                "feature": TEMPORAL_FEATURES[i],
                "standardized_deviation": round(float(z[i]), 4),
                "value": round(float(X_row.iloc[0, i]), 5),
            }
            for i in top_idx
        ]
        return items, float((time.perf_counter() - t0) * 1000.0)

    return [], float((time.perf_counter() - t0) * 1000.0)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "healthy",
        "selected_model": MODEL_METADATA.get("selected_model"),
        "selection_criterion": MODEL_METADATA.get("selection_criterion"),
        "classes": CLASS_NAMES,
        "window_size": WINDOW_SIZE,
        "sample_interval_seconds": SAMPLE_INTERVAL_SECONDS,
        "buffer_samples": _feature_buffer.count,
        "buffer_ready": _feature_buffer.is_warm,
        "explainer_kind": _explainer_kind,
        "prometheus_url": PROM_URL,
        "early_prediction_validated": EARLY_VALIDATED,
    }


@app.post("/reset_buffer")
def reset_buffer() -> Dict[str, Any]:
    global _last_sample_mono, _last_prom_signature, _last_response
    with _buffer_lock:
        _feature_buffer.reset()
        _last_sample_mono = None
        _last_prom_signature = None
        _last_response = None
    return {"status": "reset", "buffer_samples": 0, "window_size": WINDOW_SIZE}


@app.get("/predict")
def predict_fault(
    explain: bool = Query(default=True, description="Include lightweight SHAP feature attribution"),
    top_k: int = Query(default=3, ge=1, le=16, description="Number of SHAP feature contributions to return"),
    force_sample: bool = Query(default=False, description="Bypass 15s deduplication interval (diagnostic only)"),
) -> Dict[str, Any]:
    global _last_sample_mono, _last_prom_signature, _last_response

    t_req_start = time.perf_counter()
    now_mono = time.monotonic()

    # Enforce 15-second unique sampling interval so repeated API requests do not duplicate buffer entries
    with _buffer_lock:
        if (
            not force_sample
            and _last_sample_mono is not None
            and _last_response is not None
            and (now_mono - _last_sample_mono) < SAMPLE_INTERVAL_SECONDS
        ):
            elapsed_since = now_mono - _last_sample_mono
            cached = dict(_last_response)
            cached["sample_appended"] = False
            cached["observation_reused"] = True
            cached["seconds_since_last_sample"] = round(elapsed_since, 3)
            cached["next_sample_in_s"] = round(max(0.0, SAMPLE_INTERVAL_SECONDS - elapsed_since), 3)
            cached["prometheus_query_latency_ms"] = 0.0
            cached["inference_latency_ms"] = 0.0
            cached["shap_explanation_latency_ms"] = 0.0
            cached["end_to_end_latency_ms"] = round((time.perf_counter() - t_req_start) * 1000.0, 4)
            return cached

    # Query Prometheus
    t_prom_start = time.perf_counter()
    metrics: Dict[str, float] = {}
    prom_timestamps: List[float] = []
    errors: Dict[str, str] = {}

    for key, promql in PROM_QUERIES.items():
        val, prom_ts, err = query_prometheus(promql)
        if err is not None or val is None:
            errors[key] = err or "Unknown error"
        else:
            metrics[key] = val
            prom_timestamps.append(prom_ts if prom_ts is not None else 0.0)
    prom_latency_ms = float((time.perf_counter() - t_prom_start) * 1000.0)

    if errors:
        return {
            "status": "prometheus_error",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "prediction": "UNKNOWN",
            "fault_type": "Unknown",
            "confidence": 0.0,
            "sample_appended": False,
            "observation_reused": False,
            "buffer_samples": _feature_buffer.count,
            "window_size": WINDOW_SIZE,
            "buffer_ready": _feature_buffer.is_warm,
            "prometheus_query_latency_ms": round(prom_latency_ms, 4),
            "inference_latency_ms": 0.0,
            "shap_explanation_latency_ms": 0.0,
            "end_to_end_latency_ms": round((time.perf_counter() - t_req_start) * 1000.0, 4),
            "errors": errors,
            "early_warning": {
                "validated": EARLY_VALIDATED,
                "active": False,
                "status": "disabled_unvalidated" if not EARLY_VALIDATED else "active",
                "note": EARLY_NOTE,
            },
        }

    # Check whether Prometheus returned the exact same scrape snapshot (metrics + timestamps)
    signature = (
        metrics["cpu"],
        metrics["memory"],
        metrics["rx"],
        metrics["tx"],
        *prom_timestamps,
    )

    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()

    with _buffer_lock:
        if not force_sample and _last_prom_signature is not None and signature == _last_prom_signature and _last_response is not None:
            cached = dict(_last_response)
            cached["sample_appended"] = False
            cached["observation_reused"] = True
            cached["stale_prometheus_sample"] = True
            cached["prometheus_query_latency_ms"] = round(prom_latency_ms, 4)
            cached["inference_latency_ms"] = 0.0
            cached["shap_explanation_latency_ms"] = 0.0
            cached["end_to_end_latency_ms"] = round((time.perf_counter() - t_req_start) * 1000.0, 4)
            return cached

        X_row, feat_dict = _feature_buffer.update_and_extract(
            cpu=metrics["cpu"],
            memory=metrics["memory"],
            rx=metrics["rx"],
            tx=metrics["tx"],
            timestamp=now_iso,
        )
        _last_sample_mono = now_mono
        _last_prom_signature = signature
        buf_count = _feature_buffer.count
        buf_ready = _feature_buffer.is_warm
        gap_reset_triggered = _feature_buffer.last_gap_reset

    # Pure model inference timing (predict + predict_proba)
    t_inf_start = time.perf_counter()
    pred_idx = int(model.predict(X_row)[0])
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_row)[0]
        confidence = float(probs[pred_idx])
        class_probs = {CLASS_NAMES[i]: round(float(probs[i]), 4) for i in range(len(CLASS_NAMES))}
    else:
        confidence = 1.0
        class_probs = {CLASS_NAMES[i]: (1.0 if i == pred_idx else 0.0) for i in range(len(CLASS_NAMES))}
    inference_latency_ms = float((time.perf_counter() - t_inf_start) * 1000.0)

    fault_type = CLASS_NAMES[pred_idx]
    binary_pred = "NORMAL" if fault_type == "Normal" else "FAULT"

    top_explanations: List[Dict[str, Any]] = []
    shap_latency_ms = 0.0
    if explain:
        top_explanations, shap_latency_ms = _compute_lightweight_explanation(X_row, pred_idx, top_k=top_k)

    end_to_end_latency_ms = float((time.perf_counter() - t_req_start) * 1000.0)

    response = {
        "status": "ok" if buf_ready else "warming_up",
        "timestamp": now_iso,
        "cpu": metrics["cpu"],
        "memory": metrics["memory"],
        "rx": metrics["rx"],
        "tx": metrics["tx"],
        "prediction": binary_pred,
        "fault_type": fault_type,
        "confidence": round(confidence, 4),
        "class_probabilities": class_probs,
        "sample_appended": True,
        "observation_reused": False,
        "prometheus_query_latency_ms": round(prom_latency_ms, 4),
        "inference_latency_ms": round(inference_latency_ms, 4),
        "shap_explanation_latency_ms": round(shap_latency_ms, 4),
        "end_to_end_latency_ms": round(end_to_end_latency_ms, 4),
        "buffer_samples": buf_count,
        "window_size": WINDOW_SIZE,
        "buffer_ready": buf_ready,
        "gap_reset_triggered": gap_reset_triggered,
        "early_warning": {
            "validated": EARLY_VALIDATED,
            "active": False,
            "status": "disabled_unvalidated" if not EARLY_VALIDATED else "active",
            "note": EARLY_NOTE,
        },
        "top_contributing_features": top_explanations,
        "temporal_features": {k: round(v, 6) for k, v in feat_dict.items()},
    }

    with _buffer_lock:
        _last_response = dict(response)
        _last_status.update({
            "status": response["status"],
            "timestamp": now_iso,
            "detection_timestamp_epoch": now_dt.timestamp(),
            "prediction": binary_pred,
            "fault_type": fault_type,
            "fault_class_id": pred_idx,
            "confidence": response["confidence"],
            "prometheus_query_latency_ms": response["prometheus_query_latency_ms"],
            "inference_latency_ms": response["inference_latency_ms"],
            "shap_explanation_latency_ms": response["shap_explanation_latency_ms"],
            "end_to_end_latency_ms": response["end_to_end_latency_ms"],
            "early_warning_validated": EARLY_VALIDATED,
            "early_warning_active": False,
            "buffer_samples": buf_count,
            "buffer_ready": buf_ready,
        })

    return response


@app.get("/grafana_status")
def grafana_status() -> Dict[str, Any]:
    """Structured JSON status endpoint for Grafana Infinity/JSON datasource panels."""
    return _last_status


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics() -> PlainTextResponse:
    """Prometheus-compatible exposition endpoint for cluster scraping and Grafana visualization."""
    if _last_sample_mono is None or (time.monotonic() - _last_sample_mono) >= SAMPLE_INTERVAL_SECONDS:
        predict_fault(explain=True, top_k=16, force_sample=False)
    s = _last_status
    lines = [
        "# HELP k8s_fault_detected Binary infrastructure state (0=Normal, 1=Fault, -1=Unknown)",
        "# TYPE k8s_fault_detected gauge",
        f"k8s_fault_detected {1 if s['prediction'] == 'FAULT' else (0 if s['prediction'] == 'NORMAL' else -1)}",
        "# HELP k8s_fault_class_id Detected multi-class fault ID (0=Normal, 1=CPU, 2=Memory, 3=RX, 4=TX, -1=Unknown)",
        "# TYPE k8s_fault_class_id gauge",
        f"k8s_fault_class_id{{fault_type=\"{s['fault_type']}\"}} {s['fault_class_id']}",
        "# HELP k8s_fault_confidence Predicted class confidence probability",
        "# TYPE k8s_fault_confidence gauge",
        f"k8s_fault_confidence {s['confidence']}",
        "# HELP k8s_prometheus_query_latency_ms Prometheus query duration in milliseconds",
        "# TYPE k8s_prometheus_query_latency_ms gauge",
        f"k8s_prometheus_query_latency_ms {s['prometheus_query_latency_ms']}",
        "# HELP k8s_inference_latency_ms Pure ML inference latency in milliseconds",
        "# TYPE k8s_inference_latency_ms gauge",
        f"k8s_inference_latency_ms {s['inference_latency_ms']}",
        "# HELP k8s_shap_explanation_latency_ms SHAP attribution latency in milliseconds",
        "# TYPE k8s_shap_explanation_latency_ms gauge",
        f"k8s_shap_explanation_latency_ms {s['shap_explanation_latency_ms']}",
        "# HELP k8s_end_to_end_latency_ms End-to-end API latency in milliseconds",
        "# TYPE k8s_end_to_end_latency_ms gauge",
        f"k8s_end_to_end_latency_ms {s['end_to_end_latency_ms']}",
        "# HELP k8s_early_warning_active Early fault warning active flag (0=inactive/unvalidated, 1=active)",
        "# TYPE k8s_early_warning_active gauge",
        f"k8s_early_warning_active {1 if s['early_warning_active'] else 0}",
        "# HELP k8s_detection_timestamp_seconds Unix epoch seconds of latest detection",
        "# TYPE k8s_detection_timestamp_seconds gauge",
        f"k8s_detection_timestamp_seconds {s['detection_timestamp_epoch']}",
    ]
    return PlainTextResponse(
        content="\n".join(lines) + "\n",
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
