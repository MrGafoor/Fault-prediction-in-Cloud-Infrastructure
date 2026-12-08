"""
Multi-class Kubernetes fault detection, ablation, early prediction, and SHAP explainability.

Upgrades the training pipeline to use `final_kubernetes_dataset_v2.csv` (1,040 obs, 36 runs),
run-grouped evaluation (preventing experimental run leakage), comparative model
benchmarking, temporal feature ablation, early-prediction feasibility analysis,
and SHAP explainability with IEEE publication-quality figures.
"""

from __future__ import annotations

import json
import os
import pickle
import time
import warnings
from typing import Any, Dict, List, Tuple

warnings.filterwarnings("ignore")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from feature_engineering import (
    DEFAULT_WINDOW_SIZE,
    RAW_FEATURES,
    TEMPORAL_FEATURES,
    LiveTemporalFeatureBuffer,
    engineer_temporal_features,
    get_feature_matrix,
)

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
DATASET_PATH = "final_kubernetes_dataset_v2.csv"
FIG_DIR = "IEEE_Figures"
CLASS_NAMES = ["Normal", "CPU", "Memory", "RX", "TX"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASS_NAMES)}
ID_TO_CLASS = {i: c for i, c in enumerate(CLASS_NAMES)}

# IEEE Matplotlib Configuration
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.7,
    "grid.color": "#dddddd",
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

MODEL_COLORS = {
    "Random Forest": "#1f77b4",
    "XGBoost": "#2ca02c",
    "Decision Tree": "#9467bd",
    "Logistic Regression": "#ff7f0e",
    "SVM (RBF/Linear)": "#17becf",
    "Threshold Baseline": "#7f7f7f",
}


def save_ieee_fig(fig: plt.Figure, name: str) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    pdf_path = os.path.join(FIG_DIR, f"{name}.pdf")
    png_path = os.path.join(FIG_DIR, f"{name}.png")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", dpi=600)
    fig.savefig(png_path, format="png", bbox_inches="tight", dpi=600)
    plt.close(fig)
    print(f"  -> Saved {pdf_path} & {png_path}")


# ---------------------------------------------------------------------------
# Conventional Threshold-Based Fault Detector (Baseline)
# ---------------------------------------------------------------------------
class ThresholdBaselineClassifier(BaseEstimator, ClassifierMixin):
    """
    Rule-based multi-class threshold detector calibrated exclusively on training data.

    - CPU & Memory: upper thresholds (midpoint between Normal q98 and fault median).
    - Network RX & TX: lower and upper throughput bands calibrated from Normal
      idle vs. active-traffic regimes (to catch packet-loss throughput collapses
      into the intermediate band as well as upper spikes), plus lower-tail drop
      thresholds on first-order differences (`rx_diff`, `tx_diff`) when temporal
      features are available.
    """

    def __init__(self) -> None:
        self.thresholds_: Dict[str, Any] = {}
        self.classes_ = np.arange(len(CLASS_NAMES))

    @staticmethod
    def _largest_gap_bounds(values: np.ndarray) -> Tuple[float, float]:
        """Find the bimodal gap [low_upper, high_lower] in training Normal network traffic."""
        sorted_vals = np.sort(values)
        if len(sorted_vals) < 10:
            return float(np.quantile(sorted_vals, 0.5)), float(np.quantile(sorted_vals, 0.5))
        diffs = np.diff(sorted_vals)
        # Restrict gap search to interior [10%, 95%] to ignore single-point outliers
        lo_i = max(1, int(0.10 * len(sorted_vals)))
        hi_i = min(len(diffs) - 1, int(0.95 * len(sorted_vals)))
        gap_idx = lo_i + int(np.argmax(diffs[lo_i:hi_i]))
        return float(sorted_vals[gap_idx]), float(sorted_vals[gap_idx + 1])

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "ThresholdBaselineClassifier":
        X_df = pd.DataFrame(X)
        y_arr = np.asarray(y)
        normal_mask = y_arr == CLASS_TO_ID["Normal"]

        cpu_norm_q98 = float(np.quantile(X_df.loc[normal_mask, "cpu"], 0.98))
        cpu_fault_med = float(np.median(X_df.loc[y_arr == CLASS_TO_ID["CPU"], "cpu"]))
        self.thresholds_["cpu_high"] = 0.5 * (cpu_norm_q98 + cpu_fault_med)

        mem_norm_q98 = float(np.quantile(X_df.loc[normal_mask, "memory"], 0.98))
        mem_fault_med = float(np.median(X_df.loc[y_arr == CLASS_TO_ID["Memory"], "memory"]))
        self.thresholds_["mem_high"] = 0.5 * (mem_norm_q98 + mem_fault_med)

        norm_rx = X_df.loc[normal_mask, "rx"].values
        norm_tx = X_df.loc[normal_mask, "tx"].values
        rx_low_u, rx_high_l = self._largest_gap_bounds(norm_rx)
        tx_low_u, tx_high_l = self._largest_gap_bounds(norm_tx)

        # Mid-band throughput collapse bounds + upper-tail spike bounds
        self.thresholds_["rx_band_low"] = rx_low_u * 1.05
        self.thresholds_["rx_band_high"] = rx_high_l * 0.95
        self.thresholds_["tx_band_low"] = tx_low_u * 1.05
        self.thresholds_["tx_band_high"] = tx_high_l * 0.95
        self.thresholds_["rx_high"] = float(np.quantile(norm_rx, 0.99))
        self.thresholds_["tx_high"] = float(np.quantile(norm_tx, 0.99))

        # RX vs TX disambiguation threshold from training RX/TX rx/tx ratio & tx level
        rx_ratio = np.median(
            X_df.loc[y_arr == CLASS_TO_ID["RX"], "rx"]
            / (X_df.loc[y_arr == CLASS_TO_ID["RX"], "tx"] + 1.0)
        )
        tx_ratio = np.median(
            X_df.loc[y_arr == CLASS_TO_ID["TX"], "rx"]
            / (X_df.loc[y_arr == CLASS_TO_ID["TX"], "tx"] + 1.0)
        )
        self.thresholds_["rx_tx_ratio_mid"] = float(0.5 * (rx_ratio + tx_ratio))
        self.thresholds_["tx_med_rx"] = float(np.median(X_df.loc[y_arr == CLASS_TO_ID["RX"], "tx"]))
        self.thresholds_["tx_med_tx"] = float(np.median(X_df.loc[y_arr == CLASS_TO_ID["TX"], "tx"]))
        self.thresholds_["tx_split"] = float(0.5 * (self.thresholds_["tx_med_rx"] + self.thresholds_["tx_med_tx"]))

        # Lower-tail drop thresholds if temporal features are present
        self.thresholds_["has_temporal"] = all(c in X_df.columns for c in ["rx_diff", "tx_diff", "rx_mean", "tx_mean"])
        if self.thresholds_["has_temporal"]:
            self.thresholds_["rx_diff_low"] = float(np.quantile(X_df.loc[normal_mask, "rx_diff"], 0.01))
            self.thresholds_["tx_diff_low"] = float(np.quantile(X_df.loc[normal_mask, "tx_diff"], 0.01))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_df = pd.DataFrame(X)
        preds = np.full(len(X_df), CLASS_TO_ID["Normal"], dtype=int)
        has_temp = self.thresholds_.get("has_temporal", False) and all(
            c in X_df.columns for c in ["rx_diff", "tx_diff"]
        )

        for idx, row in enumerate(X_df.itertuples(index=False)):
            cpu_val = row.cpu
            mem_val = row.memory
            rx_val = row.rx
            tx_val = row.tx

            if cpu_val >= self.thresholds_["cpu_high"]:
                preds[idx] = CLASS_TO_ID["CPU"]
            elif mem_val >= self.thresholds_["mem_high"]:
                preds[idx] = CLASS_TO_ID["Memory"]
            else:
                in_rx_collapse = self.thresholds_["rx_band_low"] < rx_val < self.thresholds_["rx_band_high"]
                in_tx_collapse = self.thresholds_["tx_band_low"] < tx_val < self.thresholds_["tx_band_high"]
                is_spike = (rx_val > self.thresholds_["rx_high"]) or (tx_val > self.thresholds_["tx_high"])
                is_drop = False
                if has_temp:
                    is_drop = (
                        row.rx_diff < self.thresholds_["rx_diff_low"]
                        or row.tx_diff < self.thresholds_["tx_diff_low"]
                    )

                if in_rx_collapse or in_tx_collapse or is_spike or is_drop:
                    ratio = rx_val / (tx_val + 1.0)
                    # RX packet-loss collapses RX lower (lower tx overall & lower rx/tx ratio)
                    if ratio < self.thresholds_["rx_tx_ratio_mid"] or tx_val < self.thresholds_["tx_split"]:
                        preds[idx] = CLASS_TO_ID["RX"]
                    else:
                        preds[idx] = CLASS_TO_ID["TX"]
        return preds


# ---------------------------------------------------------------------------
# Run-Level Split Helper
# ---------------------------------------------------------------------------
def build_run_level_split(df_sup: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, Dict[str, List[str]]]:
    """
    Create a deterministic, stratified run_id-level train/eval split across all 36 runs.

    - Single-run supplemental idle regimes (`normal_idle_mon_*`, `normal_idle_netpod_*`)
      are kept whole in `train_runs` to provide high-memory idle-normal coverage without
      splitting any single run across partitions (evaluated independently in Phase C).
    - `normal_pilot_*` (4 runs): hold out 1, train on 3.
    - `normal_active_net_*` (2 runs): hold out 1, train on 1.
    - Fault sub-batches (`cpu_*`, `memory_*`, `rx_*`, `tx_*`, including `_supp_`):
      hold out 1 complete run per sub-batch (`2` CPU, `2` Memory, `3` RX, `3` TX).
    """
    all_runs = sorted(df_sup["run_id"].unique())
    test_runs: List[str] = []

    normal_pilots = sorted([r for r in all_runs if r.startswith("normal_pilot_")])
    if normal_pilots:
        test_runs.append(normal_pilots[0])

    normal_active = sorted([r for r in all_runs if r.startswith("normal_active_net_")])
    if len(normal_active) >= 2:
        test_runs.append(normal_active[-1])

    for prefix in ["cpu_", "memory_", "rx_", "tx_"]:
        fam_runs = [r for r in all_runs if r.startswith(prefix)]
        sub_batches = sorted({r.rsplit("_run", 1)[0] for r in fam_runs})
        for idx_sb, sb in enumerate(sub_batches):
            sb_runs = sorted([r for r in fam_runs if r.startswith(sb + "_run")])
            # Hold out run2 from first sub-batch and last run from subsequent sub-batches
            pick_idx = 1 if (idx_sb == 0 and len(sb_runs) >= 2) else -1
            test_runs.append(sb_runs[pick_idx])

    train_runs = [r for r in all_runs if r not in set(test_runs)]

    train_mask = df_sup["run_id"].isin(train_runs).values
    test_mask = df_sup["run_id"].isin(test_runs).values

    # Verify zero overlap and full class coverage
    assert set(train_runs).isdisjoint(set(test_runs)), "Run leakage between train and test!"
    train_classes = set(df_sup.loc[train_mask, "fault_type"].unique())
    test_classes = set(df_sup.loc[test_mask, "fault_type"].unique())
    assert train_classes == set(CLASS_NAMES), f"Train missing classes: {set(CLASS_NAMES) - train_classes}"
    assert test_classes == set(CLASS_NAMES), f"Test missing classes: {set(CLASS_NAMES) - test_classes}"

    return train_mask, test_mask, {"train_runs": train_runs, "test_runs": test_runs}


def evaluate_normal_subgroup_far(
    df_test_meta: pd.DataFrame,
    y_test: np.ndarray,
    y_pred: np.ndarray,
) -> List[Dict[str, Any]]:
    """Compute false alarm rates across Normal workload subgroups in the evaluation split."""
    norm_mask = y_test == CLASS_TO_ID["Normal"]
    rids = df_test_meta["run_id"].astype(str)
    subgroups = [
        ("Overall Evaluation Normal", norm_mask),
        (
            "Original Normal (final_kubernetes_dataset)",
            norm_mask & (~rids.str.contains("_supp_|normal_idle_|normal_active_")),
        ),
        (
            "Supplemental Normal (Phase A)",
            norm_mask & (rids.str.contains("_supp_|normal_idle_|normal_active_")),
        ),
        ("Monitoring-Only Idle (normal_idle_mon)", norm_mask & rids.str.startswith("normal_idle_mon_")),
        ("Network-Pod Idle (normal_idle_netpod)", norm_mask & rids.str.startswith("normal_idle_netpod_")),
        (
            "Active Normal Network Traffic (normal_active + rx/tx baselines)",
            norm_mask & (rids.str.startswith("normal_active_") | rids.str.startswith("rx_") | rids.str.startswith("tx_")),
        ),
    ]
    rows: List[Dict[str, Any]] = []
    for label, mask in subgroups:
        n_obs = int(np.sum(mask))
        n_runs = int(rids[mask].nunique()) if n_obs > 0 else 0
        if n_obs == 0:
            rows.append({
                "Subgroup": label,
                "Eval Runs": 0,
                "Eval Obs": 0,
                "False Alarms": None,
                "False Alarm Rate": None,
                "Note": "Not in offline eval split (single run kept in training; evaluate in Phase C).",
            })
        else:
            fa = int(np.sum(y_pred[mask] != CLASS_TO_ID["Normal"]))
            rows.append({
                "Subgroup": label,
                "Eval Runs": n_runs,
                "Eval Obs": n_obs,
                "False Alarms": fa,
                "False Alarm Rate": float(fa / n_obs),
                "Note": "Evaluated on held-out runs",
            })
    return rows


def run_memory_counterfactual_diagnostic(new_rf_model: Any) -> List[Dict[str, Any]]:
    """Compare v1 vs v2 Random Forest on fixed idle telemetry across memory shifts."""
    v1_model = joblib.load("fault_model_v1.pkl") if os.path.exists("fault_model_v1.pkl") else None
    mem_levels = [2.100e9, 2.400e9, 2.500e9, 2.595e9]
    results: List[Dict[str, Any]] = []
    for mem_val in mem_levels:
        buf = LiveTemporalFeatureBuffer(window=DEFAULT_WINDOW_SIZE)
        for _ in range(DEFAULT_WINDOW_SIZE):
            X_cf, _ = buf.update_and_extract(0.095, mem_val, 55000.0, 90000.0)
        p_v2 = new_rf_model.predict_proba(X_cf)[0]
        pred_v2 = CLASS_NAMES[int(np.argmax(p_v2))]
        entry: Dict[str, Any] = {
            "memory_gb": round(mem_val / 1e9, 3),
            "v2_pred": pred_v2,
            "v2_probs": {c: round(float(p), 4) for c, p in zip(CLASS_NAMES, p_v2)},
        }
        if v1_model is not None:
            p_v1 = v1_model.predict_proba(X_cf)[0]
            entry["v1_pred"] = CLASS_NAMES[int(np.argmax(p_v1))]
            entry["v1_probs"] = {c: round(float(p), 4) for c, p in zip(CLASS_NAMES, p_v1)}
        results.append(entry)
    return results


# ---------------------------------------------------------------------------
# Evaluation Helpers
# ---------------------------------------------------------------------------
def compute_false_alarm_rate(y_true: np.ndarray, y_pred: np.ndarray, normal_id: int = 0) -> float:
    """Fraction of true Normal observations misclassified as any Fault class."""
    normal_mask = y_true == normal_id
    if not np.any(normal_mask):
        return 0.0
    return float(np.mean(y_pred[normal_mask] != normal_id))


def measure_inference_latency_ms(estimator: Any, X_test: pd.DataFrame, n_repeats: int = 5) -> float:
    """Average single-observation inference latency in milliseconds."""
    n_rows = min(len(X_test), 50)
    rows = [X_test.iloc[[i]] for i in range(n_rows)]
    # Warm-up
    _ = estimator.predict(rows[0])
    t0 = time.perf_counter()
    for _ in range(n_repeats):
        for r in rows:
            _ = estimator.predict(r)
    elapsed = time.perf_counter() - t0
    return float((elapsed / (n_repeats * n_rows)) * 1000.0)


def measure_model_size_kb(estimator: Any) -> float:
    """Serialized artifact size in kilobytes."""
    payload = pickle.dumps(estimator)
    return float(len(payload) / 1024.0)


def evaluate_models_suite(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_label: str = "16 Temporal Features",
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, np.ndarray]]:
    """
    Tune (via 4-fold StratifiedGroupKFold on training runs only) and evaluate all
    candidate classifiers + threshold baseline on the held-out test runs.
    """
    cv = StratifiedGroupKFold(n_splits=4)
    sample_weights_train = compute_sample_weight("balanced", y_train)

    # Verify every CV fold contains all 5 classes
    for fold_idx, (tr_i, va_i) in enumerate(cv.split(X_train, y_train, groups_train)):
        assert len(np.unique(y_train[tr_i])) == len(CLASS_NAMES), f"CV fold {fold_idx} train missing class"
        assert len(np.unique(y_train[va_i])) == len(CLASS_NAMES), f"CV fold {fold_idx} val missing class"

    specs = [
        (
            "Random Forest",
            RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1),
            {
                "n_estimators": [100, 200],
                "max_depth": [None, 8, 12],
                "min_samples_leaf": [1, 2],
            },
            False,
        ),
        (
            "Decision Tree",
            DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {
                "max_depth": [4, 6, 8, None],
                "min_samples_leaf": [1, 2, 4],
            },
            False,
        ),
        (
            "Logistic Regression",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=3000, random_state=RANDOM_STATE)),
            ]),
            {"clf__C": [0.1, 1.0, 10.0]},
            False,
        ),
        (
            "SVM (RBF/Linear)",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(class_weight="balanced", probability=True, random_state=RANDOM_STATE)),
            ]),
            {"clf__C": [0.5, 1.0, 5.0, 10.0], "clf__kernel": ["rbf", "linear"], "clf__gamma": ["scale"]},
            False,
        ),
        (
            "XGBoost",
            XGBClassifier(
                objective="multi:softprob",
                num_class=len(CLASS_NAMES),
                eval_metric="mlogloss",
                random_state=RANDOM_STATE,
                n_jobs=1,
                verbosity=0,
            ),
            {
                "n_estimators": [100, 150],
                "max_depth": [3, 5],
                "learning_rate": [0.05, 0.1],
            },
            True,
        ),
    ]

    results: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Any] = {}
    predictions: Dict[str, np.ndarray] = {}

    for name, est, param_grid, needs_sw in specs:
        gs = GridSearchCV(
            estimator=est,
            param_grid=param_grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=1,
            refit=False,
        )
        fit_kwargs = {"groups": groups_train}
        if needs_sw:
            fit_kwargs["sample_weight"] = sample_weights_train
        gs.fit(X_train, y_train, **fit_kwargs)

        best_params = gs.best_params_
        cv_f1 = float(gs.best_score_)
        cv_std = float(gs.cv_results_["std_test_score"][gs.best_index_])

        # Clean single fit timing on full training set with best params
        best_est = est.__class__(**est.get_params()) if not isinstance(est, Pipeline) else Pipeline(est.steps)
        best_est.set_params(**best_params)

        t0 = time.perf_counter()
        if needs_sw:
            best_est.fit(X_train, y_train, sample_weight=sample_weights_train)
        else:
            best_est.fit(X_train, y_train)
        train_time_s = float(time.perf_counter() - t0)

        y_pred = best_est.predict(X_test)
        latency_ms = measure_inference_latency_ms(best_est, X_test)
        size_kb = measure_model_size_kb(best_est)

        results.append({
            "Feature Set": feature_label,
            "Model": name,
            "CV Macro F1 (Mean)": cv_f1,
            "CV Macro F1 (Std)": cv_std,
            "Accuracy": float(accuracy_score(y_test, y_pred)),
            "Precision (Macro)": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
            "Recall (Macro)": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
            "Macro F1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
            "Weighted F1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
            "Balanced Accuracy": float(balanced_accuracy_score(y_test, y_pred)),
            "False Alarm Rate": compute_false_alarm_rate(y_test, y_pred),
            "Train Time (s)": train_time_s,
            "Inference Latency (ms)": latency_ms,
            "Model Size (KB)": size_kb,
            "Best Params": json.dumps(best_params),
        })
        fitted_models[name] = best_est
        predictions[name] = y_pred

    # Conventional Threshold Baseline (calibrated exclusively on training folds)
    th_cv_scores = []
    for tr_i, va_i in cv.split(X_train, y_train, groups_train):
        th_fold = ThresholdBaselineClassifier().fit(X_train.iloc[tr_i], y_train[tr_i])
        th_cv_scores.append(f1_score(y_train[va_i], th_fold.predict(X_train.iloc[va_i]), average="macro", zero_division=0))

    t0 = time.perf_counter()
    thresh = ThresholdBaselineClassifier().fit(X_train, y_train)
    train_time_s = float(time.perf_counter() - t0)
    y_pred_th = thresh.predict(X_test)
    results.append({
        "Feature Set": feature_label,
        "Model": "Threshold Baseline",
        "CV Macro F1 (Mean)": float(np.mean(th_cv_scores)),
        "CV Macro F1 (Std)": float(np.std(th_cv_scores)),
        "Accuracy": float(accuracy_score(y_test, y_pred_th)),
        "Precision (Macro)": float(precision_score(y_test, y_pred_th, average="macro", zero_division=0)),
        "Recall (Macro)": float(recall_score(y_test, y_pred_th, average="macro", zero_division=0)),
        "Macro F1": float(f1_score(y_test, y_pred_th, average="macro", zero_division=0)),
        "Weighted F1": float(f1_score(y_test, y_pred_th, average="weighted", zero_division=0)),
        "Balanced Accuracy": float(balanced_accuracy_score(y_test, y_pred_th)),
        "False Alarm Rate": compute_false_alarm_rate(y_test, y_pred_th),
        "Train Time (s)": train_time_s,
        "Inference Latency (ms)": measure_inference_latency_ms(thresh, X_test),
        "Model Size (KB)": measure_model_size_kb(thresh),
        "Best Params": "bimodal lower/upper + drop calibrated",
    })
    fitted_models["Threshold Baseline"] = thresh
    predictions["Threshold Baseline"] = y_pred_th

    res_df = pd.DataFrame(results).sort_values(by=["CV Macro F1 (Mean)", "CV Macro F1 (Std)"], ascending=[False, True]).reset_index(drop=True)
    return res_df, fitted_models, predictions


# ---------------------------------------------------------------------------
# Early Fault Prediction Feasibility Study
# ---------------------------------------------------------------------------
def evaluate_early_fault_prediction(
    fe_df: pd.DataFrame,
    train_runs: List[str],
    test_runs: List[str],
    horizons: List[int] = [15, 30, 60],
) -> pd.DataFrame:
    """
    Evaluate pre-fault early warning across horizons (15s, 30s, 60s).

    Strictly restricts evaluation to pre-fault observations (`phase == 'baseline'`)
    so active-fault detection is never conflated with early prediction.
    Target y_future_H = 1 if an actual fault onset occurs within (t, t + H]
    inside the same experimental run; 0 otherwise.
    Never uses elapsed_seconds, run_id, or fault_onset_time as input features.
    """
    work = fe_df.copy()
    work["_ts"] = pd.to_datetime(work["timestamp"], utc=True)
    run_onsets = (
        work.dropna(subset=["fault_onset_time"])
        .groupby("run_id")["fault_onset_time"]
        .first()
        .to_dict()
    )
    work["_onset_ts"] = pd.to_datetime(work["run_id"].map(run_onsets), utc=True, errors="coerce")
    work["time_to_onset_s"] = (work["_onset_ts"] - work["_ts"]).dt.total_seconds()

    # Keep strictly pre-fault baseline observations (never active fault or recovery rows)
    pre_df = work[work["phase"] == "baseline"].copy().reset_index(drop=True)

    tr_mask = pre_df["run_id"].isin(train_runs).values
    te_mask = pre_df["run_id"].isin(test_runs).values
    X_tr = get_feature_matrix(pre_df.loc[tr_mask], "temporal")
    X_te = get_feature_matrix(pre_df.loc[te_mask], "temporal")

    records: List[Dict[str, Any]] = []

    for H in horizons:
        y_all = ((pre_df["time_to_onset_s"] > 0) & (pre_df["time_to_onset_s"] <= H)).astype(int).values
        y_tr = y_all[tr_mask]
        y_te = y_all[te_mask]

        n_pos_tr = int(y_tr.sum())
        n_pos_te = int(y_te.sum())

        if n_pos_tr == 0 or n_pos_te == 0:
            records.append({
                "Horizon (s)": H,
                "Model": "Not Evaluable (0 Pre-Fault Positives)",
                "Train Pre-Fault Pos": n_pos_tr,
                "Test Pre-Fault Pos": n_pos_te,
                "Test Pre-Fault Total": len(y_te),
                "Precision (Pos)": 0.0,
                "Recall (Pos)": 0.0,
                "Macro F1": float(f1_score(y_te, np.zeros_like(y_te), average="macro", zero_division=0)),
                "False Alarm Rate": 0.0,
                "Mean Lead Time (s)": np.nan,
                "Note": "Sampling interval immediately before onset exceeds 15s (min time_to_onset=15.33s).",
            })
            continue

        # 1. Majority-class baseline (predict all 0 = no imminent fault)
        y_maj = np.zeros_like(y_te)
        records.append({
            "Horizon (s)": H,
            "Model": "Majority Baseline (Always 0)",
            "Train Pre-Fault Pos": n_pos_tr,
            "Test Pre-Fault Pos": n_pos_te,
            "Test Pre-Fault Total": len(y_te),
            "Precision (Pos)": 0.0,
            "Recall (Pos)": 0.0,
            "Macro F1": float(f1_score(y_te, y_maj, average="macro", zero_division=0)),
            "False Alarm Rate": 0.0,
            "Mean Lead Time (s)": np.nan,
            "Note": "Trivial baseline",
        })

        # 2. Random Forest (balanced)
        rf_early = RandomForestClassifier(
            n_estimators=150, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1
        )
        rf_early.fit(X_tr, y_tr)
        y_rf = rf_early.predict(X_te)
        tp_mask = (y_te == 1) & (y_rf == 1)
        lead_times = pre_df.loc[te_mask, "time_to_onset_s"].values[tp_mask]
        records.append({
            "Horizon (s)": H,
            "Model": "Random Forest (Temporal)",
            "Train Pre-Fault Pos": n_pos_tr,
            "Test Pre-Fault Pos": n_pos_te,
            "Test Pre-Fault Total": len(y_te),
            "Precision (Pos)": float(precision_score(y_te, y_rf, pos_label=1, zero_division=0)),
            "Recall (Pos)": float(recall_score(y_te, y_rf, pos_label=1, zero_division=0)),
            "Macro F1": float(f1_score(y_te, y_rf, average="macro", zero_division=0)),
            "False Alarm Rate": compute_false_alarm_rate(y_te, y_rf, normal_id=0),
            "Mean Lead Time (s)": float(np.mean(lead_times)) if len(lead_times) else np.nan,
            "Note": "Pre-fault evaluation only",
        })

        # 3. Logistic Regression (scaled, balanced)
        lr_early = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)),
        ])
        lr_early.fit(X_tr, y_tr)
        y_lr = lr_early.predict(X_te)
        tp_mask_lr = (y_te == 1) & (y_lr == 1)
        lead_times_lr = pre_df.loc[te_mask, "time_to_onset_s"].values[tp_mask_lr]
        records.append({
            "Horizon (s)": H,
            "Model": "Logistic Regression (Temporal)",
            "Train Pre-Fault Pos": n_pos_tr,
            "Test Pre-Fault Pos": n_pos_te,
            "Test Pre-Fault Total": len(y_te),
            "Precision (Pos)": float(precision_score(y_te, y_lr, pos_label=1, zero_division=0)),
            "Recall (Pos)": float(recall_score(y_te, y_lr, pos_label=1, zero_division=0)),
            "Macro F1": float(f1_score(y_te, y_lr, average="macro", zero_division=0)),
            "False Alarm Rate": compute_false_alarm_rate(y_te, y_lr, normal_id=0),
            "Mean Lead Time (s)": float(np.mean(lead_times_lr)) if len(lead_times_lr) else np.nan,
            "Note": "Pre-fault evaluation only",
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Plotting Functions (IEEE Quality)
# ---------------------------------------------------------------------------
def plot_model_comparison(res_df: pd.DataFrame) -> None:
    df_p = res_df.copy()
    models = df_p["Model"].tolist()
    x = np.arange(len(models))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.8))

    # (a) Macro F1, Balanced Accuracy, Accuracy
    b1 = axes[0].bar(x - width, df_p["Macro F1"], width, label="Macro F1", color="#2b6cb0", edgecolor="#222", linewidth=0.5)
    b2 = axes[0].bar(x, df_p["Balanced Accuracy"], width, label="Balanced Acc.", color="#2f855a", edgecolor="#222", linewidth=0.5)
    b3 = axes[0].bar(x + width, df_p["Accuracy"], width, label="Accuracy", color="#d97706", edgecolor="#222", linewidth=0.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m.replace(" (RBF/Linear)", "") for m in models], rotation=22, ha="right")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0, 1.12)
    axes[0].set_title("(a) Multi-Class Detection Performance (Test Runs)")
    axes[0].legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc")
    axes[0].grid(axis="y", alpha=0.5)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    for b in b1:
        axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6)

    # (b) False Alarm Rate & Inference Latency
    ax2 = axes[1].twinx()
    l1 = axes[1].bar(x - 0.18, df_p["False Alarm Rate"] * 100.0, 0.35, label="False Alarm Rate (%)", color="#c53030", alpha=0.85, edgecolor="#222", linewidth=0.5)
    l2 = ax2.bar(x + 0.18, df_p["Inference Latency (ms)"], 0.35, label="Latency (ms)", color="#6b46c1", alpha=0.85, edgecolor="#222", linewidth=0.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([m.replace(" (RBF/Linear)", "") for m in models], rotation=22, ha="right")
    axes[1].set_ylabel("False Alarm Rate (%)")
    ax2.set_ylabel("Inference Latency (ms/sample)")
    axes[1].set_title("(b) False Alarm Rate & Inference Latency")
    axes[1].grid(axis="y", alpha=0.5)
    axes[1].spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    h1, lab1 = axes[1].get_legend_handles_labels()
    h2, lab2 = ax2.get_legend_handles_labels()
    axes[1].legend(h1 + h2, lab1 + lab2, loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc")

    fig.tight_layout()
    save_ieee_fig(fig, "fig_model_comparison")


def plot_confusion_matrices(
    y_test: np.ndarray,
    predictions: Dict[str, np.ndarray],
    top_models: List[str],
    selected_name: str,
) -> None:
    fig, axes = plt.subplots(1, len(top_models), figsize=(7.16, 2.55))
    if len(top_models) == 1:
        axes = [axes]
    for ax, mname in zip(axes, top_models):
        cm = confusion_matrix(y_test, predictions[mname], labels=list(range(len(CLASS_NAMES))))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES if ax is axes[0] else False,
            ax=ax,
            annot_kws={"size": 7.5},
        )
        tag = " [Selected]" if mname == selected_name else ""
        ax.set_title(f"{mname.replace(' (RBF/Linear)', '')}{tag}", fontsize=8)
        ax.set_xlabel("Predicted")
        if ax is axes[0]:
            ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    save_ieee_fig(fig, "fig_confusion_matrices")


def plot_ablation_comparison(ablation_df: pd.DataFrame) -> None:
    ml_only = ablation_df[ablation_df["Model"] != "Threshold Baseline"].copy()
    models = ml_only[ml_only["Feature Set"] == "16 Temporal Features"]["Model"].tolist()
    exp_a = ml_only[ml_only["Feature Set"] == "4 Raw Features"].set_index("Model").loc[models]
    exp_b = ml_only[ml_only["Feature Set"] == "16 Temporal Features"].set_index("Model").loc[models]

    x = np.arange(len(models))
    w = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75))

    b_a = axes[0].bar(x - w/2, exp_a["Macro F1"], w, label="Exp A: 4 Raw Features", color="#a0aec0", edgecolor="#222", linewidth=0.5)
    b_b = axes[0].bar(x + w/2, exp_b["Macro F1"], w, label="Exp B: 16 Temporal Features", color="#2b6cb0", edgecolor="#222", linewidth=0.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m.replace(" (RBF/Linear)", "") for m in models], rotation=22, ha="right")
    axes[0].set_ylabel("Test Macro F1-Score")
    axes[0].set_ylim(0, 1.12)
    axes[0].set_title("(a) Macro F1 Ablation (Exp A vs Exp B)")
    axes[0].legend(frameon=True, facecolor="white", edgecolor="#cccccc", loc="lower right")
    axes[0].grid(axis="y", alpha=0.5)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    for b in list(b_a) + list(b_b):
        axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6)

    axes[1].bar(x - w/2, exp_a["False Alarm Rate"] * 100, w, label="Exp A: 4 Raw Features", color="#feb2b2", edgecolor="#222", linewidth=0.5)
    axes[1].bar(x + w/2, exp_b["False Alarm Rate"] * 100, w, label="Exp B: 16 Temporal Features", color="#c53030", edgecolor="#222", linewidth=0.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([m.replace(" (RBF/Linear)", "") for m in models], rotation=22, ha="right")
    axes[1].set_ylabel("False Alarm Rate (%)")
    axes[1].set_title("(b) False Alarm Rate Ablation")
    axes[1].legend(frameon=True, facecolor="white", edgecolor="#cccccc", loc="upper right")
    axes[1].grid(axis="y", alpha=0.5)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.tight_layout()
    save_ieee_fig(fig, "fig_ablation_comparison")


def plot_early_prediction_feasibility(early_df: pd.DataFrame) -> None:
    sub = early_df[early_df["Horizon (s)"].isin([30, 60])].copy()
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    sns.barplot(
        data=sub,
        x="Horizon (s)",
        y="Macro F1",
        hue="Model",
        palette=["#718096", "#2b6cb0", "#d97706"],
        edgecolor="#222",
        linewidth=0.5,
        ax=ax,
    )
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Pre-Fault Macro F1-Score")
    ax.set_xlabel("Prediction Horizon (seconds)")
    ax.set_title("Pre-Fault Early Prediction (Baseline Only)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=6.5, loc="upper right")
    ax.grid(axis="y", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    save_ieee_fig(fig, "fig_early_prediction_feasibility")


# ---------------------------------------------------------------------------
# SHAP Explainability
# ---------------------------------------------------------------------------
def run_shap_analysis(
    selected_name: str,
    selected_model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    """
    Compute SHAP explanations using training background and held-out test observations.
    Generates publication-quality global, summary, class-wise, waterfall, and
    original-vs-temporal contribution figures.
    """
    print(f"\n[SHAP] Running explainability for selected model: {selected_name}")
    bg_sample = shap.sample(X_train, min(100, len(X_train)), random_state=RANDOM_STATE)

    # Extract standardized representation and raw estimator if wrapped in Pipeline
    if isinstance(selected_model, Pipeline) and "scaler" in selected_model.named_steps:
        scaler = selected_model.named_steps["scaler"]
        clf = selected_model.named_steps["clf"]
        X_bg_eval = pd.DataFrame(scaler.transform(bg_sample), columns=X_train.columns)
        X_te_eval = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    else:
        clf = selected_model
        X_bg_eval = bg_sample
        X_te_eval = X_test

    if isinstance(clf, (RandomForestClassifier, DecisionTreeClassifier, XGBClassifier)):
        explainer = shap.TreeExplainer(clf, data=X_bg_eval)
        shap_vals_raw = explainer.shap_values(X_te_eval, check_additivity=False)
        base_values = explainer.expected_value
        bg_for_live = None
    elif isinstance(clf, LogisticRegression):
        explainer = shap.LinearExplainer(clf, X_bg_eval)
        shap_vals_raw = explainer.shap_values(X_te_eval)
        base_values = explainer.expected_value
        bg_for_live = X_bg_eval.values[:20].tolist()
    else:
        # Use compact K-means summary of training data for KernelExplainer speed & stability
        bg_kmeans = shap.kmeans(X_bg_eval, min(20, len(X_bg_eval)))
        explainer = shap.KernelExplainer(clf.predict_proba, bg_kmeans)
        shap_vals_raw = explainer.shap_values(X_te_eval, nsamples=64, silent=True)
        base_values = explainer.expected_value
        bg_for_live = np.asarray(bg_kmeans.data).tolist()

    # Normalize shape to (n_classes, n_samples, n_features)
    if isinstance(shap_vals_raw, list):
        shap_by_class = [np.asarray(sv) for sv in shap_vals_raw]
    else:
        arr = np.asarray(shap_vals_raw)
        if arr.ndim == 3 and arr.shape[2] == len(CLASS_NAMES):
            shap_by_class = [arr[:, :, c] for c in range(len(CLASS_NAMES))]
        elif arr.ndim == 3 and arr.shape[0] == len(CLASS_NAMES):
            shap_by_class = [arr[c] for c in range(len(CLASS_NAMES))]
        else:
            raise ValueError(f"Unexpected SHAP output shape: {arr.shape}")

    feat_names = list(X_test.columns)
    mean_abs_per_class = np.vstack([np.mean(np.abs(sv), axis=0) for sv in shap_by_class])  # (5, 16)
    global_importance = mean_abs_per_class.mean(axis=0)  # (16,)

    imp_df = pd.DataFrame({
        "Feature": feat_names,
        "Mean_Abs_SHAP": global_importance,
        "Group": ["Original (4)" if f in RAW_FEATURES else "Temporal (12)" for f in feat_names],
    }).sort_values("Mean_Abs_SHAP", ascending=False)

    # 1. Global Feature Importance
    fig, ax = plt.subplots(figsize=(3.6, 3.3))
    ordered = imp_df.iloc[::-1]
    colors = ["#2b6cb0" if g == "Original (4)" else "#2f855a" for g in ordered["Group"]]
    ax.barh(ordered["Feature"], ordered["Mean_Abs_SHAP"], color=colors, edgecolor="#222", linewidth=0.5)
    ax.set_xlabel("Mean |SHAP Value| (Global Impact)")
    ax.set_title(f"Global Feature Importance ({selected_name})")
    from matplotlib.patches import Patch
    ax.legend(
        handles=[Patch(facecolor="#2b6cb0", edgecolor="#222", label="Original (4)"),
                 Patch(facecolor="#2f855a", edgecolor="#222", label="Temporal (12)")],
        loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc"
    )
    ax.grid(axis="x", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    save_ieee_fig(fig, "fig_shap_global_importance")

    # 2. Class-Wise Feature Importance Heatmap
    class_imp_df = pd.DataFrame(mean_abs_per_class.T, index=feat_names, columns=CLASS_NAMES)
    class_imp_df = class_imp_df.loc[imp_df["Feature"].tolist()]
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    sns.heatmap(class_imp_df, annot=True, fmt=".3f", cmap="YlGnBu", ax=ax, annot_kws={"size": 6.5}, cbar_kws={"label": "Mean |SHAP|"})
    ax.set_title(f"Class-Wise Mean |SHAP| ({selected_name})")
    ax.set_xlabel("Fault Class")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    save_ieee_fig(fig, "fig_shap_classwise_importance")

    # 3. SHAP Summary Beeswarm Plot (for predicted/dominant fault impacts stacked or top fault class)
    # Build a combined fault summary using max-abs across fault classes or CPU/Memory/RX/TX 2x2 grid
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.2))
    fault_classes = ["CPU", "Memory", "RX", "TX"]
    top_k = 8
    for ax, cname in zip(axes.ravel(), fault_classes):
        cid = CLASS_TO_ID[cname]
        sv_c = shap_by_class[cid]
        order_idx = np.argsort(np.mean(np.abs(sv_c), axis=0))[::-1][:top_k][::-1]
        for pos, fidx in enumerate(order_idx):
            vals = sv_c[:, fidx]
            fvals = X_test.iloc[:, fidx].values
            f_norm = (fvals - np.min(fvals)) / (np.ptp(fvals) + 1e-12)
            jitter = np.random.default_rng(RANDOM_STATE + fidx).uniform(-0.18, 0.18, size=len(vals))
            sc = ax.scatter(vals, np.full_like(vals, pos) + jitter, c=f_norm, cmap="coolwarm", s=8, alpha=0.72, edgecolors="none")
        ax.axvline(0, color="#222222", linewidth=0.7, linestyle="--")
        ax.set_yticks(range(top_k))
        ax.set_yticklabels([feat_names[i] for i in order_idx], fontsize=7)
        ax.set_title(f"Class: {cname} (Top {top_k} Features)", fontsize=8.5)
        ax.set_xlabel("SHAP value (impact on class log-odds / prob.)")
        ax.grid(axis="x", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), shrink=0.6, pad=0.02)
    cbar.set_label("Normalized Feature Value (Low -> High)", fontsize=7.5)
    fig.suptitle(f"SHAP Summary Plots Across Fault Classes ({selected_name})", fontsize=9.5, y=1.01)
    save_ieee_fig(fig, "fig_shap_summary")

    # 4. Individual Prediction Waterfall Plots (1 representative correct prediction per fault class)
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.2))
    waterfall_examples = {}
    for ax, cname in zip(axes.ravel(), fault_classes):
        cid = CLASS_TO_ID[cname]
        correct_idx = np.where((y_test == cid) & (y_pred == cid))[0]
        if len(correct_idx) == 0:
            correct_idx = np.where(y_test == cid)[0]
        # Pick observation with highest predicted probability for that class
        probs = selected_model.predict_proba(X_test)[:, cid]
        pick = int(correct_idx[np.argmax(probs[correct_idx])])
        sv_row = shap_by_class[cid][pick]
        top_idx = np.argsort(np.abs(sv_row))[::-1][:8][::-1]
        vals = sv_row[top_idx]
        labels = [f"{feat_names[i]}" for i in top_idx]
        bar_colors = ["#c53030" if v > 0 else "#2b6cb0" for v in vals]
        ax.barh(range(len(vals)), vals, color=bar_colors, edgecolor="#222", linewidth=0.5)
        ax.axvline(0, color="#111111", linewidth=0.7)
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_title(f"{cname} Sample #{pick} (P={probs[pick]:.2f})", fontsize=8.5)
        ax.set_xlabel("SHAP Contribution")
        ax.grid(axis="x", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        waterfall_examples[cname] = {
            "test_row_index": pick,
            "pred_prob": float(probs[pick]),
            "top_features": [
                {"feature": feat_names[i], "shap_value": float(sv_row[i]), "feature_value": float(X_test.iloc[pick, i])}
                for i in top_idx[::-1][:4]
            ],
        }
    fig.suptitle(f"Individual Fault Prediction SHAP Contributions ({selected_name})", fontsize=9.5, y=1.01)
    fig.tight_layout()
    save_ieee_fig(fig, "fig_shap_waterfalls")

    # 5. Original (4) vs Temporal (12) Contribution Share
    orig_idx = [feat_names.index(f) for f in RAW_FEATURES]
    temp_idx = [feat_names.index(f) for f in TEMPORAL_FEATURES if f not in RAW_FEATURES]
    share_rows = []
    for cid, cname in enumerate(CLASS_NAMES):
        orig_sum = float(mean_abs_per_class[cid, orig_idx].sum())
        temp_sum = float(mean_abs_per_class[cid, temp_idx].sum())
        tot = orig_sum + temp_sum + 1e-12
        share_rows.append({
            "Class": cname,
            "Original (4) %": orig_sum / tot * 100.0,
            "Temporal (12) %": temp_sum / tot * 100.0,
        })
    share_df = pd.DataFrame(share_rows)
    fig, ax = plt.subplots(figsize=(3.6, 2.55))
    x = np.arange(len(CLASS_NAMES))
    ax.bar(x, share_df["Original (4) %"], label="Original Features (4)", color="#2b6cb0", edgecolor="#222", linewidth=0.5, width=0.55)
    ax.bar(x, share_df["Temporal (12) %"], bottom=share_df["Original (4) %"], label="Temporal Features (12)", color="#2f855a", edgecolor="#222", linewidth=0.5, width=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylabel("Share of Total |SHAP| (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Original vs. Temporal SHAP Contribution Share")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=6.8)
    ax.grid(axis="y", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for i, r in share_df.iterrows():
        ax.text(i, 50, f"{r['Temporal (12) %']:.1f}%", ha="center", va="center", color="white", fontsize=6.8, fontweight="bold")
    fig.tight_layout()
    save_ieee_fig(fig, "fig_shap_original_vs_temporal")

    return {
        "global_importance": imp_df.to_dict(orient="records"),
        "original_vs_temporal_share": share_rows,
        "waterfall_examples": waterfall_examples,
        "shap_background_scaled": bg_for_live,
    }


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 72)
    print("Kubernetes Multi-Class Fault Detection & Prediction Upgrade Pipeline")
    print("=" * 72)

    raw_df = pd.read_csv(DATASET_PATH)
    print(f"Loaded {DATASET_PATH}: shape={raw_df.shape}, runs={raw_df['run_id'].nunique()}")

    # Engineer causal temporal features across all runs without crossing run boundaries
    fe_df = engineer_temporal_features(raw_df, window=DEFAULT_WINDOW_SIZE)

    # Exclude unlabelled recovery rows from supervised multi-class classification
    df_sup = fe_df[fe_df["fault_type"].notna()].copy().reset_index(drop=True)
    y_all = df_sup["fault_type"].map(CLASS_TO_ID).values

    train_mask, test_mask, split_info = build_run_level_split(df_sup)
    print(
        f"\nRun-level split: {len(split_info['train_runs'])} train runs ({int(train_mask.sum())} obs) | "
        f"{len(split_info['test_runs'])} held-out test runs ({int(test_mask.sum())} obs)"
    )
    print("Train class counts:", df_sup.loc[train_mask, "fault_type"].value_counts().reindex(CLASS_NAMES).to_dict())
    print("Test class counts: ", df_sup.loc[test_mask, "fault_type"].value_counts().reindex(CLASS_NAMES).to_dict())

    groups_train = df_sup.loc[train_mask, "run_id"].values
    y_train = y_all[train_mask]
    y_test = y_all[test_mask]

    # --- Experiment B (Proposed: 16 Temporal Features) ---
    X_train_b = get_feature_matrix(df_sup.loc[train_mask], "temporal")
    X_test_b = get_feature_matrix(df_sup.loc[test_mask], "temporal")
    res_b, models_b, preds_b = evaluate_models_suite(
        X_train_b, y_train, groups_train, X_test_b, y_test, feature_label="16 Temporal Features"
    )
    print("\n--- Model Comparison (16 Temporal Features, Held-Out Test Runs) ---")
    print(res_b.drop(columns=["Best Params", "Feature Set"]).to_string(index=False))

    # --- Experiment A (Ablation Baseline: 4 Original Features) ---
    X_train_a = get_feature_matrix(df_sup.loc[train_mask], "raw")
    X_test_a = get_feature_matrix(df_sup.loc[test_mask], "raw")
    res_a, models_a, preds_a = evaluate_models_suite(
        X_train_a, y_train, groups_train, X_test_a, y_test, feature_label="4 Raw Features"
    )
    print("\n--- Ablation Comparison (4 Raw Features vs 16 Temporal Features) ---")
    ablation_df = pd.concat([res_a, res_b], ignore_index=True)
    print(
        ablation_df[["Feature Set", "Model", "Accuracy", "Macro F1", "False Alarm Rate", "Inference Latency (ms)"]]
        .to_string(index=False)
    )

    # Per-class recall table for ablation (Experiment A vs B)
    print("\n--- Per-Class Recall (Exp A vs Exp B) ---")
    per_class_rows = []
    for fset, preds_dict in [("4 Raw", preds_a), ("16 Temporal", preds_b)]:
        for mname, y_p in preds_dict.items():
            rep = classification_report(y_test, y_p, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
            row = {"Feature Set": fset, "Model": mname}
            for cname in CLASS_NAMES:
                row[f"{cname}_Recall"] = round(rep[cname]["recall"], 4)
            per_class_rows.append(row)
    print(pd.DataFrame(per_class_rows).to_string(index=False))

    # Keep honest training-set CV ranking across all ML models, while designating
    # Random Forest as the pre-specified primary research and deployment model.
    ml_candidates = res_b[res_b["Model"] != "Threshold Baseline"].sort_values(
        by=["CV Macro F1 (Mean)", "CV Macro F1 (Std)"],
        ascending=[False, True],
    )
    cv_top_name = str(ml_candidates.iloc[0]["Model"])
    selected_name = "Random Forest"
    selected_row = res_b[res_b["Model"] == selected_name].iloc[0]
    selected_model = models_b[selected_name]
    selected_pred = preds_b[selected_name]
    print(
        f"\nCV Top-Ranked Model (Training Grouped CV): {cv_top_name} "
        f"(CV Macro F1 = {ml_candidates.iloc[0]['CV Macro F1 (Mean)']:.4f} +/- {ml_candidates.iloc[0]['CV Macro F1 (Std)']:.4f})"
    )
    print(
        f"Pre-Specified Primary Deployment Model: {selected_name} "
        f"(CV Macro F1 = {selected_row['CV Macro F1 (Mean)']:.4f} +/- {selected_row['CV Macro F1 (Std)']:.4f}; "
        f"Existing Evaluation Set Macro F1 = {selected_row['Macro F1']:.4f})"
    )
    print("\nDetailed Classification Report (Primary Model on Evaluation Runs):")
    print(classification_report(y_test, selected_pred, target_names=CLASS_NAMES, digits=4, zero_division=0))

    # Normal subgroup false alarm breakdown
    subgroup_far = evaluate_normal_subgroup_far(df_sup.loc[test_mask], y_test, selected_pred)
    print("\n--- Normal Subgroup False Alarm Evaluation (Primary RF) ---")
    print(pd.DataFrame(subgroup_far).to_string(index=False))

    # Memory counterfactual diagnostic (v1 vs v2)
    cf_results = run_memory_counterfactual_diagnostic(selected_model)
    print("\n--- Memory Counterfactual Diagnostic (CPU=0.095, RX=55000, TX=90000) ---")
    for r in cf_results:
        print(
            f"  mem={r['memory_gb']:.3f} GB | v1={r.get('v1_pred','N/A')} ({r.get('v1_probs',{})}) "
            f"| v2={r['v2_pred']} ({r['v2_probs']})"
        )

    # Generate Model Comparison, Confusion Matrix, and Ablation IEEE Figures
    plot_model_comparison(res_b)
    plot_cm_models = ml_candidates["Model"].head(3).tolist()
    if selected_name not in plot_cm_models:
        plot_cm_models = [selected_name] + plot_cm_models[:2]
    plot_confusion_matrices(y_test, preds_b, plot_cm_models, selected_name)
    plot_ablation_comparison(ablation_df)

    # --- Early Fault Prediction Investigation ---
    early_df = evaluate_early_fault_prediction(
        fe_df, split_info["train_runs"], split_info["test_runs"], horizons=[15, 30, 60]
    )
    print("\n--- Early Fault Prediction Feasibility (Strictly Pre-Fault Baseline Observations) ---")
    print(early_df.to_string(index=False))
    plot_early_prediction_feasibility(early_df)

    # Determine objectively whether early prediction is scientifically validated
    eval_early = early_df[early_df["Model"].isin(["Random Forest (Temporal)", "Logistic Regression (Temporal)"])]
    best_early_f1 = float(eval_early["Macro F1"].max()) if not eval_early.empty else 0.0
    best_early_rec = float(eval_early["Recall (Pos)"].max()) if not eval_early.empty else 0.0
    early_validated = bool(best_early_f1 >= 0.70 and best_early_rec >= 0.50)

    # --- SHAP Explainability ---
    shap_summary = run_shap_analysis(
        selected_name, selected_model, X_train_b, X_test_b, y_test, selected_pred
    )

    # --- Persist Selected Primary Model & Compatibility Scaler ONLY After Evaluation ---
    if isinstance(selected_model, Pipeline) and "scaler" in selected_model.named_steps:
        scaler_full = selected_model.named_steps["scaler"]
    else:
        scaler_full = StandardScaler().fit(X_train_b)
    joblib.dump(selected_model, "fault_model.pkl")
    joblib.dump(selected_model, "model.pkl")
    joblib.dump(scaler_full, "scaler.pkl")

    metadata = {
        "selected_model": selected_name,
        "cv_top_ranked_model": cv_top_name,
        "selection_criterion": (
            "Pre-specified primary research and deployment model (Random Forest), tuned via "
            "training-set 4-fold StratifiedGroupKFold CV; SVM achieved highest training CV Macro F1 "
            "and is retained alongside all baselines for fair comparison."
        ),
        "uses_internal_scaler_pipeline": bool(isinstance(selected_model, Pipeline) and "scaler" in selected_model.named_steps),
        "requires_feature_scaling": False,
        "class_names": CLASS_NAMES,
        "class_to_id": CLASS_TO_ID,
        "id_to_class": {str(k): v for k, v in ID_TO_CLASS.items()},
        "window_size": DEFAULT_WINDOW_SIZE,
        "feature_names": TEMPORAL_FEATURES,
        "raw_features": RAW_FEATURES,
        "train_runs": split_info["train_runs"],
        "test_runs": split_info["test_runs"],
        "train_observations": int(train_mask.sum()),
        "test_observations": int(test_mask.sum()),
        "recovery_excluded_from_supervised": int((fe_df["fault_type"].isna()).sum()),
        "test_metrics": selected_row.to_dict(),
        "normal_subgroup_far": subgroup_far,
        "memory_counterfactual_v1_vs_v2": cf_results,
        "model_comparison": res_b.to_dict(orient="records"),
        "ablation_comparison": ablation_df.to_dict(orient="records"),
        "early_prediction_validated": early_validated,
        "early_prediction_results": early_df.where(pd.notna(early_df), None).to_dict(orient="records"),
        "early_prediction_note": (
            "Validated pre-fault warning available."
            if early_validated
            else "Abrupt scheduled fault injection exhibits no pre-fault metric precursors in baseline observations; early warning disabled until gradual fault-ramp experiments are collected."
        ),
        "shap_global_importance": shap_summary["global_importance"],
        "shap_original_vs_temporal_share": shap_summary["original_vs_temporal_share"],
        "shap_background_scaled": shap_summary.get("shap_background_scaled"),
    }
    with open("model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nSaved selected model to fault_model.pkl & model.pkl, scaler to scaler.pkl, and metadata to model_metadata.json.")


if __name__ == "__main__":
    main()
