"""
Shared temporal feature engineering module for Kubernetes fault detection and prediction.

Generates causal, run-isolated rolling statistics (mean, standard deviation, and
first-order difference) for the four Prometheus monitoring metrics so that offline
training, evaluation, and live inference share identical transformations, including
a timestamp-aware 45-second gap-reset mechanism.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

RAW_FEATURES: List[str] = ["cpu", "memory", "rx", "tx"]

TEMPORAL_FEATURES: List[str] = [
    "cpu",
    "memory",
    "rx",
    "tx",
    "cpu_mean",
    "cpu_std",
    "cpu_diff",
    "memory_mean",
    "memory_std",
    "memory_diff",
    "rx_mean",
    "rx_std",
    "rx_diff",
    "tx_mean",
    "tx_std",
    "tx_diff",
]

METADATA_AND_TARGET_COLUMNS: List[str] = [
    "timestamp",
    "run_id",
    "elapsed_seconds",
    "label",
    "fault_type",
    "phase",
    "fault_onset_time",
    "sample_valid",
]

DEFAULT_WINDOW_SIZE: int = 4  # ~1 minute at 15-second sampling interval
DEFAULT_MAX_GAP_SECONDS: float = 45.0  # 3x nominal 15s interval; prevents stale mixing


def _parse_utc_timestamp(ts: Optional[Union[str, datetime, pd.Timestamp]]) -> datetime:
    if ts is None:
        return datetime.now(timezone.utc)
    if isinstance(ts, pd.Timestamp):
        dt = ts.to_pydatetime()
    elif isinstance(ts, datetime):
        dt = ts
    else:
        dt = pd.to_datetime(ts, utc=True).to_pydatetime()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def engineer_temporal_features(
    df: pd.DataFrame,
    window: int = DEFAULT_WINDOW_SIZE,
    max_gap_seconds: Optional[float] = DEFAULT_MAX_GAP_SECONDS,
    group_col: str = "run_id",
    time_col: str = "timestamp",
    validate_no_leakage: bool = True,
) -> pd.DataFrame:
    """
    Compute causal temporal features independently within each experimental run.

    Initial-window and gap-reset handling:
    - Observations are sorted chronologically within each `run_id`.
    - If `max_gap_seconds` is set (default 45.0 s = 3x nominal 15 s interval), any
      within-run gap exceeding `max_gap_seconds` starts a fresh contiguous segment
      so stale pre-gap observations are never mixed into the rolling window.
    - Rolling windows are strictly causal (`center=False`) and never cross `run_id`
      or gap-segment boundaries.
    - Rolling mean uses `min_periods=1` (equals the current observation at segment start).
    - Rolling standard deviation uses sample std (`ddof=1`, `min_periods=1`); the first
      observation in a segment is filled with `0.0`.
    - First-order difference (`x[t] - x[t-1]`) at index 0 of a segment is filled with `0.0`.
    """
    if window < 2:
        raise ValueError(f"Rolling window must be >= 2, got {window}.")

    missing_cols = [c for c in RAW_FEATURES + [group_col, time_col] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for feature engineering: {missing_cols}")

    work = df.copy()
    work["_parsed_ts"] = pd.to_datetime(work[time_col], utc=True, errors="coerce")
    if work["_parsed_ts"].isna().any():
        raise ValueError("Invalid or unparseable timestamps detected in dataset.")

    sort_cols = [group_col, "_parsed_ts"]
    if "elapsed_seconds" in work.columns:
        sort_cols.append("elapsed_seconds")
    work = work.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    # Split within-run segments if inter-sample gap exceeds max_gap_seconds
    dt_sec = work.groupby(group_col, sort=False)["_parsed_ts"].diff().dt.total_seconds()
    is_new_seg = dt_sec.isna()
    if max_gap_seconds is not None:
        is_new_seg = is_new_seg | (dt_sec > max_gap_seconds)
    work["_seg_id"] = is_new_seg.cumsum()

    grouped = work.groupby("_seg_id", sort=False)

    for feat in RAW_FEATURES:
        work[f"{feat}_mean"] = (
            grouped[feat]
            .rolling(window=window, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )
        work[f"{feat}_std"] = (
            grouped[feat]
            .rolling(window=window, min_periods=1)
            .std(ddof=1)
            .reset_index(level=0, drop=True)
            .fillna(0.0)
        )
        work[f"{feat}_diff"] = grouped[feat].diff().fillna(0.0)

    if validate_no_leakage:
        first_idx = work.groupby("_seg_id", sort=False).head(1).index
        for feat in RAW_FEATURES:
            assert np.allclose(work.loc[first_idx, f"{feat}_diff"].values, 0.0), (
                f"Boundary leakage detected in {feat}_diff"
            )
            assert np.allclose(work.loc[first_idx, f"{feat}_std"].values, 0.0), (
                f"Boundary leakage detected in {feat}_std"
            )

    work = work.drop(columns=["_parsed_ts", "_seg_id"])
    return work


def get_feature_matrix(
    df: pd.DataFrame,
    feature_set: str = "temporal",
) -> pd.DataFrame:
    """
    Extract strictly the model input feature matrix, excluding all metadata and targets.

    Parameters
    ----------
    feature_set : {'raw', 'temporal'}
        'raw' returns the 4 original monitoring features; 'temporal' returns all 16.
    """
    if feature_set == "raw":
        cols = RAW_FEATURES
    elif feature_set == "temporal":
        cols = TEMPORAL_FEATURES
    else:
        raise ValueError(f"Unknown feature_set '{feature_set}'. Expected 'raw' or 'temporal'.")

    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing engineered feature columns: {missing}")

    overlap = set(cols).intersection(METADATA_AND_TARGET_COLUMNS)
    if overlap:
        raise RuntimeError(f"Metadata columns leaked into feature matrix: {overlap}")

    return df[cols].copy()


class LiveTemporalFeatureBuffer:
    """
    Causal, timestamp-aware rolling buffer for live Prometheus inference.

    Maintains up to `window` consecutive observations and computes the exact same
    16-feature vector used during offline training. Automatically resets the rolling
    window if consecutive observations are separated by more than `max_gap_seconds`
    (default 45.0 s), matching `engineer_temporal_features` segment breaks.
    """

    def __init__(
        self,
        window: int = DEFAULT_WINDOW_SIZE,
        max_gap_seconds: Optional[float] = DEFAULT_MAX_GAP_SECONDS,
    ) -> None:
        if window < 2:
            raise ValueError(f"Rolling window must be >= 2, got {window}.")
        self.window = window
        self.max_gap_seconds = max_gap_seconds
        self._history: Dict[str, deque] = {
            feat: deque(maxlen=window) for feat in RAW_FEATURES
        }
        self._timestamps: deque = deque(maxlen=window)
        self._last_ts_dt: Optional[datetime] = None
        self.last_gap_reset: bool = False
        self.last_gap_seconds: Optional[float] = None

    @property
    def count(self) -> int:
        return len(self._timestamps)

    @property
    def is_warm(self) -> bool:
        return self.count >= self.window

    def reset(self) -> None:
        for buf in self._history.values():
            buf.clear()
        self._timestamps.clear()
        self._last_ts_dt = None

    def update_and_extract(
        self,
        cpu: float,
        memory: float,
        rx: float,
        tx: float,
        timestamp: Optional[Union[str, datetime, pd.Timestamp]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """
        Validate metrics, enforce the 45-second gap-reset guard, append the new
        observation, and return (1x16 DataFrame, feature dictionary).
        """
        sample = {"cpu": float(cpu), "memory": float(memory), "rx": float(rx), "tx": float(tx)}
        for feat, val in sample.items():
            if not np.isfinite(val) or val < 0:
                raise ValueError(f"Invalid metric reading for {feat}: {val}")

        ts_dt = _parse_utc_timestamp(timestamp)
        self.last_gap_reset = False
        self.last_gap_seconds = None

        if self._last_ts_dt is not None:
            gap_s = (ts_dt - self._last_ts_dt).total_seconds()
            self.last_gap_seconds = float(gap_s)
            if (self.max_gap_seconds is not None and gap_s > self.max_gap_seconds) or gap_s < 0.0:
                self.reset()
                self.last_gap_reset = True

        for feat, val in sample.items():
            self._history[feat].append(val)
        self._timestamps.append(ts_dt.isoformat())
        self._last_ts_dt = ts_dt

        row: Dict[str, float] = {feat: sample[feat] for feat in RAW_FEATURES}
        for feat in RAW_FEATURES:
            vals = list(self._history[feat])
            row[f"{feat}_mean"] = float(np.mean(vals))
            row[f"{feat}_std"] = float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0
            row[f"{feat}_diff"] = float(vals[-1] - vals[-2]) if len(vals) >= 2 else 0.0

        df_row = pd.DataFrame([[row[c] for c in TEMPORAL_FEATURES]], columns=TEMPORAL_FEATURES)
        return df_row, row
