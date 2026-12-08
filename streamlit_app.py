import json
import os
import subprocess
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="KubeInsight | Kubernetes Fault Detection",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =========================
# ENVIRONMENT & CONSTANTS
# =========================
FASTAPI_BASE_URL = os.getenv("FASTAPI_URL", "http://127.0.0.1:8000").rstrip("/")
PROM_URL = os.getenv("PROMETHEUS_URL", "http://127.0.0.1:9091/api/v1/query")
PROM_RANGE_URL = PROM_URL.replace("/api/v1/query", "/api/v1/query_range")
GRAFANA_URL = os.getenv("GRAFANA_URL", "http://localhost:3000").rstrip("/")
SAMPLE_INTERVAL_SECONDS = float(os.getenv("SAMPLE_INTERVAL_SECONDS", "15.0"))
HISTORY_FILE = "fault_history.csv"
STATE_FILE = "last_state.txt"

ALL_CLASSES = ["Normal", "CPU", "Memory", "RX", "TX"]

PROM_QUERIES = {
    "cpu": "sum(rate(container_cpu_usage_seconds_total[1m]))",
    "memory": "sum(container_memory_usage_bytes)",
    "rx": "sum(rate(node_network_receive_bytes_total[1m]))",
    "tx": "sum(rate(node_network_transmit_bytes_total[1m0s]))",
}

LIVE_TIME_RANGES = {
    "Live Session": 0,
    "Last 15m": 15,
    "Last 30m": 30,
    "Last 1h": 60,
}

TIMELINE_TIME_RANGES = {
    "All History": None,
    "Last 1h": timedelta(hours=1),
    "Last 24h": timedelta(hours=24),
    "Last 7d": timedelta(days=7),
}

# Localhost-safe HTTP session (ignores OS HTTP_PROXY env vars)
_http = requests.Session()
_http.trust_env = False

# =========================
# CENTRALIZED THEME PALETTES
# =========================
THEMES: Dict[str, Dict[str, str]] = {
    "light": {
        "app_bg": "#F6F7FB",
        "card_bg": "#FFFFFF",
        "subtle_bg": "#F1F5F9",
        "text_primary": "#0F172A",
        "text_secondary": "#475569",
        "text_muted": "#64748B",
        "border": "#E2E8F0",
        "accent": "#635BDB",
        "accent_hover": "#4F46E5",
        "accent_fg": "#FFFFFF",
        "grid": "#E2E8F0",
        "track": "#E2E8F0",
        "shadow": "0 4px 18px rgba(15, 23, 42, 0.05)",
        "alert_bg": "#FEF2F2",
        "alert_border": "#FECACA",
        "alert_text": "#991B1B",
        "ok_bg": "#ECFDF5",
        "ok_border": "#A7F3D0",
        "ok_text": "#065F46",
        "grafana_theme": "light",
    },
    "dark": {
        "app_bg": "#0F172A",
        "card_bg": "#1E293B",
        "subtle_bg": "#0B1220",
        "text_primary": "#F8FAFC",
        "text_secondary": "#CBD5E1",
        "text_muted": "#94A3B8",
        "border": "#334155",
        "accent": "#A5B4FC",
        "accent_hover": "#818CF8",
        "accent_fg": "#0F172A",
        "grid": "#334155",
        "track": "#334155",
        "shadow": "0 4px 18px rgba(0, 0, 0, 0.35)",
        "alert_bg": "rgba(239, 68, 68, 0.14)",
        "alert_border": "rgba(248, 113, 113, 0.45)",
        "alert_text": "#FECACA",
        "ok_bg": "rgba(34, 197, 94, 0.14)",
        "ok_border": "rgba(74, 222, 128, 0.45)",
        "ok_text": "#BBF7D0",
        "grafana_theme": "dark",
    },
}


def get_fault_colors(is_dark: bool) -> Dict[str, str]:
    """Consistent fault-class colors adjusted cleanly for light vs dark contrast."""
    if is_dark:
        return {
            "Normal": "#22C55E",  # Green
            "CPU": "#F59E0B",     # Amber
            "Memory": "#F87171",  # Red
            "RX": "#38BDF8",      # Blue
            "TX": "#A5B4FC",      # Purple
            "Unknown": "#94A3B8",
        }
    return {
        "Normal": "#16A34A",  # Green
        "CPU": "#D97706",     # Amber
        "Memory": "#DC2626",  # Red
        "RX": "#2563EB",      # Blue
        "TX": "#635BDB",      # Purple
        "Unknown": "#64748B",
    }


def _clean_html(markup: str) -> str:
    """Strip leading whitespace per line so CommonMark never parses HTML as a code block."""
    return "\n".join(line.lstrip() for line in markup.splitlines()).strip()


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"


def svg_icon(kind: str, stroke: str, size: int = 20) -> str:
    paths = {
        "logo": '<path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/>',
        "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/>',
        "memory": '<rect x="3" y="6" width="18" height="12" rx="2"/><line x1="8" y1="10" x2="8" y2="14"/><line x1="12" y1="10" x2="12" y2="14"/><line x1="16" y1="10" x2="16" y2="14"/>',
        "rx": '<path d="M12 3v12"/><path d="M7 10l5 5 5-5"/><path d="M5 20h14"/>',
        "tx": '<path d="M12 17V5"/><path d="M7 10l5-5 5 5"/><path d="M5 20h14"/>',
        "check": '<circle cx="12" cy="12" r="10"/><path d="M9 12l2 2 4-4"/>',
        "alert": '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    }
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="{stroke}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        f'{paths.get(kind, "")}</svg>'
    )


# =========================
# SESSION STATE & THEME INIT
# =========================
def init_session_state() -> None:
    defaults = {
        "dark_mode": False,
        "last_poll_mono": None,
        "last_predict_data": None,
        "last_predict_error": None,
        "last_health_data": None,
        "last_cluster_status": None,
        "telemetry_history": [],
        "last_seen_obs_ts": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()


def inject_theme_css(t: Dict[str, str]) -> None:
    css = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Poppins:wght@600;700&display=swap');

:root {{
    --ki-app-bg: {t["app_bg"]};
    --ki-card-bg: {t["card_bg"]};
    --ki-subtle-bg: {t["subtle_bg"]};
    --ki-text-primary: {t["text_primary"]};
    --ki-text-secondary: {t["text_secondary"]};
    --ki-text-muted: {t["text_muted"]};
    --ki-border: {t["border"]};
    --ki-accent: {t["accent"]};
    --ki-accent-hover: {t["accent_hover"]};
    --ki-accent-fg: {t["accent_fg"]};
}}

html, body, .stApp, [data-testid="stAppViewContainer"] {{
    background-color: var(--ki-app-bg) !important;
    color: var(--ki-text-primary) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}}

[data-testid="stHeader"] {{
    background: transparent !important;
    pointer-events: none !important;
    left: auto !important;
    right: 0 !important;
    width: auto !important;
    height: auto !important;
    box-shadow: none !important;
}}

[data-testid="stToolbar"] {{
    pointer-events: auto !important;
    position: relative !important;
    top: 0 !important;
    right: 0 !important;
    width: fit-content !important;
    padding: 0.35rem 0.5rem !important;
    background: transparent !important;
}}

[data-testid="stMainMenu"],
[data-testid="stMainMenu"] button,
[data-testid="stMainMenuPopover"],
[data-testid="stMainMenuList"],
[data-testid="stStatusWidget"] {{
    pointer-events: auto !important;
}}

[data-testid="stMainMenu"] button {{
    color: var(--ki-text-primary) !important;
    background-color: transparent !important;
}}

[data-testid="stMainMenu"] svg {{
    fill: var(--ki-text-primary) !important;
    color: var(--ki-text-primary) !important;
}}

[data-testid="stMainMenuList"] {{
    background-color: var(--ki-card-bg) !important;
    color: var(--ki-text-primary) !important;
    border: 1px solid var(--ki-border) !important;
    border-radius: 10px !important;
}}

[data-testid="stSidebar"] {{
    background-color: var(--ki-card-bg) !important;
}}

[data-testid="stAppDeployButton"], .stAppDeployButton, .stDeployButton {{
    display: none !important;
}}

.block-container {{
    padding-top: 0.9rem !important;
    padding-bottom: 2.25rem;
    max-width: 1380px;
}}

h1, h2, h3, h4, h5, h6,
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] strong,
[data-testid="stWidgetLabel"] label,
[data-testid="stWidgetLabel"] p {{
    color: var(--ki-text-primary) !important;
}}

[data-testid="stCaptionContainer"] p,
[data-testid="stCaptionContainer"] {{
    color: var(--ki-text-muted) !important;
    font-size: 0.80rem !important;
}}

[data-testid="stMetricLabel"] p {{
    color: var(--ki-text-secondary) !important;
}}

[data-testid="stMetricValue"] {{
    color: var(--ki-text-primary) !important;
}}

/* Global Navigation Bar Card */
.ki-navbar {{
    background: var(--ki-card-bg);
    border: 1px solid var(--ki-border);
    border-radius: 16px;
    padding: 14px 20px;
    box-shadow: {t["shadow"]};
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 14px;
    margin-bottom: 12px;
}}

.ki-brand {{
    display: flex;
    align-items: center;
    gap: 12px;
}}

.ki-logo {{
    width: 40px;
    height: 40px;
    border-radius: 11px;
    background: var(--ki-accent);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}}

.ki-app-name {{
    font-family: 'Poppins', 'Inter', sans-serif;
    font-size: 1.22rem;
    font-weight: 700;
    color: var(--ki-text-primary);
    line-height: 1.15;
}}

.ki-app-sub {{
    font-size: 0.76rem;
    color: var(--ki-text-muted);
    margin-top: 2px;
}}

.ki-pill-group {{
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}}

.ki-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    background: var(--ki-subtle-bg);
    border: 1px solid var(--ki-border);
    color: var(--ki-text-secondary);
}}

.ki-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}}

/* Segmented Navigation Radio */
div[data-testid="stRadio"] > div {{
    background: var(--ki-card-bg) !important;
    border: 1px solid var(--ki-border) !important;
    border-radius: 12px !important;
    padding: 5px !important;
    display: inline-flex !important;
    flex-wrap: wrap !important;
    gap: 4px !important;
    box-shadow: {t["shadow"]};
}}

div[data-testid="stRadio"] label {{
    border-radius: 8px !important;
    padding: 7px 16px !important;
    margin: 0 !important;
    cursor: pointer !important;
    background: transparent !important;
    transition: background 0.15s ease;
}}

div[data-testid="stRadio"] label:hover {{
    background: var(--ki-subtle-bg) !important;
}}

div[data-testid="stRadio"] label p {{
    font-size: 0.86rem !important;
    font-weight: 600 !important;
    color: var(--ki-text-secondary) !important;
    margin: 0 !important;
}}

div[data-testid="stRadio"] label:has(input:checked) {{
    background: var(--ki-accent) !important;
}}

div[data-testid="stRadio"] label:has(input:checked) p {{
    color: var(--ki-accent-fg) !important;
}}

div[data-testid="stRadio"] label > div:first-child {{
    display: none !important;
}}

/* Toggle */
[data-testid="stToggle"] label p {{
    color: var(--ki-text-primary) !important;
    font-size: 0.84rem !important;
    font-weight: 600 !important;
}}

/* Native Bordered Containers & Custom Cards */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]),
.ki-card {{
    background: var(--ki-card-bg) !important;
    border: 1px solid var(--ki-border) !important;
    border-radius: 14px !important;
    padding: 18px 20px !important;
    box-shadow: {t["shadow"]} !important;
    margin-bottom: 14px !important;
}}

.ki-kpi-card {{
    background: var(--ki-card-bg);
    border: 1px solid var(--ki-border);
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: {t["shadow"]};
    height: 100%;
    margin-bottom: 8px;
}}

.ki-kpi-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 8px;
}}

.ki-kpi-label {{
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ki-text-muted);
}}

.ki-icon-chip {{
    width: 34px;
    height: 34px;
    border-radius: 9px;
    display: flex;
    align-items: center;
    justify-content: center;
}}

.ki-kpi-value {{
    font-family: 'Poppins', 'Inter', sans-serif;
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--ki-text-primary);
    line-height: 1.15;
}}

.ki-kpi-unit {{
    font-size: 0.78rem;
    color: var(--ki-text-secondary);
    margin-top: 4px;
    margin-bottom: 8px;
}}

.ki-page-title {{
    font-family: 'Poppins', 'Inter', sans-serif;
    font-size: 1.35rem;
    font-weight: 700;
    color: var(--ki-text-primary);
    margin: 4px 0 2px 0;
}}

.ki-section-title {{
    font-family: 'Poppins', 'Inter', sans-serif;
    font-size: 1.02rem;
    font-weight: 600;
    color: var(--ki-text-primary);
    margin: 0 0 2px 0;
}}

.ki-section-sub {{
    font-size: 0.82rem;
    color: var(--ki-text-secondary);
    margin: 0 0 12px 0;
}}

/* Probability Bars */
.ki-prob-row {{
    margin-bottom: 10px;
}}
.ki-prob-meta {{
    display: flex;
    justify-content: space-between;
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--ki-text-primary);
    margin-bottom: 4px;
}}
.ki-prob-track {{
    width: 100%;
    height: 8px;
    background: {t["track"]};
    border-radius: 999px;
    overflow: hidden;
}}
.ki-prob-fill {{
    height: 100%;
    border-radius: 999px;
}}

/* Buttons, Links & Inputs */
.stButton > button,
.stDownloadButton > button,
[data-testid="stLinkButton"] > a {{
    background-color: var(--ki-card-bg) !important;
    color: var(--ki-text-primary) !important;
    border: 1px solid var(--ki-border) !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
}}

.stButton > button:hover,
.stDownloadButton > button:hover,
[data-testid="stLinkButton"] > a:hover {{
    border-color: var(--ki-accent) !important;
    color: var(--ki-accent) !important;
}}

div[data-baseweb="select"] > div {{
    background-color: var(--ki-card-bg) !important;
    border-color: var(--ki-border) !important;
    color: var(--ki-text-primary) !important;
    border-radius: 10px !important;
}}

div[data-baseweb="select"] span,
div[data-baseweb="select"] input {{
    color: var(--ki-text-primary) !important;
}}

div[data-baseweb="tag"] {{
    background-color: var(--ki-subtle-bg) !important;
    border: 1px solid var(--ki-border) !important;
    color: var(--ki-text-primary) !important;
}}

div[data-baseweb="tag"] span {{
    color: var(--ki-text-primary) !important;
}}

div[data-baseweb="popover"],
ul[role="listbox"],
li[role="option"] {{
    background-color: var(--ki-card-bg) !important;
    color: var(--ki-text-primary) !important;
    border-color: var(--ki-border) !important;
}}

li[role="option"]:hover {{
    background-color: var(--ki-subtle-bg) !important;
}}

/* Tables & Alerts */
[data-testid="stDataFrame"] {{
    background-color: var(--ki-card-bg) !important;
    border-radius: 10px !important;
}}

[data-testid="stAlert"] {{
    background-color: var(--ki-card-bg) !important;
    border: 1px solid var(--ki-border) !important;
    color: var(--ki-text-primary) !important;
}}

.ki-cmd {{
    background: var(--ki-subtle-bg);
    border: 1px solid var(--ki-border);
    border-left: 3px solid var(--ki-accent);
    border-radius: 9px;
    padding: 9px 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.79rem;
    color: var(--ki-text-primary);
    margin-bottom: 10px;
    overflow-x: auto;
}}

[data-testid="stCode"],
[data-testid="stCode"] > div,
[data-testid="stCode"] pre {{
    background-color: var(--ki-subtle-bg) !important;
    color: var(--ki-text-primary) !important;
    border: 1px solid var(--ki-border) !important;
    border-radius: 10px !important;
}}

[data-testid="stCode"] code,
[data-testid="stCode"] span {{
    color: var(--ki-text-primary) !important;
}}

[data-testid="stCode"] button {{
    color: var(--ki-text-secondary) !important;
}}

.ki-banner-alert {{
    background: {t["alert_bg"]};
    border: 1px solid {t["alert_border"]};
    color: {t["alert_text"]};
    border-radius: 12px;
    padding: 12px 16px;
    font-size: 0.86rem;
    font-weight: 500;
    margin-bottom: 14px;
}}

.ki-banner-ok {{
    background: {t["ok_bg"]};
    border: 1px solid {t["ok_border"]};
    color: {t["ok_text"]};
    border-radius: 12px;
    padding: 12px 16px;
    font-size: 0.86rem;
    font-weight: 500;
    margin-bottom: 14px;
}}

.ki-badge {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
}}
</style>
"""
    st.markdown(_clean_html(css), unsafe_allow_html=True)


# =========================
# FORMATTING & HISTORY HELPERS
# =========================
def format_bytes_rate(bps: Optional[float]) -> Tuple[str, str]:
    if bps is None:
        return "Unavailable", "Waiting for telemetry"
    if bps >= 1_000_000:
        return f"{bps / 1_000_000:.2f} MB/s", f"{bps:,.0f} B/s"
    if bps >= 1_000:
        return f"{bps / 1_000:.2f} KB/s", f"{bps:,.0f} B/s"
    return f"{bps:.1f} B/s", f"{bps:,.1f} B/s"


def format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m {rem:02d}s"
    hrs, mins = divmod(mins, 60)
    return f"{hrs}h {mins:02d}m"


def normalize_fault_class(prediction: str, root_cause: str) -> str:
    pred_u = str(prediction).strip().upper()
    rc_u = str(root_cause).strip().upper()
    if pred_u == "NORMAL" or rc_u == "NORMAL":
        return "Normal"
    mapping = {
        "CPU": "CPU",
        "MEMORY": "Memory",
        "NETWORK_RX": "RX",
        "RX": "RX",
        "NETWORK_TX": "TX",
        "TX": "TX",
    }
    return mapping.get(rc_u, str(root_cause).strip() or "Unknown")


def get_last_state() -> Optional[str]:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return f.read().strip()
        except Exception:
            return None
    return None


def set_last_state(state: str) -> None:
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            f.write(state)
    except Exception:
        pass


def append_history_transition(
    timestamp_iso: str,
    cpu: float,
    memory: float,
    rx: float,
    tx: float,
    fault_type: str,
) -> None:
    """Append only valid state transitions so stale or unchanged samples never duplicate."""
    status = "NORMAL" if fault_type == "Normal" else "FAULT"
    rca_map = {"Normal": "NORMAL", "CPU": "CPU", "Memory": "MEMORY", "RX": "NETWORK_RX", "TX": "NETWORK_TX"}
    state_tag = f"{status}:{fault_type}"
    if state_tag == get_last_state():
        return

    file_exists = os.path.exists(HISTORY_FILE) and os.path.getsize(HISTORY_FILE) > 0
    try:
        dt_str = pd.to_datetime(timestamp_iso, utc=True).tz_convert(None).strftime("%Y-%m-%d %H:%M:%S.%f")
    except Exception:
        dt_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")

    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        if not file_exists:
            f.write("Time,CPU,Memory,RX,TX,Prediction,RootCause\n")
        f.write(f"{dt_str},{cpu},{memory},{rx},{tx},{status},{rca_map.get(fault_type, fault_type.upper())}\n")
    set_last_state(state_tag)


# =========================
# BACKEND & PROMETHEUS POLLING
# =========================
def fetch_prom_instant(query: str) -> Tuple[Optional[float], Optional[str]]:
    try:
        r = _http.get(PROM_URL, params={"query": query}, timeout=4)
        r.raise_for_status()
        payload = r.json()
        if payload.get("status") != "success":
            return None, "Prometheus query failed"
        res = payload.get("data", {}).get("result", [])
        if not res:
            return None, "Empty result"
        return float(res[0]["value"][1]), None
    except Exception as exc:
        return None, str(exc)


def fetch_cluster_status() -> Dict[str, Any]:
    ready_nodes, err_rn = fetch_prom_instant('count(count by (node) (kube_node_status_condition{condition="Ready",status="true"} == 1))')
    total_nodes, err_tn = fetch_prom_instant("count(count by (node) (kube_node_info))")
    running_pods, err_rp = fetch_prom_instant('count(count by (namespace, pod) (kube_pod_status_phase{phase="Running"} == 1))')
    prom_ok = err_rn is None or err_tn is None or err_rp is None

    grafana_ok = False
    try:
        gr = _http.get(f"{GRAFANA_URL}/api/health", timeout=2)
        grafana_ok = gr.status_code == 200
    except Exception:
        grafana_ok = False

    return {
        "prom_connected": prom_ok,
        "ready_nodes": int(ready_nodes) if ready_nodes is not None else None,
        "total_nodes": int(total_nodes) if total_nodes is not None else None,
        "running_pods": int(running_pods) if running_pods is not None else None,
        "grafana_ok": grafana_ok,
    }


def fetch_prom_range_df(minutes: int) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    if minutes <= 0:
        return None, None
    end_ts = time.time()
    start_ts = end_ts - minutes * 60
    series_map: Dict[str, pd.Series] = {}
    try:
        for key, query in PROM_QUERIES.items():
            r = _http.get(
                PROM_RANGE_URL,
                params={"query": query, "start": start_ts, "end": end_ts, "step": "15s"},
                timeout=6,
            )
            r.raise_for_status()
            payload = r.json()
            res = payload.get("data", {}).get("result", [])
            if not res:
                return None, f"No Prometheus history returned for {key}"
            vals = res[0].get("values", [])
            idx = pd.to_datetime([float(v[0]) for v in vals], unit="s", utc=True)
            series_map[key] = pd.Series([float(v[1]) for v in vals], index=idx, name=key)

        df = pd.concat(series_map.values(), axis=1).sort_index()
        df["Time"] = df.index
        df["CPU (cores)"] = df["cpu"]
        df["Memory (GB)"] = df["memory"] / 1e9
        df["RX (KB/s)"] = df["rx"] / 1024.0
        df["TX (KB/s)"] = df["tx"] / 1024.0
        return df.reset_index(drop=True), None
    except Exception as exc:
        return None, str(exc)


def sync_live_state(force: bool = False) -> None:
    """Poll FastAPI on a strict 15-second interval so tab/theme changes never duplicate inference."""
    now_mono = time.monotonic()
    last_mono = st.session_state.last_poll_mono
    if not force and last_mono is not None and (now_mono - last_mono) < SAMPLE_INTERVAL_SECONDS:
        return

    st.session_state.last_poll_mono = now_mono
    st.session_state.last_cluster_status = fetch_cluster_status()

    try:
        hr = _http.get(f"{FASTAPI_BASE_URL}/health", timeout=4)
        if hr.status_code == 200:
            st.session_state.last_health_data = hr.json()
    except Exception:
        pass

    try:
        pr = _http.get(f"{FASTAPI_BASE_URL}/predict", params={"explain": "true", "top_k": 16}, timeout=12)
        pr.raise_for_status()
        data = pr.json()
        if data.get("status") == "prometheus_error":
            st.session_state.last_predict_error = f"FastAPI reachable, Prometheus telemetry failed: {data.get('errors', {})}"
            st.session_state.last_predict_data = data
            return

        st.session_state.last_predict_data = data
        st.session_state.last_predict_error = None

        ts_iso = data.get("timestamp")
        is_new_obs = bool(data.get("sample_appended", False)) and not bool(data.get("observation_reused", False))
        if is_new_obs and ts_iso and ts_iso != st.session_state.last_seen_obs_ts:
            st.session_state.last_seen_obs_ts = ts_iso
            cpu = float(data["cpu"])
            mem = float(data["memory"])
            rx = float(data["rx"])
            tx = float(data["tx"])
            ft = str(data.get("fault_type", "Normal"))
            conf = float(data.get("confidence", 0.0))

            st.session_state.telemetry_history.append(
                {
                    "Time": pd.to_datetime(ts_iso, utc=True),
                    "CPU (cores)": cpu,
                    "Memory (GB)": mem / 1e9,
                    "RX (KB/s)": rx / 1024.0,
                    "TX (KB/s)": tx / 1024.0,
                    "fault_type": ft,
                    "confidence": conf,
                }
            )
            if len(st.session_state.telemetry_history) > 240:
                st.session_state.telemetry_history = st.session_state.telemetry_history[-240:]

            append_history_transition(ts_iso, cpu, mem, rx, tx, ft)
    except Exception as exc:
        st.session_state.last_predict_error = f"FastAPI backend unreachable ({FASTAPI_BASE_URL}): {exc}"


# =========================
# CHARTS & VISUAL COMPONENTS
# =========================
def build_svg_sparkline(values: List[float], stroke_color: str) -> str:
    if len(values) < 2:
        return '<div style="height:26px; font-size:0.72rem; color:var(--ki-text-muted); display:flex; align-items:center;">Collecting trend...</div>'
    vmin, vmax = min(values), max(values)
    span = (vmax - vmin) if (vmax - vmin) > 1e-12 else 1.0
    w, h, pad = 210.0, 28.0, 3.0
    pts = []
    for i, v in enumerate(values[-20:]):
        n_pts = min(len(values), 20)
        x = (i / max(1, n_pts - 1)) * w
        y = h - pad - ((v - vmin) / span) * (h - 2 * pad)
        pts.append(f"{x:.1f},{y:.1f}")
    poly = " ".join(pts)
    return (
        f'<svg width="100%" height="28" viewBox="0 0 210 28" preserveAspectRatio="none">'
        f'<polyline fill="none" stroke="{stroke_color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" points="{poly}"/>'
        f"</svg>"
    )


def build_theme_line_chart(df: pd.DataFrame, y_col: str, title: str, color: str, unit: str, t: Dict[str, str]) -> alt.Chart:
    chart_df = df[["Time", y_col]].dropna().copy()
    chart_df["TimeLabel"] = pd.to_datetime(chart_df["Time"]).dt.strftime("%H:%M:%S UTC")
    return (
        alt.Chart(chart_df)
        .mark_area(
            line={"color": color, "strokeWidth": 2.2},
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color=hex_to_rgba(color, 0.24), offset=0),
                    alt.GradientStop(color=hex_to_rgba(color, 0.02), offset=1),
                ],
                x1=1,
                x2=1,
                y1=1,
                y2=0,
            ),
        )
        .encode(
            x=alt.X(
                "Time:T",
                title=None,
                axis=alt.Axis(grid=False, format="%H:%M:%S", labelColor=t["text_muted"], domainColor=t["border"], tickColor=t["border"], labelFontSize=11),
            ),
            y=alt.Y(
                f"{y_col}:Q",
                title=unit,
                scale=alt.Scale(zero=False),
                axis=alt.Axis(
                    gridColor=t["grid"],
                    gridDash=[3, 3],
                    domain=False,
                    tickCount=4,
                    labelColor=t["text_muted"],
                    titleColor=t["text_secondary"],
                    labelFontSize=11,
                ),
            ),
            tooltip=[
                alt.Tooltip("TimeLabel:N", title="Time"),
                alt.Tooltip(f"{y_col}:Q", title=title, format=".3f"),
            ],
        )
        .properties(
            height=220,
            title=alt.TitleParams(title, anchor="start", fontSize=13, fontWeight=600, color=t["text_primary"]),
        )
        .configure(background=t["card_bg"])
        .configure_view(strokeWidth=0, fill=t["card_bg"])
    )


def build_confidence_gauge_svg(confidence: float, color: str, t: Dict[str, str]) -> str:
    pct = max(0.0, min(100.0, confidence * 100.0))
    radius = 60
    circumference = 3.14159265 * radius
    dash_filled = circumference * (pct / 100.0)
    return (
        f'<div style="text-align:center; padding:6px 0;">'
        f'<svg width="170" height="104" viewBox="0 0 170 104">'
        f'<path d="M 25 86 A 60 60 0 0 1 145 86" fill="none" stroke="{t["track"]}" stroke-width="12" stroke-linecap="round"/>'
        f'<path d="M 25 86 A 60 60 0 0 1 145 86" fill="none" stroke="{color}" stroke-width="12" stroke-linecap="round" stroke-dasharray="{dash_filled:.2f} {circumference:.2f}"/>'
        f'<text x="85" y="72" text-anchor="middle" font-family="Poppins, Inter, sans-serif" font-size="25" font-weight="700" fill="{t["text_primary"]}">{pct:.1f}%</text>'
        f'<text x="85" y="94" text-anchor="middle" font-family="Inter, sans-serif" font-size="11" font-weight="600" fill="{t["text_muted"]}">CONFIDENCE</text>'
        f"</svg></div>"
    )


def group_fault_events(live_fault_type: Optional[str]) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Group consecutive identical predictions into unique events without stale duplicates."""
    rows: List[Dict[str, Any]] = []
    if os.path.exists(HISTORY_FILE) and os.path.getsize(HISTORY_FILE) > 0:
        try:
            raw = pd.read_csv(HISTORY_FILE)
            for _, r in raw.iterrows():
                ts = pd.to_datetime(r["Time"], errors="coerce")
                if pd.isna(ts):
                    continue
                ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
                fc = normalize_fault_class(r.get("Prediction", ""), r.get("RootCause", ""))
                rows.append({"Time": ts, "FaultClass": fc, "Confidence": None})
        except Exception:
            pass

    for obs in st.session_state.telemetry_history:
        rows.append({"Time": obs["Time"], "FaultClass": obs["fault_type"], "Confidence": obs["confidence"]})

    if not rows:
        return pd.DataFrame(), {"total_faults": 0, "active_alerts": 0, "returned_to_normal": 0}

    df = pd.DataFrame(rows).sort_values("Time").drop_duplicates(subset=["Time", "FaultClass"], keep="last").reset_index(drop=True)

    groups: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        fc, ts, conf = row["FaultClass"], row["Time"], row["Confidence"]
        if not groups or groups[-1]["FaultClass"] != fc:
            groups.append(
                {
                    "StartTime": ts,
                    "EndTime": ts,
                    "FaultClass": fc,
                    "Confs": [conf] if pd.notna(conf) else [],
                }
            )
        else:
            groups[-1]["EndTime"] = ts
            if pd.notna(conf):
                groups[-1]["Confs"].append(conf)

    now_utc = pd.Timestamp.now(tz="UTC")
    events: List[Dict[str, Any]] = []
    total_faults = 0
    active_alerts = 0
    returned_to_normal = 0
    fault_seq = 0

    for i, g in enumerate(groups):
        fc = g["FaultClass"]
        has_next = i + 1 < len(groups)
        next_start = groups[i + 1]["StartTime"] if has_next else now_utc
        next_fc = groups[i + 1]["FaultClass"] if has_next else None

        dur_s = max(0.0, (next_start - g["StartTime"]).total_seconds())
        conf_val = f"{100.0 * sum(g['Confs']) / len(g['Confs']):.1f}%" if g["Confs"] else "Historical (N/A)"

        if fc == "Normal":
            status = "Healthy Window" if has_next else "Healthy (Current)"
            event_id = "NORM"
        else:
            fault_seq += 1
            total_faults += 1
            event_id = f"EVT-{fault_seq:03d}"
            if has_next and next_fc == "Normal":
                status = "Returned to Normal"
                returned_to_normal += 1
            elif has_next:
                status = f"Transitioned ({next_fc})"
            elif live_fault_type and live_fault_type == fc:
                status = "Active Alert"
                active_alerts += 1
            else:
                status = "Latest Recorded"

        events.append(
            {
                "Event ID": event_id,
                "Start Time": g["StartTime"],
                "End Time": g["EndTime"] if has_next else now_utc,
                "Predicted Fault Type": fc,
                "Model Confidence": conf_val,
                "Duration": format_duration(dur_s) + (" (Ongoing)" if status == "Active Alert" else ""),
                "Status": status,
            }
        )

    events_df = pd.DataFrame(events).sort_values("Start Time", ascending=False).reset_index(drop=True)
    return events_df, {
        "total_faults": total_faults,
        "active_alerts": active_alerts,
        "returned_to_normal": returned_to_normal,
    }


def _run_readonly_kubectl(args: List[str], timeout_s: float = 3.0) -> Tuple[bool, str]:
    """Run a strictly read-only kubectl inspection command without raising."""
    try:
        res = subprocess.run(
            ["kubectl"] + args,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_s,
        )
        return res.returncode == 0, (res.stdout or res.stderr or "").strip()
    except Exception as exc:
        return False, str(exc)


@st.cache_data(ttl=15, show_spinner=False)
def inspect_active_fault_environment() -> Dict[str, Any]:
    """Inspect existing experimental pods and active stress/netem faults without modifying cluster state."""
    env: Dict[str, Any] = {
        "kubectl_ok": False,
        "pods": {},
        "cpu_stress_active": False,
        "memory_stress_active": False,
        "rx_netem_active": False,
        "tx_netem_active": False,
        "verified_faults": [],
    }
    ok, out = _run_readonly_kubectl(["get", "pods", "-n", "default", "-o", "json"], timeout_s=4.0)
    if not ok:
        env["kubectl_error"] = out
        return env

    env["kubectl_ok"] = True
    try:
        items = json.loads(out).get("items", [])
        for item in items:
            name = item.get("metadata", {}).get("name", "")
            phase = item.get("status", {}).get("phase", "Unknown")
            env["pods"][name] = phase
    except Exception as exc:
        env["kubectl_error"] = str(exc)
        return env

    if env["pods"].get("cpu-experiment") == "Running":
        p_ok, ps_out = _run_readonly_kubectl(["exec", "cpu-experiment", "-n", "default", "--", "ps"])
        if p_ok and "stress" in ps_out:
            env["cpu_stress_active"] = True
            env["verified_faults"].append("CPU")

    if env["pods"].get("memory-experiment") == "Running":
        p_ok, ps_out = _run_readonly_kubectl(["exec", "memory-experiment", "-n", "default", "--", "ps"])
        if p_ok and "stress" in ps_out:
            env["memory_stress_active"] = True
            env["verified_faults"].append("Memory")

    if env["pods"].get("network-client") == "Running":
        rx_ok, rx_out = _run_readonly_kubectl(["exec", "network-client", "-n", "default", "--", "tc", "-s", "qdisc", "show", "dev", "ifb0"])
        if rx_ok and "netem" in rx_out:
            env["rx_netem_active"] = True
            env["verified_faults"].append("RX")
        tx_ok, tx_out = _run_readonly_kubectl(["exec", "network-client", "-n", "default", "--", "tc", "-s", "qdisc", "show", "dev", "eth0"])
        if tx_ok and "netem" in tx_out:
            env["tx_netem_active"] = True
            env["verified_faults"].append("TX")

    return env


def build_environment_aware_recovery_plan(fault_type: str, env: Dict[str, Any]) -> Dict[str, Any]:
    """Build 3-step environment-aware verification and recovery guidance without assuming nonexistent resources."""
    verified = env.get("verified_faults", [])
    pods = env.get("pods", {})

    mismatch_warning = None
    if fault_type != "Normal" and verified and fault_type not in verified:
        mismatch_warning = (
            f"Classification mismatch: Model predicted **{fault_type}**, whereas read-only cluster inspection "
            f"verified active experimental fault(s): **{', '.join(verified)}**."
        )

    # Target the verified experimental workload if a mismatch occurred; otherwise inspect predicted class
    target_class = verified[0] if (fault_type != "Normal" and verified and fault_type not in verified) else fault_type

    step1_verify: List[Tuple[str, str]] = []
    step2_recover: List[Tuple[str, str]] = []
    step3_verify: List[Tuple[str, str]] = []

    if target_class == "CPU":
        pod_exists = "cpu-experiment" in pods
        stress_active = env.get("cpu_stress_active", False)
        if pod_exists:
            step1_verify = [
                ("Confirm the CPU experiment pod status in the default namespace.", "kubectl get pod cpu-experiment"),
                ("Verify whether the stress process is actively running inside cpu-experiment.", "kubectl exec cpu-experiment -- ps"),
            ]
        else:
            step1_verify = [
                ("Check whether any CPU experiment or workload pods exist in default (cpu-experiment is currently absent).", "kubectl get pods -A"),
                ("Query cluster CPU utilization directly in Prometheus.", f'curl -s "{PROM_URL}" --get --data-urlencode "query={PROM_QUERIES["cpu"]}"'),
            ]

        if pod_exists and stress_active:
            step2_recover = [
                ("Remove the verified CPU fault injection pod.", "kubectl delete pod cpu-experiment --ignore-not-found"),
            ]
        elif pod_exists:
            step2_recover = [
                ("Pod cpu-experiment exists without an active stress process; verify logs or remove it if leftover.", "kubectl delete pod cpu-experiment --ignore-not-found"),
            ]
        else:
            step2_recover = [
                ("No cpu-experiment fault pod was verified; inspect cluster pod states and Prometheus CPU series rather than deleting workloads.", "kubectl get pods -A -o wide"),
            ]

        step3_verify = [
            ("Confirm cluster CPU utilization returns toward baseline in Prometheus and Grafana Live Metrics.", PROM_QUERIES["cpu"]),
            ("Confirm cpu-experiment is no longer present.", "kubectl get pod cpu-experiment --ignore-not-found"),
        ]

    elif target_class == "Memory":
        pod_exists = "memory-experiment" in pods
        stress_active = env.get("memory_stress_active", False)
        if pod_exists:
            step1_verify = [
                ("Confirm the Memory experiment pod status in the default namespace.", "kubectl get pod memory-experiment"),
                ("Verify whether the stress VM worker is running inside memory-experiment.", "kubectl exec memory-experiment -- ps"),
            ]
        else:
            step1_verify = [
                ("Check whether any Memory experiment or workload pods exist in default (memory-experiment is currently absent).", "kubectl get pods -A"),
                ("Query cluster memory usage directly in Prometheus.", f'curl -s "{PROM_URL}" --get --data-urlencode "query={PROM_QUERIES["memory"]}"'),
            ]

        if pod_exists and stress_active:
            step2_recover = [
                ("Remove the verified Memory fault injection pod.", "kubectl delete pod memory-experiment --ignore-not-found"),
            ]
        elif pod_exists:
            step2_recover = [
                ("Pod memory-experiment exists without an active stress process; verify or clean up leftover pod.", "kubectl delete pod memory-experiment --ignore-not-found"),
            ]
        else:
            step2_recover = [
                ("No memory-experiment fault pod was verified; inspect cluster pods and Prometheus memory telemetry rather than issuing destructive deletions.", "kubectl get pods -A -o wide"),
            ]

        step3_verify = [
            ("Confirm cluster memory usage drops toward baseline in Prometheus and Grafana Live Metrics.", PROM_QUERIES["memory"]),
            ("Confirm memory-experiment is no longer present.", "kubectl get pod memory-experiment --ignore-not-found"),
        ]

    elif target_class == "RX":
        pod_exists = "network-client" in pods
        netem_active = env.get("rx_netem_active", False)
        if pod_exists:
            step1_verify = [
                ("Inspect active ingress netem packet-loss rules on ifb0 inside network-client.", "kubectl exec network-client -- tc -s qdisc show dev ifb0"),
            ]
        else:
            step1_verify = [
                ("Check whether network-client exists in the cluster (currently absent).", "kubectl get pods -A"),
                ("Query cluster Network RX throughput in Prometheus.", f'curl -s "{PROM_URL}" --get --data-urlencode "query={PROM_QUERIES["rx"]}"'),
            ]

        if pod_exists and netem_active:
            step2_recover = [
                ("Remove the verified ingress netem packet-loss rule on ifb0.", "kubectl exec network-client -- tc qdisc del dev ifb0 root"),
            ]
        elif pod_exists:
            step2_recover = [
                ("No active netem rule detected on ifb0; inspect network traffic and node qdisc state before changing network configuration.", 'minikube ssh "tc qdisc show"'),
            ]
        else:
            step2_recover = [
                ("No network-client pod was verified; inspect node network qdiscs and Prometheus RX rate instead of running pod netem cleanup.", 'minikube ssh "tc qdisc show"'),
            ]

        step3_verify = [
            ("Confirm RX throughput recovers toward baseline in Prometheus and Grafana Live Metrics.", PROM_QUERIES["rx"]),
            ("Verify ifb0 qdisc no longer shows netem loss." if pod_exists else "Verify cluster interface qdiscs remain clean.", "kubectl exec network-client -- tc -s qdisc show dev ifb0" if pod_exists else 'minikube ssh "tc qdisc show"'),
        ]

    elif target_class == "TX":
        pod_exists = "network-client" in pods
        netem_active = env.get("tx_netem_active", False)
        if pod_exists:
            step1_verify = [
                ("Inspect active egress netem packet-loss rules on eth0 inside network-client.", "kubectl exec network-client -- tc -s qdisc show dev eth0"),
            ]
        else:
            step1_verify = [
                ("Check whether network-client exists in the cluster (currently absent).", "kubectl get pods -A"),
                ("Query cluster Network TX throughput in Prometheus.", f'curl -s "{PROM_URL}" --get --data-urlencode "query={PROM_QUERIES["tx"]}"'),
            ]

        if pod_exists and netem_active:
            step2_recover = [
                ("Remove the verified egress netem packet-loss rule on eth0.", "kubectl exec network-client -- tc qdisc del dev eth0 root"),
            ]
        elif pod_exists:
            step2_recover = [
                ("No active netem rule detected on eth0; inspect network traffic and node qdisc state before changing network configuration.", 'minikube ssh "tc qdisc show"'),
            ]
        else:
            step2_recover = [
                ("No network-client pod was verified; inspect node network qdiscs and Prometheus TX rate instead of running pod netem cleanup.", 'minikube ssh "tc qdisc show"'),
            ]

        step3_verify = [
            ("Confirm TX throughput recovers toward baseline in Prometheus and Grafana Live Metrics.", PROM_QUERIES["tx"]),
            ("Verify eth0 qdisc no longer shows netem loss." if pod_exists else "Verify cluster interface qdiscs remain clean.", "kubectl exec network-client -- tc -s qdisc show dev eth0" if pod_exists else 'minikube ssh "tc qdisc show"'),
        ]

    return {
        "verified": verified,
        "target_class": target_class,
        "mismatch_warning": mismatch_warning,
        "step1_verify": step1_verify,
        "step2_recover": step2_recover,
        "step3_verify": step3_verify,
    }


# =========================
# TOP PERSISTENT BAR (THEME + NAV)
# =========================
sync_live_state(force=False)

top_l, top_r, _top_menu_reserve = st.columns([5.0, 1.15, 0.35])
with top_r:
    dark_mode = st.toggle("Dark Mode", value=st.session_state["dark_mode"], key="ui_dark_toggle")
    st.session_state["dark_mode"] = dark_mode

theme_key = "dark" if dark_mode else "light"
t = THEMES[theme_key]
fault_colors = get_fault_colors(dark_mode)
inject_theme_css(t)

cluster_init = st.session_state.last_cluster_status or {}
prom_ok_hdr = cluster_init.get("prom_connected", False)
api_ok_hdr = st.session_state.last_predict_error is None and st.session_state.last_predict_data is not None

with top_l:
    prom_dot = fault_colors["Normal"] if prom_ok_hdr else fault_colors["Memory"]
    api_dot = fault_colors["Normal"] if api_ok_hdr else fault_colors["CPU"]
    prom_label = "Prometheus Connected" if prom_ok_hdr else "Prometheus Disconnected"
    api_label = "FastAPI Online" if api_ok_hdr else "FastAPI Offline"
    navbar_html = _clean_html(
        f"""
        <div class="ki-navbar">
          <div class="ki-brand">
            <div class="ki-logo">{svg_icon("logo", t["accent_fg"], 22)}</div>
            <div>
              <div class="ki-app-name">KubeInsight</div>
              <div class="ki-app-sub">Explainable Machine Learning for Multi-Class Fault Detection and Prediction in Kubernetes Using Temporal Features</div>
            </div>
          </div>
          <div class="ki-pill-group">
            <span class="ki-pill"><span class="ki-dot" style="background:{prom_dot};"></span>{prom_label}</span>
            <span class="ki-pill"><span class="ki-dot" style="background:{api_dot};"></span>{api_label}</span>
          </div>
        </div>
        """
    )
    st.markdown(navbar_html, unsafe_allow_html=True)

nav_col, refresh_col = st.columns([5.2, 1.0])
with nav_col:
    active_page = st.radio(
        "Navigation",
        ["Live Metrics", "Prediction", "Root Cause", "Fault Timeline"],
        horizontal=True,
        label_visibility="collapsed",
        key="main_nav_radio",
    )
with refresh_col:
    manual_refresh = st.button("Refresh", width="stretch")


# =========================
# LIVE AUTO-REFRESHING BODY
# =========================
@st.fragment(run_every=15)
def render_page_body(selected_page: str, force_poll: bool, is_dark: bool) -> None:
    sync_live_state(force=force_poll)

    pal = THEMES["dark" if is_dark else "light"]
    colors = get_fault_colors(is_dark)

    pred = st.session_state.last_predict_data
    pred_err = st.session_state.last_predict_error
    health = st.session_state.last_health_data or {}
    cluster = st.session_state.last_cluster_status or {}

    if pred_err:
        st.markdown(
            f'<div class="ki-banner-alert"><strong>Backend / Telemetry Unavailable:</strong> {pred_err}</div>',
            unsafe_allow_html=True,
        )

    valid_pred = pred is not None and pred.get("status") not in ("prometheus_error", None)
    cpu = float(pred["cpu"]) if valid_pred else None
    mem = float(pred["memory"]) if valid_pred else None
    rx = float(pred["rx"]) if valid_pred else None
    tx = float(pred["tx"]) if valid_pred else None
    fault_type = str(pred.get("fault_type", "Unknown")) if valid_pred else "Unavailable"
    confidence = float(pred.get("confidence", 0.0)) if valid_pred else 0.0
    ts_iso = str(pred.get("timestamp", "")) if valid_pred else ""
    try:
        ts_caption = pd.to_datetime(ts_iso, utc=True).strftime("%Y-%m-%d %H:%M:%S UTC") if ts_iso else "Unavailable"
    except Exception:
        ts_caption = ts_iso or "Unavailable"

    # -------------------------
    # 1. LIVE METRICS
    # -------------------------
    if selected_page == "Live Metrics":
        # Live Resource Metrics (4 KPI cards + sparklines)
        st.markdown('<div class="ki-section-title">Live Resource Metrics</div>', unsafe_allow_html=True)
        hist_sess = pd.DataFrame(st.session_state.telemetry_history) if st.session_state.telemetry_history else pd.DataFrame()
        rx_val, rx_sub = format_bytes_rate(rx)
        tx_val, tx_sub = format_bytes_rate(tx)

        k1, k2, k3, k4 = st.columns(4)
        kpi_specs = [
            (k1, "CPU Usage", f"{cpu:.4f} cores" if cpu is not None else "Unavailable", "Cluster CPU (1m rate)", "cpu", colors["CPU"], hist_sess["CPU (cores)"].tolist() if not hist_sess.empty else []),
            (k2, "Memory Usage", f"{mem / 1e9:.3f} GB" if mem is not None else "Unavailable", f"{mem / (1024**2):,.0f} MiB" if mem is not None else "Waiting for telemetry", "memory", colors["Memory"], hist_sess["Memory (GB)"].tolist() if not hist_sess.empty else []),
            (k3, "Network RX", rx_val, rx_sub, "rx", colors["RX"], hist_sess["RX (KB/s)"].tolist() if not hist_sess.empty else []),
            (k4, "Network TX", tx_val, tx_sub, "tx", colors["TX"], hist_sess["TX (KB/s)"].tolist() if not hist_sess.empty else []),
        ]
        for col, title_lbl, val_str, unit_str, icon_k, clr, spark_vals in kpi_specs:
            with col:
                card_html = _clean_html(
                    f"""
                    <div class="ki-kpi-card">
                      <div class="ki-kpi-head">
                        <span class="ki-kpi-label">{title_lbl}</span>
                        <div class="ki-icon-chip" style="background:{hex_to_rgba(clr, 0.14)};">{svg_icon(icon_k, clr, 18)}</div>
                      </div>
                      <div class="ki-kpi-value">{val_str}</div>
                      <div class="ki-kpi-unit">{unit_str}</div>
                      {build_svg_sparkline(spark_vals, clr)}
                    </div>
                    """
                )
                st.markdown(card_html, unsafe_allow_html=True)

        # Section 3: Grafana Cluster Telemetry View (ABOVE Historical Cluster Telemetry)
        with st.container(border=True):
            gf_l, gf_r = st.columns([4.5, 1.2])
            with gf_l:
                st.markdown('<div class="ki-section-title">Grafana Cluster Telemetry View</div>', unsafe_allow_html=True)
                st.caption(f"Live panel from Grafana ({GRAFANA_URL}) using Prometheus datasource (localhost:9091)")
            with gf_r:
                st.link_button("Open in Grafana", f"{GRAFANA_URL}/d/ad92dd6/new-dashboard?orgId=1&refresh=15s", width="stretch")

            if cluster.get("grafana_ok"):
                components.html(
                    f'<iframe src="{GRAFANA_URL}/d-solo/ad92dd6/new-dashboard?orgId=1&refresh=15s&panelId=1&theme={pal["grafana_theme"]}" '
                    f'width="100%" height="360" frameborder="0" scrolling="no" style="border-radius:10px; overflow:hidden; display:block;"></iframe>',
                    height=364,
                    scrolling=False,
                )
            else:
                st.warning(f"Grafana is unreachable at {GRAFANA_URL}. Verify Grafana is running on port 3000.")

        # Section 4: Historical Cluster Telemetry (BELOW Grafana, 2x2 grid)
        with st.container(border=True):
            hc_l, hc_r = st.columns([4.2, 1.5])
            with hc_l:
                st.markdown('<div class="ki-section-title">Historical Cluster Telemetry</div>', unsafe_allow_html=True)
                st.caption("15-second Prometheus observation series across CPU, Memory, Network RX and Network TX")
            with hc_r:
                selected_range = st.selectbox(
                    "Time Range",
                    list(LIVE_TIME_RANGES.keys()),
                    index=1,
                    label_visibility="collapsed",
                    key="live_hist_range",
                )

            minutes = LIVE_TIME_RANGES[selected_range]
            hist_df: Optional[pd.DataFrame] = None
            hist_err: Optional[str] = None
            if minutes > 0:
                hist_df, hist_err = fetch_prom_range_df(minutes)
                if hist_err and not hist_sess.empty:
                    hist_df = hist_sess
            elif not hist_sess.empty:
                hist_df = hist_sess

            if hist_err:
                st.warning(f"Prometheus range query unavailable ({hist_err}).")

            if hist_df is not None and not hist_df.empty:
                c1, c2 = st.columns(2)
                with c1:
                    st.altair_chart(build_theme_line_chart(hist_df, "CPU (cores)", "CPU Utilization (cores)", colors["CPU"], "Cores", pal), width="stretch", theme=None)
                    st.altair_chart(build_theme_line_chart(hist_df, "RX (KB/s)", "Network RX Throughput (KB/s)", colors["RX"], "KB/s", pal), width="stretch", theme=None)
                with c2:
                    st.altair_chart(build_theme_line_chart(hist_df, "Memory (GB)", "Memory Consumption (GB)", colors["Memory"], "GB", pal), width="stretch", theme=None)
                    st.altair_chart(build_theme_line_chart(hist_df, "TX (KB/s)", "Network TX Throughput (KB/s)", colors["TX"], "KB/s", pal), width="stretch", theme=None)
            else:
                st.info("Waiting for historical telemetry observations. Select Last 15m/30m/1h or wait for live 15s updates.")

    # -------------------------
    # 2. PREDICTION
    # -------------------------
    elif selected_page == "Prediction":
        if not valid_pred:
            st.error("Prediction unavailable. Verify FastAPI (port 8000) and Prometheus (port 9091) connectivity.")
        else:
            fc_color = colors.get(fault_type, pal["accent"])
            probs = pred.get("class_probabilities", {})
            buf_n = int(pred.get("buffer_samples", 0))
            buf_w = int(pred.get("window_size", 4))
            buf_ready = bool(pred.get("buffer_ready", False))
            inf_ms = float(pred.get("inference_latency_ms", 0.0))
            e2e_ms = float(pred.get("end_to_end_latency_ms", 0.0))
            sample_int = float(health.get("sample_interval_seconds", SAMPLE_INTERVAL_SECONDS))
            model_name = str(health.get("selected_model") or "Random Forest")
            obs_note = "Reused cached observation (15s interval)" if pred.get("observation_reused") else "New observation"

            # Section 1: Current Fault Classification
            with st.container(border=True):
                st.markdown('<div class="ki-section-title">Current Fault Classification</div>', unsafe_allow_html=True)
                cls_col, gauge_col = st.columns([1.6, 1.0])
                with cls_col:
                    status_lbl = "HEALTHY" if fault_type == "Normal" else "FAULT ALERT"
                    icon_type = "check" if fault_type == "Normal" else "alert"
                    cls_html = _clean_html(
                        f"""
                        <div style="padding:10px 0;">
                          <span class="ki-badge" style="background:{hex_to_rgba(fc_color, 0.14)}; color:{fc_color};">
                            {svg_icon(icon_type, fc_color, 15)} {status_lbl}
                          </span>
                          <div style="font-family:'Poppins',sans-serif; font-size:2.4rem; font-weight:700; color:{fc_color}; margin:10px 0 4px 0;">
                            {fault_type}
                          </div>
                        </div>
                        """
                    )
                    st.markdown(cls_html, unsafe_allow_html=True)
                    st.caption(f"Last updated: {ts_caption} · {obs_note}")
                with gauge_col:
                    st.markdown(build_confidence_gauge_svg(confidence, fc_color, pal), unsafe_allow_html=True)

            # Section 2: Fault Class Probabilities
            with st.container(border=True):
                st.markdown('<div class="ki-section-title">Fault Class Probabilities</div>', unsafe_allow_html=True)
                st.caption("Live Random Forest multi-class probability distribution")
                bars_chunks = []
                for cls in ALL_CLASSES:
                    p_val = float(probs.get(cls, 0.0))
                    c_hex = colors.get(cls, pal["accent"])
                    bars_chunks.append(
                        f'<div class="ki-prob-row">'
                        f'<div class="ki-prob-meta"><span>{cls}</span><span style="color:{c_hex};">{p_val * 100:.1f}%</span></div>'
                        f'<div class="ki-prob-track"><div class="ki-prob-fill" style="width:{min(100.0, p_val * 100.0):.1f}%; background:{c_hex};"></div></div>'
                        f"</div>"
                    )
                st.markdown("".join(bars_chunks), unsafe_allow_html=True)

            # Section 3: Inference Information
            with st.container(border=True):
                st.markdown('<div class="ki-section-title">Inference Information</div>', unsafe_allow_html=True)
                i1, i2, i3, i4 = st.columns(4)
                i1.metric("Inference Latency", f"{inf_ms:.2f} ms")
                i2.metric("End-to-End Latency", f"{e2e_ms:.2f} ms")
                i3.metric("Temporal Buffer Readiness", f"{'Ready' if buf_ready else 'Warming Up'} ({buf_n}/{buf_w})")
                i4.metric("Sampling Interval", f"{sample_int:.0f} s")

            # Section 4: Model Information (compact)
            with st.container(border=True):
                st.markdown('<div class="ki-section-title">Model Information</div>', unsafe_allow_html=True)
                m1, m2, m3 = st.columns(3)
                m1.metric("Primary Classifier", model_name)
                m2.metric("Input Features", "16 features")
                m3.metric("Early Prediction Status", "Not Validated")

    # -------------------------
    # 3. ROOT CAUSE
    # -------------------------
    elif selected_page == "Root Cause":
        st.markdown('<div class="ki-page-title">Root Cause</div>', unsafe_allow_html=True)
        st.caption("SHAP-based Model Explanation")

        if not valid_pred:
            st.error("SHAP model explanation unavailable because FastAPI / Prometheus telemetry could not be loaded.")
        else:
            shap_items = pred.get("top_contributing_features", [])
            fc_color = colors.get(fault_type, pal["accent"])

            # 1. Current predicted fault and confidence
            with st.container(border=True):
                st.markdown('<div class="ki-section-title">Current Predicted Fault & Confidence</div>', unsafe_allow_html=True)
                r1, r2, r3 = st.columns(3)
                r1.metric("Predicted Class", fault_type)
                r2.metric("Model Confidence", f"{confidence * 100:.1f}%")
                r3.metric("SHAP Features Evaluated", f"{len(shap_items)}")
                st.caption(f"Observation timestamp: {ts_caption}")

            # 2. SHAP feature contribution chart
            with st.container(border=True):
                st.markdown(f'<div class="ki-section-title">SHAP Feature Contributions ({fault_type})</div>', unsafe_allow_html=True)
                st.caption("Positive SHAP values increase the model score for the predicted class; negative values decrease it.")
                if shap_items:
                    shap_df = pd.DataFrame(shap_items)
                    val_col = "shap_contribution" if "shap_contribution" in shap_df.columns else "standardized_deviation"
                    shap_df["Direction"] = shap_df[val_col].apply(lambda v: "Positive (+)" if v >= 0 else "Negative (-)")
                    shap_df["AbsVal"] = shap_df[val_col].abs()
                    chart_df = shap_df.sort_values("AbsVal", ascending=False).head(12)

                    shap_chart = (
                        alt.Chart(chart_df)
                        .mark_bar(cornerRadius=4)
                        .encode(
                            x=alt.X(
                                f"{val_col}:Q",
                                title="SHAP Contribution",
                                axis=alt.Axis(gridColor=pal["grid"], gridDash=[3, 3], domain=False, labelColor=pal["text_muted"], titleColor=pal["text_secondary"]),
                            ),
                            y=alt.Y(
                                "feature:N",
                                sort=alt.EncodingSortField(field="AbsVal", order="descending"),
                                title=None,
                                axis=alt.Axis(labelColor=pal["text_primary"], labelFontSize=11),
                            ),
                            color=alt.Color(
                                "Direction:N",
                                scale=alt.Scale(domain=["Positive (+)", "Negative (-)"], range=[fc_color, pal["text_muted"]]),
                                legend=alt.Legend(orient="top", title=None, labelColor=pal["text_primary"]),
                            ),
                            tooltip=[
                                alt.Tooltip("feature:N", title="Feature"),
                                alt.Tooltip(f"{val_col}:Q", title="SHAP", format="+.5f"),
                                alt.Tooltip("value:Q", title="Actual Value", format=".4f"),
                            ],
                        )
                        .properties(height=320)
                        .configure(background=pal["card_bg"])
                        .configure_view(strokeWidth=0, fill=pal["card_bg"])
                    )
                    st.altair_chart(shap_chart, width="stretch", theme=None)
                else:
                    st.info("No SHAP feature attribution values were returned for this observation.")

            # Human-readable model explanation
            with st.container(border=True):
                st.markdown('<div class="ki-section-title">Human-Readable Model Explanation</div>', unsafe_allow_html=True)
                pos_feats = [x for x in shap_items if x.get("shap_contribution", 0.0) > 0]
                neg_feats = [x for x in shap_items if x.get("shap_contribution", 0.0) < 0]
                pos_txt = ", ".join([f"`{x['feature']}` ({x['shap_contribution']:+.4f})" for x in pos_feats[:3]]) or "none"
                neg_txt = ", ".join([f"`{x['feature']}` ({x['shap_contribution']:+.4f})" for x in neg_feats[:3]]) or "none"

                if fault_type == "Normal":
                    st.markdown(
                        f'<div class="ki-banner-ok"><strong>Normal Operating State ({confidence * 100:.1f}% confidence):</strong> Cluster telemetry aligns with baseline operating behavior.</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"The Random Forest classifier predicted **Normal** (`{confidence * 100:.1f}%` confidence) without triggering any fault alert. "
                        f"The primary features supporting the Normal classification were {pos_txt}, while opposing shifts came from {neg_txt}."
                    )
                else:
                    st.markdown(
                        f'<div class="ki-banner-alert"><strong>Predicted {fault_type} Fault ({confidence * 100:.1f}% confidence):</strong> Temporal telemetry patterns matched the {fault_type} class.</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"The Random Forest classifier predicted **{fault_type}** (`{confidence * 100:.1f}%` confidence). "
                        f"Features pushing the model most strongly toward **{fault_type}** were {pos_txt}, whereas opposing contributions came from {neg_txt}."
                    )
                st.caption("Scope note: SHAP values explain how observed telemetry features influenced the Random Forest model output; they do not establish a verified physical root cause.")

            # 5. Environment-aware fault recovery actions
            with st.container(border=True):
                st.markdown('<div class="ki-section-title">Recommended Recovery Actions</div>', unsafe_allow_html=True)
                env_state = inspect_active_fault_environment()
                verified_list = env_state.get("verified_faults", [])
                verified_label = ", ".join(verified_list) if verified_list else "None detected in default namespace"
                st.caption(
                    f"Predicted fault class: {fault_type} | Verified experimental fault: {verified_label}. "
                    "Aggregate cluster telemetry and SHAP values do not identify a specific faulty pod."
                )

                if fault_type == "Normal":
                    st.info("No recovery action required.")
                    if verified_list:
                        st.warning(
                            f"Classification mismatch: Model predicted **Normal**, whereas read-only cluster inspection "
                            f"detected active experimental fault(s): **{', '.join(verified_list)}**."
                        )
                else:
                    plan = build_environment_aware_recovery_plan(fault_type, env_state)
                    if plan["mismatch_warning"]:
                        st.warning(plan["mismatch_warning"])
                    if not verified_list:
                        st.info("No matching experimental workload or active stress/netem injection was verified in the default namespace; showing diagnostic commands rather than destructive recovery.")

                    st.markdown("**1. Verify the fault**")
                    for desc, cmd in plan["step1_verify"]:
                        st.caption(desc)
                        st.code(cmd, language="bash")

                    st.markdown("**2. Recommended recovery command**")
                    for desc, cmd in plan["step2_recover"]:
                        st.caption(desc)
                        st.code(cmd, language="bash")

                    st.markdown("**3. Verify recovery**")
                    for desc, cmd in plan["step3_verify"]:
                        st.caption(desc)
                        st.code(cmd, language="bash")

    # -------------------------
    # 4. FAULT TIMELINE
    # -------------------------
    elif selected_page == "Fault Timeline":
        events_df, summary = group_fault_events(live_fault_type=fault_type if valid_pred else None)

        # 1-3: Summary KPI metrics in exact order
        k1, k2, k3 = st.columns(3)
        summary_cards = [
            (k1, "Total Recorded Predicted Fault Events", str(summary["total_faults"]), "Grouped consecutive fault runs", pal["accent"]),
            (k2, "Active Predicted Alerts", str(summary["active_alerts"]), "Currently ongoing non-Normal fault predictions", colors["Memory"] if summary["active_alerts"] > 0 else colors["Normal"]),
            (k3, "Events Returned to Normal", str(summary["returned_to_normal"]), "Fault events followed by Normal recovery", colors["Normal"]),
        ]
        for col, lbl, val_s, sub_s, accent_clr in summary_cards:
            with col:
                card_html = _clean_html(
                    f"""
                    <div class="ki-kpi-card">
                      <div class="ki-kpi-label">{lbl}</div>
                      <div class="ki-kpi-value" style="margin-top:8px; color:{accent_clr};">{val_s}</div>
                      <div class="ki-kpi-unit" style="margin-bottom:0;">{sub_s}</div>
                    </div>
                    """
                )
                st.markdown(card_html, unsafe_allow_html=True)

        if events_df.empty:
            with st.container(border=True):
                st.info("No fault events have been recorded yet. Live non-duplicate observations appear automatically as telemetry is collected.")
        else:
            fault_only_types = sorted([x for x in events_df["Predicted Fault Type"].unique().tolist() if x != "Normal"])
            all_event_types = sorted(events_df["Predicted Fault Type"].unique().tolist())
            default_types = fault_only_types if fault_only_types else all_event_types

            if "tl_type_filter" not in st.session_state:
                st.session_state["tl_type_filter"] = default_types
            else:
                st.session_state["tl_type_filter"] = [x for x in st.session_state["tl_type_filter"] if x in all_event_types]
            if "tl_time_filter" not in st.session_state or st.session_state["tl_time_filter"] not in TIMELINE_TIME_RANGES:
                st.session_state["tl_time_filter"] = "All History"

            selected_types = st.session_state["tl_type_filter"]
            selected_window = st.session_state["tl_time_filter"]

            filtered = events_df.copy()
            if selected_types:
                filtered = filtered[filtered["Predicted Fault Type"].isin(selected_types)]
            else:
                filtered = filtered.iloc[0:0]

            cutoff_delta = TIMELINE_TIME_RANGES[selected_window]
            if cutoff_delta is not None and not filtered.empty:
                cutoff_ts = pd.Timestamp.now(tz="UTC") - cutoff_delta
                filtered = filtered[filtered["Start Time"] >= cutoff_ts]

            # 4. Fault activity timeline chart
            with st.container(border=True):
                st.markdown('<div class="ki-section-title">Fault Activity Timeline</div>', unsafe_allow_html=True)
                if not filtered.empty:
                    chart_ev = filtered.copy()
                    chart_ev["StartLabel"] = pd.to_datetime(chart_ev["Start Time"]).dt.strftime("%Y-%m-%d %H:%M:%S UTC")
                    tl_chart = (
                        alt.Chart(chart_ev)
                        .mark_bar(cornerRadius=4, height=18)
                        .encode(
                            x=alt.X(
                                "Start Time:T",
                                title=None,
                                axis=alt.Axis(gridColor=pal["grid"], gridDash=[3, 3], domain=False, labelColor=pal["text_muted"]),
                            ),
                            x2="End Time:T",
                            y=alt.Y(
                                "Predicted Fault Type:N",
                                title=None,
                                axis=alt.Axis(labelColor=pal["text_primary"], labelFontWeight=600),
                            ),
                            color=alt.Color(
                                "Predicted Fault Type:N",
                                scale=alt.Scale(domain=list(colors.keys()), range=list(colors.values())),
                                legend=None,
                            ),
                            tooltip=[
                                alt.Tooltip("Event ID:N", title="Event ID"),
                                alt.Tooltip("StartLabel:N", title="Start Time"),
                                alt.Tooltip("Predicted Fault Type:N", title="Fault Type"),
                                alt.Tooltip("Model Confidence:N", title="Confidence"),
                                alt.Tooltip("Duration:N", title="Duration"),
                                alt.Tooltip("Status:N", title="Status"),
                            ],
                        )
                        .properties(height=210)
                        .configure(background=pal["card_bg"])
                        .configure_view(strokeWidth=0, fill=pal["card_bg"])
                    )
                    st.altair_chart(tl_chart, width="stretch", theme=None)
                else:
                    st.info("No recorded events match the selected fault-type and time-range filters.")

            # 5. Fault-type and time-range filters
            with st.container(border=True):
                st.markdown('<div class="ki-section-title">Fault-Type & Time-Range Filters</div>', unsafe_allow_html=True)
                f_col1, f_col2 = st.columns([2.5, 1.5])
                with f_col1:
                    st.multiselect(
                        "Fault-Type Filter",
                        options=all_event_types,
                        key="tl_type_filter",
                    )
                with f_col2:
                    st.selectbox(
                        "Time-Range Filter",
                        list(TIMELINE_TIME_RANGES.keys()),
                        key="tl_time_filter",
                    )

            # 6. Historical event table & 7. CSV export option
            with st.container(border=True):
                st.markdown('<div class="ki-section-title">Historical Event Table</div>', unsafe_allow_html=True)
                if not filtered.empty:
                    disp = filtered[
                        ["Event ID", "Start Time", "End Time", "Predicted Fault Type", "Model Confidence", "Duration", "Status"]
                    ].copy()
                    disp["Start Time"] = pd.to_datetime(disp["Start Time"]).dt.strftime("%Y-%m-%d %H:%M:%S UTC")
                    disp["End Time"] = pd.to_datetime(disp["End Time"]).dt.strftime("%Y-%m-%d %H:%M:%S UTC")
                    disp = disp.rename(
                        columns={
                            "Start Time": "Start time",
                            "End Time": "End time",
                            "Predicted Fault Type": "Predicted fault type",
                            "Model Confidence": "Model confidence",
                        }
                    )
                    st.dataframe(disp, width="stretch", hide_index=True)

                    # 7. CSV export option
                    csv_bytes = disp.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Export Events CSV",
                        data=csv_bytes,
                        file_name="kubeinsight_fault_events.csv",
                        mime="text/csv",
                    )
                else:
                    st.info("No fault events to display or export for the current filter.")


render_page_body(active_page, manual_refresh, dark_mode)
