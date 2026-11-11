import streamlit as st
import requests
import joblib
import pandas as pd
import time
import os
from datetime import datetime
import streamlit.components.v1 as components

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Kubernetes Fault Prediction",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================
# THEME TOGGLE & STATE
# =========================
# We use a checkbox for the toggle in the top right
c1, c2 = st.columns([6, 1])
with c2:
    dark_mode = st.toggle("🌙 Dark Mode", value=False)

import base64

def get_base64(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

# Init bg_cmd
bg_css = ""

# Theme Variables
if dark_mode:
    bg_color = "#0f172a"        # Slate-900
    card_bg = "#1e293b"         # Slate-800
    text_color = "#f8fafc"      # Slate-50
    subtext_color = "#cbd5e1"   # Slate-300
    border_color = "#334155"    # Slate-700
    shadow_color = "rgba(0,0,0,0.3)"
    nav_bg = "#1e293b"          # Dark Nav
    nav_text = "#f8fafc"        # White Text
    header_bg = "#1e293b"       # Match card bg
    header_text = "#f8fafc"     # White
else:
    bg_color = "#f8fafc"        # Slate-50
    card_bg = "#ffffff"         # White
    text_color = "#0f172a"      # Slate-900
    subtext_color = "#64748b"   # Slate-500
    border_color = "#e2e8f0"    # Slate-200
    shadow_color = "rgba(0,0,0,0.05)"
    nav_bg = "#ffffff"          # White
    nav_text = "#0f172a"        # Dark Text
    header_bg = "#ffffff"       # White
    header_text = "#0f172a"     # Dark Text
    
    # Try to load light mode background
    try:
        bg_img = get_base64("bg.jpg")
        bg_css = f"""
        background-image: url("data:image/png;base64,{bg_img}");
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
        """
    except:
        bg_css = ""

# =========================
# CUSTOM CSS (Dynamic)
# =========================
st.markdown(f"""
<style>
/* Main Background */
.stApp {{
    background-color: {bg_color};
    {bg_css}
    color: {text_color};
    font-family: 'Inter', sans-serif;
}}

/* Header Styling */
.header-container {{
    background-color: {header_bg};
    padding: 2rem 0;
    margin-bottom: 2rem;
    text-align: center;
    border-bottom: 1px solid {border_color};
}}

.header-title {{
    font-size: 2.5rem;
    font-weight: 800;
    color: {header_text};
    letter-spacing: -0.025em;
    margin: 0;
}}

/* Animations */
@keyframes fadeIn {{
    from {{ opacity: 0; transform: translateY(10px); }}
    to {{ opacity: 1; transform: translateY(0); }}
}}

@keyframes pulse {{
    0% {{ box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.4); }}
    70% {{ box-shadow: 0 0 0 10px rgba(239, 68, 68, 0); }}
    100% {{ box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }}
}}

/* Metric Cards */
.metric-card {{
    background: {card_bg};
    padding: 24px;
    border-radius: 12px;
    border: 1px solid {border_color};
    box-shadow: 0 1px 3px 0 {shadow_color};
    text-align: center;
    transition: all 0.2s ease;
    animation: fadeIn 0.5s ease-out;
    height: 100%;
}}
.metric-card:hover {{
    transform: translateY(-2px);
    box-shadow: 0 4px 6px -1px {shadow_color};
    border-color: {subtext_color};
}}

/* Metric Colors */
.card-cpu .metric-value {{ color: #3b82f6; }}   /* Blue */
.card-mem .metric-value {{ color: #8b5cf6; }}   /* Purple */
.card-rx .metric-value  {{ color: #10b981; }}   /* Emerald */
.card-tx .metric-value  {{ color: #f59e0b; }}   /* Amber */

.metric-title {{
    font-size: 0.875rem;
    font-weight: 600;
    color: {subtext_color};
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 8px;
}}
.metric-value {{
    font-size: 2rem;
    font-weight: 700;
    margin-top: 4px;
}}

/* Navigation Container */
div[data-testid="stRadio"] {{
    width: 100%;
}}
div[data-testid="stRadio"] > div {{
    display: flex;
    width: 100%;
    justify-content: center;
    background: {nav_bg};
    padding: 8px;
    border-radius: 12px;
    box-shadow: 0 1px 2px 0 {shadow_color};
    border: 1px solid {border_color};
    margin-bottom: 2rem;
}}
div[data-testid="stRadio"] label {{
    font-weight: 600;
    color: {nav_text} !important;
    font-size: 14px;
    padding: 8px 16px;
    border-radius: 8px;
    transition: all 0.2s;
}}
div[data-testid="stRadio"] label p {{
    font-weight: 600;
    color: {nav_text} !important;
    font-size: 14px;
    padding: 0;
    margin: 0;
}}
div[data-testid="stRadio"] label:hover {{
    background: {border_color};
    color: {text_color} !important;
}}
div[data-testid="stRadio"] label:hover p {{
    color: {text_color} !important;
}}

/* Headings */
h1, h2, h3 {{
    color: {text_color} !important;
}}

/* Status Indicators */
.fault-alert {{
    background: rgba(254, 226, 226, 0.2); /* Red-100 with opacity */
    border: 1px solid #fee2e2;
    padding: 24px;
    border-radius: 12px;
    color: #ef4444;
    font-size: 20px;
    font-weight: 600;
    text-align: center;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 12px;
    animation: pulse 2s infinite;
}}
.normal-status {{
    background: rgba(220, 252, 231, 0.2); /* Green-100 with opacity */
    border: 1px solid #dcfce7;
    padding: 24px;
    border-radius: 12px;
    color: #22c55e;
    font-size: 20px;
    font-weight: 600;
    text-align: center;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 12px;
    animation: fadeIn 0.6s ease-out;
}}

/* Command Box */
.cmd-box {{
    background: #0f172a;
    color: #cbd5e1;
    padding: 16px;
    border-radius: 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 13px;
    margin-top: 8px;
    border-left: 4px solid #3b82f6;
}}
</style>
""", unsafe_allow_html=True)

# =========================
# HEADER & NAV
# =========================
st.markdown(f"""
<div class="header-container">
    <div class="header-title">🚀 Kubernetes Fault Prediction</div>
</div>
""", unsafe_allow_html=True)

# Horizontal Navigation
nav_options = ["Dashboard", "Prediction", "Fault Timeline", "Root Cause Analysis"]
selection = st.radio("Navigation", nav_options, horizontal=True, label_visibility="collapsed")

st.markdown("---") # Divider

# =========================
# PROMETHEUS CONFIG
# =========================
PROM_URL = "http://localhost:9091/api/v1/query"

def query_prometheus(query):
    try:
        r = requests.get(PROM_URL, params={"query": query}, timeout=5)
        data = r.json()
        if data["status"] == "success" and data["data"]["result"]:
            return float(data["data"]["result"][0]["value"][1])
        return 0.0
    except:
        return 0.0

# =========================
# METRICS FETCH
# =========================
cpu = query_prometheus("sum(rate(container_cpu_usage_seconds_total[1m]))")
memory = query_prometheus("sum(container_memory_usage_bytes)")
rx = query_prometheus("sum(rate(node_network_receive_bytes_total[1m]))")
tx = query_prometheus("sum(rate(node_network_transmit_bytes_total[1m]))")

# =========================
# LOGIC FUNCTIONS
# =========================
def find_root_cause(cpu, memory, rx, tx):
    if cpu > 1.5: return "CPU"
    elif memory > 3 * 1024 * 1024 * 1024: return "MEMORY"
    elif rx > 500000: return "NETWORK_RX"
    elif tx > 500000: return "NETWORK_TX"
    else: return "NORMAL"

def generate_recovery_actions(root_cause, namespace="default", pod="demo-pod", deployment="demo-deployment"):
    actions = []
    if root_cause == "CPU":
        actions.append({"title": "Restart Pod", "cmd": f"kubectl delete pod {pod} -n {namespace}"})
    elif root_cause == "MEMORY":
        actions.append({"title": "Rollout Restart Deployment", "cmd": f"kubectl rollout restart deployment {deployment} -n {namespace}"})
    elif root_cause in ["NETWORK_RX", "NETWORK_TX"]:
        actions.append({"title": "Restart Pod", "cmd": f"kubectl delete pod {pod} -n {namespace}"})
    else:
        actions.append({"title": "Inspect Pod", "cmd": f"kubectl describe pod {pod} -n {namespace}"})
    return actions

STATE_FILE = "last_state.txt"
def get_last_state():
    if os.path.exists(STATE_FILE): return open(STATE_FILE).read().strip()
    return None

def set_last_state(state):
    with open(STATE_FILE, "w") as f: f.write(state)

def save_history(cpu, memory, rx, tx, prediction):
    root_cause = find_root_cause(cpu, memory, rx, tx) if prediction == "FAULT" else "NORMAL"
    file_exists = os.path.exists("fault_history.csv")
    with open("fault_history.csv", "a") as f:
        if not file_exists:
            f.write("Time,CPU,Memory,RX,TX,Prediction,RootCause\n")
        f.write(f"{datetime.now()},{cpu},{memory},{rx},{tx},{prediction},{root_cause}\n")

# =========================
# VIEW: DASHBOARD
# =========================
if selection == "Dashboard":
    st.markdown("### 📊 System Overview")
    
    # Check if Grafana is running, otherwise show placeholder
    try:
        components.html("""
        <iframe src="http://localhost:3000/d-solo/ad92dd6/new-dashboard?orgId=1&refresh=5s&panelId=1"
        width="100%" height="400" frameborder="0"></iframe>
        """, height=420)
    except:
        st.warning("Grafana dashboard not reachable.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class='metric-card card-cpu'>
            <div class='metric-title'>CPU Usage</div>
            <div class='metric-value'>{cpu:.4f}</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class='metric-card card-mem'>
            <div class='metric-title'>Memory Usage</div>
            <div class='metric-value'>{memory/1024/1024:.0f} MB</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class='metric-card card-rx'>
            <div class='metric-title'>Network RX</div>
            <div class='metric-value'>{rx/1024:.2f} KB/s</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class='metric-card card-tx'>
            <div class='metric-title'>Network TX</div>
            <div class='metric-value'>{tx/1024:.2f} KB/s</div>
        </div>
        """, unsafe_allow_html=True)

# =========================
# VIEW: PREDICTION
# =========================
elif selection == "Prediction":
    st.markdown("### 🤖 ML Fault Prediction")

    try:
        model = joblib.load("fault_model.pkl")
        scaler = joblib.load("scaler.pkl")
        
        X = pd.DataFrame([[cpu, memory, rx, tx]], columns=["Cpu", "Memory", "RX_value", "TX_value"])
        X_scaled = scaler.transform(X)
        prediction = model.predict(X_scaled)[0]
        
        root_cause = find_root_cause(cpu, memory, rx, tx)

        if prediction == 1 and root_cause != "NORMAL":
            status = "FAULT"
        else:
            status = "NORMAL"
        
        last_state = get_last_state()
        
        if status != last_state:
            save_history(cpu, memory, rx, tx, status)
            set_last_state(status)
            
        if status == "FAULT":
            st.markdown(f"""
            <div class='fault-alert'>
                <span>🚨</span>
                <div>
                    <strong>CRITICAL FAULT DETECTED</strong>
                    <div style='font-size:16px; font-weight:400;'>Immediate action required.</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            root_cause = find_root_cause(cpu, memory, rx, tx)
            
            c1, c2 = st.columns([1, 1])
            with c1:
                st.markdown("#### Root Cause Analysis")
                st.info(f"Identified Cause: **{root_cause}**")
                
            with c2:
                st.markdown("#### Recommended Actions")
                actions = generate_recovery_actions(root_cause)
                for a in actions:
                    st.markdown(f"**{a['title']}**")
                    st.markdown(f"<div class='cmd-box'>{a['cmd']}</div>", unsafe_allow_html=True)
                    
        else:
            st.markdown("""
            <div class='normal-status'>
                <span>✅</span>
                <div>
                    <strong>SYSTEM HEALTHY</strong>
                    <div style='font-size:16px; font-weight:400;'>All metrics are within normal operating ranges.</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
    except Exception as e:
        st.error(f"Error loading model: {e}")

# =========================
# VIEW: TIMELINE
# =========================
elif selection == "Fault Timeline":
    st.markdown("### ⏱ Fault History Timeline")
    
    if os.path.exists("fault_history.csv"):
        df = pd.read_csv("fault_history.csv")
        df["Time"] = pd.to_datetime(df["Time"])
        
        # Enhanced Chart
        st.line_chart(df.set_index("Time")["Prediction"].map({"FAULT": 1, "NORMAL": 0}), color="#ef4444")
        
        st.dataframe(df, width='stretch')
    else:
        st.info("No fault history recorded yet.")

# =========================
# VIEW: RCA
# =========================
if selection == "Root Cause Analysis":
    st.subheader("🧠 Root Cause Distribution")

    if os.path.exists("fault_history.csv"):
        df = pd.read_csv("fault_history.csv")
        df = df[df["Prediction"] == "FAULT"]

        if not df.empty:
            st.bar_chart(df["RootCause"].value_counts())
            st.dataframe(df)
        else:
            st.info("No fault events recorded yet.")
    else:
        st.info("No data available.")

# =========================
# FOOTER / REFRESH
# =========================
st.markdown(f"<div style='text-align: center; margin-top: 50px; color: {subtext_color}; font-size: 12px;'>Auto-refreshing every 10s • Kubernetes Fault Predictor v2.1</div>", unsafe_allow_html=True)
time.sleep(10)
st.rerun()