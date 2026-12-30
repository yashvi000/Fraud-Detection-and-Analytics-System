import streamlit as st
import streamlit.components.v1 as comp
from mlflow.tracking import MlflowClient
import altair as alt
import requests
import pandas as pd
import yaml
import os
import sys
import uuid
import json
import time
import datetime
import logging
from pathlib import Path
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.database.db import engine, get_batch_scored_transactions
from sqlalchemy import text

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Loading paths and config
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

SHAP_PLOT_PATH = PROJECT_ROOT / config["artifacts"]["shap_global_plot_path"]
DRIFT_REPORT_PATH = PROJECT_ROOT / config["monitoring"]["drift_report_path"]
REFRESH_SECONDS = config["dashboard"]["refresh_seconds"]

V1_TRAIN_START = config["splits"]["v1_train_start"]
V1_TRAIN_END = config["splits"]["v1_train_end"]
V1_VAL_START = config["splits"]["v1_val_start"]
V1_VAL_END = config["splits"]["v1_val_end"]
V1_TEST_START = config["splits"]["v1_test_start"]
V1_TEST_END = config["splits"]["v1_test_end"]
V2_TEST_START = config["splits"]["v2_test_start"]
V2_TEST_END = config["splits"]["v2_test_end"]

THRESHOLD = config["model"]["threshold"]
LATENCY_TARGET_MS = config["monitoring"]["latency_target_ms"]
ALGORITHM = config["model"]["lgbm"]["algorithm"]
ERROR_OPTIONS = config["dashboard"]["error_options"]

METRICS_DIR = PROJECT_ROOT / config["artifacts"].get("model_dir", "models/artifacts")
VERSION_SPECS = config["model"]["versions"]
SESSION_EXPIRY_MIN = config["dashboard"]["session_expiry_min"]

# MLflow connections
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME")
MLFLOW_EVALUATION_RUNS = config["mlflow"]["evaluation_runs"]


# Loading from .env
API_HOST = os.getenv("API_HOST", "localhost")
API_PORT = os.getenv("API_PORT", "8000")
API_URL = f"http://{API_HOST}:{API_PORT}"
USER_PASSWORD = os.getenv("USER_PASSWORD", "")
API_KEY = os.getenv("API_KEY", "")

HEADERS = {"X-API-Key": API_KEY}

# Setting up logger
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%d-%m-%Y %H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_DIR / "app.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Getting API responses
@st.cache_data(ttl=60)
def fetch_metrics() -> dict:
    try:
        response = requests.get(f"{API_URL}/metrics", headers=HEADERS, timeout=60)
        return response.json()
    except Exception:
        return {}
    
@st.cache_data(ttl=60)
def fetch_alerts(limit: int = 50) -> list:
    try:
        response = requests.get(f"{API_URL}/alerts?limit={limit}", headers=HEADERS, timeout=30)
        return response.json().get("alerts", [])
    except Exception:
        return []


# GET /monitoring/status : fetches active version, previous version & available versions
@st.cache_data(ttl=60)
def fetch_monitoring_status() -> dict:

    try:
        response = requests.get(f"{API_URL}/monitoring/status", headers=HEADERS, timeout=30)
        if response.status_code == 200:
            return response.json()
        return {}
    except Exception:
        return {}


# GET /monitoring/drift : fetches latest drift report summary
@st.cache_data(ttl=60)
def fetch_monitoring_drift() -> dict:

    try:
        response = requests.get(f"{API_URL}/monitoring/drift", headers=HEADERS, timeout=30)
        if response.status_code == 200:
            return response.json()
        return {}
    except Exception:
        return {}


# GET /monitoring/audit-logs : consists of 5 event types
@st.cache_data(ttl=60)
def fetch_audit_logs(limit : int = 50) -> list:

    try:
        response = requests.get(f"{API_URL}/monitoring/audit-logs?limit={limit}", headers=HEADERS, timeout=30)
        if response.status_code == 200:
            data = response.json()
            return data if isinstance(data, list) else []
        return []
    except Exception:
        return []


# GET /monitoring/predictions-by-version : version-wise prediction stats
@st.cache_data(ttl=60)
def fetch_predictions_by_version() -> list:

    try:
        response = requests.get(f"{API_URL}/monitoring/predictions-by-version", headers=HEADERS, timeout=30)
        if response.status_code == 200:
            data = response.json()
            return data if isinstance(data, list) else []
        return []
    except Exception:
        return []


# Loads metrics JSON from disk for the version
@st.cache_data(ttl=300)
def load_version_metrics(version : str) -> dict:

    path = METRICS_DIR / f"{version}_metrics.json"
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return json.load(f)


# Loads V1 vs V2 evaluation metrics from MLflow experiments
@st.cache_data(ttl=300)
def load_mlflow_eval_metrics(version: str) -> dict:

    run_name = MLFLOW_EVALUATION_RUNS.get(version)

    if not MLFLOW_TRACKING_URI or not MLFLOW_EXPERIMENT_NAME or not run_name:
        return {}

    try:
        client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
        experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)

        if experiment is None:
            return {}

        safe_run_name = run_name.replace("\\", "\\\\").replace("'", "\\'")
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=f"tags.mlflow.runName = '{safe_run_name}'",
            order_by=["attributes.start_time DESC"],
            max_results=20
        )

        evaluation_run = next(
            (run for run in runs if run.info.status == "FINISHED"),
            None
        )

        if evaluation_run is None:
            return {}
        
        logged_metrics = evaluation_run.data.metrics
        metrics_aliases = {
            "pr_auc": ("test_pr_auc", "post_chip_test_pr_auc", "pr_auc"),
            "roc_auc": ("test_roc_auc", "post_chip_test_roc_auc", "roc_auc"),
            "recall": ("test_recall", "post_chip_test_recall", "recall"),
            "fpr": ("test_fpr", "post_chip_test_fpr", "fpr"),
            "fraud_caught": ("test_fraud_caught", "fraud_caught"),
            "false_alarm": ("test_false_alarms", "false_alarms"),
            "fn_loss_usd": ("test_fn_loss", "fn_loss"),
            "fp_loss_usd": ("test_fp_loss", "fp_loss"),
            "total_loss_usd": ("test_total_loss", "total_loss")
        }

        normalized_metrics = {}

        for dashboard_key, possible_keys in metrics_aliases.items():
            for metric_key in possible_keys:
                if metric_key in logged_metrics:
                    normalized_metrics[dashboard_key] = logged_metrics[metric_key]
                    break

        if not normalized_metrics:
            return {}

        normalized_metrics["_mlflow_run_id"] = evaluation_run.info.run_id
        normalized_metrics["_mlflow_run_name"] = run_name
        normalized_metrics["_mlflow_experiment"] = MLFLOW_EXPERIMENT_NAME
        
        return normalized_metrics

    except Exception:
        logger.exception(f"Unable to fetch MLflow evaluation metrics for {version}")
        return {}


# Uses MLflow for full-data V1, V2 evaluation and JSON for notebook V3, V4, V5 comparisons
@st.cache_data(ttl=300)
def load_comparison_metrics(version: str) -> tuple[dict, str]:

    if version in MLFLOW_EVALUATION_RUNS:
        data = load_mlflow_eval_metrics(version)
        source = f"MLflow run : {MLFLOW_EVALUATION_RUNS.get(version, '-')}"
        return data, source
    
    data = load_version_metrics(version)
    metric_data, metric_block = metrics_block(version, data)
    source = f"JSON : {metric_block}" if metric_data else "JSON metrics unavailable"
    return metric_data, source


# Finds challenger version fron JSON
@st.cache_data(ttl=300)
def find_challenger_version() -> str | None:
    
    for v in VERSION_SPECS:
        m = load_version_metrics(v)
        if m.get("status") == "challenger":
            return v
    return None


# Specifies the metric block to be used for given version
def metrics_block(version: str, data: dict) -> tuple[dict, str]:

    if "post_chip_metrics" in data and data["post_chip_metrics"]:
        return data["post_chip_metrics"], "post_chip_metrics"
    return data.get("metrics", {}), "metrics"


# Specifying SHAP plot path
def shap_path(version: str) -> Path:

    spec = VERSION_SPECS.get(version, {})
    key = spec.get("shap_key")

    if key:
        path = config["artifacts"].get(key)
        if path:
            return PROJECT_ROOT / path
    return None


# Version-wise metadata
def version_metadata(version: str) -> dict:

    spec = VERSION_SPECS.get(version, VERSION_SPECS["v1"])
    threshold_key = spec.get("threshold_key", "threshold")

    return {
        "algorithm" : spec.get("algorithm", ALGORITHM),
        "train_start" : spec.get("train_start", V1_TRAIN_START),
        "train_end" : spec.get("train_end", V1_TRAIN_END),
        "val_start" : spec.get("val_start", V1_VAL_START),
        "val_end" : spec.get("val_end", V1_VAL_END),
        "test_start" : spec.get("test_start", V1_TEST_START),
        "test_end" : spec.get("test_end", V1_TEST_END),
        "threshold" : config["model"].get(threshold_key, THRESHOLD)
    }


# Loading states and cities from PostgreSQL
@st.cache_data(ttl=3600)
def load_unique_states() -> list:
    
    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT merchant_state, COUNT(*) AS txn_count
            FROM transactions
            WHERE merchant_state != 'ONLINE'
            GROUP BY merchant_state
            ORDER BY txn_count DESC
        """)).fetchall()

    return [row[0] for row in rows]

@st.cache_data(ttl=3600)
def load_cities_by_states() -> dict:
    
    with engine.connect() as conn:
        rows = conn.execute(text("""
            WITH city_freq AS (
                SELECT merchant_state, merchant_city, COUNT(*) AS txn_count
                FROM transactions
                WHERE merchant_state != 'ONLINE' AND merchant_city != 'ONLINE'
                GROUP BY merchant_state, merchant_city
            )
            SELECT merchant_state, merchant_city
            FROM city_freq
            ORDER BY merchant_state, txn_count DESC
        """)).fetchall()
    
    state_cities = {}
    for row in rows:
        state = row[0]
        city = row[1]

        if state not in state_cities:
            state_cities[state] = []
        if len(state_cities[state]) < 10:     # Taking only top 10 cities per state
            state_cities[state].append(city)

    return state_cities


# Loads unique MCC, sorted by frequency
@st.cache_data(ttl=3600)
def load_mcc_codes() -> list:
    
    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT mcc, COUNT(*) AS txn_count
            FROM transactions
            GROUP BY mcc
            ORDER BY txn_count DESC
        """)).fetchall()

    return [int(row[0]) for row in rows]


# Page config
st.set_page_config(
    page_title= "Fraud Detection, Analysis & Monitoring Dashboard",
    layout= "wide"
)

_status_on_load = fetch_monitoring_status()
_active_version = _status_on_load.get("active_version", None)

# Sidebar
st.sidebar.title("FraudOps")
st.sidebar.caption(f"{_active_version.upper() if _active_version else "No Version"} Active | 1991-2020")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Live Alerts", "Model Insights", "Score Transactions", "Monitoring", "Promotion Controls"],
    index=0
)
st.sidebar.divider()


# Auto-Refreshing
auto_refresh = st.sidebar.toggle(
    f"Auto-Refresh ({REFRESH_SECONDS}s)",
    value=True
)

if auto_refresh:
    st.sidebar.caption(
        f"Last Refresh : {pd.Timestamp.now().strftime('%H:%M:%S')}"
    )


# Page 1- Overview

if page == "Overview":
    st.title("FraudOps Overview")
    st.caption(f"Real-time fraud analytics | Active model : {_active_version.upper() if _active_version else "None"}")
    st.divider()

    metrics = fetch_metrics()

    if not metrics:
        st.error("Cannot connect to API. Make sure FastAPI is running.")
        st.stop()
    
    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        label= "Total Predictions",
        value= f"{metrics.get('total_predictions', 0):,}"
    )

    col2.metric(
        label= "Total Alerts",
        value= f"{metrics.get('total_alerts', 0):,}"
    )

    col3.metric(
        label= "Alert Rate",
        value= f"{metrics.get('alert_rate', 0):.4f}"
    )

    col4.metric(
        label= "Average Exposure",
        value= f"${metrics.get('avg_exposure', 0):.2f}"
    )

    st.divider()

    col_time, col_risk = st.columns(2)

    # Alert Rate Over Time (Line Chart)
    with col_time:
        st.subheader("Alert Rate Over Time")
        alert_over_time = metrics.get("alert_over_time", [])
        
        if alert_over_time:
            df_time = pd.DataFrame(alert_over_time)
            df_time["month"] = pd.to_datetime(df_time["month"])
            df_time["alert_rate"] = df_time["alerts"] / df_time["total"].replace(0, 1) * 100
            
            chart = alt.Chart(df_time).mark_line(point=True).encode(
                x= alt.X("month:T", axis=alt.Axis(format="%d %b'%y", labelAngle=0)),
                y= alt.Y("alert_rate:Q", title= "Alert Rate (%)")
            )
            st.altair_chart(chart, use_container_width=True)
        
        else:
            st.info("No data available")
    
    # Risk Tier Distribution (Bar Graph)
    with col_risk:
        st.subheader("Risk Tier Distribution")
        risk_tiers = metrics.get("risk_tiers", [])

        if risk_tiers:
            tier_order = ["minimal", "low", "medium", "high", "critical"]
            df_tiers = pd.DataFrame([
                {"tier" : k, "count" : v}
                for k, v in risk_tiers.items()
            ])

            df_tiers["tier"] = pd.Categorical(
                df_tiers["tier"], categories=tier_order, ordered=True
            )

            df_tiers = df_tiers.sort_values("tier").set_index("tier")
            st.bar_chart(df_tiers["count"], use_container_width=True)
        
        else:
            st.info("No data available")

    st.divider()

    # Alert Volume Over Time (Line Chart)
    st.subheader("Alert Volume Over Time")

    if alert_over_time:
        df_alert_vol = pd.DataFrame(alert_over_time)
        df_alert_vol["month"] = pd.to_datetime(df_alert_vol["month"])
        
        chart = alt.Chart(df_alert_vol).mark_line(point=True).encode(
            x= alt.X("month:T", axis=alt.Axis(format="%d %b'%y", labelAngle=0)),
            y= alt.Y("alerts:Q", title= "Alert Count")
        )
        st.altair_chart(chart, use_container_width=True)
    
    else:
        st.info("No data available")


# Page 2- Live Alerts

elif page == "Live Alerts":
    st.title("Live Fraud Alert Feed")
    st.caption(f"Most recent fraud alerts (refreshes every {REFRESH_SECONDS}s)")
    st.divider()

    limit = st.slider(
        "Number of alerts to display",
        min_value=10, max_value=500, value=50, step=10
    )

    alerts = fetch_alerts(limit=limit)

    if not alerts:
        st.info("No fraud alerts found in predictions table")
    
    else:
        df_alerts = pd.DataFrame(alerts)

        user_or_demo_ids = [
            row["transaction_id"]
            for _, row in df_alerts.iterrows()
            if str(row.get("transaction_id", "")).startswith(("USER_", "DEMO_"))
        ]

        scored_store = get_batch_scored_transactions(user_or_demo_ids)

        def fill_txn_columns(row):
            txn_id = row.get("transaction_id", "")

            if not txn_id.startswith(("USER_", "DEMO_")):
                return row

            store = scored_store.get(txn_id)
            if store:
                row["user_id"] = store["user_id"]
                row["card"] = store["card"]
                row["amount"] = store["amount"]
                row["merchant_city"] = store["merchant_city"]
                row["merchant_state"] = store["merchant_state"]
                row["use_chip"] = store["use_chip"]
                row["txn_timestamp"] = str(store["timestamp"])
            
            return row

        df_alerts = df_alerts.apply(fill_txn_columns, axis=1)
        

        if "fraud_probability" in df_alerts.columns:
            df_alerts["fraud_probability"] = df_alerts["fraud_probability"].round(4)
        
        if "expected_exposure" in df_alerts.columns:
            df_alerts["expected_exposure"] = (
                df_alerts["expected_exposure"]
                .apply(lambda x: f"${x:,.2f}" if x else "$0.00")
            )

        if "amount" in df_alerts.columns:
            df_alerts["amount"] = (
                df_alerts["amount"]
                .apply(lambda x: f"${x:,.2f}" if x is not None and x != "N/A" else "N/A")
            )
        
        
        display_cols = [
            c for c in [
                "transaction_id", "fraud_probability", "risk_tier",
                "expected_exposure", "amount", "user_id", "card", 
                "merchant_city", "merchant_state", "use_chip", 
                "txn_timestamp", "predicted_at", "model_version"
            ] if c in df_alerts.columns
        ]

        st.dataframe(
            df_alerts[display_cols],
            use_container_width=True,
            height=600
        )

        st.caption(f"Showing {len(df_alerts):,} most recent alerts")


# Page 3- Model Insights

elif page == "Model Insights":
    st.title("Model Insights")
    st.divider()

    metrics = fetch_metrics()
    _version_meta = version_metadata(_active_version)
    _shap_path = shap_path(_active_version)

    # Model Information
    st.subheader("Model Information")

    col1, col2, col3 = st.columns(3)
    col1.metric("Algorithm", _version_meta["algorithm"])
    col2.metric("Decision Threshold", f"{_version_meta['threshold']}")
    col3.metric("Features", f"{len(config['feature_cols'])}")

    col4, col5, col6, col7 = st.columns(4)
    col4.metric("Training Period", f"{_version_meta['train_start']} - {_version_meta['train_end']}")
    col5.metric("Validation Period", f"{_version_meta['val_start']} - {_version_meta['val_end']}")
    col6.metric("Testing Period", f"{_version_meta['test_start']} - {_version_meta['test_end']}")
    col7.metric("Model Version", _active_version.upper())

    st.divider()


    # SHAP Global Importance
    st.subheader("SHAP Global Feature Importance")
    st.caption("Computed on stratified training sample")

    if _shap_path and _shap_path.exists():
        st.image(
            str(_shap_path),
            caption="Mean |SHAP| value across training sample",
            use_container_width=True
        )
    
    else:
        st.warning(f"SHAP plot for {_active_version.upper()} not found")
    st.divider()


    # Inference Performance
    st.subheader("Inference Performance")

    if metrics:
        col1, col2 = st.columns(2)
        
        col1.metric(
            "Average Latency",
            f"{metrics.get('avg_latency_ms', 0):.1f} ms",
            delta= f"Target : {LATENCY_TARGET_MS} ms"
        )

        col2.metric(
            "Average Fraud Probability",
            f"{metrics.get('avg_fraud_prob', 0):.4f}"
        )


# Page 4- Score Transactions

elif page == "Score Transactions":
    st.title("Score a Transaction")
    st.caption("Submit a transaction to get a real-time fraud score")
    st.divider()

    # transaction_id for USER
    transaction_id = f"USER_TXN_{uuid.uuid4().hex[:8].upper()}"
    st.caption(f"Transaction ID : **{transaction_id}**")

    # Loading states and cities
    STATES = load_unique_states()
    state_cities = load_cities_by_states()
    MCC_CODES = load_mcc_codes()

    min_year = V1_TEST_START if _active_version == "v1" else V2_TEST_START

    valid_cities = []
    pre_col1, pre_col2, pre_col3 = st.columns(3)

    with pre_col1:

        timestamp = st.text_input(
            "Timestamp (YYYY-MM-DD HH:MM:SS)",
            value= f"{min_year}-06-15 14:23:00",
            help= f"Use a date within {min_year}-{V2_TEST_END} for model accuracy"
        )
        st.caption(f"Allowed transaction years : {min_year}-{V2_TEST_END}")


    try:
        ts_year = int(timestamp[:4])
    except Exception:
        ts_year = 2013
    
    with pre_col2:
        if ts_year >= 2015:
            use_chip_options = ["swipe", "chip", "online"]
        else:
            use_chip_options = ["swipe", "online"]
        
        use_chip = st.selectbox(
            "Transaction Method",
            options= use_chip_options,
            help= "swipe : physical card swipe | online : without physical card | chip : EMV chip (2015+)"
        )

        if ts_year < 2015:
            st.caption("Chip cards were not available before 2015")
    

    with pre_col3:
        if use_chip == "online":
            merchant_state = "ONLINE"
            
            st.selectbox(
                "Merchant State / Country",
                options=["ONLINE"],
                disabled=True,
                help="Online transactions have no physical location"
            )
        
        else:
            merchant_state = st.selectbox(
                "Merchant State / Country",
                options=STATES,
                index=0,
                help="Includes US States & International locations from dataset"
            )

            valid_cities = state_cities.get(merchant_state, [])
            

    with st.form("predict_form"):
        col1, col2 = st.columns(2)

        with col1:
            user_id = st.number_input(
                "User ID (0 - 1999)",
                min_value=0, max_value=1999,
                value=0, step=1,
                help="IBM dataset users range from 0 to 1999"
            )

            card = st.number_input(
                "Card (0 - 8)",
                min_value=0, max_value=8,
                value=0, step=1,
                help="Each user has upto 9 cards numbered from 0 to 8"
            )

            amount = st.number_input(
                "Amount ($)",
                value=100.00,
                step=0.01,
                help= "For refund transaction, enter negative amount"
            )


        with col2:
            mcc = st.selectbox(
                "MCC (Merchant Category Code)",
                options=MCC_CODES if MCC_CODES else [5912],
                index=0,
                help= "4-digit code indentifying merchant category"
            )

            merchant_name = st.number_input(
                "Merchant ID",
                value= 9999999999,
                help= "Numeric merchant identifier from IBM dataset"
            )

            if use_chip == "online":

                st.text_input(
                    "Merchant City",
                    value="ONLINE",
                    disabled=True,
                    help="Online transactions have no physical location"
                )
                merchant_city = "ONLINE"
            
            else:

                merchant_city = st.selectbox(
                    "Merchant City",
                    options=valid_cities if valid_cities else [""],
                    index=0,
                    help="Top 10 cities by transaction volume for the selected state"
                )
            
            selected_errors = st.selectbox(
                "Transaction Errors",
                options=ERROR_OPTIONS,
                index=0,
                help= "Select any errors with this transaction"
            )
        
        submitted = st.form_submit_button(
            "Score Transaction",
            use_container_width= True
        )
    
    if submitted:
        try:
            parsed_ts = datetime.datetime.strptime(
                timestamp, "%Y-%m-%d %H:%M:%S"
            )

            if not min_year <= parsed_ts.year <= V2_TEST_END:
                st.error(
                    f"Timestamp must be between {min_year} and {V2_TEST_END} "
                    f"for active model version {_active_version.upper()}."
                )
                st.stop()

        except ValueError:
            st.error("Invalid timestamp format. Use YYYY-MM-DD HH:MM:SS.")
            st.stop()

        payload = {
            "transaction_id" : transaction_id,
            "user_id" : int(user_id),
            "card" : int(card),
            "timestamp" : timestamp,
            "amount" : float(amount),
            "use_chip" : use_chip,
            "merchant_name" : int(merchant_name),
            "merchant_city" : merchant_city,
            "merchant_state" : merchant_state,
            "mcc" : int(mcc),
            "errors" : selected_errors,
        }

        with st.spinner("Scoring your transaction ..."):
            try:
                response = requests.post(
                    f"{API_URL}/predict",
                    json=payload, 
                    headers=HEADERS,
                    timeout=60
                )

                if response.status_code == 200:
                    result = response.json()
                    st.divider()

                    st.subheader("Fraud Score Result")
                    col1, col2, col3, col4 = st.columns(4)

                    col1.metric("Fraud Probability", f"{result['fraud_probability']:.6f}")
                    col2.metric("Risk Tier", result["risk_tier"].upper())
                    col3.metric("Expected Exposure", f"${result['expected_exposure']:,.2f}")
                    col4.metric("Is Alert", "YES" if result["is_alert"] else "NO")

                    col5, col6 = st.columns(2)
                    col5.metric("Inference Latency", f"{result['inference_latency']} ms")
                    col6.metric("Model Version", result.get("model_version", "-").upper())

                    if result.get("shap_explainability"):
                        st.divider()
                        st.subheader("SHAP Explaination - Top 10 Features")
                        st.caption(
                            "Red : pushes towards fraud | Green : pushes towards not fraud"
                        )

                        shap_df = pd.DataFrame([
                            {"feature": k, "shap_value": round(v, 5)}
                            for k, v in result["shap_explainability"].items()
                        ]).sort_values(
                            "shap_value", key=abs, ascending=False
                        ).head(10)

                        chart = alt.Chart(shap_df).mark_bar().encode(
                            x=alt.X("shap_value:Q", title="SHAP Value"),
                            y=alt.Y("feature:N", sort="-x", title=""),
                            color=alt.condition(
                                alt.datum.shap_value > 0,
                                alt.value("red"),
                                alt.value("green")
                            )
                        )
                        
                        st.altair_chart(chart, use_container_width=True)
                    
                    else:
                        st.info(
                            "SHAP Explaination (only for high or critical risk transactions)"
                        )
                
                else:
                    st.error(f"API Error {response.status_code} : {response.text}")
            
            except requests.exceptions.RequestException as e:
                st.error(f"Cannot connect to API : {e}")


# Page 5- Monitoring

elif page == "Monitoring":
    st.title("Model Monitoring")
    st.caption("Model drift report and challenger comparison ")
    st.divider()

    # Version Status
    status = fetch_monitoring_status()

    if not status:
        st.error("Cannot reach API monitoring endpoint.")
        st.stop()

    active_version = status.get("active_version", "unknown")
    previous_version = status.get("previous_version")
    available = status.get("available_versions", [])

    st.subheader("Version Status")
    col1, col2, col3 = st.columns(3)
    col1.metric("Active Version", active_version.upper())
    col2.metric("Previous Version", previous_version.upper() if previous_version else "-")
    col3.metric("Loaded Versions", ", ".join(v.upper() for v in available))
    st.divider()


    # Drift Summary
    st.subheader("Data Drift")

    drift = fetch_monitoring_drift()
    drift_col1, drift_col2 = st.columns([3, 1])

    with drift_col1:
        if not drift:
            st.info("No drift data available | run a drift check or restart API")
        elif "drift_detected" not in drift:
            st.warning("Drift data unavailable - unexpected API response")
        else:
            drift_detected = drift.get("drift_detected", False)
            drift_share = drift.get("drift_share")
            n_drifted = drift.get("n_drifted")
            n_features = drift.get("n_features")
            drifted_features = drift.get("drifted_features", [])
            ref_period = drift.get("reference_period", "-")
            curr_period = drift.get("current_period", "-")
            detected_at = drift.get("detected_at", "-")

            d1, d2, d3 = st.columns(3)
            d1.metric("Drift Detected", "YES" if drift_detected else "NO")

            d2.metric(
                "Drift Share",
                f"{drift_share:.4f}" if drift_share is not None else "-"
            )

            d3.metric(
                "Drifted Features",
                f"{n_drifted} / {n_features}" if n_drifted is not None else "-"
            )

            st.caption(
                f"Reference : {ref_period} | "
                f"Current : {curr_period} | "
                f"Detected at : {detected_at}"
            )

            if drifted_features:
                st.markdown("**Drifted Features**")
                st.write(", ".join(drifted_features))
        
            elif drift_share is None:
                st.info("No drift detection run yet. Click Run Drift Check to generate a report")


    with drift_col2:
        st.markdown("**Run Drift Check**")
        st.caption("Triggers Evidently AI drift detection in background")

        if st.button("Run Drift Check", use_container_width=True):
            with st.spinner("Submitting drift check ..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/monitoring/drift/run", 
                        headers=HEADERS,
                        timeout=30
                    )

                    if resp.status_code in (202, 200):
                        st.success("Drift check running in background")
                        fetch_monitoring_drift.clear()
                        fetch_audit_logs.clear()

                    else:
                        st.error(f"API error {resp.status_code} : {resp.text}")

                except Exception as e:
                    st.error(f"API error : {e}")

    st.divider()


    # HTML Drift Report
    st.subheader("Drift Report")

    if DRIFT_REPORT_PATH.exists():
        with open(DRIFT_REPORT_PATH, "r", encoding="utf-8") as f:
            drift_html = f.read()
        comp.html(drift_html, height=600, scrolling=True)

    else:
        st.info(f"Drift report not found")

    st.divider()


    # Active vs Challenger Comparison
    st.subheader(f"{active_version.upper()} (Active) vs Challenger : Post-Chip Test Set")

    challenger_version = find_challenger_version()
    active_m, active_source = load_comparison_metrics(active_version)

    if challenger_version:
        challenger_m, challenger_source = load_comparison_metrics(challenger_version)
        challenger_label = f"{challenger_version.upper()} (Challenger)"

    else:
        challenger_m = {}
        challenger_source = "No Challenger"
        challenger_label = "No Challenger"

    if active_m:
        active_meta = version_metadata(active_version)
        active_threshold = active_meta["threshold"]

        challenger_threshold = (
            version_metadata(challenger_version)["threshold"]
            if challenger_version else "-"
        )

        metric_keys = [
            ("pr_auc", "PR-AUC"),
            ("roc_auc", "ROC-AUC"),
            ("recall", "Recall"),
            ("fpr", "FPR"),
            ("fraud_caught", "Fraud Caught"),
            ("false_alarm", "False Alarms"),
            ("fn_loss_usd", "FN Loss (USD)"),
            ("fp_loss_usd", "FP Loss (USD)"),
            ("total_loss_usd", "Total Loss (USD)")
        ]

        rows = []
        for key, label in metric_keys:
            rows.append({
                "Metric" : label,
                f"{active_version.upper()} (Active)" : active_m.get(key, "-"),
                challenger_label : challenger_m.get(key, "-") if challenger_m else "-"
            })

        rows.append({
            "Metric" : "Threshold",
            f"{active_version.upper()} (Active)" : active_threshold,
            challenger_label : challenger_threshold
        })

        df_comparison = pd.DataFrame(rows).set_index("Metric")
        st.dataframe(df_comparison, use_container_width=True)

        logger.info(
            f"{active_version.upper()} source : {active_source} | "
            f"{challenger_version.upper() if challenger_version else 'Challenger'} source : {challenger_source}"
        )

        if active_m.get("_mlflow_run_id"):
            logger.info(f"{active_version.upper()} MLflow Run ID : {active_m['_mlflow_run_id']}")
        
        if challenger_m.get("_mlflow_run_id"):
            logger.info(f"{challenger_version.upper()} MLflow Run ID : {challenger_m['_mlflow_run_id']}")

        # Savings and fraud caught with challenger
        if challenger_m:
            active_loss = active_m.get("total_loss_usd", 0) or 0
            challenger_loss = challenger_m.get("total_loss_usd", 0) or 0

            if active_loss and challenger_loss:
                savings = active_loss - challenger_loss

                if savings >= 0:
                    st.success(
                        f"{challenger_label} saves **${savings:,.2f}** vs "
                        f"{active_version.upper()} on total loss if promoted"
                    )
                else:
                    st.warning(
                        f"{challenger_label} total loss is **${abs(savings):,.2f}**, "
                        f"worse than {active_version.upper()}"
                    )

            active_fraud_caught = active_m.get("fraud_caught", 0) or 0
            challenger_fraud_caught = challenger_m.get("fraud_caught", 0) or 0
            
            if active_fraud_caught and challenger_fraud_caught:
                gap = int(challenger_fraud_caught - active_fraud_caught)

                if gap >= 0:
                    st.success(
                        f"{challenger_label} catches **{gap:,}** more frauds than "
                        f"{active_version.upper()} if promoted"
                    )
                else:
                    st.warning(
                        f"{challenger_label} catches **{challenger_fraud_caught:,}** frauds, "
                        f"worse than {active_version.upper()}"
                    )

    else:
        if active_version in MLFLOW_EVALUATION_RUNS:
            st.warning(f"Could not load {active_version.upper()} evaluation metrics from MLflow")
        else:
            st.info("Active version metrics not found")
    st.divider()


# Page 6- Promotion Controls

elif page == "Promotion Controls":
    st.title("Promotion Controls")
    st.caption("Human-in-the-loop model promotion or rollback")
    st.divider()

    # Session state for Auth
    if "user_authenticated" not in st.session_state:
        st.session_state.user_authenticated = False
    if "user_username" not in st.session_state:
        st.session_state.user_username = ""
    if "user_failed_attempts" not in st.session_state:
        st.session_state.user_failed_attempts = 0
    if "user_lockout_until" not in st.session_state:
        st.session_state.user_lockout_until = 0.0   # timestamp of lockout expiry
    if "user_login_time" not in st.session_state:
        st.session_state.user_login_time = 0.0
    if "_session_expired" not in st.session_state:
        st.session_state["_session_expired"] = False

    if st.session_state.user_authenticated:
        _session_age = time.time() - st.session_state.user_login_time
        
        if _session_age > SESSION_EXPIRY_MIN * 60:
            st.session_state.user_authenticated = False
            st.session_state.user_username = ""
            st.session_state.user_login_time = 0.0
            st.session_state["_session_expired"] = True
            st.session_state["login_name_input"] = ""
            st.session_state["login_pwd_input"] = ""
            st.rerun()

    if not st.session_state.user_authenticated:
        st.subheader("Authorized Access Only")
        st.caption("This page is restricted. Enter your credentials to continue")

        if st.session_state.pop("_session_expired", False):
            st.warning(
                f"Session expired after {SESSION_EXPIRY_MIN} minutes of inactivity. "
                f"Please log in again."
            )

        now = time.time()
        locked = st.session_state.user_lockout_until > now

        if locked:
            remaining = int(st.session_state.user_lockout_until - now)
            st.error(f"Too many failed attempts. Try again in {remaining} seconds.")
            st.stop()

        with st.form("user_login_form"):
            login_name = st.text_input(
                "Your Name",
                placeholder="Enter your name",
                help="This will be recorded in the audit logs",
                key="login_name_input"
            )

            login_pwd = st.text_input(
                "Management Password",
                type="password",
                key="login_pwd_input"
            )

            login_button = st.form_submit_button(
                "Authenticate",
                use_container_width=True
            )

        if login_button:
            if not login_name.strip():
                st.warning("Name cannot be empty.")

            elif login_pwd == USER_PASSWORD and USER_PASSWORD != "":    # correct password
                st.session_state.user_authenticated = True
                st.session_state.user_username = login_name.strip()
                st.session_state.user_failed_attempts = 0
                st.session_state.user_lockout_until = 0.0
                st.session_state.user_login_time = time.time()
                st.rerun()

            else:   # wrong password
                st.session_state.user_failed_attempts += 1
                remaining_attempts = 5 - st.session_state.user_failed_attempts

                if st.session_state.user_failed_attempts >= 5:
                    st.session_state.user_lockout_until = time.time() + 300
                    st.session_state.user_failed_attempts = 0
                    st.error("Too many failed attempts. Try again after 5 minutes.")

                else:
                    st.error(f"Invalid password. {remaining_attempts} attempt(s) remaining.")
        st.stop()

    triggered_by = st.session_state.user_username
    auth_col1, auth_col2, auth_col3 = st.columns([3, 1, 1])

    with auth_col1:
        st.success(f"Authenticated as **{triggered_by}**")

    with auth_col2:
        _remaining_session = SESSION_EXPIRY_MIN * 60 - (time.time() - st.session_state.user_login_time)
        _remaining_min = max(0, int(_remaining_session // 60))
        _remaining_sec = max(0, int(_remaining_session % 60))
        st.caption(f"Session expires in {_remaining_min}m {_remaining_sec}s")

    with auth_col3:
        if st.button("Logout", use_container_width=True):
            st.session_state.user_authenticated = False
            st.session_state.user_username = ""
            st.session_state.user_login_time = 0.0
            st.session_state["_session_expired"] = False
            st.session_state["login_name_input"] = ""
            st.session_state["login_pwd_input"] = ""
            st.rerun()

    st.divider()


    # Promote or Rollback
    st.subheader("Promote or Rollback")
    st.caption("All actions are taken with human approval and logged to the audit trail")

    # Version Status
    status = fetch_monitoring_status()

    if not status:
        st.error("Cannot reach API monitoring endpoint.")
        st.stop()

    active_version = status.get("active_version", "unknown")
    previous_version = status.get("previous_version")
    available = status.get("available_versions", [])

    pro_col1, pro_col2 = st.columns(2)

    with pro_col1:
        st.markdown("**Promote a Version**")
        promote_options = [v for v in available if v != active_version]
        
        promote_version = st.selectbox(
            "Select a version to promote",
            options=promote_options if promote_options else ["-"],
            disabled=not promote_options,
            key="promote_select"
        )

        promote_ready = (
            promote_options
            and promote_version != "-"
            and triggered_by.strip() != ""
        )

        if st.button(
            f"Promote {promote_version.upper() if promote_version != '-' else ''}",
            disabled=not promote_ready,
            use_container_width=True,
            key="promote_button"
        ):
            with st.spinner(f"Promoting {promote_version} ..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/monitoring/promote",
                        json={
                            "version" : promote_version,
                            "triggered_by" : triggered_by.strip()
                        },
                        headers=HEADERS,
                        timeout=30
                    )

                    if resp.status_code == 200:
                        st.success(
                            f"{promote_version.upper()} promoted successfully "
                            f"by {triggered_by.strip()}"
                        )

                        fetch_monitoring_status.clear()
                        fetch_audit_logs.clear()
                        st.rerun()

                    else:
                        st.error(f"Promotion failed | {resp.status_code} : {resp.text}")

                except Exception as e:
                    st.error(f"API error : {e}")

    with pro_col2:
        st.markdown("**Rollback to Previous Active Version**")

        rollback_ready = (
            previous_version is not None
            and triggered_by.strip() != ""
        )

        if st.button(
            f"Rollback to: {previous_version.upper() if previous_version else 'N/A'}",
            disabled=not rollback_ready,
            use_container_width=True,
            key="rollback_button"
        ):
            with st.spinner(f"Rolling back to {previous_version} ..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/monitoring/rollback",
                        json={
                            "triggered_by" : triggered_by.strip()
                        }, 
                        headers=HEADERS,
                        timeout=30
                    )

                    if resp.status_code == 200:
                        st.success(
                            f"Rolled back to {previous_version.upper()} "
                            f"by {triggered_by.strip()}"
                        )

                        fetch_monitoring_status.clear()
                        fetch_audit_logs.clear()
                        st.rerun()

                    else:
                        st.error(f"Rollback failed | {resp.status_code} : {resp.text}")

                except Exception as e:
                    st.error(f"API error : {e}")

        if not previous_version:
            st.caption("No previous version to roll back to")
    
    st.divider()


    # Predictions by version
    st.subheader("Predictions by Version")
    pred_by_version = fetch_predictions_by_version()

    if pred_by_version:
        df_pred = pd.DataFrame(pred_by_version)

        if "avg_fraud_prob" in df_pred.columns:
            df_pred["avg_fraud_prob"] = pd.to_numeric(df_pred["avg_fraud_prob"], errors="coerce").round(6)
        if "alert_rate" in df_pred.columns:
            df_pred["alert_rate"] = pd.to_numeric(df_pred["alert_rate"], errors="coerce").round(4)
        if "avg_latency_ms" in df_pred.columns:
            df_pred["avg_latency_ms"] = pd.to_numeric(df_pred["avg_latency_ms"], errors="coerce").round(3)

        st.dataframe(df_pred, use_container_width=True)
                
    else:
        st.info("No prediction data by version yet")
    st.divider()


    # Audit Logs
    st.subheader("Audit Logs")
    st.caption(
        "model_promoted | model_rolled_back | model_switch_failed | "
        "drift_detected | drift_report_generated"
    )

    audit_limit = st.slider(
        "Number of audit entries to display",
        min_value=10, max_value=200, value=50, step=10,
        key="audit_limit_slider"
    )

    audit_logs = fetch_audit_logs(limit=audit_limit)

    if audit_logs:
        df_audit = pd.DataFrame(audit_logs)
        st.dataframe(df_audit, use_container_width=True, height=400)
        st.caption(f"Showing {len(df_audit)} most recent audit entries")
    else:
        if fetch_monitoring_status():
            st.info("No audit log entries found")
        else:
            st.error("API unreachable | Audit logs unavailable")


# Auto-Refresh
if auto_refresh:
    time.sleep(REFRESH_SECONDS)
    st.rerun()