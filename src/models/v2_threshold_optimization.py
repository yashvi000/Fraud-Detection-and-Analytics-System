import pandas as pd
import numpy as np
import os
from pathlib import Path
import logging
import yaml
import mlflow
import lightgbm as lgb
import joblib
from dotenv import load_dotenv
import sys

from sklearn.metrics import (
    average_precision_score, roc_auc_score, 
    f1_score, recall_score, precision_score
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

# Setting up logger
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%d-%m-%Y %H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_DIR / "v2_threshold_optimization.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Loading config and paths
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

FEATURES_PATH = PROJECT_ROOT / config["data"]["features_path"]
ARTIFACTS_DIR = PROJECT_ROOT / config["artifacts"]["model_dir"]

# Splits
V2_VAL_START = config["splits"]["v2_val_start"]
V2_VAL_END = config["splits"]["v2_val_end"]

BEST_THRESHOLD = config["model"]["v2_threshold"]
FP_COST = config["model"]["fp_cost"]
RECALL_FLOOR = config["model"]["recall_floor"]

FEATURE_COLS = config["feature_cols"]

THRESHOLDS = np.unique(
    np.append(
        np.arange(0.01, 1.00, 0.01),
        BEST_THRESHOLD
    )
)

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = ARTIFACTS_DIR / "v2_threshold_optimization.csv"

# Loading Model
lgbm_path = PROJECT_ROOT / config["artifacts"]["lgbm_v2_path"]
logger.info(f"Loading model : {lgbm_path.name}")
lgbm_v2 = joblib.load(lgbm_path)

# Loading Data
logger.info(f"Loading : {FEATURES_PATH}")
df = pd.read_parquet(FEATURES_PATH)
year = df["timestamp"].dt.year

v2_val = df[(year >= V2_VAL_START) & (year <= V2_VAL_END)]
x_val = v2_val[FEATURE_COLS].astype("float32")
y_val = v2_val["is_fraud"].to_numpy()

val_amounts = v2_val["amount"].to_numpy()

logger.info(f"V2 Validation : {len(x_val):,} Rows")
logger.info(f"Recall Floor : {RECALL_FLOOR:.4f}")
logger.info(f"FP Cost : ${FP_COST:,.2f}")
logger.info(f"Thresholds : {len(THRESHOLDS)}")

# Threshold Optimization
load_dotenv()
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))
mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME"))

mlflow.end_run()
with mlflow.start_run(run_name="v2_threshold_optimization"):

    mlflow.set_tag("model_version", "v2")
    mlflow.set_tag("evaluation_type", "threshold_optimization")
    mlflow.set_tag("dataset", "validation")
    
    logger.info("Generating V2 Validation Predictions ...")
    val_prob = lgbm_v2.predict_proba(x_val)[:, 1]

    logger.info("Calculating threshold-independent metrics ...")
    pr_auc = average_precision_score(y_val, val_prob)
    roc_auc = roc_auc_score(y_val, val_prob)

    logger.info(f"Validation PR-AUC : {pr_auc:.5f}")
    logger.info(f"Validation ROC-AUC : {roc_auc:.5f}")

    fraud_mask = y_val == 1
    non_fraud_mask = ~fraud_mask

    fraud_amounts = val_amounts[fraud_mask]
    total_fraud = int(fraud_mask.sum())
    total_non_fraud = int(non_fraud_mask.sum())

    logger.info("Evaluating Thresholds ...")
    results = []

    fraud_prob = val_prob[fraud_mask]
    sorted_indices = np.argsort(fraud_prob)

    sorted_fraud_prob = fraud_prob[sorted_indices]
    sorted_fraud_amounts = fraud_amounts[sorted_indices]

    cumulative_fraud_amounts = np.concatenate([
        [0.0],
        np.cumsum(sorted_fraud_amounts, dtype=np.float64)
    ])

    for threshold in THRESHOLDS:
        y_pred = (val_prob >= threshold).astype(int)

        tp = int(np.sum(fraud_mask & (y_pred == 1)))
        fp = int(np.sum(non_fraud_mask & (y_pred == 1)))
        fn = int(np.sum(fraud_mask & (y_pred == 0)))
        tn = int(np.sum(non_fraud_mask & (y_pred == 0)))

        precision = precision_score(y_val, y_pred, zero_division=0)
        recall = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        
        fpr = fp / total_non_fraud if total_non_fraud else 0.0

        missed_count = np.searchsorted(sorted_fraud_prob, threshold, side="left")

        fn_loss = float(cumulative_fraud_amounts[missed_count])
        fp_loss = fp * FP_COST
        total_loss = fn_loss + fp_loss

        results.append({
            "threshold": float(threshold),
            "pr_auc":pr_auc,
            "roc_auc":roc_auc,
            "f1":f1,
            "recall":recall,
            "precision":precision,
            "fpr":fpr,
            "fraud_caught":tp,
            "fraud_missed":fn,
            "false_alarms":fp,
            "true_negatives":tn,
            "fn_loss":fn_loss,
            "fp_loss":fp_loss,
            "total_loss":total_loss
        })

    results_df = pd.DataFrame(results)
    logger.info("Selecting Optimal Threshold ...")
    
    selection_method = "balanced score"
    logger.info("Using balanced selection across recall, FPR, and total loss")    

    # Normalizing recall
    recall_min = results_df["recall"].min()
    recall_max = results_df["recall"].max()

    if recall_max > recall_min:
        results_df["recall_score"] = (
            (results_df["recall"] - recall_min) / 
            (recall_max - recall_min)
        )
    else:
        results_df["recall_score"] = 1.0

    # Normalizing fpr
    fpr_min = results_df["fpr"].min()
    fpr_max = results_df["fpr"].max()

    if fpr_max > fpr_min:
        results_df["fpr_score"] = (
            1 -
            (results_df["fpr"] - fpr_min) / 
            (fpr_max - fpr_min)
        )
    else:
        results_df["fpr_score"] = 1.0

    # Normalizing total loss
    total_loss_min = results_df["total_loss"].min()
    total_loss_max = results_df["total_loss"].max()

    if total_loss_max > total_loss_min:
        results_df["total_loss_score"] = (
            1 -
            (results_df["total_loss"] - total_loss_min) / 
            (total_loss_max - total_loss_min)
        )
    else:
        results_df["total_loss_score"] = 1.0

    results_df["balanced_score"] = (
        results_df["recall_score"] + 
        results_df["fpr_score"] + 
        results_df["total_loss_score"]
    ) / 3
    
    best_row = results_df.sort_values(
        by=[
            "balanced_score",
            "total_loss",
            "fpr",
            "recall"
        ],
        ascending=[False, True, True, False]
    ).iloc[0]

    recall_floor_met = True if best_row["recall"] >= RECALL_FLOOR else False

    # Saving results
    results_df.to_csv(OUTPUT_PATH, index=False)
    logger.info(f"Threshold Results Saved : {OUTPUT_PATH}")
    
    # Best Threshold Results
    optimal_threshold = float(best_row["threshold"])
    
    logger.info(f"Optimal Threshold : {optimal_threshold:.4f}")
    logger.info(f"Selection method : {selection_method}")
    logger.info(f"Recall Floor met : {recall_floor_met}")
    
    logger.info(f"PR-AUC : {best_row['pr_auc']:.5f}")
    logger.info(f"ROC-AUC : {best_row['roc_auc']:.5f}")
    logger.info(f"F1 : {best_row['f1']:.5f}")
    logger.info(f"Recall : {best_row['recall']:.5f}")
    logger.info(f"Precision : {best_row['precision']:.5f}")
    logger.info(f"FPR : {best_row['fpr']:.5f}")

    logger.info(
        f"Fraud Caught : {int(best_row['fraud_caught']):,} / {total_fraud:,} "
        f"({best_row['recall'] * 100:.2f}%)"
    )
    logger.info(f"FN Loss : ${best_row['fn_loss']:,.2f}")
    logger.info(f"FP Loss : ${best_row['fp_loss']:,.2f}")
    logger.info(f"Total Loss : ${best_row['total_loss']:,.2f}")

    mlflow.log_params({
        "original_threshold": BEST_THRESHOLD,
        "selection_method": selection_method,
        "recall_floor": RECALL_FLOOR,
        "fp_cost": FP_COST,
        "threshold_count": len(THRESHOLDS),
        "optimization_objective": "minimize_total_loss",
        "threshold_constraint": "recall >= recall_floor"
    })
    mlflow.log_param("recall_floor_met", str(recall_floor_met))

    if not recall_floor_met:
        mlflow.log_metric("optimal_balanced_score", best_row["balanced_score"])

    mlflow.log_metrics({
        "optimal_threshold": optimal_threshold,
        "optimal_f1": float(best_row["f1"]),
        "optimal_recall": float(best_row["recall"]),
        "optimal_precision": float(best_row["precision"]),
        "optimal_fpr": float(best_row["fpr"]),
        "optimal_pr_auc": float(best_row["pr_auc"]),
        "optimal_roc_auc": float(best_row["roc_auc"]),
        "optimal_fraud_caught": int(best_row["fraud_caught"]),
        "optimal_fraud_missed": int(best_row["fraud_missed"]),
        "optimal_false_alarms": int(best_row["false_alarms"]),
        "optimal_fn_loss": float(best_row["fn_loss"]),
        "optimal_fp_loss": float(best_row["fp_loss"]),
        "optimal_total_loss": float(best_row["total_loss"])
    })

    mlflow.log_artifact(str(OUTPUT_PATH))

    # Updating in config
    config["model"]["v2_threshold"] = optimal_threshold
    below_threshold = val_prob[val_prob < optimal_threshold]

    config["risk"]["v2_thresholds"]["low"] = round(float(np.percentile(below_threshold, 90)), 3)
    config["risk"]["v2_thresholds"]["medium"] = round(float(np.percentile(below_threshold, 95)), 3)
    config["risk"]["v2_thresholds"]["high"] = round(float(np.percentile(below_threshold, 97)), 3)
    config["risk"]["v2_thresholds"]["critical"] = optimal_threshold
    
    with open(CONFIG_PATH, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    logger.info("Saved changes in config.yaml")
