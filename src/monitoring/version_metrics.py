import json
import logging
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "models" / "artifacts"

# Loading logger
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "notebook_metrics.log"

logging.basicConfig(
    level= logging.INFO,
    format= "%(asctime)s | %(levelname)s | %(message)s",
    datefmt= "%d-%m-%Y %H:%M:%S",
    handlers= [
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

METRICS_REGISTRY = {
    "v1": {
        "metrics": {
            "pr_auc" : 0.75329,
            "roc_auc" : 0.98413,
            "f1" : 0.20099,
            "recall" : 0.90195,
            "precision" : 0.11309,
            "fpr" : 0.00654,
            "recall_at_0.1_fpr" : 0.80130,
            "recall_at_1_fpr" : 0.91629,
            "precision_top_1k" : 0.98700,
            "precision_top_5k" : 0.48240,
            "precision_top_10k" : 0.26060,
            "fraud_caught" : 2769,
            "fraud_total" : 3070,
            "false_alarm" : 21_715,
            "fn_loss_usd" : 27_829.21,
            "fp_loss_usd" : 43_430.00,
            "total_loss_usd" : 71_259.21
        },
        "train_rows" : 8_966_456,
        "val_rows" : 3_181_346,
        "test_rows" : 3_323_230,
        "fraud_rows" : 13_606,
        "status" : "deployed",
        "decision_reason" : "Best overall; meets Recall Floor with acceptable FPR"
    },

    "v2": {
        "metrics": {
            "pr_auc" : 0.05293,
            "roc_auc" : 0.91335,
            "f1" : 0.08386,
            "recall" : 0.39387,
            "precision" : 0.04692,
            "fpr" : 0.00811,
            "recall_at_0.1_fpr" : 0.14183,
            "recall_at_1_fpr" : 0.43028,
            "precision_top_1k" : 0.16100,
            "precision_top_5k" : 0.08900,
            "precision_top_10k" : 0.06410,
            "fraud_caught" : 822,
            "fraud_total" : 2087,
            "false_alarm" : 16_696,
            "fn_loss_usd" : 87_147.96,
            "fp_loss_usd" : 33_392.00,
            "total_loss_usd" : 120_539.96
        },
        "train_rows" : 20_604_650,
        "val_rows" : 1_721_605,
        "test_rows" : 2_060_423,
        "fraud_rows" : 25_179,
        "status" : "not_promoted",
        "decision_reason" : "Pre-chip data dilutes post-chip signal; Recall Floor not met"
    },

    "v3": {
        "metrics": {
            "pr_auc" : 0.06596,
            "roc_auc" : 0.93484,
            "f1" : 0.02690,
            "recall" : 0.72592,
            "precision" : 0.01370,
            "fpr" : 0.05298,
            "recall_at_0.1_fpr" : 0.14327,
            "recall_at_1_fpr" : 0.42932,
            "precision_top_1k" : 0.18000,
            "precision_top_5k" : 0.08960,
            "precision_top_10k" : 0.06510,
            "fraud_caught" : 1515,
            "fraud_total" : 2087,
            "false_alarm" : 109_042,
            "fn_loss_usd" : 26_185.88,
            "fp_loss_usd" : 218_084.00,
            "total_loss_usd" : 244_269.88
        },
        "train_rows" : 20_604_650,
        "val_rows" : 1_721_605,
        "test_rows" : 2_060_423,
        "fraud_rows" : 25_179,
        "status" : "challenger",
        "decision_reason" : "FPR 5.3 pct operationally unacceptable; best post-chip recall"
    },

    "v4": {
        "metrics": {
            "pr_auc" : 0.03447,
            "roc_auc" : 0.89631,
            "f1" : 0.08794,
            "recall" : 0.24149,
            "precision" : 0.05375,
            "fpr" : 0.00431,
            "recall_at_0.1_fpr" : 0.09727,
            "recall_at_1_fpr" : 0.35458,
            "precision_top_1k" : 0.11300,
            "precision_top_5k" : 0.07040,
            "precision_top_10k" : 0.05190,
            "fraud_caught" : 504,
            "fraud_total" : 2087,
            "false_alarm" : 8872,
            "fn_loss_usd" : 122_694.94,
            "fp_loss_usd" : 17_744.00,
            "total_loss_usd" : 140_438.94,
            "score_p99" : 0.02382
        },
        "train_rows" : 5_133_618,
        "val_rows" : 1_721_605,
        "test_rows" : 2_060_423,
        "fraud_rows" : 7_115,
        "status" : "not_promoted",
        "decision_reason" : "Score compression; 99th percentile 0.024; insufficient fraud signal"
    },

    "v5": {
        "metrics": {
            "pr_auc" : 0.03432,
            "roc_auc" : 0.90803,
            "f1" : 0.09447,
            "recall" : 0.20268,
            "precision" : 0.06159,
            "fpr" : 0.00313,
            "recall_at_0.1_fpr" : 0.09583,
            "recall_at_1_fpr" : 0.36128,
            "precision_top_1k" : 0.11000,
            "precision_top_5k" : 0.06900,
            "precision_top_10k" : 0.04930,
            "fraud_caught" : 423,
            "fraud_total" : 2087,
            "false_alarm" : 6445,
            "fn_loss_usd" : 129_382.43,
            "fp_loss_usd" : 12_890.00,
            "total_loss_usd" : 142_272.43,
            "score_p99" : 0.01742
        },
        "train_rows_raw" : 5_133_618,
        "train_rows_post_smote" : 5_177_768,
        "val_rows" : 1_721_605,
        "test_rows" : 2_060_423,
        "fraud_rows_real" : 7_115,
        "fraud_rows_synthetic" : 44_150,
        "fraud_rows_total" : 51_265,
        "status" : "not_promoted",
        "decision_reason" : "SMOTE worsened score compression; 99th percentile 0.017"
    },
}


def save_all_metrics() -> None:
    # Writes one JSON file for each model version

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    for version_key, data in METRICS_REGISTRY.items():
        output_path = ARTIFACTS_DIR / f"{version_key}_metrics.json"

        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)

        logger.info(f"{version_key} metrics saved : {output_path.name}")

    logger.info(f"Done | {len(METRICS_REGISTRY)} metrics files written to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    save_all_metrics()