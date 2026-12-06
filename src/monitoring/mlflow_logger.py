import os
import sys
from pathlib import Path
import mlflow
import yaml
import logging
import json

from dotenv import load_dotenv
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

# Loading config
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

splits = config["splits"]
model_cfg = config["model"]
lgbm_cfg = config["model"]["lgbm"]
catb_cfg = config["model"]["catboost"]
smote_cfg = config["model"]["smote"]
art_cfg = config["artifacts"]
feat_cols = config["feature_cols"]

ARTIFACTS_DIR = PROJECT_ROOT / art_cfg["model_dir"]
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"

EXPERIMENT_NAME = config["mlflow"]["experiment_name"]
TRACKING_URI = config["mlflow"]["tracking_uri"]


# Loading logger
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "mlflow_logger.log"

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


def _load_metrics(version_key: str) -> dict:
    # Reads saved JSON metrics

    metrics_path = ARTIFACTS_DIR / f"{version_key}_metrics.json"

    if not metrics_path.exists():
        raise FileNotFoundError(
            f"{metrics_path.name} not found | "
            f"Run version_metrics.py to generate JSON file"
        )

    with open(metrics_path, "r") as f:
        data = json.load(f)

    logger.info(f"{version_key} metrics loaded from {metrics_path.name}")
    return data


def _build_registry() -> dict:
    # Builds MODEL_REGISTRY from config.yaml and metrics JSON files

    v1_tuned = lgbm_cfg["tuned"]
    v2_tuned = lgbm_cfg["v2_tuned"]
    catb_base = catb_cfg["baseline"]
    lgbm_alg = lgbm_cfg["algorithm"]
    catb_alg = catb_cfg["algorithm"]
    n_features = len(feat_cols)

    v1_era = f"pre-chip ({splits['v1_train_start']}-{splits['v1_train_end']})"
    v2_era = f"full era ({splits['v2_train_start']}-{splits['v2_train_end']})"
    v4_era = f"post-chip only ({splits['drift_detection_year']}-{splits['v2_train_end']})"
    v5_era = f"post-chip only with Borderline SMOTE ({splits['drift_detection_year']}-{splits['v2_train_end']})"

    registry = {
        "v1": {
            "tags": {
                "model_version": "v1",
                "algorithm": lgbm_alg,
                "era": v1_era,
                "optuna_result_used": "true",
                "smote_used": "false"
            },
            "params": {
                "learning_rate": v1_tuned["learning_rate"],
                "n_estimators": v1_tuned["n_estimators"],
                "max_depth": v1_tuned["max_depth"],
                "num_leaves": v1_tuned["num_leaves"],
                "feature_fraction": v1_tuned["feature_fraction"],
                "min_child_samples": v1_tuned["min_child_samples"],
                "reg_alpha": v1_tuned["reg_alpha"],
                "reg_lambda": v1_tuned["reg_lambda"],
                "scale_pos_weight": lgbm_cfg["baseline"]["scale_pos_weight"],
                "threshold": model_cfg["threshold"],
                "feature_count": n_features,
                "smote": False,
                "lgbm_weight": model_cfg["hybrid"]["lgbm_weight"],
                "iso_forest_weight": model_cfg["hybrid"]["iso_weight"]
            },
            "artifacts": {
                "model": PROJECT_ROOT / art_cfg["lgbm_v1_path"],
                "isolation_forest": PROJECT_ROOT / art_cfg["iso_v1_path"],
                "drift_report": DASHBOARD_DIR / "drift_report.html"
            }
        },
        
        "v2": {
            "tags": {
                "model_version": "v2",
                "algorithm": lgbm_alg,
                "era": v2_era,
                "optuna_result_used": "true",
                "smote_used": "false"
            },
            "params": {
                "learning_rate": v2_tuned["learning_rate"],
                "n_estimators": v2_tuned["n_estimators"],
                "max_depth": v2_tuned["max_depth"],
                "num_leaves": v2_tuned["num_leaves"],
                "feature_fraction": v2_tuned["feature_fraction"],
                "min_child_samples": v2_tuned["min_child_samples"],
                "reg_alpha": v2_tuned["reg_alpha"],
                "reg_lambda": v2_tuned["reg_lambda"],
                "scale_pos_weight": lgbm_cfg["baseline"]["v2_scale_pos_weight"],
                "threshold": model_cfg["v2_threshold"],
                "feature_count": n_features,
                "smote": False,
                "lgbm_weight": model_cfg["v2_hybrid"]["lgbm_weight"],
                "iso_forest_weight": model_cfg["v2_hybrid"]["iso_weight"]
            },
            "artifacts": {
                "model": PROJECT_ROOT / art_cfg["lgbm_v2_path"],
                "isolation_forest": PROJECT_ROOT / art_cfg["iso_v2_path"]
            }
        },
        
        "v3": {
            "tags": {
                "model_version": "v3",
                "algorithm": catb_alg,
                "era": v2_era,
                "optuna_result_used": "false",
                "smote_used": "false"
            },
            "params": {
                "learning_rate": catb_base["learning_rate"],
                "loss_function": catb_base["loss_function"],
                "depth": catb_base["depth"],
                "l2_leaf_reg": catb_base["l2_leaf_reg"],
                "rsm": catb_base["rsm"],
                "min_data_in_leaf": catb_base["min_data_in_leaf"],
                "iterations": catb_base["iterations"],
                "bagging_temperature": catb_base["bagging_temperature"],
                "scale_pos_weight": lgbm_cfg["baseline"]["v2_scale_pos_weight"],
                "threshold": model_cfg["v3_threshold"],
                "feature_count": n_features,
                "smote": False,
                "catb_weight": model_cfg["v3_hybrid"]["catb_weight"],
                "iso_forest_weight": model_cfg["v3_hybrid"]["iso_weight"]
            },
            "artifacts": {
                "model": PROJECT_ROOT / art_cfg["catb_v3_path"],
                "isolation_forest": PROJECT_ROOT / art_cfg["iso_v3_path"]
            }
        },
        
        "v4": {
            "tags": {
                "model_version": "v4",
                "algorithm": lgbm_alg,
                "era": v4_era,
                "optuna_result_used": "false",
                "smote_used": "false"
            },
            "params": {
                "learning_rate": v2_tuned["learning_rate"],
                "n_estimators": v2_tuned["n_estimators"],
                "max_depth": v2_tuned["max_depth"],
                "num_leaves": v2_tuned["num_leaves"],
                "feature_fraction": v2_tuned["feature_fraction"],
                "min_child_samples": v2_tuned["min_child_samples"],
                "reg_alpha": v2_tuned["reg_alpha"],
                "reg_lambda": v2_tuned["reg_lambda"],
                "scale_pos_weight": lgbm_cfg["baseline"]["v4_scale_pos_weight"],
                "threshold": model_cfg["v4_threshold"],
                "feature_count": n_features,
                "smote": False,
                "lgbm_weight": model_cfg["v4_hybrid"]["lgbm_weight"],
                "iso_forest_weight": model_cfg["v4_hybrid"]["iso_weight"]
            },
            "artifacts": {
                "model": PROJECT_ROOT / art_cfg["lgbm_v4_path"],
                "isolation_forest": PROJECT_ROOT / art_cfg["iso_v4_path"]
            }
        },
        
        "v5": {
            "tags": {
                "model_version": "v5",
                "algorithm": lgbm_alg,
                "era": v5_era,
                "optuna_result_used": "false",
                "smote_used": "true"
            },
            "params": {
                "learning_rate": v2_tuned["learning_rate"],
                "n_estimators": v2_tuned["n_estimators"],
                "max_depth": v2_tuned["max_depth"],
                "num_leaves": v2_tuned["num_leaves"],
                "feature_fraction": v2_tuned["feature_fraction"],
                "min_child_samples": v2_tuned["min_child_samples"],
                "reg_alpha": v2_tuned["reg_alpha"],
                "reg_lambda": v2_tuned["reg_lambda"],
                "scale_pos_weight": lgbm_cfg["baseline"]["v5_scale_pos_weight"],
                "threshold": model_cfg["v5_threshold"],
                "feature_count": n_features,
                "smote": True,
                "smote_kind": smote_cfg["kind"],
                "smote_sampling_strategy": smote_cfg["sampling_strategy"],
                "lgbm_weight": model_cfg["v5_hybrid"]["lgbm_weight"],
                "iso_forest_weight": model_cfg["v5_hybrid"]["iso_weight"]
            },
            "artifacts": {
                "model": PROJECT_ROOT / art_cfg["lgbm_v5_path"],
                "isolation_forest": PROJECT_ROOT / art_cfg["iso_v5_path"]
            }
        }
    }

    # Inserting data from JSON into the registry
    for version_key in registry:
        data = _load_metrics(version_key)

        registry[version_key]["metrics"] = data["metrics"]
        registry[version_key]["tags"]["status"] = data["status"]
        registry[version_key]["tags"]["decision_reason"] = data["decision_reason"]

        for key in [
            "train_rows", "val_rows", "test_rows", "fraud_rows", "train_rows_raw",
            "train_rows_post_smote", "fraud_rows_real", "fraud_rows_synthetic",
            "fraud_rows_total"
        ]:
            if key in data:
                registry[version_key]["params"][key] = data[key]

    return registry


MODEL_REGISTRY = _build_registry()

def _get_or_create_experiment(experiment_name: str) -> str:
    # Returns or creates experiment_id

    experiment = mlflow.get_experiment_by_name(experiment_name)

    if experiment is None:
        experiment_id = mlflow.create_experiment(experiment_name)
        logger.info(f"Created MLflow experiment '{experiment_name}' | id : {experiment_id}")
    else:
        experiment_id = experiment.experiment_id
        logger.info(f"Using existing MLflow experiment '{experiment_name}' | id : {experiment_id}")

    return experiment_id


def _run_already_exists(experiment_id: str, version_key: str) -> bool:
    # Returns True if a completed run already exists for the version

    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.model_version = '{version_key}'",
        max_results=1
    )

    return not runs.empty


def _log_artifact_safe(local_path: Path, artifact_subdir: str = "") -> None:
    # Logs artifacts files present on disk else skips

    if local_path.exists():
        mlflow.log_artifact(str(local_path), artifact_path=artifact_subdir or None)
        logger.info(f"Artifacts logged : {local_path.name}")
    else:
        logger.warning(f"Artifact not found, skipping : {local_path}")


def log_model_version(version_key: str, experiment_id: str) -> str | None:
    # Logs each model version as single MLflow run and returns run_id

    if version_key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown version '{version_key}' | "
            f"Valid keys : {list(MODEL_REGISTRY.keys())}"
        )

    # Skips if run already exists
    if _run_already_exists(experiment_id, version_key):
        logger.info(f"{version_key} run already exists : skipping")
        return None

    spec = MODEL_REGISTRY[version_key]
    metrics = spec["metrics"]

    with mlflow.start_run(experiment_id=experiment_id, run_name=f"FraudOps-{version_key}") as run:
        run_id = run.info.run_id
        logger.info(f"{version_key} run started : {run_id}")

        mlflow.set_tags(spec["tags"])
        mlflow.log_params(spec["params"])
        mlflow.log_metrics(metrics)

        # Derived metrics
        fraud_caught = metrics.get("fraud_caught", 0)
        fraud_total = metrics.get("fraud_total", 1)
        recall = metrics.get("recall", 0.0)
        fpr = metrics.get("fpr", 1.0)

        mlflow.log_metric("fraud_catch_rate", round((fraud_caught / fraud_total), 5))

        if fpr > 0:
            mlflow.log_metric("recall_fpr_ratio", round((recall / fpr), 5))

        for artifact_key, artifact_path in spec.get("artifacts", {}).items():
            subdir = "model" if artifact_key == "model" else artifact_key
            _log_artifact_safe(Path(artifact_path), artifact_subdir=subdir)

        logger.info(
            f"{version_key} logged | "
            f"pr_auc = {metrics.get('pr_auc', 0):.5f} | "
            f"recall = {metrics.get('recall', 0):.5f} | "
            f"fpr = {metrics.get('fpr', 0):.5f} | "
            f"status = {spec['tags'].get('status')}"
        )

    return run_id


def log_all_versions(force: bool = False) -> dict:
    # Logs all versions that don't exist; force overrides all existing versions

    mlflow.set_tracking_uri(TRACKING_URI)
    logger.info(f"MLflow tracking URI : {TRACKING_URI}")

    experiment_id = _get_or_create_experiment(EXPERIMENT_NAME)
    results = {}

    for version_key in MODEL_REGISTRY:
        if force and _run_already_exists(experiment_id, version_key):
            # Deletes existing runs before re-logging
            existing = mlflow.search_runs(
                experiment_ids=[experiment_id],
                filter_string=f"tags.model_version = '{version_key}'",
            )

            for run_id in existing["run_id"].tolist():
                mlflow.delete_run(run_id)
                logger.info(f"Deleted {version_key} existing run {run_id} (force = True)")

        try:
            run_id = log_model_version(version_key, experiment_id)
            results[version_key] = run_id
        except Exception as e:
            logger.error(f"{version_key} Failed : {e}")
            results[version_key] = None

    logged = [k for k, v in results.items() if v is not None]
    skipped = [k for k, v in results.items() if v is None]
    logger.info(f"Done | Logged : {logged} | Skipped : {skipped}")

    return results


if __name__ == "__main__":
    log_all_versions()