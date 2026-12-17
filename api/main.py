import os
import yaml
import logging
import joblib
from pathlib import Path
from dotenv import load_dotenv

from fastapi import FastAPI, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from api.routes import predict, alerts, metrics, monitoring
from api.dependencies import verify_api_key

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

load_dotenv()
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Setting up logger
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%d-%m-%Y %H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_DIR / "api.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# Loading config and paths
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

ARTIFACTS_PATH = PROJECT_ROOT / config["artifacts"]["model_dir"]
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "https://localhost:8501").split(",")

limiter = Limiter(key_func=get_remote_address)

def _load_artifact(path : Path, label : str):
    # Loads pkl files; skips and returns None if it is missing

    if not path.exists():
        logger.warning(f"Artifact not found - skipping | {path.name} | label : {label}")
        return None
    
    artifact = joblib.load(path)
    logger.info(f"Loaded | {path.name} | label : {label}")
    return artifact


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Loading all artifacts once (at start), storing in app.state

    logger.info("Loading model artifacts ...")

    app.state.mcc_freq = joblib.load(ARTIFACTS_PATH / "mcc_encoding.pkl")
    app.state.cold_start = joblib.load(ARTIFACTS_PATH / "cold_start_fill_values.pkl")
    app.state.config = config
    app.state.feature_cols = config["feature_cols"]

    # Config-driven version registry
    model_version = config["model"]["versions"]
    app.state.models = {}

    for version, spec in model_version.items():
        artifact_path = PROJECT_ROOT / config["artifacts"][spec["artifact_key"]]
        model = _load_artifact(artifact_path, version)

        if model is None:
            continue   # versions with missing pkl are not added

        app.state.models[version] = {
            "model" : model,
            "threshold" : config["model"][spec["threshold_key"]],
            "artifact_path" : str(artifact_path),
            "risk_thresholds" : config["risk"][spec["risk_key"]]
        }

    active = config["model"]["active_version"]

    if active not in app.state.models:
        raise RuntimeError(
            f"Active version '{active}' artifact is missing, cannot start API without it | "
            f"Loaded versions : {list(app.state.models.keys())}"
        )

    app.state.active_version = active
    app.state.previous_version = None

    app.state.model = app.state.models[active]["model"]
    app.state.threshold = app.state.models[active]["threshold"]

    logger.info(f"Models loaded : {list(app.state.models.keys())}")
    logger.info(f"Active Version : {app.state.active_version}")
    logger.info(f"Threshold : {app.state.threshold}")
    logger.info(f"Feature Columns : {len(app.state.feature_cols)}")

    # Shutdown
    yield
    logger.info("Shutting down FastAPI")


app = FastAPI(
    title="Fraud Detection API",
    description="Real-time fraud detection and risk scoring",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"]
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.include_router(predict.router, dependencies=[Depends(verify_api_key)])
app.include_router(alerts.router, dependencies=[Depends(verify_api_key)])
app.include_router(metrics.router, dependencies=[Depends(verify_api_key)])
app.include_router(monitoring.router, dependencies=[Depends(verify_api_key)])


@app.get("/health")
def health():
    # Checking endpoint health
    return {"status" : "ok"}