from pydantic import BaseModel, Field, field_validator
from datetime import datetime
from typing import Optional, Literal
from enum import Enum
import yaml
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Loading paths and config
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

V1_TEST_START = config["splits"]["v1_test_start"]
V2_TEST_END = config["splits"]["v2_test_end"]

class RiskTier(str, Enum):
    minimal = "minimal"
    low = "low"
    medium = "medium"
    high = "high"
    critical = "critical"

class TransactionInput(BaseModel):
    # Input schema for POST /predict
    # Raw transaction fields

    transaction_id : str = Field(..., min_length=1, max_length=100)
    user_id : int = Field(..., ge=0, le=1999, description="IBM dataset users range from 0 to 1999")
    card : int = Field(..., ge=0, le=8, description="Each user has upto 9 cards numbered from 0 to 8")
    timestamp : datetime
    amount : float = Field(..., ge=-50000.0, le=1000000.0, description="Negative for refund transactions")
    use_chip : Literal["swipe", "chip", "online"]
    merchant_name : int = Field(..., ge=0, description="Numeric merchant identifier from IBM dataset")
    merchant_city : str = Field(..., min_length=1, max_length=100)
    merchant_state : str = Field(..., min_length=1, max_length=100)
    mcc : int = Field(..., ge=1000, le=9999, description="4-digit merchant category code")
    errors : Optional[str] = Field(default="None", max_length=200)

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, value: datetime) -> datetime:
        if not V1_TEST_START <= value.year <= V2_TEST_END:
            raise ValueError(f"Timestamp year must be between {V1_TEST_START} and {V2_TEST_END}")
        return value


class PredictionOutput(BaseModel):
    # Output schema for POST /predict
    # Prediction results, scoring and SHAP (if risk = high / critical)

    transaction_id : str
    fraud_probability : float
    risk_tier : RiskTier
    expected_exposure : float
    is_alert : bool
    inference_latency : float
    shap_explainability : Optional[dict] = None
    model_version : str


class AlertRecord(BaseModel):
    # One alert record for GET /alets
    # Joined predictions and transactions tables

    transaction_id : str
    predicted_at : datetime
    model_version : str
    fraud_probability : float
    risk_tier : RiskTier
    expected_exposure : float
    
    user_id : Optional[int] = None
    card : Optional[int] = None
    amount : Optional[float] = None
    merchant_city : Optional[str] = None
    merchant_state : Optional[str] = None
    use_chip : Optional[str] = None
    txn_timestamp : Optional[datetime] = None


class AlertOutput(BaseModel):
    # Output schema for GET /alerts

    alerts : list[AlertRecord]
    total : int


class MetricsOutput(BaseModel):
    # Output schema for GET /metrics

    total_predictions : int
    total_alerts : int
    alert_rate : float
    avg_fraud_prob : float
    avg_exposure : float
    avg_latency_ms : float
    risk_tiers : dict
    alert_over_time : list[dict]


class PromoteRequest(BaseModel):
    # Request schema for POST /monitoring/promote

    version : str = Field(..., min_length=1, max_length=10, pattern=r"^v\d+$", description="Must match version pattern v1, v2, etc")
    triggered_by : str = Field(..., min_length=1, max_length=100)


class RollbackRequest(BaseModel):
    # Request schema for POST /monitoring/rollback

    triggered_by : str = Field(..., min_length=1, max_length=100)


class VersionStatusResponse(BaseModel):
    # Response for GET /monitoring/status

    active_version : str
    previous_version : Optional[str]
    available_versions : list[str]


class PromoteResponse(BaseModel):
    # Response for POST /monitoring/promote and /rollback

    success : bool
    active_version : str
    previous_version : Optional[str]
    message : str


class DriftResponse(BaseModel):
    # Response for GET /monitoring/drift

    drift_detected : bool
    drift_share : Optional[float]
    n_drifted : Optional[int]
    n_features : Optional[int]
    drifted_features : Optional[list[str]]
    reference_period : Optional[str]
    current_period : Optional[str]
    detected_at : Optional[str]