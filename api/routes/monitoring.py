import logging
import json
from slowapi import Limiter
from slowapi.util import get_remote_address
from fastapi import APIRouter, Request, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse

from src.database.db import get_audit_logs, get_predictions_by_version
from src.monitoring.logger import log_model_promoted, log_model_rolled_back, log_model_switch_failed
from src.monitoring.drift_detection import run_drift_detection

from api.schemas import (
    PromoteRequest,
    RollbackRequest,
    VersionStatusResponse,
    PromoteResponse,
    DriftResponse
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/monitoring", tags=["monitoring"])
limiter = Limiter(key_func=get_remote_address)


# Helper functions
def _swap_active_version(
        app_state,
        target_version : str,
        triggered_by : str,
        is_rollback : bool = False
) -> None:
    # Loads target version model into app.state and updates active_version
    # Called by promote and rollback (when is_rollback = True)

    if target_version not in app_state.models:
        raise ValueError(f"Version '{target_version}' not loaded in app.state.models")

    previous_version = app_state.active_version
    spec = app_state.models[target_version]

    # Swapping active model artifacts in app.state
    app_state.model = spec["model"]
    app_state.threshold = spec["threshold"]
    app_state.previous_version = previous_version
    app_state.active_version = target_version

    artifact_path = spec["artifact_path"]

    if is_rollback:
        log_model_rolled_back(
            from_version= previous_version,
            to_version= target_version,
            artifact_path= str(artifact_path),
            triggered_by= triggered_by
        )

    else:
        log_model_promoted(
            from_version= previous_version,
            to_version= target_version,
            artifact_path= str(artifact_path),
            triggered_by= triggered_by
        )


    logger.info(
        f"Model swapped | "
        f"{'rollback' if is_rollback else 'promote'} | "
        f"{previous_version} -> {target_version} | "
        f"triggered_by : {triggered_by}"
    )


# Endpoints

@router.get("/status", response_model=VersionStatusResponse)
def get_status(request : Request):
    # Returns active model version, previous version, and all available versions

    return VersionStatusResponse(
        active_version= request.app.state.active_version,
        previous_version= getattr(request.app.state, "previous_version", None),
        available_versions= list(request.app.state.models.keys())
    )


@router.post("/promote", response_model=PromoteResponse)
@limiter.limit("5/minute")
async def promote_model(body : PromoteRequest, request : Request):
    # Promotes a model version to active production with human decision

    target_version = body.version
    triggered_by = body.triggered_by
    current_version = request.app.state.active_version

    if target_version == current_version:
        return PromoteResponse(
            success= False,
            active_version= current_version,
            previous_version= getattr(request.app.state, "previous_version", None),
            message= f"{target_version} is already the active version"
        )

    if target_version not in request.app.state.models:
        log_model_switch_failed(
            requested_version= target_version,
            current_version= current_version,
            reason= f"Version '{target_version}' not found in loaded models"
        )

        raise HTTPException(
            status_code= 404,
            detail= f"Version '{target_version}' not available | "
                    f"Available : {list(request.app.state.models.keys())}"
        )

    try:
        _swap_active_version(
            app_state= request.app.state,
            target_version= target_version,
            triggered_by= triggered_by,
            is_rollback= False
        )

        return PromoteResponse(
            success= True,
            active_version= request.app.state.active_version,
            previous_version= request.app.state.previous_version,
            message= f"Promoted {current_version} -> {target_version}"
        )

    except Exception as e:
        log_model_switch_failed(
            requested_version= target_version,
            current_version= current_version,
            reason= str(e)
        )

        logger.info(f"Promotion failed | {current_version} -> {target_version} | {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/rollback", response_model=PromoteResponse)
@limiter.limit("5/minute")
async def rollback_model(body : RollbackRequest, request : Request):
    # Rollbacks to previous active version

    current_version = request.app.state.active_version
    previous_version = getattr(request.app.state, "previous_version", None)

    if previous_version is None:
        log_model_switch_failed(
            requested_version= "previous",
            current_version= current_version,
            reason= f"No previous version found | No promotion has occured yet"
        )

        raise HTTPException(
            status_code= 400,
            detail= f"No previous version to roll back to"
        )

    if previous_version not in request.app.state.models:
        log_model_switch_failed(
            requested_version= previous_version,
            current_version= current_version,
            reason= f"Previous version '{previous_version}' not found in loaded models"
        )

        raise HTTPException(
            status_code= 404,
            detail= f"Previous version '{previous_version}' not available"
        )

    try:
        _swap_active_version(
            app_state= request.app.state,
            target_version= previous_version,
            triggered_by= body.triggered_by,
            is_rollback= True
        )

        return PromoteResponse(
            success= True,
            active_version= request.app.state.active_version,
            previous_version= request.app.state.previous_version,
            message= f"Rolled back {current_version} -> {previous_version}"
        )

    except Exception as e:
        log_model_switch_failed(
            requested_version= previous_version,
            current_version= current_version,
            reason= str(e)
        )

        logger.info(f"Rollback failed | {current_version} -> {previous_version} | {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/drift", response_model=DriftResponse)
def get_drift(request : Request):
    # Returns cached results of the latest drift detection from audit_logs

    logs = get_audit_logs(limit=50)
    drift_logs = [l for l in logs if l["event_type"] == "drift_detected"]

    if not drift_logs:
        # Drift detection event not present
        report_logs = [l for l in logs if l["event_type"] == "drift_report_generated"]

        if not report_logs:
            # No drift detection run has occured

            return DriftResponse(
                drift_detected=False,
                drift_share=None,
                n_drifted=None,
                n_features=None,
                drifted_features=None,
                reference_period=None,
                current_period=None,
                detected_at=None
            )

        # Drift detection is performed but drift is not detected yet (drift_share < 0.20)
        latest = report_logs[0]
        details = json.loads(latest["details"])

        return DriftResponse(
            drift_detected= False,
            drift_share= details.get("drift_share"),
            n_drifted= details.get("n_drifted"),
            n_features= details.get("n_features"),
            drifted_features= details.get("drifted_features"),
            reference_period= details.get("reference_period"),
            current_period= details.get("current_period"),
            detected_at= details.get("detected_at")
        )

    # Drift detected (drift_share >= 0.20)
    latest = drift_logs[0]
    details = json.loads(latest["details"])

    return DriftResponse(
        drift_detected= True,
        drift_share= details.get("drift_share"),
        n_drifted= details.get("n_drifted"),
        n_features= details.get("n_features"),
        drifted_features= details.get("drifted_features"),
        reference_period= details.get("reference_period"),
        current_period= details.get("current_period"),
        detected_at= details.get("detected_at")
    )


@router.post("/drift/run")
@limiter.limit("5/minute")
async def trigger_drift_run(request: Request, background_tasks : BackgroundTasks):
    # Triggers a new drift detection run as background task
    # Writes results to audit_logs and HTML report

    def _run():
        try:
            logger.info("Background drift detection started")
            run_drift_detection()
            logger.info("Background drift detection completed")
        except Exception as e:
            logger.error(f"Background drift detection failed : {e}")

    background_tasks.add_task(_run)

    return JSONResponse(
        status_code=200,
        content={
            "status" : "accepted",
            "message" : "Drift detection started in background. Check /monitoring/drift for results."
        }
    )


@router.get("/predictions-by-version")
def predictions_by_version():
    # Returns live prediction stats grouped by model version

    return get_predictions_by_version()


@router.get("/audit-logs")
def audit_logs(limit : int = 50):
    # Returns recent model lifecycle and drift audit events
    # Filtered to model_promoted, model_rolled_back, model_switch_failed, and drift_detected

    return get_audit_logs(limit=limit)