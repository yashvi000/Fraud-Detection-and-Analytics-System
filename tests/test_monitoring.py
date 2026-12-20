import pytest
import json
from unittest.mock import patch, MagicMock

class TestMonitoringStatus:

    def test_returns_200(self, mock_app):

        response = mock_app.get("/monitoring/status")
        assert response.status_code == 200


    def test_response_has_all_fields(self, mock_app):
        # should have active_version, previous_version, available_versions

        data = mock_app.get("/monitoring/status").json()
        assert "active_version" in data
        assert "previous_version" in data
        assert "available_versions" in data


    def test_first_active_version_is_v1(self, mock_app):
        # Before any promotions, 1st active version should be v1

        data = mock_app.get("/monitoring/status").json()
        assert data["active_version"] == "v1"


    def test_previous_version_is_none_before_any_promotion(self, mock_app):

        data = mock_app.get("/monitoring/status").json()
        assert data["previous_version"] is None


    def test_available_versions_has_all_five(self, mock_app):
        # should have a list of v1, v2, v3, v4, and v5

        data = mock_app.get("/monitoring/status").json()
        assert isinstance(data["available_versions"], list)
        assert sorted(data["available_versions"]) == ["v1", "v2", "v3", "v4", "v5"]


class TestMonitoringPromote:

    def test_promote_v2_returns_200(self, mock_app):

        with patch("api.routes.monitoring.log_model_promoted"):
            response = mock_app.post(
                "/monitoring/promote",
                json={"version": "v2", "triggered_by": "test_user"}
            )
        assert response.status_code == 200


    def test_promote_v2_success_is_True(self, mock_app):
        
        with patch("api.routes.monitoring.log_model_promoted"):
            data = mock_app.post(
                "/monitoring/promote",
                json={"version": "v2", "triggered_by": "test_user"}
            ).json()
        assert data["success"] is True


    def test_promote_v2_active_version_is_updated(self, mock_app):

        with patch("api.routes.monitoring.log_model_promoted"):
            data = mock_app.post(
                "/monitoring/promote",
                json={"version": "v2", "triggered_by": "test_user"}
            ).json()
        assert data["active_version"] == "v2"


    def test_promote_v2_previous_version_is_set(self, mock_app):
    
        with patch("api.routes.monitoring.log_model_promoted"):
            data = mock_app.post(
                "/monitoring/promote",
                json={"version": "v2", "triggered_by": "test_user"}
            ).json()
        assert data["previous_version"] == "v1"


    def test_promote_v2_message_contains_both_versions(self, mock_app):
    
        with patch("api.routes.monitoring.log_model_promoted"):
            data = mock_app.post(
                "/monitoring/promote",
                json={"version": "v2", "triggered_by": "test_user"}
            ).json()

        assert "v1" in data["message"]
        assert "v2" in data["message"]


    def test_promote_calls_log_model_promoted_once(self, mock_app):
    
        with patch("api.routes.monitoring.log_model_promoted") as mock_log:
            mock_app.post(
                "/monitoring/promote",
                json={"version": "v2", "triggered_by": "test_user"}
            )
            mock_log.assert_called_once()


    def test_promote_triggered_by_is_passed_to_logger(self, mock_app):
        
        with patch("api.routes.monitoring.log_model_promoted") as mock_log:
            mock_app.post(
                "/monitoring/promote",
                json={"version": "v2", "triggered_by": "alice"}
            )
            assert mock_log.call_args.kwargs["triggered_by"] == "alice"


    def test_promote_already_active_returns_success_false(self, mock_app):
        # When the model to be promoted is already active -> no swap -> success = False
    
        with patch("api.routes.monitoring.log_model_promoted"):
            data = mock_app.post(
                "/monitoring/promote",
                json={"version": "v1", "triggered_by": "test_user"}
            ).json()
        assert data["success"] is False


    def test_promote_unknown_version_404(self, mock_app):
        # When the model to be promoted is already active -> no swap -> success = False
    
        with patch("api.routes.monitoring.log_model_switch_failed"):
            response = mock_app.post(
                "/monitoring/promote",
                json={"version": "v13", "triggered_by": "test_user"}
            )
        assert response.status_code == 404


    def test_promote_unknown_version_calls_switch_failed(self, mock_app):
        
        with patch("api.routes.monitoring.log_model_switch_failed") as mock_log:
            mock_app.post(
                "/monitoring/promote",
                json={"version": "v13", "triggered_by": "test_user"}
            )
            mock_log.assert_called_once()


    def test_promote_missing_version_field_returns_422(self, mock_app):
    
        response = mock_app.post(
            "/monitoring/promote",
            json={"triggered_by": "test_user"}
        )
        assert response.status_code == 422


    def test_promote_missing_triggered_by_field_returns_422(self, mock_app):
        
        response = mock_app.post(
            "/monitoring/promote",
            json={"version": "v2"}
        )
        assert response.status_code == 422


    def test_promote_invalid_version_pattern_returns_422(self, mock_app):
        # version should follow pattern like v1, v2, etc i.e. r"^v\d+$""
            
        response = mock_app.post(
            "/monitoring/promote",
            json={"version": "bad", "triggered_by": "test_user"}
        )
        assert response.status_code == 422


    def test_status_updated_after_promote(self, mock_app):
            
        with patch("api.routes.monitoring.log_model_promoted"):
            mock_app.post(
                "/monitoring/promote",
                json={"version": "v2", "triggered_by": "test_user"}
            )

        data = mock_app.get("/monitoring/status").json()
        assert data["active_version"] == "v2"
        assert data["previous_version"] == "v1"


class TestMonitoringRollback:

    def test_rollback_without_previous_version_returns_400(self, mock_app):
        # if previous version is None, rollback is not possible

        with patch("api.routes.monitoring.log_model_switch_failed"):
            response = mock_app.post(
                "/monitoring/rollback",
                json={"triggered_by": "test_user"}
            )
        assert response.status_code == 400


    def test_rollback_without_previous_calls_switch_failed(self, mock_app):

        with patch("api.routes.monitoring.log_model_switch_failed") as mock_log:
            mock_app.post(
                "/monitoring/rollback",
                json={"triggered_by": "test_user"}
            )
            mock_log.assert_called_once()


    def test_rollback_after_promote_returns_200(self, mock_app):
    
        with patch("api.routes.monitoring.log_model_promoted"):
            mock_app.post(
                "/monitoring/promote",
                json={"version": "v2","triggered_by": "test_user"}
            )
    
        with patch("api.routes.monitoring.log_model_rolled_back"):
            response = mock_app.post(
                "/monitoring/rollback",
                json={"triggered_by": "test_user"}
            )
        assert response.status_code == 200


    def test_rollback_success_is_true(self, mock_app):
    
        with patch("api.routes.monitoring.log_model_promoted"):
            mock_app.post(
                "/monitoring/promote",
                json={"version": "v2","triggered_by": "test_user"}
            )
    
        with patch("api.routes.monitoring.log_model_rolled_back"):
            data = mock_app.post(
                "/monitoring/rollback",
                json={"triggered_by": "test_user"}
            ).json()
        assert data["success"] is True


    def test_rollback_restores_v1(self, mock_app):
    
        with patch("api.routes.monitoring.log_model_promoted"):
            mock_app.post(
                "/monitoring/promote",
                json={"version": "v2","triggered_by": "test_user"}
            )
    
        with patch("api.routes.monitoring.log_model_rolled_back"):
            data = mock_app.post(
                "/monitoring/rollback",
                json={"triggered_by": "test_user"}
            ).json()
        assert data["active_version"] == "v1"


    def test_rollback_message_has_both_versions(self, mock_app):
    
        with patch("api.routes.monitoring.log_model_promoted"):
            mock_app.post(
                "/monitoring/promote",
                json={"version": "v2","triggered_by": "test_user"}
            )
    
        with patch("api.routes.monitoring.log_model_rolled_back"):
            data = mock_app.post(
                "/monitoring/rollback",
                json={"triggered_by": "test_user"}
            ).json()

        assert "v1" in data["message"]
        assert "v2" in data["message"]


    def test_rollback_calls_log_rolled_back_once(self, mock_app):
    
        with patch("api.routes.monitoring.log_model_promoted"):
            mock_app.post(
                "/monitoring/promote",
                json={"version": "v2","triggered_by": "test_user"}
            )
    
        with patch("api.routes.monitoring.log_model_rolled_back") as mock_log:
            mock_app.post(
                "/monitoring/rollback",
                json={"triggered_by": "test_user"}
            )
            mock_log.assert_called_once()


    def test_rollback_triggered_by_is_passed_to_logger(self, mock_app):
    
        with patch("api.routes.monitoring.log_model_promoted"):
            mock_app.post(
                "/monitoring/promote",
                json={"version": "v2","triggered_by": "test_user"}
            )
    
        with patch("api.routes.monitoring.log_model_rolled_back") as mock_log:
            mock_app.post(
                "/monitoring/rollback",
                json={"triggered_by": "bob"}
            )
            assert mock_log.call_args.kwargs["triggered_by"] == "bob"


    def test_status_updated_after_rollback(self, mock_app):
    
        with patch("api.routes.monitoring.log_model_promoted"):
            mock_app.post(
                "/monitoring/promote",
                json={"version": "v2","triggered_by": "test_user"}
            )
    
        with patch("api.routes.monitoring.log_model_rolled_back"):
            mock_app.post(
                "/monitoring/rollback",
                json={"triggered_by": "test_user"}
            )

        data = mock_app.get("/monitoring/status").json()
        assert data["active_version"] == "v1"


class TestMonitoringDrift:
    
    def test_no_logs_return_200(self, mock_app):

        with patch("api.routes.monitoring.get_audit_logs", return_value=[]):
            response = mock_app.get("/monitoring/drift")
        assert response.status_code == 200


    def test_no_logs_drift_detected_is_false(self, mock_app):

        with patch("api.routes.monitoring.get_audit_logs", return_value=[]):
            data = mock_app.get("/monitoring/drift").json()
        assert data["drift_detected"] is False


    def test_no_all_fields_are_none(self, mock_app):

        with patch("api.routes.monitoring.get_audit_logs", return_value=[]):
            data = mock_app.get("/monitoring/drift").json()

        assert data["drift_share"] is None
        assert data["n_drifted"] is None
        assert data["n_features"] is None
        assert data["drifted_features"] is None


    def test_report_with_no_drift_returns_false(self, mock_app):
        # if drift report is generated but drift is not detected, then it should return false

        details = json.dumps({
            "drift_share": 0.10, "n_drifted": 4, "n_features": 38,
            "drifted_features": ["amount"], "reference_period": "1991-2010",
            "current_period": "2015-2017", "detected_at": "2026-01-01T00:00:00"
        })

        mock_logs = [{"event_type": "drift_report_generated", "details": details}]

        with patch("api.routes.monitoring.get_audit_logs", return_value=mock_logs):
            data = mock_app.get("/monitoring/drift").json()
        assert data["drift_detected"] is False


    def test_report_with_drift_detected_is_false(self, mock_app):

        details = json.dumps({
            "drift_share": 0.10, "n_drifted": 4, "n_features": 38,
            "drifted_features": ["amount"], "reference_period": "1991-2010",
            "current_period": "2015-2017", "detected_at": "2026-01-01T00:00:00"
        })

        mock_logs = [{"event_type": "drift_report_generated", "details": details}]

        with patch("api.routes.monitoring.get_audit_logs", return_value=mock_logs):
            data = mock_app.get("/monitoring/drift").json()

        assert data["drift_share"] == 0.10
        assert data["n_drifted"] == 4


    def test_drift_detected_is_true_when_event_is_present(self, mock_app):

        details = json.dumps({
            "drift_share": 0.42, "n_drifted": 16, "n_features": 38,
            "drifted_features": ["amount", "card_txn_count_60min"], 
            "reference_period": "1991-2010", "current_period": "2015-2017", 
            "detected_at": "2026-06-01T00:00:00"
        })

        mock_logs = [{"event_type": "drift_detected", "details": details}]

        with patch("api.routes.monitoring.get_audit_logs", return_value=mock_logs):
            data = mock_app.get("/monitoring/drift").json()
        assert data["drift_detected"] is True


    def test_drift_detected_returns_correct_share(self, mock_app):

        details = json.dumps({
            "drift_share": 0.42, "n_drifted": 16, "n_features": 38,
            "drifted_features": ["amount", "card_txn_count_60min"], 
            "reference_period": "1991-2010", "current_period": "2015-2017", 
            "detected_at": "2026-06-01T00:00:00"
        })

        mock_logs = [{"event_type": "drift_detected", "details": details}]

        with patch("api.routes.monitoring.get_audit_logs", return_value=mock_logs):
            data = mock_app.get("/monitoring/drift").json()

        assert data["drift_share"] == 0.42
        assert data["n_drifted"] == 16
        assert "amount" in data["drifted_features"]


    def test_drift_detected_uses_first_log(self, mock_app):

        details_new = json.dumps({
            "drift_share": 0.55, "n_drifted": 21, "n_features": 38,
            "drifted_features": [], "reference_period": "1991-2010", 
            "current_period": "2015-2017", "detected_at": "2026-12-01T00:00:00"
        })

        details_old = json.dumps({
            "drift_share": 0.30, "n_drifted": 11, "n_features": 38,
            "drifted_features": [], "reference_period": "1991-2010", 
            "current_period": "2015-2017", "detected_at": "2026-01-01T00:00:00"
        })

        mock_logs = [
            {"event_type": "drift_detected", "details": details_new},
            {"event_type": "drift_detected", "details": details_old}
        ]

        with patch("api.routes.monitoring.get_audit_logs", return_value=mock_logs):
            data = mock_app.get("/monitoring/drift").json()
        assert data["drift_share"] == 0.55
        

    def test_drift_detected_event_has_more_priority_over_report(self, mock_app):

        details_detected = json.dumps({
            "drift_share": 0.42, "n_drifted": 16, "n_features": 38,
            "drifted_features": [], "reference_period": "1991-2010", 
            "current_period": "2015-2017", "detected_at": "2026-06-01T00:00:00"
        })

        details_report = json.dumps({
            "drift_share": 0.10, "n_drifted": 4, "n_features": 38,
            "drifted_features": [], "reference_period": "1991-2010", 
            "current_period": "2013-2014", "detected_at": "2025-01-01T00:00:00"
        })

        mock_logs = [
            {"event_type": "drift_detected", "details": details_detected},
            {"event_type": "drift_report_generated", "details": details_report}
        ]

        with patch("api.routes.monitoring.get_audit_logs", return_value=mock_logs):
            data = mock_app.get("/monitoring/drift").json()

        assert data["drift_detected"] is True
        assert data["drift_share"] == 0.42


class TestMonitoringDriftRun:

    def test_returns_200(self, mock_app):

        with patch("api.routes.monitoring.run_drift_detection"):
            response = mock_app.post("/monitoring/drift/run")
        assert response.status_code == 200


    def test_status_is_accepted(self, mock_app):

        with patch("api.routes.monitoring.run_drift_detection"):
            data = mock_app.post("/monitoring/drift/run").json()
        assert data["status"] == "accepted"


    def test_message_field_is_present(self, mock_app):

        with patch("api.routes.monitoring.run_drift_detection"):
            data = mock_app.post("/monitoring/drift/run").json()
        assert "message" in data
        assert len(data["message"]) > 0


class TestPredictionsByVersion:

    def test_returns_200(self, mock_app):

        with patch("api.routes.monitoring.get_predictions_by_version", return_value=[]):
            response = mock_app.get("/monitoring/predictions-by-version")
        assert response.status_code == 200


    def test_empty_table_returns_empty_list(self, mock_app):

        with patch("api.routes.monitoring.get_predictions_by_version", return_value=[]):
            data = mock_app.get("/monitoring/predictions-by-version").json()
        assert data == []


    def test_returns_list(self, mock_app):

        mock_rows = [{
            "model_version": "v1", "count": 150, "avg_fraud_prob": 0.04, "alert_rate": 0.06
        }]

        with patch("api.routes.monitoring.get_predictions_by_version", return_value=mock_rows):
            data = mock_app.get("/monitoring/predictions-by-version").json()
        assert isinstance(data, list )


    def test_row_has_model_version_and_count(self, mock_app):

        mock_rows = [{
            "model_version": "v1", "count": 150, "avg_fraud_prob": 0.04, "alert_rate": 0.06
        }]

        with patch("api.routes.monitoring.get_predictions_by_version", return_value=mock_rows):
            data = mock_app.get("/monitoring/predictions-by-version").json()
        
        assert data[0]["model_version"] == "v1"
        assert data[0]["count"] == 150


    def test_multiple_versions_returned(self, mock_app):
    
        mock_rows = [
            {"model_version": "v1", "count": 150, "avg_fraud_prob": 0.04, "alert_rate": 0.06},
            {"model_version": "v2", "count": 50, "avg_fraud_prob": 0.06, "alert_rate": 0.08},
            ]

        with patch("api.routes.monitoring.get_predictions_by_version", return_value=mock_rows):
            data = mock_app.get("/monitoring/predictions-by-version").json()
        
        assert len(data) == 2
        versions = [r["model_version"] for r in data]
        assert "v1" in versions
        assert "v2" in versions


class TestAuditLogs:

    def test_returns_200(self, mock_app):

        with patch("api.routes.monitoring.get_audit_logs", return_value= []):
            response = mock_app.get("/monitoring/audit-logs")
        assert response.status_code == 200


    def test_empty_logs_return_empty_list(self, mock_app):

        with patch("api.routes.monitoring.get_audit_logs", return_value=[]):
            data = mock_app.get("/monitoring/audit-logs").json()
        assert data == []


    def test_default_limit_is_50(self, mock_app):

        with patch("api.routes.monitoring.get_audit_logs", return_value=[]) as mock_fn:
            mock_app.get("/monitoring/audit-logs")
            mock_fn.assert_called_once_with(limit=50)


    def test_custom_limit_is_passed(self, mock_app):

        with patch("api.routes.monitoring.get_audit_logs", return_value=[]) as mock_fn:
            mock_app.get("/monitoring/audit-logs?limit=10")
            mock_fn.assert_called_once_with(limit=10)


    def test_return_list(self, mock_app):

        with patch("api.routes.monitoring.get_audit_logs", return_value=[]):
            data = mock_app.get("/monitoring/audit-logs").json()
        assert isinstance(data, list)


    def test_row_returns_all_five_event_types(self, mock_app):

        event_types = [
            "model_promoted",
            "model_rolled_back",
            "model_switch_failed",
            "drift_detected",
            "drift_report_generated"
        ]

        mock_rows = [
            {"event_type": x, "details": "{'details'}", "created_at": "2026-01-01T00:00:00"}
            for x in event_types
        ]

        with patch("api.routes.monitoring.get_audit_logs", return_value=mock_rows):
            data = mock_app.get("/monitoring/audit-logs").json()
        assert "event_type" in data[0]

        returned = [r["event_type"] for r in data]
        for x in event_types:
            assert x in returned