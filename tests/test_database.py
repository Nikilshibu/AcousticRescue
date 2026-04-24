"""
Tests for database.py
"""
import pytest
import sys
import os
import time

# ── 1. ROBUST PATH INJECTION ──────────────────────────────────────────────
# We calculate the root directory to ensure 'src' is always importable
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

try:
    from src.data.database import AcousticRescueDB
except ImportError:
    # Fallback if running from a different context
    from data.database import AcousticRescueDB

# ── 2. FIXTURES (The "Glue" for your tests) ───────────────────────────────

@pytest.fixture
def temp_db():
    """
    Creates a temporary in-memory database for each test.
    Using ':memory:' prevents Windows from looking for physical paths,
    which fixes [WinError 3].
    """
    # Initialize with the special memory string
    db = AcousticRescueDB(db_path=":memory:")
    yield db
    # SQLite memory DBs are wiped automatically when the connection closes

@pytest.fixture
def session_with_detection(temp_db):
    """Sets up a database with a pre-existing session and detection."""
    session_id = temp_db.create_session(device_id="test-device")
    detection_id = temp_db.save_detection(
        session_id=session_id,
        detected_class="human",
        confidence=0.94,
        alert_level="CRITICAL",
        formants=[500, 1500, 2500],
        evidence=["rhythmic pattern"],
        component_scores={"neural": 0.95, "physics": 0.92},
        whisper_transcript="help"
    )
    return {
        "db": temp_db,
        "session_id": session_id,
        "detection_id": detection_id
    }

@pytest.fixture
def human_pipeline_result():
    return {
        "neural_classification": {"predicted_class": "human", "confidence": 0.95},
        "detections": {"human_count": 1, "snr_db": 15.0}
    }

@pytest.fixture
def human_fusion_result():
    return {
        "final_class": "human",
        "final_confidence": 0.94,
        "alert_level": "CRITICAL"
    }

# ── 3. TEST CLASSES ──────────────────────────────────────────────────────

class TestSessionOperations:

    def test_create_session_returns_string(self, temp_db):
        session_id = temp_db.create_session(device_id="device-001")
        assert isinstance(session_id, str)
        assert len(session_id) == 36   # UUID format

    def test_create_session_with_location(self, temp_db):
        session_id = temp_db.create_session(
            device_id="device-001",
            location_lat=12.9716,
            location_lng=77.5946
        )
        session = temp_db.get_session(session_id)
        assert session["location_lat"] == pytest.approx(12.9716)
        assert session["location_lng"] == pytest.approx(77.5946)

    def test_get_session_returns_dict(self, temp_db):
        session_id = temp_db.create_session(device_id="device-001")
        session    = temp_db.get_session(session_id)
        assert isinstance(session, dict)
        assert session["session_id"] == session_id

    def test_get_session_none_for_missing(self, temp_db):
        result = temp_db.get_session("nonexistent-id")
        assert result is None

    def test_end_session(self, temp_db):
        session_id = temp_db.create_session(device_id="device-001")
        result     = temp_db.end_session(session_id)
        assert result is True
        session = temp_db.get_session(session_id)
        assert session["end_time"] is not None

    def test_end_nonexistent_session_returns_false(self, temp_db):
        result = temp_db.end_session("nonexistent-id")
        assert result is False

    def test_get_all_sessions(self, temp_db):
        temp_db.create_session(device_id="device-001")
        temp_db.create_session(device_id="device-001")
        sessions = temp_db.get_all_sessions()
        assert len(sessions) >= 2

    def test_get_sessions_filtered_by_device(self, temp_db):
        temp_db.create_session(device_id="device-001")
        temp_db.create_session(device_id="device-002")
        sessions = temp_db.get_all_sessions(device_id="device-001")
        assert all(s["device_id"] == "device-001" for s in sessions)


class TestDetectionOperations:

    def test_save_detection_returns_string(self, temp_db):
        session_id   = temp_db.create_session(device_id="device-001")
        detection_id = temp_db.save_detection(
            session_id     = session_id,
            detected_class = "human",
            confidence     = 0.94,
            alert_level    = "CRITICAL"
        )
        assert isinstance(detection_id, str)
        assert len(detection_id) == 36

    def test_get_detection_returns_dict(self, session_with_detection):
        db           = session_with_detection["db"]
        detection_id = session_with_detection["detection_id"]
        detection    = db.get_detection(detection_id)
        assert isinstance(detection, dict)
        assert detection["detection_id"] == detection_id

    def test_detection_class_saved_correctly(self, session_with_detection):
        db           = session_with_detection["db"]
        detection_id = session_with_detection["detection_id"]
        detection    = db.get_detection(detection_id)
        assert detection["detected_class"] == "human"

    def test_detection_confidence_saved_correctly(self, session_with_detection):
        db           = session_with_detection["db"]
        detection_id = session_with_detection["detection_id"]
        detection    = db.get_detection(detection_id)
        assert detection["confidence"] == pytest.approx(0.94, abs=0.001)

    def test_formants_serialised_as_list(self, session_with_detection):
        db           = session_with_detection["db"]
        detection_id = session_with_detection["detection_id"]
        detection    = db.get_detection(detection_id)
        assert isinstance(detection["formants"], list)
        assert len(detection["formants"]) == 3

    def test_evidence_serialised_as_list(self, session_with_detection):
        db           = session_with_detection["db"]
        detection_id = session_with_detection["detection_id"]
        detection    = db.get_detection(detection_id)
        assert isinstance(detection["evidence"], list)

    def test_component_scores_serialised_as_dict(self, session_with_detection):
        db           = session_with_detection["db"]
        detection_id = session_with_detection["detection_id"]
        detection    = db.get_detection(detection_id)
        assert isinstance(detection["component_scores"], dict)
        assert "neural" in detection["component_scores"]

    def test_whisper_transcript_saved(self, session_with_detection):
        db           = session_with_detection["db"]
        detection_id = session_with_detection["detection_id"]
        detection    = db.get_detection(detection_id)
        assert detection["whisper_transcript"] == "help"

    def test_get_session_detections(self, session_with_detection):
        db         = session_with_detection["db"]
        session_id = session_with_detection["session_id"]
        detections = db.get_session_detections(session_id)
        assert len(detections) == 1
        assert detections[0]["detected_class"] == "human"

    def test_get_session_detections_class_filter(self, temp_db):
        session_id = temp_db.create_session(device_id="device-001")
        temp_db.save_detection(session_id, "human",      0.91, "CRITICAL")
        temp_db.save_detection(session_id, "electronic", 0.85, "INFO")
        temp_db.save_detection(session_id, "human",      0.88, "CRITICAL")

        humans = temp_db.get_session_detections(session_id, class_filter="human")
        assert len(humans) == 2
        assert all(d["detected_class"] == "human" for d in humans)

    def test_get_session_detections_confidence_filter(self, temp_db):
        session_id = temp_db.create_session(device_id="device-001")
        temp_db.save_detection(session_id, "human", 0.91, "CRITICAL")
        temp_db.save_detection(session_id, "human", 0.40, "NONE")

        high_conf = temp_db.get_session_detections(session_id, min_confidence=0.65)
        assert all(d["confidence"] >= 0.65 for d in high_conf)

    def test_get_human_detections(self, temp_db):
        session_id = temp_db.create_session(device_id="device-001")
        temp_db.save_detection(session_id, "human",      0.91, "CRITICAL")
        temp_db.save_detection(session_id, "electronic", 0.85, "INFO")

        humans = temp_db.get_human_detections(session_id)
        assert all(d["detected_class"] == "human" for d in humans)

    def test_get_recent_detections(self, temp_db):
        session_id = temp_db.create_session(device_id="device-001")
        for _ in range(5):
            temp_db.save_detection(session_id, "human", 0.9, "CRITICAL")
        recent = temp_db.get_recent_detections(limit=3)
        assert len(recent) == 3

    def test_save_detection_from_result(
        self, temp_db, 
        human_pipeline_result, human_fusion_result
    ):
        session_id   = temp_db.create_session(device_id="device-001")
        explanation  = {
            "offline": {
                "summary"       : "Human detected",
                "evidence"      : ["Breathing confirmed"],
                "risk"          : "low",
                "recommendation": "INVESTIGATE IMMEDIATELY."
            }
        }
        detection_id = temp_db.save_detection_from_result(
            session_id      = session_id,
            pipeline_result = human_pipeline_result,
            fusion_result   = human_fusion_result,
            explanation     = explanation,
        )
        assert detection_id
        detection = temp_db.get_detection(detection_id)
        assert detection["detected_class"] == "human"
        assert detection["confidence"]     == pytest.approx(0.94, abs=0.01)


class TestScanPointOperations:

    def test_save_scan_point_returns_string(self, temp_db):
        session_id    = temp_db.create_session(device_id="device-001")
        scan_point_id = temp_db.save_scan_point(
            session_id=session_id, lat=12.97, lng=77.59
        )
        assert isinstance(scan_point_id, str)

    def test_get_session_scan_points(self, temp_db):
        session_id = temp_db.create_session(device_id="device-001")
        temp_db.save_scan_point(session_id, lat=12.97, lng=77.59)
        temp_db.save_scan_point(session_id, lat=12.98, lng=77.60)
        points = temp_db.get_session_scan_points(session_id)
        assert len(points) == 2

    def test_scan_point_with_human_detected(self, temp_db):
        session_id    = temp_db.create_session(device_id="device-001")
        scan_point_id = temp_db.save_scan_point(
            session_id     = session_id,
            lat            = 12.97,
            lng            = 77.59,
            detection_count= 1,
            human_detected = True
        )
        points = temp_db.get_session_scan_points(session_id)
        assert points[0]["human_detected"] == 1


class TestSyncQueue:

    def test_pending_sync_items_after_create(self, temp_db):
        temp_db.create_session(device_id="device-001")
        pending = temp_db.get_pending_sync_items()
        assert len(pending) >= 1

    def test_pending_sync_items_after_detection(self, session_with_detection):
        db      = session_with_detection["db"]
        pending = db.get_pending_sync_items()
        assert len(pending) >= 1

    def test_mark_synced(self, temp_db):
        temp_db.create_session(device_id="device-001")
        pending = temp_db.get_pending_sync_items()
        assert len(pending) > 0
        ids = [item["id"] for item in pending]
        temp_db.mark_synced(ids)
        pending_after = temp_db.get_pending_sync_items()
        assert len(pending_after) == 0

    def test_increment_retry(self, temp_db):
        temp_db.create_session(device_id="device-001")
        pending    = temp_db.get_pending_sync_items()
        sync_id    = pending[0]["id"]
        temp_db.increment_retry(sync_id)
        pending_after = temp_db.get_pending_sync_items()
        updated = next((i for i in pending_after if i["id"] == sync_id), None)
        if updated:
            assert updated["retry_count"] == 1

    def test_payload_is_dict(self, temp_db):
        temp_db.create_session(device_id="device-001")
        pending = temp_db.get_pending_sync_items()
        assert isinstance(pending[0]["payload"], dict)


class TestStatistics:

    def test_session_stats_returns_dict(self, session_with_detection):
        db         = session_with_detection["db"]
        session_id = session_with_detection["session_id"]
        stats       = db.get_session_stats(session_id)
        assert isinstance(stats, dict)

    def test_session_stats_human_count(self, session_with_detection):
        db         = session_with_detection["db"]
        session_id = session_with_detection["session_id"]
        stats       = db.get_session_stats(session_id)
        assert stats["human_detections"] == 1

    def test_session_stats_total_detections(self, session_with_detection):
        db         = session_with_detection["db"]
        session_id = session_with_detection["session_id"]
        stats       = db.get_session_stats(session_id)
        assert stats["total_detections"] == 1

    def test_session_stats_critical_alerts(self, session_with_detection):
        db         = session_with_detection["db"]
        session_id = session_with_detection["session_id"]
        stats       = db.get_session_stats(session_id)
        assert stats["critical_alerts"] == 1

    def test_get_db_info(self, session_with_detection):
        db   = session_with_detection["db"]
        info = db.get_db_info()
        assert "sessions"    in info
        assert "detections"  in info
        assert info["sessions"]   >= 1
        assert info["detections"] >= 1

    def test_avg_confidence_correct(self, temp_db):
        session_id = temp_db.create_session(device_id="device-001")
        temp_db.save_detection(session_id, "human", 0.90, "CRITICAL")
        temp_db.save_detection(session_id, "human", 0.80, "CRITICAL")
        stats = temp_db.get_session_stats(session_id)
        assert stats["avg_confidence"] == pytest.approx(0.85, abs=0.01)