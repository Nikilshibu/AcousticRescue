"""
Tests for backend/main.py FastAPI endpoints
"""
import pytest
import base64
import numpy as np
from fastapi.testclient import TestClient

# We import 'app' directly. conftest.py has already handled the 
# sys.modules mocking of heavy dependencies.
from main import app

client = TestClient(app)

# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def audio_b64():
    """Valid base64-encoded synthetic audio."""
    t = np.linspace(0, 3.0, 22050 * 3)
    audio = (
        0.5 * np.sin(2 * np.pi * 150 * t) +
        0.3 * np.sin(2 * np.pi * 300 * t) +
        0.02 * np.random.randn(len(t))
    ).astype(np.float32)
    # Ensure audio is normalized to prevent clipping issues in some decoders
    audio = audio / np.max(np.abs(audio))
    return base64.b64encode(audio.tobytes()).decode("utf-8")

@pytest.fixture
def invalid_audio_b64():
    """Invalid base64 data."""
    return "not_really_base64_but_formatted_as_string!!!"

# ── Health & Root ─────────────────────────────────────────────────────────────

class TestHealthEndpoint:
    def test_health_returns_200(self):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_returns_ok_status(self):
        response = client.get("/health")
        assert response.json()["status"] == "ok"

    def test_root_returns_200(self):
        response = client.get("/")
        assert response.status_code == 200

# ── Inference Endpoints ───────────────────────────────────────────────────────

class TestInferenceClassify:
    def test_classify_returns_200(self, audio_b64):
        # We rely on the mock_pipeline defined in conftest.py
        response = client.post("/inference/classify", json={"audio_b64": audio_b64})
        assert response.status_code == 200

    def test_classify_returns_class(self, audio_b64):
        response = client.post("/inference/classify", json={"audio_b64": audio_b64})
        data = response.json()
        assert "class" in data
        # Check against expected mock output from conftest
        assert data["class"] in ["human", "electronic", "structural", "fire", "unknown"]

    def test_classify_returns_confidence(self, audio_b64):
        response = client.post("/inference/classify", json={"audio_b64": audio_b64})
        assert 0.0 <= response.json()["confidence"] <= 1.0

    def test_classify_missing_audio_returns_422(self):
        response = client.post("/inference/classify", json={})
        assert response.status_code == 422

class TestInferenceEnhanced:
    def test_enhanced_returns_200(self, audio_b64):
        response = client.post("/inference/enhanced", json={"audio_b64": audio_b64})
        assert response.status_code == 200

    def test_enhanced_returns_detection_id(self, audio_b64):
        response = client.post("/inference/enhanced", json={"audio_b64": audio_b64})
        assert "detection_id" in response.json()

    def test_enhanced_returns_explainer_block(self, audio_b64):
        response = client.post("/inference/enhanced", json={"audio_b64": audio_b64})
        data = response.json()
        assert "explainer" in data
        assert "summary" in data["explainer"]

    def test_enhanced_with_session_id(self, audio_b64):
        payload = {
            "audio_b64": audio_b64,
            "session_id": "test-session-enhanced-001",
            "scan_number": 3
        }
        response = client.post("/inference/enhanced", json=payload)
        data = response.json()
        # Ensure the API reflects the session_id passed in the payload
        assert data.get("session_id") == "test-session-enhanced-001"

# ── Session & Team Sync ───────────────────────────────────────────────────────

class TestSessionSync:
    def test_session_sync_returns_200(self):
        payload = {
            "session_id": "test-session-001",
            "device_id": "test-device-001",
            "detections": []
        }
        response = client.post("/session/sync", json=payload)
        assert response.status_code == 200

    def test_team_sync_returns_200(self):
        payload = {
            "session_id": "test-session-xyz",
            "device_id": "device-001",
            "device_name": "Rescuer 1",
            "detection": {"class": "human", "confidence": 0.94}
        }
        response = client.post("/team/sync", json=payload)
        assert response.status_code == 200