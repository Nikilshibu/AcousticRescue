"""
AcousticRescue — pytest fixtures
===================================
Shared test fixtures used across all test files.
Define mock data once, reuse everywhere.

Run all tests:
    pytest tests/ -v

Run specific file:
    pytest tests/test_fusion_engine.py -v

Run with coverage:
    pytest tests/ --cov=src --cov-report=term-missing
"""

import sys
import os
import pytest
import numpy as np
from unittest.mock import MagicMock

# ── Mock ONLY unavailable external dependencies ───────────────────────────
# Do NOT mock src.pipeline.* modules that exist and need to be tested
_unavailable = [
    'src.models.neural_classifier',
    'src.pipeline.noise_profiler',
    'src.pipeline.background_characterizer',
    'src.pipeline.material_detector',
    'src.pipeline.preprocessor',
    'src.visualization',
    'src.visualization.room_renderer',
    'src.visualization.heatmap_renderer',
    'pyroomacoustics',
    'plotly',
    'plotly.graph_objects',
    'soundfile',
    'librosa',
]
for mod in _unavailable:
    if mod not in sys.modules:
        sys.modules[mod] = MagicMock()

# Configure material detector mock to return real-looking dict
mat_mock = MagicMock()
mat_mock.detect.return_value = {
    "label": "Concrete", "confidence": 0.72,
    "common_scenarios": [], "icon": "brick"
}
mat_mock.get_adjusted_speed_of_sound.return_value = 343.0
sys.modules['src.pipeline.material_detector'].MaterialDetector.return_value = mat_mock

# Configure background characterizer mock
bg_mock = MagicMock()
bg_mock.characterize.return_value = {
    "summary": "No noise", "detected_sources": [],
    "environment_type": "small_room", "exclusion_zones": []
}
bg_mock.characterization_done = True
bg_mock.filter_human_fundamentals.return_value = ([], [])
sys.modules['src.pipeline.background_characterizer'].BackgroundCharacterizer.return_value = bg_mock

# Configure noise profiler mock
noise_mock = MagicMock()
noise_mock.process.return_value = {
    "clean_audio": None,
    "noise_reduction_db": 0,
    "profile_info": {"has_profile": False, "message": "No profile"}
}
noise_mock.clear_profile.return_value = None
noise_mock.get_profile_info.return_value = {"has_profile": False, "message": "No profile"}
sys.modules['src.pipeline.noise_profiler'].NoiseProfiler.return_value = noise_mock

# Neural classifier mock
neural_mock = MagicMock()
neural_mock.classify.return_value = {
    "predicted_class": "unknown",
    "confidence": 0.5,
    "human_probability": 0.3,
    "is_human": False,
    "all_probabilities": {
        "human": 0.3, "electronic": 0.3,
        "structural": 0.2, "fire": 0.1, "unknown": 0.1
    },
    "environment_type": "unknown"
}
sys.modules['src.models.neural_classifier'].NeuralClassifier.return_value = neural_mock
# Ensure src is importable from tests/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))

# Add the project root to sys.path so 'main' can be found
backend_path = os.path.join(project_root, "backend")
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)
from main import app

# ── Audio Fixtures ────────────────────────────────────────────────────────────

SAMPLE_RATE = 22050
DURATION_S  = 3.0
N_SAMPLES   = int(SAMPLE_RATE * DURATION_S)


@pytest.fixture
def sample_rate():
    return SAMPLE_RATE


@pytest.fixture
def silence_audio():
    """Pure silence — should trigger SNR gate."""
    return np.zeros(N_SAMPLES, dtype=np.float32)


@pytest.fixture
def noise_audio():
    """White noise — no human signal."""
    rng = np.random.default_rng(42)
    return rng.standard_normal(N_SAMPLES).astype(np.float32) * 0.1


@pytest.fixture
def human_voice_audio():
    """
    Synthetic human voice-like signal.
    Fundamental at 150Hz with 5 harmonics — natural harmonic decay.
    """
    t   = np.linspace(0, DURATION_S, N_SAMPLES)
    sig = (
        0.50 * np.sin(2 * np.pi * 150 * t) +   # fundamental
        0.35 * np.sin(2 * np.pi * 300 * t) +   # 2nd harmonic
        0.22 * np.sin(2 * np.pi * 450 * t) +   # 3rd harmonic
        0.12 * np.sin(2 * np.pi * 600 * t) +   # 4th harmonic
        0.06 * np.sin(2 * np.pi * 750 * t) +   # 5th harmonic
        0.02 * np.random.randn(N_SAMPLES)       # slight noise
    ).astype(np.float32)
    return sig / np.max(np.abs(sig))


@pytest.fixture
def fan_noise_audio():
    """
    Synthetic fan/motor noise.
    Locked harmonic series at 120Hz — should NOT trigger human detection.
    """
    t   = np.linspace(0, DURATION_S, N_SAMPLES)
    sig = (
        0.6 * np.sin(2 * np.pi * 120 * t) +
        0.6 * np.sin(2 * np.pi * 240 * t) +
        0.6 * np.sin(2 * np.pi * 360 * t) +
        0.6 * np.sin(2 * np.pi * 480 * t)
    ).astype(np.float32)
    return sig / np.max(np.abs(sig))


@pytest.fixture
def fire_audio():
    """Synthetic fire-like crackling audio."""
    rng      = np.random.default_rng(42)
    base     = rng.standard_normal(N_SAMPLES).astype(np.float32) * 0.3
    # Random crackling bursts
    for _ in range(30):
        pos = rng.integers(0, N_SAMPLES - 100)
        base[pos:pos+100] *= rng.uniform(3, 8)
    return base / np.max(np.abs(base))


# ── InferenceOutputs Fixtures ─────────────────────────────────────────────────

@pytest.fixture
def high_confidence_human_outputs():
    """Mock InferenceOutputs for high-confidence human detection."""
    from src.pipeline.offline_explainer import InferenceOutputs
    return InferenceOutputs(
        object_logits      = np.array([2.8, -0.5, -1.2, -0.8, -0.3]),
        env_logits         = np.array([-0.4, 2.1, -1.1, -0.6]),
        object_probs       = np.array([0.91, 0.04, 0.02, 0.02, 0.01]),
        env_probs          = np.array([0.08, 0.82, 0.05, 0.05]),
        resnet38_score     = 0.91,
        conformer_score    = 0.88,
        whisper_flag       = True,
        whisper_transcript = "help",
        physics_score      = 0.86,
        formants           = [820.0, 1180.0, 2400.0],
        breathing_hz       = 0.28,
        dominant_noise_hz  = 120.0,
        snr_db             = 12.4,
    )


@pytest.fixture
def low_confidence_outputs():
    """Mock InferenceOutputs for low-confidence ambiguous detection."""
    from src.pipeline.offline_explainer import InferenceOutputs
    return InferenceOutputs(
        object_logits      = np.array([0.3, 0.2, 0.1, 0.1, 0.3]),
        env_logits         = np.array([0.5, 0.2, 0.2, 0.1]),
        object_probs       = np.array([0.35, 0.25, 0.15, 0.10, 0.15]),
        env_probs          = np.array([0.50, 0.20, 0.20, 0.10]),
        resnet38_score     = 0.35,
        conformer_score    = 0.30,
        whisper_flag       = False,
        whisper_transcript = None,
        physics_score      = 0.25,
        formants           = [],
        breathing_hz       = None,
        dominant_noise_hz  = None,
        snr_db             = 4.2,
    )


@pytest.fixture
def electronic_outputs():
    """Mock InferenceOutputs for electronic/fan source."""
    from src.pipeline.offline_explainer import InferenceOutputs
    return InferenceOutputs(
        object_logits      = np.array([-1.2, 2.5, -0.5, -0.8, -0.5]),
        env_logits         = np.array([-0.3, 1.8, -0.8, -0.7]),
        object_probs       = np.array([0.03, 0.88, 0.04, 0.02, 0.03]),
        env_probs          = np.array([0.10, 0.75, 0.08, 0.07]),
        resnet38_score     = 0.88,
        conformer_score    = 0.85,
        whisper_flag       = False,
        whisper_transcript = None,
        physics_score      = 0.82,
        formants           = [],
        breathing_hz       = None,
        dominant_noise_hz  = 120.0,
        snr_db             = 18.0,
    )


# ── Pipeline Result Fixtures ──────────────────────────────────────────────────

@pytest.fixture
def human_pipeline_result():
    """Mock FastPipeline.run() output — human detected."""
    return {
        "success": True,
        "neural_classification": {
            "predicted_class"  : "human",
            "confidence"       : 0.91,
            "human_probability": 0.91,
            "all_probabilities": {
                "human": 0.91, "electronic": 0.04,
                "structural": 0.02, "fire": 0.02, "unknown": 0.01
            }
        },
        "detections": {
            "success"    : True,
            "human_count": 1,
            "confidence" : 0.88,
            "snr_db"     : 12.4,
            "detections" : [{
                "object_class"      : "human",
                "person_index"      : 1,
                "fundamental_hz"    : 150.0,
                "harmonics_found"   : 5,
                "overall_confidence": 0.88,
                "zone_label"        : "Mid Zone (2-5m)",
                "zone"              : "mid",
                "is_moving"         : False,
                "estimated_distance_m": 3.2,
                "breathing_hz"      : 0.28,
                "evidence"          : {"proof": "Fundamental 150Hz + 5 harmonics"}
            }],
            "heatmap_data": []
        },
        "environment": {
            "environment" : "large_indoor",
            "label"       : "Large Indoor",
            "icon"        : "factory",
            "confidence"  : 0.80,
            "measurements": {"rt60_sec": 0.8, "drr_db": 5.2},
            "pipeline_config": {
                "speed_of_sound": 343.0,
                "geometry_reliable": True,
                "confidence_boost": 0.85
            }
        },
        "geometry": {
            "success"   : True,
            "dimensions": {"length_m": 18.0, "width_m": 12.0, "height_m": 6.0},
            "confidence": 0.70,
            "material"  : {"label": "Concrete"},
            "proof"     : "Wall distances detected"
        },
        "background_characterization": {
            "summary"         : "Industrial fan at 120Hz",
            "detected_sources": [{"source": "industrial_fan", "frequency_hz": 120.0}],
            "environment_type": "large_indoor",
            "exclusion_zones" : [(115, 125)]
        },
        "material_detection": {
            "label"           : "Concrete",
            "confidence"      : 0.72,
            "common_scenarios": ["industrial", "structural"],
            "icon"            : "🧱"
        },
        "noise_reduction_db" : 8.5,
        "noise_profile"      : {"has_profile": True, "message": "Auto profile active"},
        "total_time_ms"      : 245.0,
        "stage_times"        : {
            "environment": 12.0, "neural": 85.0,
            "analysis": 45.0, "detection": 67.0,
            "geometry": 32.0, "rendering": 4.0
        },
        "proof_summary"      : "Fundamental 150Hz + 5 harmonics confirmed",
        "scored"             : {
            "alert_level": "CRITICAL",
            "human_count": 1,
            "summary"    : "ALERT: 1 HUMAN(S) DETECTED",
            "detections" : [{
                "display_message": "Person 1 — Mid Zone (2-5m) — STATIONARY — 88%",
                "proof"          : "Fundamental 150Hz + 5 harmonics",
                "alert_level"    : "CRITICAL"
            }]
        }
    }


@pytest.fixture
def no_human_pipeline_result():
    """Mock FastPipeline.run() output — no human detected."""
    return {
        "success": True,
        "neural_classification": {
            "predicted_class"  : "electronic",
            "confidence"       : 0.88,
            "human_probability": 0.03,
            "all_probabilities": {
                "human": 0.03, "electronic": 0.88,
                "structural": 0.04, "fire": 0.02, "unknown": 0.03
            }
        },
        "detections": {
            "success"    : True,
            "human_count": 0,
            "confidence" : 0.0,
            "snr_db"     : 18.0,
            "detections" : [],
            "heatmap_data": []
        },
        "environment": {
            "environment" : "large_indoor",
            "label"       : "Large Indoor",
            "icon"        : "factory",
            "confidence"  : 0.80,
            "measurements": {"rt60_sec": 0.9, "drr_db": 4.8},
            "pipeline_config": {
                "speed_of_sound": 343.0,
                "geometry_reliable": True,
                "confidence_boost": 0.85
            }
        },
        "geometry": {
            "success"   : False,
            "dimensions": None,
            "confidence": 0.0,
            "proof"     : "Insufficient echo data"
        },
        "background_characterization": {
            "summary"         : "Fan noise dominant",
            "detected_sources": [{"source": "fan_120hz", "frequency_hz": 120.0}],
            "environment_type": "large_indoor",
            "exclusion_zones" : [(115, 125)]
        },
        "material_detection": {
            "label": "Unknown", "confidence": 0.2,
            "common_scenarios": [], "icon": "❓"
        },
        "noise_reduction_db": 3.0,
        "noise_profile"     : {"has_profile": False, "message": "No profile"},
        "total_time_ms"     : 198.0,
        "stage_times"       : {},
        "proof_summary"     : "No human signals detected",
        "scored"            : {
            "alert_level": "NONE",
            "human_count": 0,
            "summary"    : "No human presence detected",
            "detections" : []
        }
    }


# ── Fusion Result Fixtures ────────────────────────────────────────────────────

@pytest.fixture
def human_fusion_result():
    """Mock FusionEngine output — human confirmed."""
    return {
        "final_class"         : "human",
        "final_confidence"    : 0.94,
        "alert_level"         : "CRITICAL",
        "agreeing_count"      : 4,
        "agreement_bonus"     : 0.08,
        "neural_score"        : 0.91,
        "physics_score"       : 0.88,
        "whisper_score"       : 0.95,
        "verifier_score"      : 0.86,
        "whisper_transcript"  : "help",
        "dominant_noise_hz"   : 120.0,
        "breathing_hz"        : 0.28,
        "formants"            : [820.0, 1180.0, 2400.0],
        "reasoning"           : "Final decision: HUMAN (94.0%) | 4/4 agree",
        "suppression_applied" : False,
        "suppression_reason"  : "",
        "component_votes"     : [
            {"component": "neural",   "voted_class": "human", "confidence": 0.91, "weight": 0.35},
            {"component": "physics",  "voted_class": "human", "confidence": 0.88, "weight": 0.30},
            {"component": "whisper",  "voted_class": "human", "confidence": 0.95, "weight": 0.20},
            {"component": "verifier", "voted_class": "human", "confidence": 0.86, "weight": 0.15},
        ]
    }


@pytest.fixture
def electronic_fusion_result():
    """Mock FusionEngine output — electronic source."""
    return {
        "final_class"         : "electronic",
        "final_confidence"    : 0.88,
        "alert_level"         : "INFO",
        "agreeing_count"      : 4,
        "agreement_bonus"     : 0.08,
        "neural_score"        : 0.88,
        "physics_score"       : 0.82,
        "whisper_score"       : 0.0,
        "verifier_score"      : 0.79,
        "whisper_transcript"  : None,
        "dominant_noise_hz"   : 120.0,
        "breathing_hz"        : None,
        "formants"            : [],
        "reasoning"           : "Final decision: ELECTRONIC (88.0%) | 4/4 agree",
        "suppression_applied" : False,
        "suppression_reason"  : "",
        "component_votes"     : []
    }


# ── Neural / Physics Result Fixtures ─────────────────────────────────────────

@pytest.fixture
def human_neural_result():
    return {
        "predicted_class"  : "human",
        "confidence"       : 0.91,
        "human_probability": 0.91,
        "is_human"         : True,
        "all_probabilities": {
            "human": 0.91, "electronic": 0.04,
            "structural": 0.02, "fire": 0.02, "unknown": 0.01
        },
        "environment_type": "large_indoor"
    }


@pytest.fixture
def human_physics_result():
    return {
        "success"     : True,
        "human_count" : 1,
        "confidence"  : 0.88,
        "snr_db"      : 12.4,
        "detections"  : [{
            "object_class"      : "human",
            "person_index"      : 1,
            "fundamental_hz"    : 150.0,
            "harmonics_found"   : 5,
            "overall_confidence": 0.88,
            "zone_label"        : "Mid Zone (2-5m)",
            "breathing_hz"      : 0.28
        }]
    }


@pytest.fixture
def human_whisper_result():
    return {
        "voice_detected": True,
        "confidence"    : 0.95,
        "transcript"    : "help"
    }


@pytest.fixture
def human_verifier_result():
    return {
        "human_verified": True,
        "confidence"    : 0.86,
        "formants"      : [820.0, 1180.0, 2400.0],
        "breathing_hz"  : 0.28
    }


@pytest.fixture
def background_result():
    return {
        "summary"         : "Industrial fan at 120Hz",
        "detected_sources": [{"source": "industrial_fan", "frequency_hz": 120.0}],
        "dominant_hz"     : 120.0,
        "environment_type": "large_indoor",
        "exclusion_zones" : [(115, 125)]
    }


# ── Database Fixture ──────────────────────────────────────────────────────────

@pytest.fixture
def temp_db(tmp_path):
    """In-memory SQLite database for tests — deleted after each test."""
    from src.data.database import AcousticRescueDB
    db_path = str(tmp_path / "test_acousticrescue.db")
    os.makedirs(str(temp_path), exist_ok=True)
    db      = AcousticRescueDB(db_path=db_path)
    yield db
    if os.path.exists(db_path):
        os.unlink(db_path)


@pytest.fixture
def session_with_detection(temp_db):
    """Pre-populated database with one session and one human detection."""
    session_id   = temp_db.create_session(device_id="test-device")
    detection_id = temp_db.save_detection(
        session_id      = session_id,
        detected_class  = "human",
        confidence      = 0.94,
        alert_level     = "CRITICAL",
        environment     = "large_indoor",
        human_count     = 1,
        is_moving       = False,
        breathing_hz    = 0.28,
        formants        = [820.0, 1180.0, 2400.0],
        snr_db          = 12.4,
        whisper_transcript = "help",
        explanation_summary = "Human detected — 94% confidence",
        evidence        = ["Breathing at 0.28Hz", "Formants confirmed"],
        false_positive_risk = "low",
        recommendation  = "INVESTIGATE IMMEDIATELY.",
        component_scores = {"neural": 0.91, "physics": 0.88, "whisper": 0.95},
    )
    return {"session_id": session_id, "detection_id": detection_id, "db": temp_db}
