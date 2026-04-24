"""
Tests for fusion_engine.py
"""
import pytest
from src.pipeline.fusion_engine import (
    FusionEngine, fuse_pipeline_results,
    WEIGHTS, THRESHOLD_HIGH, THRESHOLD_MEDIUM
)


@pytest.fixture
def engine():
    return FusionEngine()


class TestFusionEngine:

    # ── Basic fusion ──────────────────────────────────────────────────────────

    def test_human_detection_all_agree(
        self, engine,
        human_neural_result, human_physics_result,
        human_whisper_result, human_verifier_result,
        background_result
    ):
        result = engine.fuse(
            human_neural_result, human_physics_result,
            human_whisper_result, human_verifier_result,
            background_result
        )
        assert result.final_class == "human"
        assert result.final_confidence >= THRESHOLD_HIGH

    def test_agreement_count_all_four(
        self, engine,
        human_neural_result, human_physics_result,
        human_whisper_result, human_verifier_result,
        background_result
    ):
        result = engine.fuse(
            human_neural_result, human_physics_result,
            human_whisper_result, human_verifier_result,
            background_result
        )
        assert result.agreeing_count == 4

    def test_agreement_bonus_applied(
        self, engine,
        human_neural_result, human_physics_result,
        human_whisper_result, human_verifier_result,
        background_result
    ):
        result = engine.fuse(
            human_neural_result, human_physics_result,
            human_whisper_result, human_verifier_result,
            background_result
        )
        assert result.agreement_bonus == 0.08

    def test_alert_level_critical_for_high_confidence_human(
        self, engine,
        human_neural_result, human_physics_result,
        human_whisper_result, human_verifier_result,
        background_result
    ):
        result = engine.fuse(
            human_neural_result, human_physics_result,
            human_whisper_result, human_verifier_result,
            background_result
        )
        assert result.alert_level == "CRITICAL"

    def test_whisper_transcript_preserved(
        self, engine,
        human_neural_result, human_physics_result,
        human_whisper_result, human_verifier_result,
        background_result
    ):
        result = engine.fuse(
            human_neural_result, human_physics_result,
            human_whisper_result, human_verifier_result,
            background_result
        )
        assert result.whisper_transcript == "help"

    def test_breathing_hz_extracted(
        self, engine,
        human_neural_result, human_physics_result,
        human_whisper_result, human_verifier_result,
        background_result
    ):
        result = engine.fuse(
            human_neural_result, human_physics_result,
            human_whisper_result, human_verifier_result,
            background_result
        )
        assert result.breathing_hz == pytest.approx(0.28, abs=0.01)

    def test_formants_extracted(
        self, engine,
        human_neural_result, human_physics_result,
        human_whisper_result, human_verifier_result,
        background_result
    ):
        result = engine.fuse(
            human_neural_result, human_physics_result,
            human_whisper_result, human_verifier_result,
            background_result
        )
        assert len(result.formants) == 3

    def test_reasoning_not_empty(
        self, engine,
        human_neural_result, human_physics_result,
        human_whisper_result, human_verifier_result,
        background_result
    ):
        result = engine.fuse(
            human_neural_result, human_physics_result,
            human_whisper_result, human_verifier_result,
            background_result
        )
        assert result.reasoning
        assert len(result.reasoning) > 10

    # ── Optional components ───────────────────────────────────────────────────

    def test_fuse_without_whisper(
        self, engine, human_neural_result, human_physics_result
    ):
        result = engine.fuse(
            human_neural_result, human_physics_result,
            whisper_result=None, verifier_result=None
        )
        assert result.final_class in ["human", "unknown"]
        assert 0.0 <= result.final_confidence <= 1.0

    def test_fuse_without_verifier(
        self, engine,
        human_neural_result, human_physics_result, human_whisper_result
    ):
        result = engine.fuse(
            human_neural_result, human_physics_result,
            whisper_result=human_whisper_result, verifier_result=None
        )
        assert result.final_class == "human"

    def test_fuse_minimal_inputs(self, engine):
        """Fuse with only neural result — should not crash."""
        neural = {"predicted_class": "human", "confidence": 0.7, "human_probability": 0.7}
        physics = {"success": False, "human_count": 0, "confidence": 0.0, "detections": [], "snr_db": 10.0}
        result = engine.fuse(neural, physics)
        assert result.final_class in ["human", "unknown", "electronic", "structural", "fire"]
        assert 0.0 <= result.final_confidence <= 1.0

    # ── Suppression rules ────────────────────────────────────────────────────

    def test_suppression_when_neural_says_electronic(self, engine):
        neural_electronic = {
            "predicted_class"  : "electronic",
            "confidence"       : 0.92,
            "human_probability": 0.02,
            "is_human"         : False,
            "all_probabilities": {"human": 0.02, "electronic": 0.92, "structural": 0.03, "fire": 0.01, "unknown": 0.02}
        }
        physics_human = {
            "success": True, "human_count": 1, "confidence": 0.60,
            "snr_db": 6.0, "detections": [{
                "object_class": "human", "person_index": 1,
                "fundamental_hz": 120.0, "harmonics_found": 4,
                "overall_confidence": 0.60, "zone_label": "Mid Zone"
            }]
        }
        result = engine.fuse(neural_electronic, physics_human)
        # Should suppress human detection when neural strongly disagrees
        assert result.suppression_applied or result.final_class != "human" or result.final_confidence < 0.65

    def test_no_suppression_high_confidence_human(
        self, engine,
        human_neural_result, human_physics_result,
        human_whisper_result, human_verifier_result,
        background_result
    ):
        result = engine.fuse(
            human_neural_result, human_physics_result,
            human_whisper_result, human_verifier_result,
            background_result
        )
        assert not result.suppression_applied

    # ── Alert levels ──────────────────────────────────────────────────────────

    def test_alert_none_for_unknown(self, engine):
        neural  = {"predicted_class": "unknown", "confidence": 0.5, "human_probability": 0.1}
        physics = {"success": True, "human_count": 0, "confidence": 0.0, "detections": [], "snr_db": 15.0}
        result  = engine.fuse(neural, physics)
        assert result.alert_level in ["NONE", "INFO"]

    def test_alert_investigate_for_medium_confidence(self, engine):
        neural = {
            "predicted_class": "human", "confidence": 0.70,
            "human_probability": 0.70, "is_human": True,
            "all_probabilities": {"human": 0.70, "electronic": 0.10,
                                  "structural": 0.08, "fire": 0.05, "unknown": 0.07}
        }
        physics = {
            "success": True, "human_count": 1, "confidence": 0.68,
            "snr_db": 9.0, "detections": [{
                "object_class": "human", "person_index": 1,
                "fundamental_hz": 155.0, "harmonics_found": 4,
                "overall_confidence": 0.68, "zone_label": "Mid Zone"
            }]
        }
        result = engine.fuse(neural, physics)
        if result.final_class == "human":
            assert result.alert_level in ["INVESTIGATE", "POSSIBLE", "CRITICAL", "NONE"]

    # ── Convenience function ──────────────────────────────────────────────────

    def test_fuse_pipeline_results_returns_dict(
        self, human_neural_result, human_physics_result,
        human_whisper_result, human_verifier_result, background_result
    ):
        result = fuse_pipeline_results(
            human_neural_result, human_physics_result,
            human_whisper_result, human_verifier_result, background_result
        )
        assert isinstance(result, dict)

    def test_fuse_pipeline_results_has_required_keys(
        self, human_neural_result, human_physics_result
    ):
        result = fuse_pipeline_results(human_neural_result, human_physics_result)
        required = [
            "final_class", "final_confidence", "alert_level",
            "agreeing_count", "neural_score", "physics_score",
            "whisper_score", "reasoning", "component_votes"
        ]
        for key in required:
            assert key in result, f"Missing key: {key}"

    def test_confidence_clamped_between_0_and_1(
        self, engine,
        human_neural_result, human_physics_result,
        human_whisper_result, human_verifier_result
    ):
        result = engine.fuse(
            human_neural_result, human_physics_result,
            human_whisper_result, human_verifier_result
        )
        assert 0.0 <= result.final_confidence <= 1.0

    def test_custom_weights(self):
        custom_weights = {"neural": 0.5, "physics": 0.3, "whisper": 0.1, "verifier": 0.1}
        engine = FusionEngine(weights=custom_weights)
        neural  = {"predicted_class": "human", "confidence": 0.9, "human_probability": 0.9, "is_human": True, "all_probabilities": {}}
        physics = {"success": True, "human_count": 1, "confidence": 0.8, "snr_db": 12.0, "detections": [{"object_class": "human", "person_index": 1, "fundamental_hz": 150.0, "harmonics_found": 5, "overall_confidence": 0.8, "zone_label": "Mid"}]}
        result  = engine.fuse(neural, physics)
        assert result.final_class == "human"
