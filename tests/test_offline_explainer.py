"""
Tests for offline_explainer.py
"""
import pytest
import numpy as np
from src.pipeline.offline_explainer import (
    OfflineExplainer, ExplainerFormatter,
    InferenceOutputs, ConfidenceLevel
)


@pytest.fixture
def explainer():
    return OfflineExplainer()

@pytest.fixture
def formatter():
    return ExplainerFormatter()


class TestOfflineExplainer:

    def test_high_confidence_human_detection(self, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        assert result.detected_class == "human"
        assert result.confidence == pytest.approx(0.91, abs=0.01)
        assert result.confidence_level == ConfidenceLevel.HIGH

    def test_low_confidence_detection(self, explainer, low_confidence_outputs):
        result = explainer.explain(low_confidence_outputs)
        assert result.confidence < 0.65
        assert result.confidence_level in [ConfidenceLevel.LOW, ConfidenceLevel.NONE]

    def test_electronic_detection(self, explainer, electronic_outputs):
        result = explainer.explain(electronic_outputs)
        assert result.detected_class == "electronic"
        assert result.confidence > 0.80

    def test_summary_not_empty(self, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        assert result.summary
        assert len(result.summary) > 10

    def test_evidence_list_not_empty(self, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        assert len(result.evidence) > 0

    def test_breathing_in_evidence(self, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        breathing_evidence = [e for e in result.evidence if "breathing" in e.lower()]
        assert len(breathing_evidence) > 0

    def test_whisper_transcript_in_evidence(self, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        whisper_evidence = [e for e in result.evidence if "help" in e.lower()]
        assert len(whisper_evidence) > 0

    def test_formants_in_evidence(self, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        formant_evidence = [e for e in result.evidence if "formant" in e.lower()]
        assert len(formant_evidence) > 0

    def test_noise_separation_in_evidence(self, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        noise_evidence = [e for e in result.evidence if "120" in e]
        assert len(noise_evidence) > 0

    def test_false_positive_risk_low_for_high_confidence(self, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        assert result.false_positive_risk == "low"

    def test_false_positive_risk_high_for_low_confidence(self, explainer, low_confidence_outputs):
        result = explainer.explain(low_confidence_outputs)
        if result.detected_class == "human":
            assert result.false_positive_risk in ["medium", "high"]

    def test_recommendation_not_empty(self, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        assert result.recommendation
        assert len(result.recommendation) > 10

    def test_investigate_immediately_for_high_confidence_human(self, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        assert "INVESTIGATE" in result.recommendation.upper()

    def test_component_scores_present(self, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        assert "resnet38" in result.component_scores
        assert "conformer" in result.component_scores
        assert "whisper"   in result.component_scores
        assert "physics"   in result.component_scores

    def test_whisper_score_1_when_flag_true(self, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        assert result.component_scores["whisper"] == 1.0

    def test_raw_outputs_present(self, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        assert "formants"     in result.raw
        assert "breathing_hz" in result.raw
        assert "snr_db"       in result.raw

    def test_no_whisper_flag(self, explainer, electronic_outputs):
        result = explainer.explain(electronic_outputs)
        assert result.component_scores["whisper"] == 0.0

    def test_environment_set(self, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        assert result.environment in [
            'small_room', 'large_indoor', 'open_field', 'fire_environment'
        ]

    def test_unconscious_survivor_breathing(self, explainer):
        from src.pipeline.offline_explainer import InferenceOutputs
        outputs = InferenceOutputs(
            object_logits=np.array([2.0,-0.5,-1.0,-0.8,-0.3]),
            env_logits=np.array([0.5,1.0,-0.5,-0.5]),
            object_probs=np.array([0.88,0.05,0.03,0.02,0.02]),
            env_probs=np.array([0.35,0.45,0.10,0.10]),
            resnet38_score=0.88, conformer_score=0.82,
            whisper_flag=False, whisper_transcript=None,
            physics_score=0.75, formants=[780.0, 1100.0],
            breathing_hz=0.15,   # Below normal — unconscious
            dominant_noise_hz=None, snr_db=9.0,
        )
        result = explainer.explain(outputs)
        breathing_ev = [e for e in result.evidence if "unconscious" in e.lower()]
        assert len(breathing_ev) > 0


class TestExplainerFormatter:

    def test_to_text_contains_detection(self, formatter, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        text   = formatter.to_text(result)
        assert "DETECTION" in text
        assert "HUMAN" in text

    def test_to_text_contains_evidence(self, formatter, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        text   = formatter.to_text(result)
        assert "EVIDENCE" in text
        assert "▪" in text

    def test_to_dict_has_all_keys(self, formatter, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        d      = formatter.to_dict(result)
        required_keys = [
            "detected_class", "confidence", "confidence_level",
            "environment", "summary", "evidence",
            "false_positive_risk", "risk_reasoning",
            "component_scores", "recommendation", "raw"
        ]
        for key in required_keys:
            assert key in d, f"Missing key: {key}"

    def test_mobile_card_max_3_evidence(self, formatter, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        card   = formatter.to_mobile_card(result)
        assert len(card["evidence"]) <= 3

    def test_mobile_card_has_action(self, formatter, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        card   = formatter.to_mobile_card(result)
        assert "action" in card
        assert card["action"]

    def test_mobile_card_confidence_is_string(self, formatter, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        card   = formatter.to_mobile_card(result)
        assert isinstance(card["confidence"], str)
        assert "%" in card["confidence"]

    def test_mobile_card_prioritises_breathing_evidence(self, formatter, explainer, high_confidence_human_outputs):
        result = explainer.explain(high_confidence_human_outputs)
        card   = formatter.to_mobile_card(result)
        # At least one priority evidence item should be present
        priority = any(
            any(k in e.lower() for k in ["breathing", "formant", "voice", "whisper"])
            for e in card["evidence"]
        )
        assert priority
