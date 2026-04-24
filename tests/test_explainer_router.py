"""
Tests for explainer_router.py
"""
import pytest
from src.pipeline.explainer_router import (
    ExplainerRouter, ConnectivityMonitor, get_router
)


@pytest.fixture
def offline_router():
    """Router forced to offline mode — no API calls."""
    return ExplainerRouter(force_offline=True)


@pytest.fixture
def monitor():
    return ConnectivityMonitor()


class TestConnectivityMonitor:

    def test_force_offline_sets_offline(self, monitor):
        monitor.force_offline()
        assert monitor.is_online is False

    def test_force_online_sets_online(self, monitor):
        monitor.force_online()
        assert monitor.is_online is True

    def test_force_check_returns_bool(self, monitor):
        # May or may not have internet — just check type
        result = monitor.force_check()
        assert isinstance(result, bool)

    def test_is_online_uses_cache(self, monitor):
        monitor.force_offline()
        # Second call should use cache
        assert monitor.is_online is False
        assert monitor.is_online is False  # Cache hit


class TestExplainerRouter:

    def test_mode_is_offline_when_forced(self, offline_router):
        assert offline_router.mode == "offline"

    def test_explain_from_pipeline_returns_dict(
        self, offline_router, human_pipeline_result, human_fusion_result
    ):
        result = offline_router.explain_from_pipeline(
            human_pipeline_result, human_fusion_result
        )
        assert isinstance(result, dict)

    def test_explain_from_pipeline_has_required_keys(
        self, offline_router, human_pipeline_result, human_fusion_result
    ):
        result = offline_router.explain_from_pipeline(
            human_pipeline_result, human_fusion_result
        )
        for key in ["mode", "offline", "mobile_card", "online",
                    "detected_class", "confidence", "has_online_narrative"]:
            assert key in result, f"Missing key: {key}"

    def test_offline_block_has_summary(
        self, offline_router, human_pipeline_result, human_fusion_result
    ):
        result = offline_router.explain_from_pipeline(
            human_pipeline_result, human_fusion_result
        )
        assert "summary" in result["offline"]
        assert result["offline"]["summary"]

    def test_offline_block_has_evidence(
        self, offline_router, human_pipeline_result, human_fusion_result
    ):
        result = offline_router.explain_from_pipeline(
            human_pipeline_result, human_fusion_result
        )
        assert "evidence" in result["offline"]
        assert isinstance(result["offline"]["evidence"], list)

    def test_offline_block_has_risk(
        self, offline_router, human_pipeline_result, human_fusion_result
    ):
        result = offline_router.explain_from_pipeline(
            human_pipeline_result, human_fusion_result
        )
        assert "risk" in result["offline"]

    def test_offline_block_has_recommendation(
        self, offline_router, human_pipeline_result, human_fusion_result
    ):
        result = offline_router.explain_from_pipeline(
            human_pipeline_result, human_fusion_result
        )
        assert "recommendation" in result["offline"]

    def test_online_not_available_when_forced_offline(
        self, offline_router, human_pipeline_result, human_fusion_result
    ):
        result = offline_router.explain_from_pipeline(
            human_pipeline_result, human_fusion_result
        )
        assert result["online"]["available"] is False
        assert result["online"]["explanation"] is None

    def test_mobile_card_has_class(
        self, offline_router, human_pipeline_result, human_fusion_result
    ):
        result = offline_router.explain_from_pipeline(
            human_pipeline_result, human_fusion_result
        )
        assert "class"      in result["mobile_card"]
        assert "confidence" in result["mobile_card"]
        assert "summary"    in result["mobile_card"]
        assert "evidence"   in result["mobile_card"]
        assert "action"     in result["mobile_card"]

    def test_mobile_card_evidence_max_3(
        self, offline_router, human_pipeline_result, human_fusion_result
    ):
        result = offline_router.explain_from_pipeline(
            human_pipeline_result, human_fusion_result
        )
        assert len(result["mobile_card"]["evidence"]) <= 3

    def test_detected_class_present(
        self, offline_router, human_pipeline_result, human_fusion_result
    ):
        result = offline_router.explain_from_pipeline(
            human_pipeline_result, human_fusion_result
        )
        assert result["detected_class"] in [
            "human", "electronic", "structural", "fire", "unknown"
        ]

    def test_confidence_between_0_and_1(
        self, offline_router, human_pipeline_result, human_fusion_result
    ):
        result = offline_router.explain_from_pipeline(
            human_pipeline_result, human_fusion_result
        )
        assert 0.0 <= result["confidence"] <= 1.0

    def test_has_online_narrative_false_when_offline(
        self, offline_router, human_pipeline_result, human_fusion_result
    ):
        result = offline_router.explain_from_pipeline(
            human_pipeline_result, human_fusion_result
        )
        assert result["has_online_narrative"] is False

    def test_explain_without_fusion_result(
        self, offline_router, human_pipeline_result
    ):
        """Should work even without fusion result."""
        result = offline_router.explain_from_pipeline(human_pipeline_result)
        assert isinstance(result, dict)
        assert "offline" in result

    def test_explain_no_human_pipeline(
        self, offline_router, no_human_pipeline_result
    ):
        result = offline_router.explain_from_pipeline(no_human_pipeline_result)
        assert isinstance(result, dict)
        assert result["detected_class"] in [
            "human", "electronic", "structural", "fire", "unknown"
        ]

    def test_extract_inference_outputs_no_crash(
        self, offline_router, human_pipeline_result, human_fusion_result
    ):
        """_extract_inference_outputs should not crash on valid input."""
        outputs = offline_router._extract_inference_outputs(
            human_pipeline_result, human_fusion_result
        )
        assert outputs is not None
        assert outputs.object_probs.sum() > 0

    def test_extract_inference_outputs_empty_input(self, offline_router):
        """Should handle empty dict gracefully."""
        outputs = offline_router._extract_inference_outputs({})
        assert outputs is not None


class TestGetRouterSingleton:

    def test_get_router_returns_router(self):
        import src.pipeline.explainer_router as er
        er._router_instance = None  # Reset singleton
        router = get_router(force_offline=True)
        assert isinstance(router, ExplainerRouter)

    def test_get_router_returns_same_instance(self):
        import src.pipeline.explainer_router as er
        er._router_instance = None
        r1 = get_router(force_offline=True)
        r2 = get_router(force_offline=True)
        assert r1 is r2
