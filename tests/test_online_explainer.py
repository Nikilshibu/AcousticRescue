"""
Tests for online_explainer.py
"""
import pytest
from src.pipeline.online_explainer import OnlineExplainer, ExplainerModel


@pytest.fixture
def explainer():
    # No API key — forces template fallback in all tests
    return OnlineExplainer(api_key="")


class TestOnlineExplainer:

    def test_explain_returns_dict(self, explainer, human_pipeline_result):
        result = explainer.explain(human_pipeline_result)
        assert isinstance(result, dict)

    def test_explain_has_required_keys(self, explainer, human_pipeline_result):
        result = explainer.explain(human_pipeline_result)
        assert "success"     in result
        assert "explanation" in result
        assert "source"      in result
        assert "context"     in result

    def test_explain_success_true(self, explainer, human_pipeline_result):
        result = explainer.explain(human_pipeline_result)
        assert result["success"] is True

    def test_template_fallback_when_no_api_key(self, explainer, human_pipeline_result):
        result = explainer.explain(human_pipeline_result)
        assert result["source"] == "template"

    def test_template_explanation_not_empty(self, explainer, human_pipeline_result):
        result = explainer.explain(human_pipeline_result)
        assert result["explanation"]
        assert len(result["explanation"]) > 20

    def test_human_count_in_explanation(self, explainer, human_pipeline_result):
        result = explainer.explain(human_pipeline_result)
        assert "1" in result["explanation"] or "person" in result["explanation"].lower()

    def test_no_human_explanation(self, explainer, no_human_pipeline_result):
        result = explainer.explain(no_human_pipeline_result)
        assert result["success"] is True
        explanation = result["explanation"].lower()
        assert "no human" in explanation or "not detected" in explanation or "empty" in explanation

    def test_context_human_count(self, explainer, human_pipeline_result):
        result  = explainer.explain(human_pipeline_result)
        context = result["context"]
        assert context["human_count"] == 1

    def test_context_env_label(self, explainer, human_pipeline_result):
        result  = explainer.explain(human_pipeline_result)
        context = result["context"]
        assert context["env_label"] == "Large Indoor"

    def test_context_geo_success(self, explainer, human_pipeline_result):
        result  = explainer.explain(human_pipeline_result)
        context = result["context"]
        assert context["geo_success"] is True

    def test_context_room_dimensions(self, explainer, human_pipeline_result):
        result  = explainer.explain(human_pipeline_result)
        context = result["context"]
        assert context["room_length"] == 18.0
        assert context["room_width"]  == 12.0

    def test_context_bg_sources(self, explainer, human_pipeline_result):
        result  = explainer.explain(human_pipeline_result)
        context = result["context"]
        assert len(context["bg_sources"]) > 0

    def test_context_noise_reduction(self, explainer, human_pipeline_result):
        result  = explainer.explain(human_pipeline_result)
        context = result["context"]
        assert context["noise_reduction_db"] == 8.5

    def test_handles_empty_result(self, explainer):
        result = explainer.explain({})
        assert result["success"] is True
        assert result["explanation"]

    def test_handles_missing_detections(self, explainer):
        result = explainer.explain({"environment": {"label": "Unknown"}})
        assert result["success"] is True

    def test_backward_compat_alias(self):
        # app.py imports ExplainerModel — must still work
        model = ExplainerModel(api_key="")
        assert isinstance(model, OnlineExplainer)

    def test_multiple_humans_explanation(self, explainer):
        result_multi = {
            "detections": {
                "human_count": 3,
                "detections" : [
                    {"object_class": "human", "person_index": 1,
                     "zone_label": "Near Zone (0-2m)", "is_moving": True,
                     "estimated_distance_m": 1.5, "overall_confidence": 0.91},
                    {"object_class": "human", "person_index": 2,
                     "zone_label": "Mid Zone (2-5m)", "is_moving": False,
                     "estimated_distance_m": 3.0, "overall_confidence": 0.85},
                    {"object_class": "human", "person_index": 3,
                     "zone_label": "Far Zone (5m+)", "is_moving": False,
                     "estimated_distance_m": 7.0, "overall_confidence": 0.72},
                ]
            },
            "environment": {"label": "Large Indoor", "measurements": {}},
            "geometry"   : {"success": False, "dimensions": None},
            "material_detection": {"label": "Concrete", "confidence": 0.6, "common_scenarios": []},
            "background_characterization": {"detected_sources": []},
            "neural_classification": {"predicted_class": "human", "confidence": 0.88},
            "noise_reduction_db": 5.0,
        }
        result = explainer.explain(result_multi)
        assert result["success"] is True
        assert result["context"]["human_count"] == 3

    def test_api_not_called_without_key(self, explainer, human_pipeline_result):
        # Should fall straight to template without attempting API
        result = explainer.explain(human_pipeline_result)
        assert result["source"] == "template"

    def test_call_api_returns_none_without_key(self, explainer):
        result = explainer._call_api("test prompt")
        assert result is None
