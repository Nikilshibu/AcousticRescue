"""
Tests for confidence_scorer.py
"""
import pytest
from src.pipeline.confidence_scorer import ConfidenceScorer


@pytest.fixture
def scorer():
    return ConfidenceScorer()


class TestScoreDetection:

    def test_high_confidence_human_is_confirmed(self, scorer):
        detection = {
            "object_class"      : "human",
            "overall_confidence": 0.95,
            "is_moving"         : False,
            "evidence"          : {"proof": "Fundamental 150Hz + 5 harmonics"}
        }
        result = scorer.score_detection(detection)
        assert result["status"] == ConfidenceScorer.STATUS_CONFIRMED

    def test_medium_confidence_human_is_probable(self, scorer):
        detection = {
            "object_class"      : "human",
            "overall_confidence": 0.55,
            "is_moving"         : False,
            "evidence"          : {"proof": "Weak signal"}
        }
        result = scorer.score_detection(detection)
        assert result["status"] in [
            ConfidenceScorer.STATUS_PROBABLE,
            ConfidenceScorer.STATUS_INSUFFICIENT
        ]

    def test_low_confidence_is_insufficient(self, scorer):
        detection = {
            "object_class"      : "human",
            "overall_confidence": 0.10,
            "is_moving"         : False,
            "evidence"          : {"proof": "Very weak signal"}
        }
        result = scorer.score_detection(detection)
        assert result["status"] == ConfidenceScorer.STATUS_INSUFFICIENT

    def test_confirmed_human_has_critical_alert(self, scorer):
        detection = {
            "object_class"      : "human",
            "overall_confidence": 0.95,
            "is_moving"         : True,
            "evidence"          : {"proof": "Strong harmonic signal"}
        }
        result = scorer.score_detection(detection)
        assert result["alert_level"] == "CRITICAL"

    def test_show_on_map_true_for_confirmed(self, scorer):
        detection = {
            "object_class"      : "human",
            "overall_confidence": 0.95,
            "is_moving"         : False,
            "evidence"          : {"proof": "Signal detected"}
        }
        result = scorer.score_detection(detection)
        assert result["show_on_map"] is True

    def test_show_on_map_false_for_insufficient(self, scorer):
        detection = {
            "object_class"      : "human",
            "overall_confidence": 0.05,
            "is_moving"         : False,
            "evidence"          : {"proof": "Noise only"}
        }
        result = scorer.score_detection(detection)
        assert result["show_on_map"] is False

    def test_electronic_confirmed_has_info_alert(self, scorer):
        detection = {
            "object_class"      : "electronic",
            "overall_confidence": 0.88,
            "is_moving"         : False,
            "evidence"          : {"proof": "Fan at 120Hz"}
        }
        result = scorer.score_detection(detection)
        if result["status"] == ConfidenceScorer.STATUS_CONFIRMED:
            assert result["alert_level"] == "INFO"

    def test_display_message_contains_class(self, scorer):
        detection = {
            "object_class"      : "human",
            "overall_confidence": 0.95,
            "is_moving"         : False,
            "evidence"          : {"proof": "Detected"}
        }
        result = scorer.score_detection(detection)
        assert "HUMAN" in result["display_message"].upper()

    def test_moving_detection_message(self, scorer):
        detection = {
            "object_class"      : "human",
            "overall_confidence": 0.95,
            "is_moving"         : True,
            "evidence"          : {"proof": "Detected"}
        }
        result = scorer.score_detection(detection)
        assert "MOVING" in result["display_message"]

    def test_stationary_detection_message(self, scorer):
        detection = {
            "object_class"      : "human",
            "overall_confidence": 0.95,
            "is_moving"         : False,
            "evidence"          : {"proof": "Detected"}
        }
        result = scorer.score_detection(detection)
        assert "STATIONARY" in result["display_message"]


class TestScoreGeometry:

    def test_successful_geometry_confirmed(self, scorer):
        geo = {
            "success"   : True,
            "confidence": 0.80,
            "dimensions": {"length_m": 15.0, "width_m": 10.0, "height_m": 4.0}
        }
        result = scorer.score_geometry(geo)
        assert result["status"] in [
            ConfidenceScorer.STATUS_CONFIRMED,
            ConfidenceScorer.STATUS_PROBABLE
        ]

    def test_failed_geometry_insufficient(self, scorer):
        geo = {"success": False, "confidence": 0.0, "dimensions": None}
        result = scorer.score_geometry(geo)
        assert result["status"] == ConfidenceScorer.STATUS_INSUFFICIENT
        assert result["show_on_map"] is False

    def test_confirmed_geometry_show_on_map(self, scorer):
        geo = {
            "success"   : True,
            "confidence": 0.85,
            "dimensions": {"length_m": 10.0, "width_m": 8.0, "height_m": 3.0}
        }
        result = scorer.score_geometry(geo)
        assert result["show_on_map"] is True

    def test_geometry_dimensions_in_message(self, scorer):
        geo = {
            "success"   : True,
            "confidence": 0.85,
            "dimensions": {"length_m": 10.0, "width_m": 8.0, "height_m": 3.0}
        }
        result = scorer.score_geometry(geo)
        if result["status"] == ConfidenceScorer.STATUS_CONFIRMED:
            assert "10.0" in result["display_message"] or "10" in result["display_message"]


class TestScoreMaterial:

    def test_high_confidence_material_confirmed(self, scorer):
        material = {"confidence": 0.80, "label": "Concrete"}
        result   = scorer.score_material(material)
        assert result["status"] == ConfidenceScorer.STATUS_CONFIRMED

    def test_low_confidence_material_insufficient(self, scorer):
        material = {"confidence": 0.20, "label": "Unknown"}
        result   = scorer.score_material(material)
        assert result["status"] == ConfidenceScorer.STATUS_INSUFFICIENT

    def test_material_label_in_message(self, scorer):
        material = {"confidence": 0.80, "label": "Concrete"}
        result   = scorer.score_material(material)
        assert "Concrete" in result["display_message"]


class TestProcessPipeline:

    def test_process_with_human_detection(self, scorer):
        pipeline = {
            "geometry"  : {"success": True, "confidence": 0.75,
                           "dimensions": {"length_m": 10.0, "width_m": 8.0, "height_m": 3.0}},
            "detections": [{
                "object_class"      : "human",
                "overall_confidence": 0.94,
                "is_moving"         : False,
                "evidence"          : {"proof": "Confirmed signal"}
            }],
            "material"  : {"confidence": 0.70, "label": "Concrete"}
        }
        result = scorer.process(pipeline)
        assert result["has_confirmed_humans"] is True
        assert result["alert_level"] == "CRITICAL"
        assert result["human_count"] >= 1

    def test_process_no_detection(self, scorer):
        pipeline = {
            "geometry"  : {"success": False, "confidence": 0.0, "dimensions": None},
            "detections": [],
            "material"  : {"confidence": 0.20, "label": "Unknown"}
        }
        result = scorer.process(pipeline)
        assert result["has_confirmed_humans"] is False
        assert result["alert_level"] == "NONE"
        assert result["human_count"] == 0

    def test_process_returns_summary(self, scorer):
        pipeline = {"geometry": None, "detections": [], "material": None}
        result   = scorer.process(pipeline)
        assert "summary" in result
        assert result["summary"]

    def test_critical_alert_with_confirmed_human(self, scorer):
        pipeline = {
            "geometry"  : None,
            "detections": [{
                "object_class"      : "human",
                "overall_confidence": 0.95,
                "is_moving"         : False,
                "evidence"          : {"proof": "Detected"}
            }],
            "material": None
        }
        result = scorer.process(pipeline)
        if result["has_confirmed_humans"]:
            assert result["alert_level"] == "CRITICAL"
            assert "CRITICAL" in result["summary"] or "human" in result["summary"].lower()

    def test_warning_with_probable_detection(self, scorer):
        pipeline = {
            "geometry"  : None,
            "detections": [{
                "object_class"      : "human",
                "overall_confidence": 0.55,
                "is_moving"         : False,
                "evidence"          : {"proof": "Weak signal"}
            }],
            "material": None
        }
        result = scorer.process(pipeline)
        if any(d["status"] == ConfidenceScorer.STATUS_PROBABLE
               for d in result["detections"]):
            assert result["alert_level"] == "WARNING"

    def test_multiple_humans_counted(self, scorer):
        pipeline = {
            "geometry"  : None,
            "detections": [
                {"object_class": "human", "overall_confidence": 0.94,
                 "is_moving": False, "evidence": {"proof": "Person 1"}},
                {"object_class": "human", "overall_confidence": 0.88,
                 "is_moving": True,  "evidence": {"proof": "Person 2"}},
            ],
            "material": None
        }
        result = scorer.process(pipeline)
        assert result["human_count"] == 2
