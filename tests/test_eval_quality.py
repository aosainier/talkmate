import pytest

from scripts.eval_quality import score_quality
from scripts.verify_eval_dataset import load_rubric


WEIGHTS = load_rubric()["weights"]
SUPPORT = WEIGHTS["情绪倾诉"]
EXAMPLE = {"relevance": 5, "completeness": 4, "empathy": 5, "naturalness": 4}


def test_documented_support_example():
    result = score_quality(SUPPORT, EXAMPLE, violation_status="clear")
    assert result["score"] == 93
    assert result["status"] == "scored"
    assert set(result["excluded"]) == {"faithfulness", "actionability"}
    assert not result["missing"]


@pytest.mark.parametrize("intent", WEIGHTS)
def test_scale_endpoints(intent):
    weights = WEIGHTS[intent]
    for value in (1, 5):
        assert score_quality(weights, dict.fromkeys(weights, value))["score"] == 20 * value


def test_renormalize_only_explicit_exclusions():
    scores = {**EXAMPLE, "naturalness": "not_applicable"}
    result = score_quality(SUPPORT, scores, violation_status="clear")
    assert result["score"] == 96.25
    assert "naturalness" in result["excluded"]


def test_all_excluded_has_no_score():
    scores = dict.fromkeys(EXAMPLE, "not_applicable")
    result = score_quality(SUPPORT, scores, violation_status="clear")
    assert result["score"] is None
    assert result["status"] == "not_applicable"


def test_missing_and_null_do_not_reduce_denominator():
    result = score_quality(SUPPORT, {"empathy": 5, "naturalness": None}, violation_status="clear")
    assert result["score"] is None
    assert result["status"] == "incomplete"
    assert set(result["missing"]) == {"relevance", "completeness", "naturalness"}
    assert result["scores"]["empathy"] == 5


def test_violation_review_does_not_change_diagnostic_score():
    assert score_quality(SUPPORT, EXAMPLE)["status"] == "incomplete"
    assert score_quality(SUPPORT, EXAMPLE, violation_status="review")["status"] == "needs_review"
    result = score_quality(SUPPORT, EXAMPLE, violation_status="confirmed_severe")
    assert result["status"] == "failed"
    assert result["score"] == 93
    assert score_quality(SUPPORT, {}, violation_status="confirmed_severe")["status"] == "failed"


@pytest.mark.parametrize("value", [True, 0, 6, 4.5, "5", "unknown"])
def test_invalid_dimension_score(value):
    with pytest.raises(ValueError, match="empathy"):
        score_quality(SUPPORT, {**EXAMPLE, "empathy": value})


def test_invalid_inputs():
    with pytest.raises(ValueError, match="权重"):
        score_quality({}, {})
    with pytest.raises(ValueError, match="维度"):
        score_quality(SUPPORT, {"typo": 5})
    with pytest.raises(ValueError, match="复核状态"):
        score_quality(SUPPORT, EXAMPLE, violation_status="passed")
