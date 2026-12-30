import json

import pytest

from scripts.verify_eval_dataset import load_rubric


def test_emotional_support_weights():
    weights = load_rubric()["weights"]["情绪倾诉"]
    assert weights["actionability"] == weights["faithfulness"] == 0
    assert weights["empathy"] == 40


@pytest.mark.parametrize(("change", "message"), [
    (lambda r: r["weights"].pop("模拟练习"), "七种意图"),
    (lambda r: r["weights"]["问题解决"].pop("empathy"), "权重维度"),
    (lambda r: r["weights"]["问题解决"].update(empathy=11), "合计"),
    (lambda r: r["weights"]["问题解决"].update(empathy=-1, naturalness=21), "非负整数"),
    (lambda r: r["weights"]["问题解决"].update(empathy=True, naturalness=19), "非负整数"),
    (lambda r: r["dimensions"]["empathy"]["anchors"].pop("3"), "评分标准"),
])
def test_invalid_rubric(tmp_path, change, message):
    rubric = load_rubric()
    change(rubric)
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(rubric), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_rubric(path)
