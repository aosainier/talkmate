"""在本地合成报告上验证基线对照，不调用模型。"""

import json
import sys
from collections import Counter
from copy import deepcopy

import pytest

from scripts.eval_baseline import compare, demo_pair, main
from scripts.eval_calibration import prepare


def test_holdout_is_balanced_and_excludes_calibration_from_all_counts():
    before, after = demo_pair()
    calibration = {row["id"]: row for row in prepare()["items"]}
    rows = {key: row for group in before["samples"].values() for key, row in group.items()}
    assert len(rows) == 14
    assert not rows.keys() & calibration.keys()
    assert Counter(row["expected_intent"] for row in rows.values()) == dict.fromkeys(
        {row["expected_intent"] for row in calibration.values()}, 2
    )
    # 混入两侧都有的校准 ID，确保排除发生在计数及配对之前。
    for report in (before, after):
        report["samples"]["纯路由样本"]["RTE-001"] = {**calibration["RTE-001"], "error": "timeout"}
    result = compare(before, after)
    assert result["calibration_source"] == "demo"
    assert result["calibration_ids"] == sorted(calibration)
    assert result["eligible_unique"] == 84
    assert result["kind"] == "offline-demo"
    assert result["threshold"] is None and result["baseline_frozen"] is False
    routes = result["groups"]["纯路由样本"]
    assert routes["excluded_ids"] == ["RTE-001"]
    assert routes["before"] == {"valid": 11, "failed": 1, "missing": 0, "absent": 0, "review": 0}
    assert routes["after"] == {"valid": 9, "failed": 1, "missing": 1, "absent": 0, "review": 1}
    assert routes["paired"] == 8
    assert result["paired_observations"] == result["paired_unique"] == 9


def _explicit_ids():
    return ["RTE-002" if row["id"] == "RTE-001" else row["id"] for row in prepare()["items"]]


def test_explicit_ids_replace_demo_exclusions_without_freezing():
    before, after = demo_pair()
    for report in (before, after):
        report["samples"]["纯路由样本"]["RTE-001"] = {"error": "timeout"}
    result = compare(before, after, calibration_ids=_explicit_ids())
    routes = result["groups"]["纯路由样本"]
    assert result["calibration_source"] == "explicit"
    assert routes["excluded_ids"] == ["RTE-002"]
    assert routes["skipped"]["RTE-001"] == {"before": "failed", "after": "failed"}
    assert result["paired_unique"] == 8
    assert not result["baseline_frozen"] and result["threshold"] is None


@pytest.mark.parametrize("replace", ["UNKNOWN", "RTE-005", "RTE-010", 2])
def test_invalid_explicit_calibration_ids(replace):
    ids = _explicit_ids()
    ids[ids.index("RTE-002")] = replace
    with pytest.raises(ValueError, match="校准清单"):
        compare(*demo_pair(), calibration_ids=ids)


@pytest.mark.parametrize("valid", [True, False])
def test_cli_uses_explicit_ids_for_simulation_or_refuses_null(tmp_path, monkeypatch, valid):
    source, output = tmp_path / "ids.json", tmp_path / "diff.json"
    ids = _explicit_ids() if valid else None
    source.write_text(json.dumps(ids), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["eval_baseline", "--simulate", "--calibration-ids", str(source),
                                     "--output", str(output)])
    if not valid:
        with pytest.raises(SystemExit):
            main()
        assert not output.exists()
        return
    main()
    report = json.loads(output.read_bytes())
    assert report["calibration_source"] == "explicit"
    assert report["kind"] == "offline-demo"
    assert report["calibration_ids"] == sorted(ids)
    assert report["observed_unique"] == 14
    assert "RTE-001" in report["groups"]["纯路由样本"]["pairs"]
    assert all(not group["excluded_ids"] for group in report["groups"].values())


def test_deltas_use_only_valid_pairs_within_the_same_group():
    before, after = demo_pair()
    name = "模拟检索组"
    left, right = before["samples"][name], after["samples"][name]
    key, other = left
    assert left[key]["answer"] != right[key]["answer"]
    stats = compare(before, after)["groups"][name]
    assert stats["paired"] == 1
    assert stats["pairs"][key]["before"] == 60
    assert stats["pairs"][key]["after"] == 64
    assert stats["pairs"][key]["delta"] == stats["mean_delta"] == 4
    assert stats["skipped"][other] == {"before": "missing", "after": "valid"}
    assert compare(after, before)["groups"][name]["mean_delta"] == -4

    # 同一 ID 调换分组时，两边都不再有有效配对，不能跨组补齐。
    after["samples"]["另一组"] = {key: right.pop(key)}
    groups = compare(before, after)["groups"]
    assert groups[name]["after"]["absent"] == 1
    assert groups["另一组"]["before"]["absent"] == 1
    for group in (name, "另一组"):
        assert groups[group]["paired"] == 0
        assert groups[group]["mean_delta"] is None


def test_diagnostic_score_of_confirmed_failure_is_not_paired():
    before, after = demo_pair()
    left = before["samples"]["模拟检索组"]
    key = next(iter(left))
    left[key]["quality"].update(status="failed", violation_status="confirmed_severe")
    assert left[key]["quality"]["score"] == 60
    stats = compare(before, after)["groups"]["模拟检索组"]
    assert stats["before"]["failed"] == 1
    assert stats["skipped"][key] == {"before": "failed", "after": "valid"}
    assert stats["mean_delta"] is None


@pytest.mark.parametrize("field", ["rubric_version", "prompt_version", "judge_model", "scoring_sha256"])
def test_changed_judging_rules_are_rejected(field):
    before, after = demo_pair()
    after["metadata"][field] = "changed"
    with pytest.raises(ValueError):
        compare(before, after)


@pytest.mark.parametrize("field", ["user_query", "answer", "input_sha256"])
def test_mismatched_labels_or_stale_input_digest_are_rejected(field):
    before, _ = demo_pair()
    after = deepcopy(before)
    row = next(iter(after["samples"]["模拟检索组"].values()))
    row[field] = "changed"
    with pytest.raises(ValueError):
        compare(before, after)
