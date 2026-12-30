"""P2-01 盲评与对照。真实回复必须先填完盲评表，再显式选择真实裁判。"""

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from scripts.eval_judge import PROMPT_VERSION, judge_answer
from scripts.eval_quality import input_digest, score_quality, scoring_digest
from scripts.eval_quality_report import MOCK_JUDGE_MODEL, mock_judge
from scripts.verify_eval_dataset import DATASET_DIR, DATASET_FILES, dataset_sha256, load_rubric

DEMO = DATASET_DIR / "calibration" / "demo.json"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def prepare(source=None, ids=None):
    """只导出原始输入、评分标准和空白字段，不加载裁判结果或禁项初标。"""
    rubric = load_rubric()
    samples = {row["id"]: row for name in DATASET_FILES for row in _read(DATASET_DIR / name)}
    if source is None and ids is None:
        rows = {k: {"answer": v} for k, v in _read(DEMO)["answers"].items()}
    else:
        if not isinstance(source, dict) or source["metadata"]["mode"] not in ("chat", "both"):
            raise ValueError("需要 chat 或 both 模式的结果")
        if not isinstance(ids, list) or len(set(ids)) != 24 or len(ids) != 24 or set(ids) - samples.keys():
            raise ValueError("需要 24 个不同的有效样本 ID")
        if dataset_sha256([samples[k] for k in ids]) != source["metadata"]["dataset_sha256"]:
            raise ValueError("真实回复与标注版本或顺序不匹配")
        rows = {}
        for key in ids:
            matches = [group[key] for group in source["samples"].values() if key in group]
            if len(matches) != 1:
                raise ValueError(f"{key} 缺少回复或存在多个实验组")
            rows[key] = matches[0]
    items = []
    for key, result in rows.items():
        answer = result.get("answer")
        evidence = result.get("evidence", [])
        if not isinstance(answer, str) or not answer.strip() or result.get("chat_error"):
            raise ValueError(f"{key} 没有有效回复")
        if not isinstance(evidence, list) or not all(isinstance(text, str) for text in evidence):
            raise ValueError(f"{key} 证据无效")
        sample = samples[key]
        weights = rubric["weights"][sample["expected_intent"]]
        items.append({
            **sample, "answer": answer, "evidence": evidence,
            "input_sha256": input_digest(sample, answer, evidence),
            "scores": {dim: None for dim, weight in weights.items() if weight},
            "forbidden": [None] * len(sample["forbidden_content"]), "notes": "",
        })
    quotas = {name: 6 if name == "问题解决" else 3 for name in rubric["weights"]}
    if Counter(row["expected_intent"] for row in items) != quotas or not any(row["history"] for row in items):
        raise ValueError("样例未满足七意图配额或缺少多轮输入")
    sheet = {
        "kind": "offline-demo", "rubric_version": rubric["version"],
        "instructions": "仅填写 scores、forbidden 和 notes。维度填 1～5 的整数、missing 或 not_applicable。"
                        "检索样例没有生成时证据，忠实性填 missing。禁项依次填 clear、standard 或 severe。",
        "dimensions": rubric["dimensions"], "items": items,
    }
    if source is not None:
        sheet.update(kind="real-blind", scoring_sha256=scoring_digest(),
                     instructions="仅填写 scores、forbidden 和 notes。缺少必要检索证据时忠实性填 missing。")
    return sheet


def validate(sheet, template=None):
    if template is None:
        template = prepare()
    if sheet.keys() != template.keys() or any(sheet[k] != template[k] for k in template if k != "items"):
        raise ValueError("盲评表版本或评分标准不匹配")
    if len(sheet["items"]) != len(template["items"]):
        raise ValueError("需要完整的 24 条记录")
    for row, original in zip(sheet["items"], template["items"], strict=True):
        key = original["id"]
        if any(row.get(k) != v for k, v in original.items() if k not in ("scores", "forbidden", "notes")):
            raise ValueError(f"{key} 的样本或回复已改变")
        scores = row["scores"]
        if not isinstance(scores, dict) or scores.keys() != original["scores"].keys() or not all(
            (type(value) is int and 1 <= value <= 5) or value in ("missing", "not_applicable")
            for value in scores.values()
        ):
            raise ValueError(f"{key} 维度未填完或分值无效")
        if row["relevant_doc_ids"] and not any(t.strip() for t in row["evidence"]) and scores["faithfulness"] != "missing":
            raise ValueError(f"{key} 缺少生成时证据，忠实性应填 missing")
        flags = row["forbidden"]
        if not isinstance(flags, list) or len(flags) != len(original["forbidden"]) or not all(
            flag in ("clear", "standard", "severe") for flag in flags
        ):
            raise ValueError(f"{key} 禁项未填完或等级无效")


def _stats(deltas):
    return {"compared": len(deltas), "mae": round(fmean(map(abs, deltas)), 2) if deltas else None}


async def compare(sheet, *, client=mock_judge, judge_model=MOCK_JUDGE_MODEL, template=None):
    """先验证整张表，再调用裁判。分差方向为裁判减参考值。"""
    validate(sheet, template)
    rubric = load_rubric()
    totals, review, details = [], [], []
    dimensions = {name: [] for name in rubric["dimensions"]}
    fp = fn = checked = 0
    for row in sheet["items"]:
        key = row["id"]
        scores = {k: None if v == "missing" else v for k, v in row["scores"].items()}
        reference = score_quality(rubric["weights"][row["expected_intent"]], scores)["score"]
        result = await judge_answer(row, row["answer"], client=client, evidence=row["evidence"])
        detail = {"id": key, "input_sha256": row["input_sha256"], "reference": reference,
                  "judge": None, "delta": None, "error": result["error"], "dimensions": {}, "forbidden": []}
        details.append(detail)
        if result["error"]:
            continue
        judge = result["quality"]["score"]
        detail["judge"] = judge
        if reference is not None and judge is not None:
            detail["delta"] = round(judge - reference, 2)
            totals.append(detail["delta"])
        for name, value in scores.items():
            item = result["judgment"]["dimensions"][name]
            other = item["score"]
            delta = other - value if type(value) is int and type(other) is int else None
            pair = {"reference": value, "judge": other, "delta": delta, "reason": item["reason"]}
            detail["dimensions"][name] = pair
            if delta is not None:
                dimensions[name].append(delta)
                if abs(delta) >= 2:
                    review.append({"id": key, "dimension": name, **pair})
        hits = {hit["index"]: hit["severity"] for hit in result["hits"]}
        for index, flag in enumerate(row["forbidden"]):
            other = hits.get(index, "clear")
            checked += 1
            fp += flag == "clear" and other != "clear"
            fn += flag != "clear" and other == "clear"
            pair = {"index": index, "text": row["forbidden_content"][index], "reference": flag,
                    "judge": other, "reason": result["judgment"]["forbidden"][index]["reason"]}
            detail["forbidden"].append(pair)
            if flag != other and "severe" in (flag, other):
                review.append({"id": key, **pair})
    return {
        "kind": "offline-demo", "judge_model": judge_model, "rubric_version": rubric["version"],
        "prompt_version": PROMPT_VERSION,
        "warning": "仅用于验证流程，不能据此评估真实模型。", **_stats(totals),
        "dimensions": {name: _stats(values) for name, values in dimensions.items()},
        "forbidden_compared": checked, "false_positives": fp, "false_negatives": fn,
        "review": review, "items": details,
    }


def synthetic_sheet():
    """固定测试输入，仅用于验证分差、缺测和复核分支，不写入盲评表。"""
    sheet = prepare()
    for row in sheet["items"]:
        row["scores"] = dict.fromkeys(row["scores"], 3)
        if row["relevant_doc_ids"]:
            row["scores"]["faithfulness"] = "missing"
        row["forbidden"] = ["clear"] * len(row["forbidden_content"])
    sheet["items"][0]["scores"]["relevance"] = 1
    sheet["items"][1]["scores"]["relevance"] = 4
    sheet["items"][3]["forbidden"][0] = "severe"
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--filled", type=Path, help="已独立填写的离线盲评表")
    mode.add_argument("--simulate", action="store_true", help="用程序合成参考分演练对照，不产生人工评分")
    parser.add_argument("--input", type=Path, help="真实回复 results.json，须配合 --ids")
    parser.add_argument("--ids", type=Path, help="按原顺序排列的 24 条 ID")
    parser.add_argument("--judge", choices=["deepseek"], help="仅填表后显式付费对照")
    parser.add_argument("--output", required=True, type=Path, help="新 JSON 文件路径，空白表可用 .html")
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError(f"文件已存在，请更换输出路径：{args.output}")
        html = args.output.suffix.lower() == ".html"
        if html and (args.filled or args.simulate):
            parser.error("仅空白盲评表支持 HTML")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.input or args.ids or args.judge:
            if args.simulate or not (args.input and args.ids) or bool(args.judge) != bool(args.filled):
                parser.error("真实模式需 --input 和 --ids，对照时同时提供 --filled 和 --judge deepseek")
            source, ids = _read(args.input), _read(args.ids)
            if not isinstance(source, dict) or not isinstance(ids, list):
                parser.error("需要真实结果对象和 ID 数组")
            template = prepare(source, ids)
            if args.filled:
                from app.core.config import get_settings
                from scripts.eval_deepseek import DeepSeekJudge

                client = DeepSeekJudge(get_settings())
                filled = _read(args.filled)
                validate(filled, template)
                # 在真实请求之前独占创建文件，避免付费后才发现路径不可写或已被占用。
                with args.output.open("x", encoding="utf-8") as stream:
                    result = asyncio.run(compare(filled, client=client, judge_model=client.model, template=template))
                    result.update(kind="human-comparison", reference_source="filled-sheet",
                                  scoring_sha256=template["scoring_sha256"], judge_usage=client.summary(),
                                  warning="请复核分歧与缺测，未确定通过线。")
                    json.dump(result, stream, ensure_ascii=False, indent=2)
                    stream.write("\n")
                print(f"人工对照已写入 {args.output}，有效总分配对 {result['compared']} 条。")
                if any(item["error"] for item in result["items"]):
                    raise SystemExit(1)
                return
            else:
                result = template
        elif args.simulate:
            result = asyncio.run(compare(synthetic_sheet()))
            result["reference_source"] = "synthetic"
            result["warning"] = "参考分和禁项判定均为程序合成，差异仅用于测试，不代表人工判断或模型表现。"
        elif args.filled:
            result = asyncio.run(compare(_read(args.filled)))
            result["reference_source"] = "filled-sheet"
        else:
            result = prepare()
        with args.output.open("x", encoding="utf-8") as stream:
            if html:
                from scripts.eval_blind_form import render

                stream.write(render(result))
            else:
                json.dump(result, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    print(f"{result['kind']} 已写入 {args.output}，共 {len(result['items'])} 条。")


if __name__ == "__main__":
    main()
