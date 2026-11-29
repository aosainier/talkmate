"""成长轨迹（REQ-08）：默认以文字时间线展示用户积累的成长记录。

业务目的：
- 汇聚三类成长数据：已确认的个人 Memory（沟通习惯/问题/反馈）、已存档的
  沟通评分（单次/长期）、模拟练习及其复盘要点；
- 数据由 API 层按用户注入（chat.store.load_growth_timeline），本模块只做
  纯程序渲染——零模型调用，确定性内容由程序控制（约束 #6）；
- 评分仍需主动索要（REQ-08）：时间线只展示既有记录，不主动给用户打分，
  尾部仅附一句"想看评分随时说"的引导。
"""

# 记录类型 -> 时间线标签
KIND_LABELS = {"memory": "个人记录", "score": "沟通评分", "simulation": "模拟练习"}

_EMPTY_TIMELINE = (
    "【成长轨迹】\n"
    "还没有可展示的成长记录。聊几句并确认一条个人记录、做一次复盘或评分、"
    "或完成一次模拟练习，都会积累在这里，之后随时可以回来看。"
)
_SCORE_HINT = (
    "（以上是积累的文字记录；想了解当前表现评分的话，"
    "随时说「给这次聊天打个分」或「打个长期分」。）"
)


def format_growth_timeline(records: list[dict]) -> str:
    """把成长记录渲染为按时间排列的文字时间线（纯程序，无模型调用）。"""
    if not records:
        return _EMPTY_TIMELINE
    lines = ["【成长轨迹】（按时间排列）", ""]
    for record in sorted(records, key=lambda item: str(item.get("date") or "")):
        kind = record.get("kind")
        label = KIND_LABELS.get(kind, str(kind) if kind else "记录")
        lines.append(f"- {record.get('date', '')} 【{label}】{record.get('title', '')}")
        detail = str(record.get("detail") or "").strip()
        if detail:
            lines.append(f"  {detail}")
    lines += ["", _SCORE_HINT]
    return "\n".join(lines)
