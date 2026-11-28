"""沟通评分（REQ-05）：单次/长期两种、动态维度、证据与标准、人格红线。

业务目的：
- 用户主动要求时才评分（默认不主动评分由意图路由与 normal_chat 提示词共同保证）；
- 单次聊天评分：材料是当前会话的对话记录；
- 长期沟通能力评分：材料是该用户已存档的单次评分摘要（跨会话、可比较），
  由 API 层注入 State.score_history；积累不足（少于 MIN_LONG_TERM_SCORES 次）
  时由程序拒绝并说明，不调模型编造分数；
- 落实 REQ-05 的程序化规则：
  * 评分维度按聊天场景从六维度池动态选取；
  * 模型输出从宽解析（维度为自由文本、分数为数值、证据可为空字符串），
    收紧全部交给程序：维度白名单匹配（人格/情商等越界维度一律剔除）、
    分数四舍五入截断到 1~5、空证据/空标准说明剔除、同维度去重；
    真实模型对严格 schema 的解析失败率不低（步骤 19 冒烟实测），从宽 + 程序收紧
    比严格 schema + 解析失败降级更能保住一次可用评分；
  * 综合分由程序计算（维度均分），scope 由请求决定，模型填写仅作参考；
  * 绝不评分人格/情商/个人价值——白名单是程序闸门，不依赖模型自觉；
- 结构化评分不可用或过滤后无有效项时降级为普通文本点评（不给分数、不入档）。
"""

from statistics import mean
from typing import Literal, get_args

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from app.agent.analysis import Dimension
from app.core.llm import get_llm

ScoreScope = Literal["single", "long_term"]

# 长期评分的可比数据门槛：至少这么多次已存档单次评分（REQ-05"积累足够、可比较"）。
MIN_LONG_TERM_SCORES = 3

# 维度白名单（REQ-05"绝不评分人格/情商/个人价值"的落地：程序闸门）
_VALID_DIMENSIONS = set(get_args(Dimension))


class DimensionScore(BaseModel):
    """单个维度的评分。

    字段类型从宽（自由文本维度、数值分数、可空证据），由模型自由填写，
    白名单匹配、截断、剔除全部由 _apply_program_rules 收紧（约束 #6）：
    严格约束（Literal/min_length）会让解析失败炸掉整次评分，只剩降级点评。
    """

    dimension: str  # 程序按六维度白名单匹配，越界（人格/情商等）一律剔除
    score: float  # 程序四舍五入并截断到 1~5 整数
    evidence: str = ""  # 对话中的具体行为、简短原话或历史记录条目；程序剔除空证据
    comment: str = ""  # 该分数对应的评分标准说明


class ChatScore(BaseModel):
    """结构化评分结论（存档内容；scope 由请求强制覆盖，overall 由程序计算）。"""

    scope: str = "single"  # 模型填写仅作参考，程序按请求覆盖
    focused_topic: str | None = None
    items: list[DimensionScore] = []  # 程序过滤后只保留场景内且有依据的维度
    standards: list[str] = []  # 评分标准说明（程序保证非空）
    limitations: list[str] = []  # 局限说明（程序保证非空）
    overall: float | None = None  # 程序计算的维度均分，模型不填


_SCORE_PROMPT = """你是 TalkMate 沟通教练的评分模块。用户主动要求评分，请给出结构化评分。
硬性规则：
1. 从六个维度中按聊天场景动态选取有依据的维度（1~6 个，宁缺毋滥，场景不涉及的不要选）：
   表达清晰度、话题延续能力、情绪理解与回应、双向交流能力、沟通分寸、尊重与边界意识；
2. score 为 1~5 的整数；evidence 单次评分引用对话中的具体行为或简短原话，
   长期评分引用历史评分记录中的具体条目；comment 说明这个分数对应的评分标准；
3. standards 说明评分标准（1~5 各代表什么），limitations 说明本次评分的局限；
4. 绝不给用户的人格、情商或个人价值打分；comment 只描述可观察的表达行为；
5. focused_topic 仅当用户指定了聚焦的具体方面时填写；
6. scope=single 时材料是一次对话记录；scope=long_term 时材料是跨会话的历史评分摘要，
   能看出趋势时可在 comment 中指出，但必须引用具体记录。"""

_DEGRADED_PROMPT = """用户请求沟通评分，但结构化评分暂时不可用。
请基于对话材料写一段简短的文字点评：概括用户表达上的两三个具体特点（引用原话），
再说明本次不给出分数、稍后重试可获得结构化评分。语气温和，不评价人格与个人价值。"""


def _score_history_text(history: list[dict]) -> str:
    """把 API 层注入的单次评分摘要渲染成模型可读的材料。"""

    def item_text(item: dict) -> str:
        evidence = str(item.get("evidence") or "").strip() or "（无证据摘要）"
        return f"{item.get('dimension')} {item.get('score')}分（依据：{evidence}）"

    lines = []
    for record in history:
        items = "；".join(item_text(item) for item in record.get("items") or [])
        overall = record.get("overall")
        overall_text = f"，综合 {overall} 分" if isinstance(overall, (int, float)) else ""
        lines.append(f"- {record.get('date', '未知日期')} 的单次评分{overall_text}：{items}")
    return "\n".join(lines)


def generate_chat_score(scope: ScoreScope, material: list) -> ChatScore:
    """生成结构化评分并施加程序规则。

    scope=single 时 material 是对话消息列表；scope=long_term 时
    material 是已存档单次评分摘要（State.score_history）。
    结构化调用失败或规则过滤后无有效项时抛出异常，由节点走降级路径。
    """
    if scope == "long_term":
        material_text = _score_history_text(material)
        source_note = "材料是该用户跨会话的历史单次评分摘要。"
    else:
        material_text = _transcript(material)
        source_note = "材料是一次完整的对话记录。"
    result = get_llm().with_structured_output(ChatScore).invoke(
        [
            SystemMessage(content=_SCORE_PROMPT),
            HumanMessage(content=f"评分材料：\n{material_text}\n\n{source_note}"),
        ]
    )
    if result is None:
        raise ValueError("评分生成返回为空")
    return _apply_program_rules(result, scope)


def _match_dimension(raw: str) -> str | None:
    """把模型写的维度名匹配到白名单；人格/情商等越界名称返回 None。"""
    text = (raw or "").strip()
    if text in _VALID_DIMENSIONS:
        return text
    for valid in _VALID_DIMENSIONS:
        if valid in text:  # 容忍"表达清晰度方面做得不错"这类附加描述
            return valid
    return None


def _apply_program_rules(score: ChatScore, scope: str) -> ChatScore:
    """程序收紧模型输出并强制 REQ-05 规则，不依赖模型自觉（约束 #6）。"""
    items, seen = [], set()
    for item in score.items:
        dimension = _match_dimension(item.dimension)
        if dimension is None:
            continue  # 人格/情商等越界维度一律剔除（REQ-05 红线）
        if not item.evidence.strip() or not item.comment.strip():
            continue  # 没有证据或标准说明的评分无效
        if dimension in seen:
            continue  # 同维度去重
        rating = max(1, min(5, int(round(item.score))))
        items.append(item.model_copy(update={"dimension": dimension, "score": rating}))
        seen.add(dimension)
    if not items:
        raise ValueError("评分过滤后没有有效项")  # 节点据此走降级路径
    standards = score.standards or [
        "按 1~5 分评级：5=该场景下做法明显有效，4=良好，3=基本可行，"
        "2=效果有限，1=明显妨碍对话。"
    ]
    limitations = score.limitations or [
        "评分只基于有限的对话样本，反映的是记录中的表现，"
        "不代表长期稳定的沟通能力，更不构成对人格或个人价值的评价。"
    ]
    return score.model_copy(
        update={
            "scope": scope,  # scope 由请求决定，不信模型填写
            "items": items,
            "standards": standards,
            "limitations": limitations,
            "overall": round(mean(item.score for item in items), 1),
        }
    )


def long_term_refusal(count: int) -> str:
    """历史数据不足时的程序拒绝文案（REQ-05：长期评分需要积累足够、可比较的数据）。"""
    have = f"目前只有 {count} 次单次评分记录" if count else "目前还没有单次评分记录"
    return (
        "【暂不具备长期评分条件】\n"
        f"长期沟通能力评分需要足够、可比较的历史数据（至少 {MIN_LONG_TERM_SCORES} 次"
        f"已存档的单次聊天评分），{have}。\n"
        "可以先对我们聊过的会话说「给这次聊天打个分」，积累几次后再来评长期表现。"
    )


def degraded_score(messages: list) -> str:
    """结构化评分不可用时的文本降级：一次普通生成，不给分数。"""
    try:
        response = get_llm().invoke(
            [
                SystemMessage(content=_DEGRADED_PROMPT),
                HumanMessage(content=f"对话材料：\n{_transcript(messages)}"),
            ]
        )
        text = response.content if isinstance(response.content, str) else str(response.content)
    except Exception:
        text = "这次评分没能生成成功，稍后再试一次吧。"
    return text.strip() or "评分暂时没有生成成功。"


def format_score(score: ChatScore) -> str:
    """把结构化评分渲染为面向用户的聊天文本。"""

    def bullets(items: list[str]) -> list[str]:
        return [f"- {item}" for item in items]

    scope_label = "单次聊天评分" if score.scope == "single" else "长期沟通能力评分"
    lines = [f"【{scope_label}】", ""]
    if score.focused_topic:
        lines += [f"（聚焦：{score.focused_topic}）", ""]
    lines += [
        f"【综合评分】{score.overall}/5（{len(score.items)} 个维度的均分，由程序计算）",
        "",
        "—— 分项评分 ——",
    ]
    for item in score.items:
        lines += [
            f"【{item.dimension}】{item.score}/5　{item.comment}",
            f"  依据：{item.evidence}",
            "",
        ]
    lines += ["【评分标准】"] + bullets(score.standards) + [""]
    lines += ["【本次评分的局限】"] + bullets(score.limitations)
    return "\n".join(lines).strip()


def _transcript(messages: list) -> str:
    usable = [m for m in messages if isinstance(m, (HumanMessage, AIMessage))]
    return "\n".join(
        f"{'用户' if isinstance(m, HumanMessage) else '助手'}: {_content_text(m)}"
        for m in usable
    )


def _content_text(message) -> str:
    content = message.content
    return content if isinstance(content, str) else str(content)
