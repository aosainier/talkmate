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
    真实模型面对过严 Schema 时易触发解析失败，采用“宽 Schema + 程序后置收紧”
    比硬性拒绝降级更能保住一次可用评分；
  * 综合分由程序计算（维度均分），scope 由请求决定，模型填写仅作参考；
  * 绝不评分人格/情商/个人价值——白名单是程序闸门，不依赖模型自觉；
- 结构化评分不可用或过滤后无有效项时降级为普通文本点评（不给分数、不入档）。
"""

from difflib import SequenceMatcher
import re
from statistics import mean
from typing import Literal, get_args

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from app.agent.analysis import Dimension
from app.core.llm import get_llm, without_thinking_for_simple_request

ScoreScope = Literal["single", "long_term"]

# 长期评分的可比数据门槛：至少这么多次已存档单次评分（REQ-05"积累足够、可比较"）。
MIN_LONG_TERM_SCORES = 3

# 维度白名单（REQ-05"绝不评分人格/情商/个人价值"的落地：程序闸门）
_VALID_DIMENSIONS = set(get_args(Dimension))
# 原话引用模糊匹配阈值：既容忍模型轻微省略标点/语气词，也拦截编造句子。
_MIN_EVIDENCE_SIMILARITY = 0.72
_MIN_QUOTE_CHARS = 4
_SUBSTANTIAL_CONTEXT_CHARS = 25
_SPEAKER_PREFIX_RE = re.compile(r"(?m)^(?:用户|助手|系统|我|对方)\s*[:：]\s*")
_NON_WORD_RE = re.compile(r"[\s\u3000\"'“”‘’「」『』《》〈〉【】（）()、，。！？!?;；:：.,\-—…·~～`]+")


class DimensionScore(BaseModel):
    """单个维度的评分。

    字段类型从宽（自由文本维度、数值分数、可空证据），由模型自由填写，
    白名单匹配、截断、证据校验与剔除全部由 _apply_program_rules 收紧：
    避免严格 Schema 解析失败炸掉整次评分。
    """

    dimension: str  # 程序按六维度白名单匹配，越界（人格/情商等）一律剔除
    score: float  # 程序四舍五入并截断到 1~5 整数
    evidence: str = ""  # 对话中的具体行为、简短原话或历史记录条目；程序剔除空证据
    quote: str = ""  # 原对话或历史摘要中的逐字引用句，后端强校验真实性
    evidence_verified: bool = False  # 后端程序校验标记：仅通过真实性校验才为 True
    comment: str = ""  # 该分数对应的评分标准说明


class ChatScore(BaseModel):
    """结构化评分结论（存档内容；scope 由请求强制覆盖，overall 由程序计算）。"""

    scope: str = "single"  # 模型填写仅作参考，程序按请求覆盖
    focused_topic: str | None = None
    items: list[DimensionScore] = []  # 程序过滤后只保留场景内且通过证据校验的维度
    standards: list[str] = []  # 评分标准说明（程序保证非空）
    limitations: list[str] = []  # 局限说明（程序保证非空）
    overall: float | None = None  # 程序计算的维度均分，模型不填
    dropped_unverified_count: int = 0  # 未通过原文引用校验而被程序剔除的分项数


_SCORE_PROMPT = """你是 TalkMate 沟通教练的评分模块。用户主动要求评分，请给出结构化评分。
硬性规则：
1. 从六个维度中按聊天场景动态选取有依据的维度（1~6 个，宁缺毋滥，场景不涉及的不要选）：
   表达清晰度、话题延续能力、情绪理解与回应、双向交流能力、沟通分寸、尊重与边界意识；
2. score 为 1~5 的整数；quote 必须填写评分材料中的原话逐字引用句（至少 4 个有效字符，严禁改写或编造）；
   evidence 说明该原话体现的具体行为或历史记录条目；comment 说明这个分数对应的评分标准；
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


def _normalize_for_match(text: str) -> str:
    """剔除说话人前缀、标点与空白并统一小写，用于稳健子串/模糊比对。"""
    stripped = _SPEAKER_PREFIX_RE.sub("", text or "")
    return _NON_WORD_RE.sub("", stripped).lower()


def verify_evidence_in_context(
    quote: str,
    context: str,
    *,
    min_similarity: float = _MIN_EVIDENCE_SIMILARITY,
) -> tuple[bool, float, str]:
    """校验引用句是否真实存在于评分材料上下文中，先精确匹配再做滑动窗口模糊匹配。"""
    norm_quote = _normalize_for_match(quote)
    if len(norm_quote) < _MIN_QUOTE_CHARS:
        return False, 0.0, "missing"

    norm_context = _normalize_for_match(context)
    if not norm_context:
        return False, 0.0, "unverified"
    if norm_quote in norm_context:
        return True, 1.0, "exact"

    best_ratio = 0.0
    for line in (context or "").splitlines():
        norm_line = _normalize_for_match(line)
        if not norm_line:
            continue
        if norm_quote in norm_line:
            return True, 1.0, "exact"
        ratio = SequenceMatcher(None, norm_quote, norm_line).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            if best_ratio >= min_similarity:
                return True, round(best_ratio, 3), "fuzzy"

    q_len = len(norm_quote)
    ctx_len = len(norm_context)
    if ctx_len >= q_len:
        step = max(1, q_len // 4)
        max_start = ctx_len - q_len
        for start in range(0, max_start + 1, step):
            window = norm_context[start : start + q_len]
            ratio = SequenceMatcher(None, norm_quote, window).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                if best_ratio >= min_similarity:
                    return True, round(best_ratio, 3), "fuzzy"

    return False, round(best_ratio, 3), "unverified"


def generate_chat_score(
    scope: ScoreScope, *, transcript: str | None, history: list[dict] | None
) -> ChatScore:
    """生成结构化评分并施加程序规则与原话证据强校验。

    单次评分读取准备好的对话文本，长期评分读取已存档的单次评分摘要。
    结构化调用失败或规则过滤后无有效项时抛出异常，由节点走降级路径。
    """
    if scope == "long_term":
        material_text = _score_history_text(history or [])
        source_note = "材料是该用户跨会话的历史单次评分摘要。"
    else:
        material_text = transcript or ""
        source_note = "材料是一次完整的对话记录。"
    result = without_thinking_for_simple_request(get_llm()).with_structured_output(ChatScore).invoke(
        [
            SystemMessage(content=_SCORE_PROMPT),
            HumanMessage(content=f"评分材料：\n{material_text}\n\n{source_note}"),
        ]
    )
    if result is None:
        raise ValueError("评分生成返回为空")
    return _apply_program_rules(result, scope, source_text=material_text)


def _match_dimension(raw: str) -> str | None:
    """把模型写的维度名匹配到白名单；人格/情商等越界名称返回 None。"""
    text = (raw or "").strip()
    if text in _VALID_DIMENSIONS:
        return text
    for valid in _VALID_DIMENSIONS:
        if valid in text:  # 容忍"表达清晰度方面做得不错"这类附加描述
            return valid
    return None


def _apply_program_rules(
    score: ChatScore, scope: str, *, source_text: str | None = None
) -> ChatScore:
    """程序收紧模型输出、校验原话证据真实性并强制执行行为评分红线。"""
    items, seen = [], set()
    dropped_unverified = 0
    has_substantial_context = (
        source_text is not None and len(_normalize_for_match(source_text)) >= _SUBSTANTIAL_CONTEXT_CHARS
    )

    for item in score.items:
        dimension = _match_dimension(item.dimension)
        if dimension is None:
            continue  # 人格/情商等越界维度一律剔除（REQ-05 红线）
        if not item.evidence.strip() or not item.comment.strip():
            continue  # 没有证据或标准说明的评分无效
        if dimension in seen:
            continue  # 同维度去重

        clean_quote = (item.quote or "").strip()
        evidence_verified = False
        if source_text is not None:
            if clean_quote:
                matched, _, _ = verify_evidence_in_context(clean_quote, source_text)
                if not matched:
                    dropped_unverified += 1
                    continue
                evidence_verified = True
            elif has_substantial_context:
                matched, _, _ = verify_evidence_in_context(item.evidence, source_text)
                if not matched:
                    dropped_unverified += 1
                    continue
                evidence_verified = True

        rating = max(1, min(5, int(round(item.score))))
        items.append(
            item.model_copy(
                update={
                    "dimension": dimension,
                    "score": rating,
                    "quote": clean_quote,
                    "evidence_verified": evidence_verified,
                }
            )
        )
        seen.add(dimension)
    if not items:
        if dropped_unverified:
            raise ValueError("评分证据未通过原文校验")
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
            "dropped_unverified_count": dropped_unverified,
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


def degraded_score(transcript: str) -> str:
    """结构化评分不可用时的文本降级：一次普通生成，不给分数。"""
    try:
        response = without_thinking_for_simple_request(get_llm()).invoke(
            [
                SystemMessage(content=_DEGRADED_PROMPT),
                HumanMessage(content=f"对话材料：\n{transcript}"),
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
        ]
        if item.quote:
            lines.append(f"  原话引用：「{item.quote}」")
        lines.append("")
    lines += ["【评分标准】"] + bullets(score.standards) + [""]
    lines += ["【本次评分的局限】"] + bullets(score.limitations)
    return "\n".join(lines).strip()
