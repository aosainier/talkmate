"""沟通表现分析（REQ-04）：双来源、六维度、客观与推测分离。

业务目的：
- 支持两种分析来源：用户与 TalkMate 的会话记录、用户粘贴的外部聊天记录；
- 一次结构化调用返回可行性判断及材料充分时的分析，同时承担 REQ-05 的入口分流：
  request=scoring 的评分请求由节点转入 scoring 模块处理；
- 从六个维度分析：表达清晰度、话题延续能力、情绪理解与回应、
  双向交流能力、沟通分寸、尊重与边界意识；
- 落实 REQ-04 的程序化规则：
  * 材料不足时先追问背景（带固定标记，便于识别追问状态）；
    用户追问后仍不补充，则做"有限分析"并明确列出局限；
  * 客观行为与主观推测分离（findings 必须带 evidence；臆测进 subjective_inferences）；
  * 以用户为主要分析对象，对方回应仅作参考，不判断对方真实想法；
- 外部聊天原文不落库：只存结论（chat_analyses 表），且分析轮不写入会话记录
  （api 层既有行为），不进 checkpointer（一次性 run_id）。
"""

from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.core.llm import get_llm, without_thinking_for_simple_request

Dimension = Literal[
    "表达清晰度", "话题延续能力", "情绪理解与回应",
    "双向交流能力", "沟通分寸", "尊重与边界意识",
]
AnalysisSource = Literal["talkmate_session", "external_chat"]

# 追问标记：出现在回复开头，用于在历史中识别"已经追问过背景"（无状态状态机）。
CLARIFICATION_MARKER = "【分析需要背景】"
_DEFAULT_LIMITATION = "背景信息不足，本次为基于现有材料的有限分析。"
ANALYSIS_TRANSCRIPT_LIMIT = 30


class AnalysisFeasibility(BaseModel):
    """第一次结构化判断：请求类型（分析/评分/轨迹）+ 来源与材料是否充分。

    REQ-05 评分与 REQ-08 成长轨迹复用聊天分析入口：request=scoring 由节点
    转入评分模块（score_mode 标记单次/长期，长期的数据是否足够由程序检查）；
    request=trajectory 由节点纯程序渲染注入的成长记录（零模型生成）。
    """

    subject: AnalysisSource
    request: Literal["analysis", "scoring", "trajectory"] = "analysis"
    score_mode: Literal["single", "long_term"] | None = None
    sufficient: bool
    missing_background: list[str] = []
    clarification_question: str | None = None


class DimensionFinding(BaseModel):
    """单个维度的发现：客观依据 + 分析，二者缺一不可。"""

    dimension: Dimension
    evidence: str = Field(min_length=1)  # 对话中的客观行为或简短原话引用
    observation: str = Field(min_length=1)


class ChatAnalysis(BaseModel):
    """结构化分析结论（存档内容，不含外部聊天原文）。"""

    subject: AnalysisSource
    limited: bool = False
    findings: list[DimensionFinding] = []  # 只包含材料中有依据的维度
    strengths: list[str] = []
    improvements: list[str] = []
    other_party_notes: str | None = None  # 对方回应的参考性描述，不臆测
    subjective_inferences: list[str] = []  # 明确标注的主观推测
    limitations: list[str] = []
    focused_topic: str | None = None


class AnalysisTurn(AnalysisFeasibility):
    """同一次调用返回可行性判断，以及材料充分时的结构化分析。"""

    analysis: ChatAnalysis | None = None


_FEASIBILITY_PROMPT = """你是 TalkMate 的分析预处理模块。先判断用户要的是"分析""评分"还是"查看成长轨迹"，再判断材料充分性。
请求类型（request 字段）：
-1. 用户想查看自己的成长轨迹/长期记录/一段时间以来的进步或变化（跨会话的历史汇总，
   如"看看我的成长轨迹""我有哪些记录"）-> request=trajectory
   （数据由程序汇总，不需要判断 subject 与材料充分性，按默认值填写即可）。
0. 用户要求评分/打分（如"打个分""评分一下""我的表现能打几分"）-> request=scoring：
   - 评"这次/刚才/我们的聊天" -> score_mode=single，材料是当前对话记录：
     双方有实质交流内容（至少一问一答、不只是寒暄）-> sufficient=true，
     还没聊什么 -> sufficient=false，clarification_question 邀请用户先聊几句；
   - 评"长期/总体/最近的沟通能力" -> score_mode=long_term
     （历史数据是否足够由程序检查，模型直接给 mode 即可）；
   - 分不清评单次还是长期时，选 single。
   scoring 请求不需要判断 subject，填 talkmate_session 即可。
否则 -> request=analysis，按以下分析规则判断。
两种分析来源（subject 字段），优先按粘贴特征判断：
- external_chat：消息里粘贴了第三方对话原文——出现「我：/她：」「A：/B：」式的
  对话原文，或用户明说是微信/QQ 等聊天记录 -> subject=external_chat，
  即使当前会话恰好有历史消息；
- talkmate_session：用户要求分析"我们/这次/刚才的聊天"（ TalkMate 会话），材料是历史消息；
- 实在判断不了时：当前对话材料里没有历史往返（只有这一条消息）选 external_chat，否则选 talkmate_session。
分析判断规则：
1. 能明确材料里"哪一方是用户"且能看出双方关系或聊天场景 -> sufficient=true；
2. 分不清哪一方是用户，或完全看不出聊天场景 -> sufficient=false，
   在 missing_background 列出缺少的背景，clarification_question 给一个自然、
   一次问齐关键点的追问（如"这段对话里你是哪一位？和对方是什么关系、大概在聊什么？"）；
3. 无法判断来源时：有历史消息就选 talkmate_session，否则选 external_chat。"""

_ANALYSIS_GUIDANCE = """先核对说话人与用户身份，围绕用户说过的话分析。身份不明时不代入任何一方。
原话用引号并标明说话人，逐字短引。客观观察保留明确表态，包括自述感受、拒绝和已报告的事实。
涉及请求或约定时，保留否定、条件和时间所修饰的动作，区分告知进度、确认意向和完成任务。
有时间节点或备选动作时，说明它们怎样帮助双方衔接。对含义不明的简短应答，只描述实际回复，
不据此判断动机、情绪、完成把握或额外承诺。无依据的推测即使加上“可能”也省略。
材料允许且符合用户要求时，给一句用户能直接发送的自然话术，明确标为建议，和原话分开。
沿用用户的立场、关系与约定，不替任何人增加承诺。进度未明时可具体询问当前进展。"""

_ANALYSIS_RULES = f"""仅用于生成分析：
{_ANALYSIS_GUIDANCE}
1. 从六个维度中挑选材料里有依据的分析：表达清晰度、话题延续能力、情绪理解与回应、
   双向交流能力、沟通分寸、尊重与边界意识；没有依据的维度直接省略，不要凑数；
2. evidence 放说话人和原话短引，只有行为线索时明确标为概述。observation 仅写据此可核实的表达行为；
3. subjective_inferences 默认留空。只有确有文字线索且有助于回答时，才单列可能的沟通效果和依据；
4. other_party_notes 只记录对方实际回应和仍未确认的信息；
5. strengths / improvements 各 1~3 条，紧扣具体行为。前者说明做法的作用，后者优先给出上述话术并简述用途；
6. limited=true（有限分析）时，在 limitations 列出本次分析无法覆盖的方面；
7. focused_topic 仅当用户指定了聚焦的具体问题时填写。
语气温和自然，不批评指责，不评价人格与个人价值。"""

_ANALYSIS_PROMPT = f"你是 TalkMate 沟通教练的分析模块。基于对话材料做沟通表现分析。\n{_ANALYSIS_RULES}"

_ANALYSIS_TURN_PROMPT = f"""{_FEASIBILITY_PROMPT}

只有 request=analysis 且 sufficient=true 时，在同一份输出的 analysis 字段填写完整分析。
analysis.subject 与顶层 subject 一致，analysis.limited 填 false。
材料不足、评分或成长轨迹请求的 analysis 字段填 null，只填写前面的判断字段。
生成分析时遵守以下要求：
{_ANALYSIS_RULES}"""

_DEGRADED_PROMPT = f"""用户请求沟通表现分析，但结构化分析暂时不可用。
{_ANALYSIS_GUIDANCE}
简短分开写原话、可观察的事实和建议，省略主观推测。
明确说明这只是基于有限材料的初步观察，不做能力评价。"""


def build_chat_transcript(messages: list, *, limit: int | None = None) -> str:
    """按分析和评分共用的格式渲染对话，按需只取最近的消息。"""
    usable = [m for m in messages if isinstance(m, (HumanMessage, AIMessage))]
    if limit is not None:
        usable = usable[-limit:]
    return "\n".join(
        f"{'用户' if isinstance(m, HumanMessage) else '助手'}: {_content_text(m)}"
        for m in usable
    )


def plan_chat_analysis(transcript: str, *, has_assistant_history: bool) -> AnalysisTurn:
    """在一次结构化调用中判断材料与请求，并在充分时生成分析。"""
    prompt = _ANALYSIS_TURN_PROMPT
    if not has_assistant_history:
        prompt += "\n程序已确认本次会话没有助手历史。分析请求的来源只能是 external_chat。"
    result = without_thinking_for_simple_request(get_llm()).with_structured_output(AnalysisTurn).invoke(
        [
            SystemMessage(content=prompt),
            HumanMessage(content=f"对话材料：\n{transcript}"),
        ]
    )
    if result is None:
        raise ValueError("可行性判断返回为空")
    return result


def has_clarification_marker(messages: list) -> bool:
    """历史助手回复里是否出现过背景追问（识别'追问后仍未补充'的坚持场景）。"""
    return any(
        isinstance(m, AIMessage) and CLARIFICATION_MARKER in _content_text(m)
        for m in messages
    )


def generate_chat_analysis(
    feasibility: AnalysisFeasibility, transcript: str, *, limited: bool
) -> ChatAnalysis:
    """按程序确定的来源和材料充分性补生成一份结构化分析。"""
    limited_note = (
        "本次为有限分析：用户未补充背景，只能基于现有材料，"
        "请在 limitations 中列出无法覆盖的方面。"
        if limited
        else "背景充分，按完整分析处理。"
    )
    result = without_thinking_for_simple_request(get_llm()).with_structured_output(ChatAnalysis).invoke(
        [
            SystemMessage(content=_ANALYSIS_PROMPT),
            HumanMessage(
                content=(
                    f"对话材料：\n{transcript}\n\n"
                    f"判定来源：{feasibility.subject}。{limited_note}"
                )
            ),
        ]
    )
    if result is None:
        raise ValueError("分析生成返回为空")
    return result


def degraded_analysis(transcript: str) -> str:
    """结构化分析不可用时的文本降级：一次普通生成。"""
    try:
        response = without_thinking_for_simple_request(get_llm()).invoke(
            [
                SystemMessage(content=_DEGRADED_PROMPT),
                HumanMessage(content=f"对话材料：\n{transcript}"),
            ]
        )
        text = response.content if isinstance(response.content, str) else str(response.content)
    except Exception:
        text = "这次分析没能生成成功，稍后再试一次吧。"
    return text.strip() or "分析暂时没有生成成功。"


def apply_analysis_rules(analysis: ChatAnalysis, *, limited: bool) -> ChatAnalysis:
    """程序强制 REQ-04 规则，不依赖模型自觉（约束 #6）。"""
    findings, seen = [], set()
    for finding in analysis.findings:
        if finding.evidence.strip() and finding.dimension not in seen:
            findings.append(finding)
            seen.add(finding.dimension)
    limitations = list(analysis.limitations)
    if (limited or analysis.limited) and not limitations:
        limitations = [_DEFAULT_LIMITATION]
    return analysis.model_copy(
        update={
            "findings": findings,
            "limited": analysis.limited or limited,
            "limitations": limitations,
        }
    )


def format_analysis(analysis: ChatAnalysis) -> str:
    """把结构化分析渲染为面向用户的聊天文本。"""

    def bullets(items: list[str]) -> list[str]:
        return [f"- {item}" for item in items]

    source_label = "本次会话" if analysis.subject == "talkmate_session" else "外部聊天记录"
    lines = [f"【沟通表现分析】（来源：{source_label}）", ""]

    if analysis.focused_topic:
        lines += [f"（聚焦：{analysis.focused_topic}）", ""]
    if analysis.findings:
        lines += ["—— 客观观察 ——"]
        for finding in analysis.findings:
            lines += [f"【{finding.dimension}】依据：{finding.evidence}", f"  观察：{finding.observation}", ""]
    else:
        lines += ["材料里没有找到足够依据的维度，以下仅是有限的观察。", ""]
    if analysis.strengths:
        lines += ["【做得好的地方】"] + bullets(analysis.strengths) + [""]
    if analysis.improvements:
        lines += ["【可以改进的地方】"] + bullets(analysis.improvements) + [""]
    if analysis.other_party_notes:
        lines += [
            f"【关于对方的回应】{analysis.other_party_notes}",
            "（以上仅为基于文字的参考，不代表对方的真实想法。）",
            "",
        ]
    if analysis.subjective_inferences:
        lines += ["【主观推测·仅供参考】"] + bullets(analysis.subjective_inferences) + [""]
    if analysis.limitations:
        lines += ["【本次分析的局限】"] + bullets(analysis.limitations)
    return "\n".join(lines).strip()


def _content_text(message) -> str:
    content = message.content
    return content if isinstance(content, str) else str(content)
