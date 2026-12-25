"""端到端全链路验收脚本：覆盖账号会话、对话、复盘、记忆确认、分析、评分、模拟练习与成长轨迹。

用法（项目根目录；需配置 .env 的 DATABASE_URL 与模型 Key，本机 PostgreSQL 可达）：

    uv run python scripts/acceptance_phase3.py

链路：注册临时账号（使用登录 Cookie）→ 聊天（REQ-01）→ 复盘（REQ-03）
→ 生成候选 Memory（REQ-08）→ 确认 → 二次聊天体现记忆 → 分析外部聊天（REQ-04）
→ 评分（REQ-05）→ 模拟练习（REQ-06）→ 成长轨迹（REQ-08 文字时间线）。

每次运行注册全新验收账号（accept_<随机标识>），可重复执行；会调用真实模型，
产生的数据留在本机 talkmate 库。程序断言只检查结构化事实（状态码、存档 id、
库内记录、程序渲染文案）；模型生成的回复仅打印供人工复核，不做措辞断言。
"""

import sys
import uuid
from datetime import datetime
from pathlib import Path
from secrets import token_urlsafe
from zoneinfo import ZoneInfo

# 兼容从项目根目录直接执行 uv run python scripts/acceptance_phase3.py。
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from app.chat.store import (
    list_analyses,
    list_reviews,
    list_scores,
    list_simulations,
    load_growth_timeline,
)
from app.core.db import init_db
from app.main import app
from app.memory.store import get_memory, relevant_observations

client = TestClient(app, base_url="https://testserver", headers={"X-TalkMate-Request": "1"})
NOW = datetime.now(ZoneInfo("Asia/Shanghai"))

results: list[tuple[str, bool]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" —— {detail}" if detail else ""))


def chat(thread: str, message: str):
    response = client.post(
        "/api/chat", json={"thread_id": thread, "message": message}
    )
    body = response.json()
    print(f"\n--- [{thread}] 用户：{message}")
    print(f"--- 意图={body.get('intent')} 动作={body.get('next_action')} 状态={response.status_code}")
    print(f"--- 回复：{(body.get('reply') or '')[:320]}")
    return response, body


init_db()
username = f"accept_{uuid.uuid4().hex[:20]}"
registered = client.post("/api/auth/register", json={"username": username, "password": token_urlsafe(24)})
if registered.status_code != 201:
    raise SystemExit(f"验收账号注册失败（HTTP {registered.status_code}）")
USER = registered.json()["user_id"]
THREADS = {name: f"{username}-{name}" for name in ("chat", "mem", "ext", "sim", "track")}
print(f"验收用户（本次运行即注册）：{username}")

# ① 注册 + ② 聊天（REQ-01）：注册已设置会话 Cookie
print("\n===== ① 注册 + ② 聊天（REQ-01） =====")
_, body = chat(
    THREADS["chat"],
    "我最近在练习当众发言，今天开会前我先把要点列成了三句，讲的时候没那么慌了。",
)
check("聊天请求成功（users/会话/消息落库）", body.get("reply") is not None)

# ③ 复盘（REQ-03）
print("\n===== ③ 聊天复盘（REQ-03） =====")
_, body = chat(THREADS["chat"], "帮我复盘这次聊天")
review = body.get("review") or {}
check("复盘已生成并存档（带 id）", review.get("id") is not None)
check("chat_reviews 表可读回", len(list_reviews(THREADS["chat"], USER)) == 1)

# ④ 候选 Memory（REQ-08：复盘后自动提取；为空时回退手动提取）
print("\n===== ④ 生成候选 Memory（REQ-08） =====")
candidate = body.get("memory_candidate")
if candidate is None:
    response = client.post(f"/api/chat/{THREADS['chat']}/memory/candidates")
    record = (response.json() or {}).get("memory")
    if record:
        candidate = {
            "memory_id": record["id"], "revision": record["revision"],
            "topic": record["topic"], "observation": record["observation"],
        }
if candidate:
    print(f"--- 候选：[{candidate['topic']}] {candidate['observation']}")
check("提取到候选观察", candidate is not None)

# ⑤ 确认 Memory
print("\n===== ⑤ 确认 Memory =====")
if candidate:
    response = client.post(
        f"/api/memory/{candidate['memory_id']}/confirm",
        json={"revision": candidate["revision"]},
    )
    status = (response.json().get("memory") or {}).get("status")
    check("确认后状态为 confirmed", status == "confirmed")
    check(
        "库内记录可读回且归属正确",
        get_memory(USER, uuid.UUID(candidate["memory_id"])).status == "confirmed",
    )
else:
    check("确认 Memory（无候选，跳过）", False, "上一步未提取到候选")

# ⑥ 二次聊天体现记忆（REQ-08 跟进原则：再次提及相关主题时检索历史）
print("\n===== ⑥ 二次聊天体现记忆 =====")
probe_message = "今天又要当众发言，列要点这个办法我该继续用吗？"
_, body = chat(THREADS["mem"], probe_message)
found = []
for probe in (probe_message, "列要点", "当众发言"):
    found = relevant_observations(USER, probe)
    if found:
        break
check("再次明示相关主题时检索到历史记录", bool(found), f"命中观察：{found[:1]}")

# ⑦ 分析外部聊天（REQ-04：外部粘贴来源，原文不落库）
print("\n===== ⑦ 分析外部聊天（REQ-04） =====")
_, body = chat(
    THREADS["ext"],
    "帮我分析这段微信聊天：我是男生，对方是认识两周的女生，当时在约周末见面。"
    "我：周末有个市集挺有意思的，要不要一起去？她：再说吧，最近有点忙。"
    "我：行，那你忙完这阵告诉我，我再约你。她：嗯。",
)
if body.get("next_action") == "analysis_need_background":
    print("--- 触发背景追问，按要求补充后重试")
    _, body = chat(
        THREADS["ext"],
        "我是发消息的男生，对方是认识两周的女生，当时在聊周末要不要一起出去。",
    )
analysis = body.get("analysis") or {}
check("外部聊天分析完成并存档（带 id，来源 external_chat）",
      analysis.get("id") is not None and analysis.get("subject") == "external_chat")
check("chat_analyses 表可读回", len(list_analyses(THREADS["ext"], USER)) >= 1)
check("外部原文不落库（分析轮不写会话消息）",
      client.get(f"/api/chat/{THREADS['ext']}/history").json()["messages"] == [])

# ⑧ 评分（REQ-05：用户主动索要的单次评分）
print("\n===== ⑧ 沟通评分（REQ-05） =====")
_, body = chat(THREADS["chat"], "给这次聊天打个分")
score = body.get("score") or {}
check("单次评分已生成并存档（带 id 与综合分）",
      score.get("id") is not None and isinstance(score.get("overall"), (int, float)))
check("chat_scores 表可读回", len(list_scores(THREADS["chat"], USER)) == 1)

# ⑨ 模拟练习（REQ-06：开始 → 角色对话 → 结束复盘）
print("\n===== ⑨ 模拟聊天练习（REQ-06） =====")
_, body = chat(THREADS["sim"], "我想练习初次认识女生")
sim = body.get("simulation") or {}
check("模拟开始并存档（带 id 与场景说明）",
      sim.get("event") == "started" and sim.get("id") is not None)
check("开始头部为程序渲染文案", "【模拟练习开始】" in (body.get("reply") or ""))

_, body = chat(THREADS["sim"], "嗨，你也是被朋友拉来的吗？怎么称呼？")
check("进行中对话保持角色扮演", body.get("next_action") == "simulation_continue")

_, body = chat(THREADS["sim"], "结束练习")
sim = body.get("simulation") or {}
check("结束练习生成场景化复盘并存档",
      sim.get("event") == "finished" and (sim.get("review") or {}).get("goal_assessment"))
stored_simulations = list_simulations(THREADS["sim"], USER)
check("simulations 表可读回（finished + review）",
      len(stored_simulations) == 1 and stored_simulations[0].status == "finished")

# ⑩ 成长轨迹（REQ-08：默认文字时间线）
print("\n===== ⑩ 成长轨迹（REQ-08） =====")
_, body = chat(THREADS["track"], "看看我的成长轨迹")
check("轨迹为程序渲染时间线", "【成长轨迹】" in (body.get("reply") or ""))
timeline = load_growth_timeline(USER)
kinds = {record["kind"] for record in timeline}
check("轨迹汇总三类记录（个人记录/评分/模拟练习）",
      {"memory", "score", "simulation"} <= kinds, f"kinds={sorted(kinds)}")
check("时间线包含本次评分与模拟条目",
      "【沟通评分】" in (body.get("reply") or "") and "【模拟练习】" in (body.get("reply") or ""))

# 汇总
print("\n" + "=" * 70)
failed = [name for name, ok in results if not ok]
print(f"验收结果：{len(results) - len(failed)}/{len(results)} 项通过；验收用户：{USER}")
if failed:
    print("未通过项：")
    for name in failed:
        print(f"  - {name}")
sys.exit(1 if failed else 0)
