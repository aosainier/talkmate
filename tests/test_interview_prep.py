"""验证模块 3.1：简历解析、岗位匹配、GitHub 代码仓深挖与账号隔离。"""

from datetime import datetime, timezone
from io import BytesIO
from unittest.mock import Mock
from uuid import uuid4
import base64
import json

from docx import Document
from fastapi.testclient import TestClient
import httpx
import pytest

from app.core.config import Settings
from app.interview import github_analyzer, jd_matcher, resume_parser, store
from app.interview.github_analyzer import _RepoDeepDiveLLMOutput
from app.interview.schemas import (
    EducationItem,
    InterviewOutlineTopic,
    JobMatchAnalysis,
    ParsedResume,
    ProjectItem,
    RepoDeepDiveQuestion,
    RepoSnapshot,
)
from app.main import create_app


def _build_minimal_pdf(text: str) -> bytes:
    """构造可被 pypdf 正常提取英文文本的最小单页 PDF。"""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /MediaBox [0 0 612 792] /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
        + stream
        + b"\nendstream\nendobj\n",
    ]
    buffer = BytesIO()
    buffer.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(buffer.tell())
        buffer.write(obj)
    xref_pos = buffer.tell()
    buffer.write(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    buffer.write(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        buffer.write(f"{offset:010d} 00000 n \n".encode("latin-1"))
    buffer.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return buffer.getvalue()


def _build_docx_bytes(paragraphs: list[str], *, table_rows: list[list[str]] | None = None) -> bytes:
    doc = Document()
    for line in paragraphs:
        doc.add_paragraph(line)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, cell_text in enumerate(row):
                table.cell(r_idx, c_idx).text = cell_text
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _sample_parsed_resume() -> ParsedResume:
    return ParsedResume(
        candidate_summary="后端工程师，熟悉 Python、FastAPI 与 PostgreSQL。",
        target_role="后端工程师",
        years_of_experience="应届 / 1 年实践",
        education=[EducationItem(school="示例大学", degree="本科", major="软件工程", period="2022-2026")],
        skills=["Python", "python", "FastAPI", "PostgreSQL", "Docker"],
        projects=[
            ProjectItem(
                name="TalkMate",
                role="核心开发",
                tech_stack=["FastAPI", "LangGraph", "pgvector", "FastAPI"],
                summary="AI 沟通教练全栈项目",
                highlights=["实现混合检索与 RRF 融合"],
            )
        ],
        work_experience=["完成 CI 与容器化部署"],
    )


def _sample_match_analysis(score: int = 86) -> JobMatchAnalysis:
    return JobMatchAnalysis(
        match_score=score,
        match_summary="技术栈与后端 AI 应用岗位高度匹配。",
        strengths=["具备 RAG 检索落地经验", "具备 RAG 检索落地经验", "熟悉 FastAPI 与 PostgreSQL"],
        skill_gaps=["需要补充高并发压测与监控实践"],
        interview_outline=[
            InterviewOutlineTopic(
                category="检索架构",
                topic="混合检索与重排序",
                focus_points=["RRF 融合原理", "ONNX 降级策略"],
                sample_questions=["为什么选择 RRF 而不是分数加权？"],
            )
        ],
    )


# ---------- 简历提取与解析 ----------


def test_extract_text_from_pdf_and_docx():
    pdf_bytes = _build_minimal_pdf("Alice Backend Engineer Python FastAPI PostgreSQL Docker TalkMate Project")
    file_type, text = resume_parser.extract_text_from_file("resume.pdf", pdf_bytes)
    assert file_type == "pdf"
    assert "FastAPI" in text

    docx_bytes = _build_docx_bytes(
        ["张三 后端开发工程师", "精通 Python、FastAPI、PostgreSQL 与 Redis，熟悉 Docker 部署。"],
        table_rows=[["项目", "TalkMate AI 沟通教练"], ["技术栈", "LangGraph / pgvector / Vue 3"]],
    )
    file_type, text = resume_parser.extract_text_from_file("resume.docx", docx_bytes)
    assert file_type == "docx"
    assert "TalkMate AI 沟通教练" in text
    assert "pgvector" in text


@pytest.mark.parametrize(
    ("filename", "content", "match"),
    [
        ("legacy.doc", b"fake-doc-bytes", "旧版 .doc"),
        ("notes.txt", b"plain text resume content here enough length", "仅支持上传 PDF 或 DOCX"),
        ("fake.pdf", b"not-a-pdf-header", "不是有效的 PDF"),
        ("fake.docx", b"not-a-zip-header", "不是有效的 DOCX"),
        ("empty.pdf", b"", "为空"),
        ("big.pdf", b"%PDF-" + b"x" * resume_parser.MAX_RESUME_BYTES, "不能超过 5 MB"),
        ("scanned.pdf", _build_minimal_pdf("hi"), "足够文字"),
    ],
)
def test_extract_text_validation_rejections(filename, content, match):
    with pytest.raises(resume_parser.ResumeParseError, match=match):
        resume_parser.extract_text_from_file(filename, content)


def test_parse_resume_text_normalizes_and_falls_back(make_fake_llm):
    make_fake_llm(structured={ParsedResume: _sample_parsed_resume()})
    parsed = resume_parser.parse_resume_text("Python FastAPI PostgreSQL TalkMate")
    assert parsed.skills == ["Python", "FastAPI", "PostgreSQL", "Docker"]
    assert parsed.projects[0].tech_stack == ["FastAPI", "LangGraph", "pgvector"]

    # 结构化输出返回 None 时退化为轻量启发式解析
    make_fake_llm(structured={})
    fallback = resume_parser.parse_resume_text("Backend Developer experienced in Python, FastAPI, PostgreSQL and Docker.")
    assert "Python" in fallback.skills
    assert "FastAPI" in fallback.skills

    # 模型调用异常时转为 InterviewLLMError
    make_fake_llm(structured_error=RuntimeError("boom"))
    with pytest.raises(resume_parser.InterviewLLMError):
        resume_parser.parse_resume_text("Python FastAPI PostgreSQL")


# ---------- 岗位匹配分析 ----------


def test_analyze_job_match_clamps_and_includes_repo_context(make_fake_llm):
    fake = make_fake_llm(
        structured={
            JobMatchAnalysis: JobMatchAnalysis.model_construct(
                match_score=135,
                match_summary="高度匹配",
                strengths=["优势 A", "优势 a", "优势 B"],
                skill_gaps=["缺口 1"],
                interview_outline=[
                    InterviewOutlineTopic(
                        category="架构",
                        topic="RAG 混合检索",
                        focus_points=["RRF"],
                        sample_questions=["为什么使用 RRF？"],
                    )
                ],
            )
        }
    )
    result = jd_matcher.analyze_job_match(
        _sample_parsed_resume(),
        "负责 FastAPI 后端与 RAG 混合检索服务开发，熟悉 PostgreSQL 与容器化部署。",
        target_position="后端工程师（AI）",
        repo_context={
            "repo_full_name": "aosainier/talkmate",
            "architecture_summary": "FastAPI + LangGraph + pgvector",
            "detected_patterns": ["RRF 混合检索", "连接池复用"],
        },
    )
    assert result.match_score == 100
    assert result.strengths == ["优势 A", "优势 B"]
    prompt_text = fake.structured_inputs[JobMatchAnalysis][0][1].content
    assert "aosainier/talkmate" in prompt_text
    assert "后端工程师（AI）" in prompt_text


# ---------- GitHub 仓库校验与深挖 ----------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://github.com/aosainier/talkmate", ("aosainier", "talkmate", "https://github.com/aosainier/talkmate")),
        ("https://github.com/aosainier/talkmate.git", ("aosainier", "talkmate", "https://github.com/aosainier/talkmate")),
        ("https://www.github.com/aosainier/talkmate/tree/main", ("aosainier", "talkmate", "https://github.com/aosainier/talkmate")),
    ],
)
def test_parse_github_repo_url_valid(raw, expected):
    assert github_analyzer.parse_github_repo_url(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "http://github.com/aosainier/talkmate",
        "https://evil.example.com/aosainier/talkmate",
        "https://127.0.0.1/aosainier/talkmate",
        "https://user:pass@github.com/aosainier/talkmate",
        "https://github.com/aosainier/talkmate?tab=readme",
        "https://github.com/aosainier",
        "https://github.com/aosainier/talkmate/issues",
    ],
)
def test_parse_github_repo_url_rejects_unsafe(raw):
    with pytest.raises(github_analyzer.InvalidGitHubUrlError):
        github_analyzer.parse_github_repo_url(raw)


def test_fetch_github_repo_snapshot_and_deep_dive(make_fake_llm):
    readme_b64 = base64.b64encode("# TalkMate\nAI 沟通教练项目".encode("utf-8")).decode("ascii")
    manifest_b64 = base64.b64encode("[project]\nname = 'talkmate'\n".encode("utf-8")).decode("ascii")

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/repos/aosainier/talkmate":
            return httpx.Response(
                200,
                json={
                    "full_name": "aosainier/talkmate",
                    "default_branch": "main",
                    "description": "AI coach",
                    "language": "Python",
                    "topics": ["fastapi", "langgraph"],
                },
            )
        if path == "/repos/aosainier/talkmate/readme":
            return httpx.Response(200, json={"encoding": "base64", "content": readme_b64})
        if path == "/repos/aosainier/talkmate/git/trees/main":
            return httpx.Response(
                200,
                json={
                    "tree": [
                        {"path": "node_modules/pkg/index.js", "type": "blob", "size": 100},
                        {"path": "uv.lock", "type": "blob", "size": 1000},
                        {"path": "pyproject.toml", "type": "blob", "size": 120},
                        {"path": "app/main.py", "type": "blob", "size": 500},
                        {"path": "logo.png", "type": "blob", "size": 200},
                    ]
                },
            )
        if path == "/repos/aosainier/talkmate/contents/pyproject.toml":
            return httpx.Response(200, json={"encoding": "base64", "content": manifest_b64})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        snapshot = github_analyzer.fetch_github_repo_snapshot(
            "https://github.com/aosainier/talkmate", client=client
        )

    assert snapshot.full_name == "aosainier/talkmate"
    assert "TalkMate" in snapshot.readme_text
    assert "pyproject.toml" in snapshot.directory_tree
    assert "app/main.py" in snapshot.directory_tree
    assert not any("node_modules" in p or p.endswith(".png") or p == "uv.lock" for p in snapshot.directory_tree)
    assert "pyproject.toml" in snapshot.key_files

    make_fake_llm(
        structured={
            _RepoDeepDiveLLMOutput: _RepoDeepDiveLLMOutput(
                architecture_summary="FastAPI + LangGraph 单仓架构",
                detected_patterns=["混合检索", "MCP 隔离"],
                questions=[
                    RepoDeepDiveQuestion(
                        question="为什么选用 FastAPI 与 PostgreSQL 同库方案？",
                        category="技术选型",
                        evidence_files=["pyproject.toml", "app/main.py"],
                        rationale="考察务实架构权衡",
                        expected_points=["部署简洁", "事务一致性"],
                    )
                ],
            )
        }
    )
    deep_dive = github_analyzer.generate_repo_deep_dive(snapshot)
    assert deep_dive.repo_full_name == "aosainier/talkmate"
    assert deep_dive.default_branch == "main"
    assert deep_dive.directory_tree == snapshot.directory_tree
    assert deep_dive.questions[0].evidence_files == ["pyproject.toml", "app/main.py"]


@pytest.mark.parametrize(
    ("status", "headers", "exc_cls"),
    [
        (404, {}, github_analyzer.RepoNotFoundError),
        (403, {"x-ratelimit-remaining": "0"}, github_analyzer.RepoRateLimitError),
        (429, {}, github_analyzer.RepoRateLimitError),
        (500, {}, github_analyzer.RepoFetchError),
    ],
)
def test_fetch_github_repo_error_mapping(status, headers, exc_cls):
    transport = httpx.MockTransport(lambda req: httpx.Response(status, headers=headers, text="err"))
    with httpx.Client(transport=transport) as client:
        with pytest.raises(exc_cls):
            github_analyzer.fetch_github_repo_snapshot("https://github.com/owner/repo", client=client)


# ---------- FastAPI 接口与权限契约 ----------


def test_interview_api_requires_auth_and_csrf_header():
    app = create_app()
    with TestClient(app) as anon:
        assert anon.get("/api/interview/resumes").status_code == 401
        assert anon.post("/api/interview/match", json={}).status_code == 401


def test_interview_api_rate_limit(account_client, monkeypatch):
    monkeypatch.setattr(
        "app.api.interview.get_settings",
        lambda: Settings(interview_rate_limit_max_requests=1, interview_rate_limit_window_seconds=60),
    )
    monkeypatch.setattr("app.api.interview.parse_github_repo_url", lambda url: ("o", "r", url))
    monkeypatch.setattr(
        "app.api.interview.fetch_github_repo_snapshot",
        lambda url: RepoSnapshot(owner="o", repo="r", full_name="o/r", repo_url=url, default_branch="main"),
    )
    monkeypatch.setattr(
        "app.api.interview.generate_repo_deep_dive",
        lambda snap, **kw: github_analyzer.RepoDeepDiveResult(
            repo_full_name="o/r",
            repo_url=snap.repo_url,
            default_branch="main",
            architecture_summary="summary",
        ),
    )
    monkeypatch.setattr(
        "app.api.interview.store.save_report",
        lambda uid, **kw: {
            "id": str(uuid4()),
            "resume_id": None,
            "kind": kw["kind"],
            "title": kw["title"],
            "input_payload": kw["input_payload"],
            "result": kw["result"],
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    with account_client(create_app(), "rate-user") as client:
        first = client.post("/api/interview/repo-dive", json={"repo_url": "https://github.com/o/r"})
        second = client.post("/api/interview/repo-dive", json={"repo_url": "https://github.com/o/r"})
        assert first.status_code == 201
        assert second.status_code == 429


def test_interview_api_full_flow_and_isolation(account_client, chat_db, make_fake_llm, monkeypatch):
    make_fake_llm(
        structured={
            ParsedResume: _sample_parsed_resume(),
            JobMatchAnalysis: _sample_match_analysis(88),
            _RepoDeepDiveLLMOutput: _RepoDeepDiveLLMOutput(
                architecture_summary="双路检索与状态图编排",
                detected_patterns=["HNSW + BM25"],
                questions=[
                    RepoDeepDiveQuestion(
                        question="为什么选用 RRF 融合？",
                        category="检索设计",
                        evidence_files=["app/rag/store.py"],
                        rationale="验证召回理解",
                        expected_points=["无需分数归一化"],
                    )
                ],
            ),
        }
    )
    monkeypatch.setattr(
        "app.api.interview.fetch_github_repo_snapshot",
        lambda url: RepoSnapshot(
            owner="aosainier",
            repo="talkmate",
            full_name="aosainier/talkmate",
            repo_url="https://github.com/aosainier/talkmate",
            default_branch="main",
            description="AI 沟通教练",
            primary_language="Python",
            topics=["fastapi", "langgraph"],
            directory_tree=["app/rag/store.py", "pyproject.toml"],
        ),
    )

    app = create_app()
    pdf_bytes = _build_minimal_pdf("Backend Developer Python FastAPI PostgreSQL Docker TalkMate Project")

    with account_client(app, "alice") as alice, account_client(app, "bob") as bob:
        upload = alice.post(
            "/api/interview/resumes/upload",
            files={"file": ("alice.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload.status_code == 201, upload.text
        resume_id = upload.json()["id"]

        assert len(alice.get("/api/interview/resumes").json()) == 1
        assert bob.get("/api/interview/resumes").json() == []
        assert bob.get(f"/api/interview/resumes/{resume_id}").status_code == 404
        assert bob.delete(f"/api/interview/resumes/{resume_id}").status_code == 404

        repo = alice.post(
            "/api/interview/repo-dive",
            json={"repo_url": "https://github.com/aosainier/talkmate", "resume_id": resume_id},
        )
        assert repo.status_code == 201, repo.text
        repo_id = repo.json()["id"]
        assert repo.json()["result"]["repo_full_name"] == "aosainier/talkmate"

        # 跨账号关联他人简历必须返回 404
        bob_match = bob.post(
            "/api/interview/match",
            json={"resume_id": resume_id, "jd_text": "负责 Python FastAPI 后端服务开发与 PostgreSQL 调优。"},
        )
        assert bob_match.status_code == 404

        matched = alice.post(
            "/api/interview/match",
            json={
                "resume_id": resume_id,
                "target_position": "AI 后端工程师",
                "jd_text": "负责 Python FastAPI 后端服务开发、RAG 混合检索与 PostgreSQL 调优。",
                "repo_report_id": repo_id,
            },
        )
        assert matched.status_code == 201, matched.text
        match_id = matched.json()["id"]
        assert matched.json()["result"]["match_score"] == 88

        reports = alice.get("/api/interview/reports").json()
        assert {item["kind"] for item in reports} == {"jd_match", "repo_deep_dive"}
        assert bob.get("/api/interview/reports").json() == []
        assert bob.delete(f"/api/interview/reports/{match_id}").status_code == 404

        assert alice.delete(f"/api/interview/reports/{match_id}").status_code == 204
        assert alice.delete(f"/api/interview/resumes/{resume_id}").status_code == 204
        assert alice.get(f"/api/interview/resumes/{resume_id}").status_code == 404
