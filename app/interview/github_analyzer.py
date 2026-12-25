"""公开 GitHub 仓库结构拉取与架构深挖追问生成。"""

import base64
import re
from urllib.parse import urlsplit

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.llm import get_llm, without_thinking_for_simple_request
from app.interview.resume_parser import InterviewLLMError
from app.interview.schemas import (
    ParsedResume,
    RepoDeepDiveQuestion,
    RepoDeepDiveResult,
    RepoSnapshot,
)

_GITHUB_API_BASE = "https://api.github.com"
_ALLOWED_HOSTS = {"github.com", "www.github.com"}
_OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_MAX_README_CHARS = 8000
_MAX_TREE_PATHS = 80
_MAX_MANIFEST_FILES = 2
_MAX_MANIFEST_BYTES = 10_240
_MAX_MANIFEST_CHARS = 2500

_NOISE_PREFIXES = (
    ".git/",
    "node_modules/",
    "dist/",
    "build/",
    "target/",
    "vendor/",
    ".venv/",
    "venv/",
    "__pycache__/",
    ".pytest_cache/",
    ".mypy_cache/",
    ".idea/",
    ".vscode/",
    "coverage/",
)
_NOISE_FILENAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "uv.lock",
    "poetry.lock",
    "cargo.lock",
    "go.sum",
}
_NOISE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico",
    ".mp3", ".wav", ".flac", ".mp4", ".pdf", ".zip", ".jar",
    ".pyc", ".pyo", ".class", ".so", ".dll", ".woff", ".woff2", ".ttf",
}
_MANIFEST_PRIORITY = (
    "docker-compose.yml",
    "docker-compose.yaml",
    "pyproject.toml",
    "package.json",
    "pom.xml",
    "build.gradle",
    "go.mod",
    "cargo.toml",
)

_REPO_DEEP_DIVE_PROMPT = """你是资深系统架构师与技术面试官。请基于给定的 GitHub 仓库元数据、README、核心目录结构和关键配置文件，生成具有工程深度的架构追问。
要求：
1. architecture_summary 用 2~4 句准确概括项目定位、技术分层与核心数据流/控制流。
2. detected_patterns 提炼 3~8 个可从目录与配置中确认的架构模式或关键技术决策（如 RAG 混合检索、租约锁、Outbox、MCP 子进程、连接池、SSE 流式输出等）。
3. questions 生成 5~7 个深入追问，重点考察技术选型权衡（例如“为什么用 A 而不用 B？”）、一致性与并发边界、故障降级、性能瓶颈、安全隔离。
4. 每个问题必须在 evidence_files 中引用真实存在于给定目录树或配置文件中的路径，禁止虚构不存在的文件或模块。
5. rationale 说明面试官提出该问题的考察意图；expected_points 给出 2~4 条高分回答要点。"""


class InvalidGitHubUrlError(ValueError):
    """GitHub 仓库地址不合法或不在允许范围内。"""


class RepoNotFoundError(RuntimeError):
    """目标公开仓库不存在或无访问权限。"""


class RepoRateLimitError(RuntimeError):
    """GitHub API 请求达到频率限制。"""


class RepoFetchError(RuntimeError):
    """拉取 GitHub 仓库信息失败。"""


class _RepoDeepDiveLLMOutput(BaseModel):
    architecture_summary: str = Field(min_length=1)
    detected_patterns: list[str] = Field(default_factory=list)
    questions: list[RepoDeepDiveQuestion] = Field(default_factory=list)


def parse_github_repo_url(raw_url: str) -> tuple[str, str, str]:
    """严格校验公开 GitHub 仓库 URL，返回 (owner, repo, canonical_url)。"""
    text = (raw_url or "").strip()
    if not text or len(text) > 300:
        raise InvalidGitHubUrlError("请输入有效的公开 GitHub 仓库地址。")
    parsed = urlsplit(text)
    if parsed.scheme != "https" or parsed.username is not None or parsed.password is not None:
        raise InvalidGitHubUrlError("仅支持 https://github.com/<owner>/<repo> 格式的公开仓库地址。")
    host = (parsed.hostname or "").lower()
    if host not in _ALLOWED_HOSTS or parsed.port is not None:
        raise InvalidGitHubUrlError("仅支持 github.com 域名下的公开仓库。")
    if parsed.query or parsed.fragment:
        raise InvalidGitHubUrlError("请不要在仓库地址中携带查询参数或锚点。")

    segments = [seg for seg in parsed.path.split("/") if seg]
    if len(segments) < 2:
        raise InvalidGitHubUrlError("仓库地址需包含用户名和仓库名，例如 https://github.com/owner/repo。")
    owner = segments[0]
    repo = segments[1]
    if repo.endswith(".git"):
        repo = repo[:-4]
    if len(segments) > 2 and segments[2] not in {"tree", "blob"}:
        raise InvalidGitHubUrlError("请输入仓库首页地址，例如 https://github.com/owner/repo。")
    if not _OWNER_RE.fullmatch(owner) or not _REPO_RE.fullmatch(repo) or repo in {".", ".."}:
        raise InvalidGitHubUrlError("GitHub 用户名或仓库名格式不正确。")

    return owner, repo, f"https://github.com/{owner}/{repo}"


def _github_headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "TalkMate-InterviewPrep",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    token = get_settings().github_api_token.get_secret_value().strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _handle_github_response(response: httpx.Response, *, allow_not_found: bool = False) -> dict | None:
    if response.status_code == 404:
        if allow_not_found:
            return None
        raise RepoNotFoundError("未找到该公开 GitHub 仓库，请检查地址是否正确或确认仓库为公开状态。")
    if response.status_code == 429 or (
        response.status_code == 403 and response.headers.get("x-ratelimit-remaining") == "0"
    ):
        raise RepoRateLimitError("GitHub API 请求频率已达上限，请稍后重试或配置 GITHUB_API_TOKEN。")
    if response.status_code == 403:
        raise RepoRateLimitError("GitHub 拒绝访问该接口或触发速率限制，请稍后重试。")
    if response.status_code >= 400:
        raise RepoFetchError(f"GitHub 接口返回异常状态（{response.status_code}）。")
    try:
        data = response.json()
    except ValueError as exc:
        raise RepoFetchError("GitHub 接口返回了无法解析的数据。") from exc
    if not isinstance(data, dict):
        raise RepoFetchError("GitHub 接口响应格式异常。")
    return data


def _decode_github_content(payload: dict | None, *, max_chars: int) -> str:
    if not payload:
        return ""
    raw = payload.get("content")
    encoding = payload.get("encoding")
    if not isinstance(raw, str) or not raw:
        return ""
    if encoding == "base64":
        try:
            decoded = base64.b64decode(raw, validate=False).decode("utf-8", errors="replace")
        except Exception:
            return ""
    else:
        decoded = raw
    return decoded.replace("\x00", "").strip()[:max_chars]


def _is_noise_path(path: str) -> bool:
    lower = path.lower()
    if any(lower.startswith(prefix) or f"/{prefix}" in lower for prefix in _NOISE_PREFIXES):
        return True
    name = lower.rsplit("/", 1)[-1]
    if name in _NOISE_FILENAMES:
        return True
    dot = name.rfind(".")
    if dot != -1 and name[dot:] in _NOISE_EXTENSIONS:
        return True
    return False


def _select_tree_and_manifests(tree_items: list) -> tuple[list[str], list[str]]:
    candidates: list[tuple[int, str]] = []
    manifest_sizes: dict[str, int] = {}
    for item in tree_items:
        if not isinstance(item, dict):
            continue
        path = item.get("path")
        kind = item.get("type")
        if not isinstance(path, str) or not path or kind not in {"blob", "tree"}:
            continue
        if _is_noise_path(path):
            continue
        lower = path.lower()
        depth = path.count("/")
        if kind == "blob":
            size = item.get("size")
            if lower in _MANIFEST_PRIORITY and isinstance(size, int) and 0 < size <= _MAX_MANIFEST_BYTES:
                manifest_sizes[path] = size
        # 优先保留根目录配置文件与前两层核心源码/目录结构，让 LLM 更聚焦于架构边界。
        if lower in _MANIFEST_PRIORITY or lower in {"readme.md", "dockerfile", "nginx.conf"}:
            priority = 0
        elif depth == 0:
            priority = 1
        elif depth == 1:
            priority = 2
        elif depth == 2:
            priority = 3
        else:
            priority = 4
        candidates.append((priority, path + ("/" if kind == "tree" else "")))

    candidates.sort(key=lambda pair: (pair[0], pair[1]))
    seen: set[str] = set()
    selected: list[str] = []
    for _, path in candidates:
        if path in seen:
            continue
        seen.add(path)
        selected.append(path)
        if len(selected) >= _MAX_TREE_PATHS:
            break

    manifests = sorted(
        manifest_sizes.keys(),
        key=lambda p: _MANIFEST_PRIORITY.index(p.lower()),
    )[:_MAX_MANIFEST_FILES]
    return selected, manifests


def fetch_github_repo_snapshot(repo_url: str, *, client: httpx.Client | None = None) -> RepoSnapshot:
    """从 GitHub REST API 拉取公开仓库元数据、README、核心目录树与少量清单文件。"""
    owner, repo, canonical_url = parse_github_repo_url(repo_url)
    settings = get_settings()
    headers = _github_headers()
    own_client = client is None
    http = client or httpx.Client(
        timeout=settings.github_timeout_seconds,
        trust_env=settings.github_use_system_proxy,
        follow_redirects=False,
    )
    try:
        meta_resp = http.get(f"{_GITHUB_API_BASE}/repos/{owner}/{repo}", headers=headers)
        meta = _handle_github_response(meta_resp)
        if meta is None:
            raise RepoNotFoundError("未找到该公开 GitHub 仓库。")
        default_branch = str(meta.get("default_branch") or "main")
        full_name = str(meta.get("full_name") or f"{owner}/{repo}")
        description = str(meta.get("description") or "").strip()
        primary_language = meta.get("language") if isinstance(meta.get("language"), str) else None
        raw_topics = meta.get("topics")
        topics = [str(t).strip() for t in raw_topics if str(t).strip()][:12] if isinstance(raw_topics, list) else []

        readme_resp = http.get(f"{_GITHUB_API_BASE}/repos/{owner}/{repo}/readme", headers=headers)
        readme_payload = _handle_github_response(readme_resp, allow_not_found=True)
        readme_text = _decode_github_content(readme_payload, max_chars=_MAX_README_CHARS)

        tree_resp = http.get(
            f"{_GITHUB_API_BASE}/repos/{owner}/{repo}/git/trees/{default_branch}",
            params={"recursive": "1"},
            headers=headers,
        )
        tree_payload = _handle_github_response(tree_resp, allow_not_found=True)
        tree_items = tree_payload.get("tree") if isinstance(tree_payload, dict) else []
        directory_tree, manifest_paths = _select_tree_and_manifests(tree_items if isinstance(tree_items, list) else [])

        key_files: dict[str, str] = {}
        for path in manifest_paths:
            try:
                file_resp = http.get(
                    f"{_GITHUB_API_BASE}/repos/{owner}/{repo}/contents/{path}",
                    params={"ref": default_branch},
                    headers=headers,
                )
                file_payload = _handle_github_response(file_resp, allow_not_found=True)
                content = _decode_github_content(file_payload, max_chars=_MAX_MANIFEST_CHARS)
                if content:
                    key_files[path] = content
            except (RepoRateLimitError, RepoFetchError):
                # 清单文件为增强信息，单文件读取失败不影响主流程。
                continue
    except (InvalidGitHubUrlError, RepoNotFoundError, RepoRateLimitError, RepoFetchError):
        raise
    except httpx.HTTPError as exc:
        raise RepoFetchError("连接 GitHub 服务失败，请检查网络或稍后重试。") from exc
    finally:
        if own_client:
            http.close()

    return RepoSnapshot(
        owner=owner,
        repo=repo,
        full_name=full_name,
        repo_url=canonical_url,
        default_branch=default_branch,
        description=description,
        primary_language=primary_language,
        topics=topics,
        readme_text=readme_text,
        directory_tree=directory_tree,
        key_files=key_files,
    )


def _dedupe(items: list[str], limit: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = item.strip()
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
        if len(out) >= limit:
            break
    return out


def generate_repo_deep_dive(
    snapshot: RepoSnapshot,
    *,
    jd_text: str | None = None,
    resume: ParsedResume | None = None,
) -> RepoDeepDiveResult:
    """结合真实代码仓快照生成架构摘要与深挖面试追问，保留仓库权威元数据。"""
    sections = [
        f"仓库：{snapshot.full_name}（默认分支：{snapshot.default_branch}）",
    ]
    if snapshot.description:
        sections.append(f"简介：{snapshot.description}")
    if snapshot.primary_language:
        sections.append(f"主语言：{snapshot.primary_language}")
    if snapshot.topics:
        sections.append("标签：" + "、".join(snapshot.topics))
    if snapshot.directory_tree:
        sections.append("核心目录结构：\n" + "\n".join(snapshot.directory_tree))
    if snapshot.readme_text:
        sections.append("README 内容：\n" + snapshot.readme_text)
    if snapshot.key_files:
        for path, content in snapshot.key_files.items():
            sections.append(f"关键配置文件（{path}）：\n{content}")
    if resume is not None and resume.projects:
        proj_names = "、".join(p.name for p in resume.projects[:6])
        sections.append(f"候选人简历提及的项目：{proj_names}")
    if jd_text and jd_text.strip():
        sections.append(f"目标岗位 JD（请适当结合考察重点）：\n{jd_text.strip()[:3000]}")

    try:
        output = (
            without_thinking_for_simple_request(get_llm())
            .with_structured_output(_RepoDeepDiveLLMOutput)
            .invoke(
                [
                    SystemMessage(content=_REPO_DEEP_DIVE_PROMPT),
                    HumanMessage(content="\n\n".join(sections)),
                ]
            )
        )
    except Exception as exc:
        raise InterviewLLMError("代码仓深挖分析服务暂时不可用，请稍后重试。") from exc
    if output is None:
        raise InterviewLLMError("未能生成代码仓深挖追问，请稍后重试。")

    questions = [
        RepoDeepDiveQuestion(
            question=q.question.strip(),
            category=q.category.strip() or "架构设计",
            evidence_files=_dedupe(q.evidence_files, 5),
            rationale=q.rationale.strip(),
            expected_points=_dedupe(q.expected_points, 5),
        )
        for q in output.questions[:8]
        if q.question.strip()
    ]
    return RepoDeepDiveResult(
        repo_full_name=snapshot.full_name,
        repo_url=snapshot.repo_url,
        default_branch=snapshot.default_branch,
        description=snapshot.description,
        primary_language=snapshot.primary_language,
        topics=list(snapshot.topics),
        directory_tree=list(snapshot.directory_tree),
        architecture_summary=output.architecture_summary.strip(),
        detected_patterns=_dedupe(output.detected_patterns, 10),
        questions=questions,
    )
