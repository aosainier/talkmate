"""中文与中英混合文本的 BM25 分词、倒排词频构建与 Okapi BM25 计分。"""

from __future__ import annotations

import logging
import math
import re
import warnings
from collections import Counter
from collections.abc import Mapping, Sequence

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=SyntaxWarning, module=r"jieba(\..*)?$")
    import jieba

jieba.setLogLevel(logging.WARNING)

_VALID_TOKEN = re.compile(r"^[0-9a-z\u4e00-\u9fff]+$")
_CJK_SPAN = re.compile(r"[\u4e00-\u9fff]{2,}")
_STOP_TOKENS = frozenset({
    "的", "了", "吗", "呢", "吧", "啊", "哦", "呀", "嘛", "么",
    "是", "在", "有", "和", "与", "及", "或", "而", "但", "却",
    "把", "被", "让", "给", "对", "向", "从", "到", "于", "以",
    "就", "都", "也", "还", "很", "更", "最", "太", "挺", "只",
    "这", "那", "个", "些", "种", "样", "里", "上", "下", "中",
    "我", "你", "他", "她", "它", "们", "您", "咱们", "自己",
    "什么", "怎么", "怎样", "如何", "为什么", "一下", "一点", "一个",
    "可以", "能够", "应该", "需要", "想要", "觉得", "如果", "因为", "所以",
})


def tokenize_for_bm25(text: str) -> list[str]:
    """对中文与英文/数字混合文本做搜索引擎级分词，仅在长复合词内部补充双字切分，避免跨词边界噪声。"""
    normalized = (text or "").strip().lower()
    if not normalized:
        return []

    tokens: list[str] = []
    seen_in_cut: set[str] = set()
    for raw in jieba.lcut_for_search(normalized):
        token = raw.strip()
        if not token or not _VALID_TOKEN.match(token):
            continue
        if token in _STOP_TOKENS:
            continue
        if len(token) == 1 and (token.isdigit() or ("\u4e00" <= token <= "\u9fff")):
            continue
        tokens.append(token)
        seen_in_cut.add(token)
        # 仅对 4 字及以上的未拆分中文复合词在词内补充双字切分，绝不跨越句子词边界。
        if len(token) >= 4 and _CJK_SPAN.fullmatch(token):
            for idx in range(len(token) - 1):
                bigram = token[idx : idx + 2]
                if bigram not in _STOP_TOKENS and bigram not in seen_in_cut:
                    tokens.append(bigram)
                    seen_in_cut.add(bigram)

    return tokens


def unique_query_terms(query: str) -> list[str]:
    """提取去重且保持原顺序的查询词项，用于构造 PostgreSQL tsquery 与 BM25 计分。"""
    seen: set[str] = set()
    ordered: list[str] = []
    for token in tokenize_for_bm25(query):
        if token not in seen:
            seen.add(token)
            ordered.append(token)
    return ordered


def build_bm25_index_fields(
    title: str, category: str | None, content: str,
) -> tuple[str, dict[str, int], int]:
    """为单条知识子块生成 PostgreSQL tsvector 文本、词频字典与文档长度。

    标题词权重计 2 次，使标题精确命中获得更高的词频贡献。
    """
    combined = f"{title}\n{title}\n{category or ''}\n{content}"
    tokens = tokenize_for_bm25(combined)
    if not tokens:
        return "", {}, 0
    counts = dict(Counter(tokens))
    tsv_space_text = " ".join(counts.keys())
    return tsv_space_text, counts, len(tokens)


def score_okapi_bm25(
    query_terms: Sequence[str],
    doc_tf: Mapping[str, int],
    doc_len: int,
    *,
    total_docs: int,
    avg_doc_len: float,
    doc_freqs: Mapping[str, int],
    k1: float = 1.5,
    b: float = 0.75,
) -> tuple[float, int, float]:
    """计算标准 Okapi BM25 分数、命中查询词数，以及按查询总 IDF 归一的词汇覆盖比。"""
    if not query_terms or not doc_tf or total_docs <= 0:
        return 0.0, 0, 0.0

    safe_avgdl = max(1.0, float(avg_doc_len))
    safe_dl = max(1, int(doc_len))
    norm_factor = k1 * (1.0 - b + b * (safe_dl / safe_avgdl))
    ref_tf_unit = (1.0 * (k1 + 1.0)) / (1.0 + k1)

    score = 0.0
    ref_total = 0.0
    matched = 0
    unmatched_ref_df = max(1, total_docs // 8)
    for term in query_terms:
        raw_df = int(doc_freqs.get(term, 0))
        effective_df = raw_df if raw_df > 0 else unmatched_ref_df
        idf = math.log(1.0 + (max(0, total_docs - effective_df) + 0.5) / (effective_df + 0.5))
        ref_total += idf * ref_tf_unit
        tf = int(doc_tf.get(term, 0))
        if tf <= 0 or raw_df <= 0:
            continue
        matched += 1
        tf_component = (tf * (k1 + 1.0)) / (tf + norm_factor)
        score += idf * tf_component

    idf_ratio = (score / ref_total) if ref_total > 0 else 0.0
    return score, matched, idf_ratio


def normalize_bm25_score(
    raw_bm25: float,
    matched_terms: int,
    total_query_terms: int,
    idf_ratio: float = 0.0,
) -> float:
    """结合查询总 IDF 覆盖比与命中词数将 BM25 分数映射至 [0, 0.95]，消除语料规模差异。"""
    if raw_bm25 <= 0.0 or matched_terms <= 0 or total_query_terms <= 0:
        return 0.0
    term_coverage = min(1.0, matched_terms / max(1, total_query_terms))
    if total_query_terms >= 3 and matched_terms <= 1 and idf_ratio < 0.5:
        return min(0.55, 0.35 * idf_ratio)
    effective_ratio = max(idf_ratio, term_coverage * (raw_bm25 / (raw_bm25 + 2.5)))
    return min(0.95, 0.25 + 0.65 * min(1.08, effective_ratio))
