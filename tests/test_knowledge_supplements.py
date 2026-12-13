"""离线验证知识缺口补充的人工审核、入库事务和来源保护。"""

import sys
from unittest.mock import Mock

import psycopg
import pytest

from app.rag import store, supplements
from app.rag.loader import LoadedDocument
from scripts import ingest_knowledge, knowledge_supplements


SOURCE = "https://example.org/communication"
BODY = "主持人先复述已达成的共识，再邀请参与者说明仍需澄清的事项。"


@pytest.fixture
def gap_id(isolated_db, monkeypatch):
    for module in (store, supplements):
        monkeypatch.setattr(module, "get_connection", isolated_db)
    assert store.record_knowledge_gap("如何总结会议", source="web_fallback")
    return store.list_knowledge_gaps(only_open=True)[0].id


def _stage(gap_id, content=BODY):
    return supplements.stage_supplement(
        gap_id, LoadedDocument("draft", "会议总结", "会议沟通", content), source_kind="external", source_ref=SOURCE,
    )


def test_cli_requires_review_then_publishes_the_reviewed_snapshot_once(
    gap_id, isolated_db, tmp_path, monkeypatch, capsys, fake_embedder,
):
    document = tmp_path / "draft.md"
    document.write_text(
        f"---\ntitle: 会议总结\ncategory: 会议沟通\nsource_url: {SOURCE}\n---\n\n{BODY}",
        encoding="utf-8",
    )
    embed = Mock(wraps=fake_embedder)
    monkeypatch.setattr(supplements, "get_embedder", lambda: embed)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["knowledge_supplements", *map(str, args)])
        exit_code = knowledge_supplements.main()
        result = capsys.readouterr()
        return exit_code, result.out + result.err

    exit_code, receipt = run("stage", gap_id, document, "--source-url", SOURCE)
    assert exit_code == 0 and "pending" in receipt
    supplement_id = int(receipt.split()[1])
    assert _stage(gap_id).id == supplement_id
    assert run("publish", supplement_id)[0] == 1
    assert store.search_knowledge(BODY) == []
    embed.embed_texts.assert_not_called()
    assert store.list_knowledge_gaps()[0].status == "open"

    document.write_text("这次更改尚未审核。", encoding="utf-8")
    assert BODY in run("show", supplement_id)[1]
    assert run("approve", supplement_id, "--reviewer", "内容审核员")[0] == 0
    assert run("publish", supplement_id)[0] == 0
    assert run("publish", supplement_id)[0] == 0
    embed.embed_texts.assert_called_once_with([BODY])
    assert store.search_knowledge(BODY)[0].content == BODY
    assert store.list_knowledge_gaps(only_open=True) == []
    assert store.list_knowledge_gaps()[0].status == "resolved"
    with isolated_db() as connection:
        assert connection.execute("SELECT count(*) FROM knowledge_chunks").fetchone() == (1,)
        assert connection.execute(
            """
            SELECT s.source_kind, s.source_ref, s.reviewed_by, s.reviewed_at IS NOT NULL, d.doc_id
            FROM knowledge_supplements s JOIN knowledge_documents d ON s.published_document_pk = d.id
            """
        ).fetchall() == [("external", SOURCE, "内容审核员", True, f"gap-supplement-{gap_id}")]


def test_titles_alone_cannot_publish_or_close_a_gap(gap_id):
    draft = _stage(gap_id, "# 会议总结\n## 归纳共识")
    supplements.approve_supplement(draft.id, reviewer="内容审核员")
    embedder = Mock()

    with pytest.raises(supplements.SupplementError, match="可检索的正文"):
        supplements.publish_supplement(draft.id, embedder)

    embedder.embed_texts.assert_not_called()
    assert supplements.get_supplement(draft.id).published_document_pk is None
    assert store.list_knowledge_gaps(only_open=True)[0].id == gap_id


@pytest.mark.parametrize("with_metadata", [True, False])
def test_bulk_ingest_refuses_reviewed_workflow_inputs_before_embedding(tmp_path, monkeypatch, with_metadata):
    text = f"---\nsource_url: {SOURCE}\n---\n正文。" if with_metadata else "试图覆盖补充资料。"
    filename = "unreviewed.md" if with_metadata else "gap-supplement-1.md"
    (tmp_path / filename).write_text(text, encoding="utf-8")
    init_db = Mock()
    monkeypatch.setattr(store, "init_db", init_db)
    embed = Mock()
    with pytest.raises(store.IngestError, match="审核"):
        store.ingest_directory(tmp_path, embed)
    init_db.assert_not_called()
    embed.embed_texts.assert_not_called()


def test_bulk_ingest_custom_directory_requires_local_source_confirmation(tmp_path, monkeypatch, capsys):
    (tmp_path / "local.md").write_text("本地编辑的沟通知识。", encoding="utf-8")
    ingest = Mock(return_value=store.IngestReport(1, 1, 0))
    monkeypatch.setattr(ingest_knowledge, "ingest_directory", ingest)
    command = ["ingest_knowledge", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", command)
    assert ingest_knowledge.main() == 1
    assert "--trusted-local" in capsys.readouterr().err
    ingest.assert_not_called()

    monkeypatch.setattr(sys, "argv", [*command, "--trusted-local"])
    assert ingest_knowledge.main() == 0
    ingest.assert_called_once()


def test_bad_content_and_sources_cannot_enter_review(gap_id):
    with pytest.raises(supplements.SupplementError, match="有效标题"):
        _stage(gap_id, "# !!")
    for invalid_source in ("file:///tmp/resource", "https://user:pass@example.org", "https://example.org:bad"):
        with pytest.raises(supplements.SupplementError, match="来源链接"):
            supplements.stage_supplement(
                gap_id, LoadedDocument("draft", "标题", "", BODY),
                source_kind="external", source_ref=invalid_source,
            )
    with pytest.raises(supplements.SupplementError, match="外部资料来源"):
        supplements.stage_supplement(
            gap_id, LoadedDocument("draft", "标题", "", BODY),
            source_kind="local", source_ref=SOURCE,
        )


def test_publish_failure_keeps_review_and_preserves_atomicity(gap_id, isolated_db, monkeypatch, fake_embedder):
    case = _stage(gap_id)
    supplements.approve_supplement(case.id, reviewer="审核员")
    with pytest.raises(store.IngestError, match="维度"):
        supplements.publish_supplement(case.id, Mock(embed_texts=Mock(return_value=[[1.0]])))

    real_write = supplements.write_document

    def interrupted_write(*args, **kwargs):
        real_write(*args, **kwargs)
        raise psycopg.OperationalError("模拟事务中断")

    monkeypatch.setattr(supplements, "write_document", interrupted_write)
    with pytest.raises(supplements.SupplementError, match="数据库"):
        supplements.publish_supplement(case.id, fake_embedder)
    assert supplements.get_supplement(case.id).status == "approved"
    assert store.list_knowledge_gaps(only_open=True)[0].id == gap_id
    with isolated_db() as connection:
        assert connection.execute("SELECT count(*) FROM knowledge_documents").fetchone() == (0,)
        assert connection.execute("SELECT count(*) FROM knowledge_chunks").fetchone() == (0,)


def test_only_one_reviewed_supplement_can_close_the_same_gap(gap_id, fake_embedder):
    first = _stage(gap_id)
    winner = _stage(gap_id, "先核对每一项任务的负责人，再复述各自承诺的交付时间。")
    for case in (first, winner):
        supplements.approve_supplement(case.id, reviewer="审核员")

    def publish_other_during_embedding(texts):
        supplements.publish_supplement(winner.id, fake_embedder)
        return fake_embedder.embed_texts(texts)

    with pytest.raises(supplements.SupplementError, match="其他补充资料"):
        supplements.publish_supplement(first.id, Mock(embed_texts=publish_other_during_embedding))
    assert supplements.get_supplement(first.id).status == "approved"
    assert store.search_knowledge(winner.content)[0].content == winner.content
