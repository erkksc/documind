from pathlib import Path

from documind.rag.ingest import _parse_frontmatter, doc_id_from_path, document_hash


def test_frontmatter_scalars():
    metadata, body = _parse_frontmatter('---\ntitle: "Guide"\nacl: platform,eng\n---\nBody')
    assert metadata == {"title": "Guide", "acl": "platform,eng"}
    assert body == "Body"
    assert _parse_frontmatter("Body") == ({}, "Body")


def test_metadata_only_changes_invalidate_hash():
    initial = document_hash("Body", "Guide", "platform", ["eng", "platform"])
    assert initial == document_hash("Body", "Guide", "platform", ["platform", "eng"])
    assert initial != document_hash("Body", "Guide", "platform", ["legal"])
    assert initial != document_hash("Body", "New title", "platform", ["eng", "platform"])


def test_document_ids_are_relative():
    assert doc_id_from_path(Path("corpus/runbooks/payments.md"), Path("corpus")) == "runbooks/payments.md"
