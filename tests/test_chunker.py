import pytest

from documind.rag.chunker import chunk_markdown

DOC = (
    "# Deployment guide\n\n## Requirements\n\nConfigure cluster access.\n\n## Deploy\n\n" + "long text " * 200
)


def test_chunks_follow_sections():
    chunks = chunk_markdown("## A\n\ntext a\n\n## B\n\ntext b", title="Doc")
    assert {chunk.section for chunk in chunks} == {"A", "B"}


def test_context_prefix():
    chunks = chunk_markdown("## Rollback\n\nSteps.", title="Runbook")
    assert chunks[0].text.startswith("Runbook > Rollback")


def test_chunk_size():
    chunks = chunk_markdown(DOC, title="Guide", max_chars=500, overlap=50)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 500 for chunk in chunks)


def test_sequential_positions():
    chunks = chunk_markdown(DOC, title="Guide", max_chars=500)
    assert [chunk.position for chunk in chunks] == list(range(len(chunks)))


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_invalid_sizes_fail_fast(size, overlap):
    with pytest.raises(ValueError):
        chunk_markdown("text", max_chars=size, overlap=overlap)


def test_long_prefix_does_not_create_infinite_loop():
    chunks = chunk_markdown(
        "## " + "section" * 30 + "\n\n" + "body " * 100, title="title" * 100, max_chars=100, overlap=90
    )
    assert chunks and all(len(chunk.text) <= 100 for chunk in chunks)
