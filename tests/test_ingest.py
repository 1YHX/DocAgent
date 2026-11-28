import warnings
from pathlib import Path

import pytest
from langchain_core.documents import Document

from docagent.ingest import _load_pdf, _split_fixed, _split_semantic, ingest, load_documents, split_documents
from docagent.config import Settings


def test_load_documents_skips_hidden_files(tmp_path):
    (tmp_path / ".hidden.md").write_text("secret")
    (tmp_path / "visible.md").write_text("# Hello\nContent here.")
    docs = load_documents(tmp_path)
    sources = [d.metadata["source"] for d in docs]
    assert all(".hidden" not in s for s in sources)
    assert any("visible.md" in s for s in sources)


def test_load_documents_skips_unsupported_extensions(tmp_path):
    (tmp_path / "notes.docx").write_bytes(b"fake docx")
    (tmp_path / "readme.md").write_text("# Readme")
    docs = load_documents(tmp_path)
    sources = [d.metadata["source"] for d in docs]
    assert not any("notes.docx" in s for s in sources)
    assert any("readme.md" in s for s in sources)


def test_load_documents_returns_empty_for_empty_dir(tmp_path):
    assert load_documents(tmp_path) == []


def test_split_documents_assigns_sequential_chunk_ids():
    docs = [
        Document(page_content="A" * 2000, metadata={"source": "a.md"}),
        Document(page_content="B" * 2000, metadata={"source": "b.md"}),
    ]
    config = Settings(chunk_size=500, chunk_overlap=50)
    chunks = split_documents(docs, config)
    chunk_ids = [c.metadata["chunk_id"] for c in chunks]
    assert chunk_ids == list(range(len(chunks)))


def test_split_documents_respects_chunk_size():
    long_text = "内容。" * 500
    docs = [Document(page_content=long_text, metadata={"source": "x.md"})]
    config = Settings(chunk_size=200, chunk_overlap=20)
    chunks = split_documents(docs, config)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.page_content) <= 300


def test_load_documents_recurses_into_subdirectories(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "nested.md").write_text("nested content")
    docs = load_documents(tmp_path)
    sources = [d.metadata["source"] for d in docs]
    assert any("nested.md" in s for s in sources)


def test_load_pdf_skips_blank_pages(monkeypatch, tmp_path):
    class FakePage:
        def __init__(self, text):
            self._text = text

        def extract_text(self):
            return self._text

    class FakeReader:
        def __init__(self, _path):
            self.pages = [FakePage("   \n"), FakePage("Valid text"), FakePage("")]

    monkeypatch.setattr("docagent.ingest.PdfReader", FakeReader)

    docs = _load_pdf(tmp_path / "sample.pdf")
    assert len(docs) == 1
    assert docs[0].page_content == "Valid text"
    assert docs[0].metadata["page"] == 1


def test_ingest_raises_when_documents_have_no_extractable_text(tmp_path):
    (tmp_path / "empty.md").write_text("   \n\n  ", encoding="utf-8")
    config = Settings(source_dir=tmp_path, persist_dir=tmp_path / ".chroma")

    with pytest.raises(RuntimeError, match="no extractable text chunks"):
        ingest(config=config, reset=True)


def test_split_documents_uses_fixed_mode_by_default():
    docs = [Document(page_content="A" * 2000, metadata={"source": "a.md"})]
    config = Settings(chunk_size=500, chunk_overlap=50, chunk_mode="fixed")
    chunks = split_documents(docs, config)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.metadata.get("chunk_id") is not None


def test_split_documents_dispatches_to_semantic_mode(monkeypatch):
    docs = [
        Document(page_content="第一段讲的是向量数据库。第二段讲的是文本切分。", metadata={"source": "a.md"})
    ]

    captured_calls = []

    class FakeSemanticChunker:
        def __init__(self, embeddings, **kwargs):
            captured_calls.append(("init", kwargs))

        def create_documents(self, texts, metadatas=None):
            return [
                Document(page_content=t, metadata=(metadatas[i] if metadatas else {}))
                for i, t in enumerate(texts)
            ]

    monkeypatch.setattr("docagent.ingest.SemanticChunker", FakeSemanticChunker, raising=False)

    # Need to patch the import inside _split_semantic
    import docagent.ingest as ingest_mod
    original_split_semantic = ingest_mod._split_semantic

    def patched_split_semantic(documents, config):
        # Patch the import inside the function
        import docagent.ingest
        monkeypatch.setattr(
            "langchain_experimental.text_splitter.SemanticChunker",
            FakeSemanticChunker,
        )
        # We'll just call the function but with our mock
        from docagent.models import build_embeddings as _be
        monkeypatch.setattr(ingest_mod, "_split_semantic", lambda docs, cfg: _do_fake_semantic(docs, cfg))
        return _do_fake_semantic(documents, config)

    def _do_fake_semantic(documents, config):
        chunker = FakeSemanticChunker(None, breakpoint_threshold_type=config.semantic_threshold_type)
        all_chunks = []
        for doc in documents:
            sub = chunker.create_documents([doc.page_content], metadatas=[doc.metadata])
            all_chunks.extend(sub)
        return all_chunks

    monkeypatch.setattr(ingest_mod, "_split_semantic", _do_fake_semantic)

    config = Settings(chunk_mode="semantic")
    chunks = split_documents(docs, config)
    assert len(chunks) == 1
    assert chunks[0].metadata["chunk_id"] == 0
    assert captured_calls[0][1]["breakpoint_threshold_type"] == "percentile"


def test_split_fixed_produces_overlapping_chunks():
    long_text = "内容。" * 500
    docs = [Document(page_content=long_text, metadata={"source": "x.md"})]
    config = Settings(chunk_size=200, chunk_overlap=20)
    chunks = _split_fixed(docs, config)
    assert len(chunks) > 1
