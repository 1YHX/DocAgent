from __future__ import annotations

import argparse
import logging
import re
import warnings
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from docagent.config import Settings, settings
from docagent.vectorstore import get_vectorstore


SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}

# Regex that splits on Chinese/English sentence endings.
# Covers：。！？!? and also ".\n" for Markdown paragraphs.
_SENTENCE_SPLIT_RE = r"(?<=[。！？!?\.\n])\s*"


def _load_pdf(path: Path) -> list[Document]:
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    reader = PdfReader(str(path))
    docs = []
    for page_num, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        docs.append(Document(
            page_content=text,
            metadata={"source": str(path), "page": page_num},
        ))
    return docs


def _load_text(path: Path) -> list[Document]:
    return [Document(
        page_content=path.read_text(encoding="utf-8"),
        metadata={"source": str(path)},
    )]


def load_documents(source_dir: Path) -> list[Document]:
    documents: list[Document] = []
    for path in sorted(source_dir.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            continue
        if suffix == ".pdf":
            documents.extend(_load_pdf(path))
        else:
            documents.extend(_load_text(path))
    return documents


def split_documents(documents: list[Document], config: Settings = settings) -> list[Document]:
    if config.chunk_mode == "semantic":
        chunks = _split_semantic(documents, config)
    else:
        chunks = _split_fixed(documents, config)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = index
    return chunks


def _split_fixed(documents: list[Document], config: Settings = settings) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        separators=["\n\n", "\n", "。", "，", " ", ""],
    )
    return splitter.split_documents(documents)


def _split_semantic(documents: list[Document], config: Settings = settings) -> list[Document]:
    from langchain_experimental.text_splitter import SemanticChunker

    from docagent.models import build_embeddings

    kwargs: dict[str, object] = {
        "breakpoint_threshold_type": config.semantic_threshold_type,
        "sentence_split_regex": _SENTENCE_SPLIT_RE,
    }
    if config.semantic_threshold_amount is not None:
        kwargs["breakpoint_threshold_amount"] = config.semantic_threshold_amount

    chunker = SemanticChunker(build_embeddings(config), **kwargs)

    # SemanticChunker works on plain text; we process each Document
    # individually to preserve per-document metadata (source, page, etc.).
    all_chunks: list[Document] = []
    for doc in documents:
        text = doc.page_content.strip()
        if not text:
            continue
        try:
            sub_chunks = chunker.create_documents(
                [text],
                metadatas=[doc.metadata],
            )
            all_chunks.extend(sub_chunks)
        except Exception:
            # Fallback: if semantic splitting fails for a document
            # (e.g. too short to have sentence boundaries), keep it as-is.
            all_chunks.append(doc)
    return all_chunks


def ingest(config: Settings = settings, reset: bool = False) -> int:
    config.source_dir.mkdir(parents=True, exist_ok=True)
    documents = load_documents(config.source_dir)
    if not documents:
        raise RuntimeError(f"No supported documents found in {config.source_dir}. Add .md, .txt, or .pdf files.")

    chunks = split_documents(documents, config)
    if not chunks:
        raise RuntimeError(
            f"Documents in {config.source_dir} produced no extractable text chunks "
            "(for example, scanned PDFs without a text layer)."
        )
    vectorstore = get_vectorstore(config)
    if reset:
        vectorstore.reset_collection()
    else:
        existing = vectorstore.get()
        if existing and existing.get("ids"):
            warnings.warn(
                f"Adding {len(chunks)} chunks to an existing collection with "
                f"{len(existing['ids'])} entries. Run with reset=True (--reset) "
                "to avoid duplicate chunks.",
                stacklevel=2,
            )
    vectorstore.add_documents(chunks)
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into the DocAgent Chroma index.")
    parser.add_argument("--reset", action="store_true", help="Clear the existing Chroma collection before ingesting.")
    args = parser.parse_args()
    count = ingest(reset=args.reset)
    print(f"Ingested {count} chunks into {settings.persist_dir}.")


if __name__ == "__main__":
    main()
