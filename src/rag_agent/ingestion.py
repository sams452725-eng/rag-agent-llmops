"""Document loading, chunking and vector index (FAISS / Chroma) management."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

if TYPE_CHECKING:
    from langchain_core.embeddings import Embeddings
    from langchain_core.vectorstores import VectorStore

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}
# Korean-aware separators: paragraph -> line -> sentence ("다." endings) -> word -> char
DEFAULT_SEPARATORS = ["\n\n", "\n", "다. ", ". ", "? ", "! ", " ", ""]
FAISS_INDEX_NAME = "index"
CHROMA_COLLECTION = "rag_agent"


@dataclass(frozen=True)
class IngestResult:
    num_files: int
    num_documents: int
    num_chunks: int
    total_chunks: int
    backend: str


def iter_files(paths: Iterable[str | Path]) -> list[Path]:
    """Expand directories and filter supported file types."""
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files.extend(p for p in sorted(path.rglob("*")) if p.suffix.lower() in SUPPORTED_SUFFIXES)
        elif path.suffix.lower() in SUPPORTED_SUFFIXES and path.exists():
            files.append(path)
        else:
            logger.warning("skip unsupported or missing file", extra={"path": str(path)})
    return files


def load_documents(paths: Iterable[str | Path]) -> list[Document]:
    """Load PDF (page-wise) and TXT/MD files with provenance metadata."""
    from langchain_community.document_loaders import PyPDFLoader, TextLoader

    docs: list[Document] = []
    ingested_at = datetime.now(UTC).isoformat()
    for file in iter_files(paths):
        suffix = file.suffix.lower()
        loader = PyPDFLoader(str(file)) if suffix == ".pdf" else TextLoader(str(file), encoding="utf-8")
        for doc in loader.load():
            doc.metadata.update(
                {
                    "source": file.name,
                    "path": str(file),
                    "file_type": suffix.lstrip("."),
                    "ingested_at": ingested_at,
                }
            )
            docs.append(doc)
    return docs


def make_chunk_id(source: str, index: int, content: str) -> str:
    digest = hashlib.sha1(f"{source}:{index}:{content}".encode()).hexdigest()
    return digest[:16]


def split_documents(
    docs: Sequence[Document], chunk_size: int = 500, chunk_overlap: int = 50
) -> list[Document]:
    """Split documents and attach a deterministic ``chunk_id`` + ``chunk_index``."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=DEFAULT_SEPARATORS,
        keep_separator="end",
    )
    chunks = splitter.split_documents(list(docs))
    per_source: dict[str, int] = {}
    for chunk in chunks:
        source = str(chunk.metadata.get("source", "unknown"))
        idx = per_source.get(source, 0)
        per_source[source] = idx + 1
        chunk.metadata["chunk_index"] = idx
        chunk.metadata["chunk_id"] = make_chunk_id(source, idx, chunk.page_content)
    return chunks


def save_chunks(chunks: Sequence[Document], path: Path) -> None:
    """Persist chunks as JSONL so BM25 can be rebuilt without re-parsing files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({"page_content": c.page_content, "metadata": c.metadata}, ensure_ascii=False))
            f.write("\n")


def load_chunks(path: Path) -> list[Document]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [Document(**json.loads(line)) for line in f if line.strip()]


def dedupe_chunks(chunks: Iterable[Document]) -> list[Document]:
    seen: set[str] = set()
    unique: list[Document] = []
    for c in chunks:
        cid = str(c.metadata.get("chunk_id"))
        if cid in seen:
            continue
        seen.add(cid)
        unique.append(c)
    return unique


def build_vector_store(
    chunks: Sequence[Document], embeddings: Embeddings, backend: str, index_dir: Path
) -> VectorStore:
    """(Re)build the dense index from scratch and persist it."""
    index_dir.mkdir(parents=True, exist_ok=True)
    ids = [str(c.metadata["chunk_id"]) for c in chunks]
    if backend == "faiss":
        from langchain_community.vectorstores import FAISS

        store = FAISS.from_documents(list(chunks), embeddings, ids=ids)
        store.save_local(str(index_dir / "faiss"), index_name=FAISS_INDEX_NAME)
        return store
    if backend == "chroma":
        from langchain_chroma import Chroma

        store = Chroma(
            collection_name=CHROMA_COLLECTION,
            embedding_function=embeddings,
            persist_directory=str(index_dir / "chroma"),
        )
        existing = store.get(include=[])["ids"]
        if existing:
            store.delete(ids=existing)
        store.add_documents(list(chunks), ids=ids)
        return store
    raise ValueError(f"unknown vector backend: {backend}")


def load_vector_store(embeddings: Embeddings, backend: str, index_dir: Path) -> VectorStore | None:
    if backend == "faiss":
        faiss_dir = index_dir / "faiss"
        if not (faiss_dir / f"{FAISS_INDEX_NAME}.faiss").exists():
            return None
        from langchain_community.vectorstores import FAISS

        return FAISS.load_local(
            str(faiss_dir),
            embeddings,
            index_name=FAISS_INDEX_NAME,
            allow_dangerous_deserialization=True,  # index is produced locally by this service
        )
    if backend == "chroma":
        chroma_dir = index_dir / "chroma"
        if not chroma_dir.exists():
            return None
        from langchain_chroma import Chroma

        return Chroma(
            collection_name=CHROMA_COLLECTION,
            embedding_function=embeddings,
            persist_directory=str(chroma_dir),
        )
    raise ValueError(f"unknown vector backend: {backend}")
