"""Persist FAISS natively with validated JSON metadata (no pickle loading)."""
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import faiss
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from rag.config import Settings

INDEX_FILE = "children.faiss"
DOCS_FILE = "children.json"
PARENTS_FILE = "parents.json"
MANIFEST_FILE = "manifest.json"
INDEX_FILES = (INDEX_FILE, DOCS_FILE, PARENTS_FILE)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_embeddings(settings: Settings) -> GoogleGenerativeAIEmbeddings:
    if not settings.api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Configure it in your local .env file.")
    return GoogleGenerativeAIEmbeddings(model=settings.embedding_model, google_api_key=settings.api_key)


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.flush()
        os.fsync(handle.fileno())


def save_index(settings: Settings, child_docs: list[Document], parent_docs: dict[str, Document], manifest: dict) -> None:
    """Build into a staging directory; publish manifest last as commit marker."""
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    if not child_docs or not parent_docs:
        raise ValueError("Cannot save an empty vector index.")
    embeddings = make_embeddings(settings)
    vector_store = FAISS.from_documents(child_docs, embeddings)
    with tempfile.TemporaryDirectory(prefix="index-build-", dir=settings.index_dir) as temp_dir:
        stage = Path(temp_dir)
        faiss.write_index(vector_store.index, str(stage / INDEX_FILE))
        docs_payload = []
        for row_id, doc_id in vector_store.index_to_docstore_id.items():
            doc = vector_store.docstore.search(doc_id)
            docs_payload.append({"row_id": int(row_id), "doc_id": str(doc_id),
                                 "page_content": doc.page_content, "metadata": doc.metadata})
        _write_json(stage / DOCS_FILE, docs_payload)
        _write_json(stage / PARENTS_FILE, {
            pid: {"page_content": doc.page_content, "metadata": doc.metadata}
            for pid, doc in parent_docs.items()
        })
        committed_manifest = dict(manifest)
        committed_manifest["artifacts_sha256"] = {name: _sha256(stage / name) for name in INDEX_FILES}
        _write_json(stage / MANIFEST_FILE, committed_manifest)
        # Remove old commit marker first; manifest is always published last.
        (settings.index_dir / MANIFEST_FILE).unlink(missing_ok=True)
        for name in INDEX_FILES:
            os.replace(stage / name, settings.index_dir / name)
        os.replace(stage / MANIFEST_FILE, settings.index_dir / MANIFEST_FILE)


def load_index(settings: Settings) -> tuple[FAISS, list[Document], dict[str, Document], dict]:
    paths = {name: settings.index_dir / name for name in (*INDEX_FILES, MANIFEST_FILE)}
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Knowledge base is incomplete. Re-ingest the PDF; missing: " + ", ".join(missing))
    try:
        with paths[MANIFEST_FILE].open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        checksums = manifest.get("artifacts_sha256", {})
        if not all(checksums.get(name) == _sha256(paths[name]) for name in INDEX_FILES):
            raise ValueError("Index integrity check failed. Re-ingest the source PDF.")
        with paths[DOCS_FILE].open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        with paths[PARENTS_FILE].open("r", encoding="utf-8") as handle:
            parent_payload = json.load(handle)
        if not isinstance(payload, list) or not isinstance(parent_payload, dict) or not payload:
            raise ValueError("Index metadata has an invalid structure. Re-ingest the PDF.")
        native_index = faiss.read_index(str(paths[INDEX_FILE]))
        if native_index.ntotal != len(payload):
            raise ValueError("FAISS and document metadata counts do not match. Re-ingest the PDF.")
        docstore_mapping = {}
        index_to_docstore_id = {}
        child_docs = []
        for item in payload:
            row_id = int(item["row_id"])
            doc_id = str(item["doc_id"])
            if row_id < 0 or row_id >= native_index.ntotal or row_id in index_to_docstore_id:
                raise ValueError("Index row mapping is invalid. Re-ingest the PDF.")
            doc = Document(page_content=str(item["page_content"]), metadata=item.get("metadata", {}))
            docstore_mapping[doc_id] = doc
            index_to_docstore_id[row_id] = doc_id
            child_docs.append(doc)
        if len(index_to_docstore_id) != native_index.ntotal:
            raise ValueError("Index row mapping is incomplete. Re-ingest the PDF.")
        parent_docs = {
            str(pid): Document(page_content=str(item["page_content"]), metadata=item.get("metadata", {}))
            for pid, item in parent_payload.items()
        }
        vector_store = FAISS(embedding_function=make_embeddings(settings), index=native_index,
                             docstore=InMemoryDocstore(docstore_mapping),
                             index_to_docstore_id=index_to_docstore_id)
        return vector_store, child_docs, parent_docs, manifest
    except (json.JSONDecodeError, KeyError, TypeError, OSError, RuntimeError) as exc:
        raise ValueError("The saved knowledge base is corrupted or unreadable. Re-ingest the source PDF.") from exc
