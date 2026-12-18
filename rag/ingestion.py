"""Ingestion orchestration: load -> fixed parent/child chunks -> embeddings -> FAISS."""
import hashlib
import json
from pathlib import Path
import re
from langchain_core.documents import Document

from rag.chunking import split_parent_child
from rag.config import Settings
from rag.index_store import save_index
from rag.loaders import load_pdf

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def ingest_pdf(path: str | Path, settings: Settings, progress=None, force: bool = False, source_name: str | None = None) -> dict:
    progress = progress or (lambda label, value: None)
    file_path = Path(path).resolve()
    document_name = Path(source_name or file_path.name).name
    document_name = re.sub(r"[^A-Za-z0-9._ -]", "_", document_name).strip(" .")
    if not document_name:
        raise ValueError("The uploaded filename is invalid.")
    if not document_name.lower().endswith(".pdf"):
        raise ValueError("Only PDF filenames are accepted.")
    digest = sha256_file(file_path)
    manifest_path = settings.index_dir / "manifest.json"
    old_manifest = {}
    old_children: list[dict] = []
    old_parents: dict = {}

    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as handle:
            old_manifest = json.load(handle)
        if old_manifest.get("files", {}).get(document_name, {}).get("sha256") == digest and not force:
            return {
                "status": "skipped",
                "message": f"{document_name} is already indexed and unchanged.",
                "parents": old_manifest.get("files", {}).get(document_name, {}).get("parents", 0),
                "children": old_manifest.get("files", {}).get(document_name, {}).get("children", 0),
            }
        docs_file = settings.index_dir / "children.json"
        parents_file = settings.index_dir / "parents.json"
        if docs_file.exists():
            old_children = json.loads(docs_file.read_text(encoding="utf-8"))
        if parents_file.exists():
            old_parents = json.loads(parents_file.read_text(encoding="utf-8"))

    progress("Loading PDF pages", 0.05)
    pages = load_pdf(file_path)
    for page in pages:
        page.metadata["source"] = document_name

    progress("Creating fixed parent-child chunks", 0.15)
    new_parents, new_children = split_parent_child(pages, settings)

    # Replacing a same-named file removes its old chunks before indexing.
    old_children = [
        item for item in old_children
        if item.get("metadata", {}).get("source") != document_name
    ]
    old_parents = {
        pid: item for pid, item in old_parents.items()
        if item.get("metadata", {}).get("source") != document_name
    }

    new_child_payload = [
        {"page_content": d.page_content, "metadata": d.metadata}
        for d in new_children
    ]
    new_parent_payload = {
        pid: {"page_content": d.page_content, "metadata": d.metadata}
        for pid, d in new_parents.items()
    }
    all_child_payload = old_children + new_child_payload
    all_parent_payload = {**old_parents, **new_parent_payload}

    all_child_docs = [
        Document(page_content=item["page_content"], metadata=item["metadata"])
        for item in all_child_payload
    ]
    all_parent_docs = {
        pid: Document(page_content=item["page_content"], metadata=item["metadata"])
        for pid, item in all_parent_payload.items()
    }

    progress("Embedding child chunks with Gemini and building FAISS", 0.25)
    manifest = old_manifest if isinstance(old_manifest, dict) else {}
    files_meta = dict(manifest.get("files", {}))
    files_meta[document_name] = {
        "sha256": digest,
        "parents": len(new_parents),
        "children": len(new_children),
    }
    manifest = {
        "files": files_meta,
        "total_parents": len(all_parent_docs),
        "total_children": len(all_child_docs),
        "chunking": {
            "parent_size": settings.parent_chunk_size,
            "parent_overlap": settings.parent_overlap,
            "child_size": settings.child_chunk_size,
            "child_overlap": settings.child_overlap,
        },
    }
    save_index(settings, all_child_docs, all_parent_docs, manifest)
    progress("Index saved successfully", 1.0)
    return {
        "status": "ingested",
        "message": f"Indexed {document_name}.",
        "parents": len(new_parents),
        "children": len(new_children),
        "total_children": len(all_child_docs),
    }
