"""Hybrid retrieval: FAISS dense + BM25 sparse + Reciprocal Rank Fusion."""
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from rag.config import Settings
from rag.index_store import load_index
from rag.errors import RetrievalError
from rag.models import RetrievalHit


def reciprocal_rank_fusion(rankings: list[list[Document]], rrf_k: int = 60):
    """Return (documents, scores) keyed by stable document identity."""
    scores: dict[tuple, float] = {}
    docs: dict[tuple, Document] = {}
    for ranking in rankings:
        seen_in_ranking = set()
        for rank, doc in enumerate(ranking, start=1):
            key = (doc.metadata.get("parent_id"), doc.metadata.get("child_index"), doc.page_content)
            if key in seen_in_ranking:
                continue
            seen_in_ranking.add(key)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
            docs[key] = doc
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [docs[key] for key in ordered], {key: scores[key] for key in ordered}


class HybridRetriever:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.vector_store, self.child_docs, self.parent_docs, self.manifest = load_index(settings)
        if not self.child_docs:
            raise ValueError("The index contains no searchable chunks.")
        self.bm25 = BM25Retriever.from_documents(self.child_docs)
        self.bm25.k = min(settings.bm25_fetch_k, len(self.child_docs))

    def retrieve(self, query: str) -> list[RetrievalHit]:
        query = query.strip()
        if not query or len(query) > 2000:
            raise ValueError("Question must contain between 1 and 2,000 characters.")
        try:
            dense_docs = self.vector_store.similarity_search(
                query, k=min(self.settings.dense_fetch_k, len(self.child_docs))
            )
        except Exception as exc:
            raise RetrievalError("Dense FAISS retrieval failed.") from exc
        try:
            sparse_docs = self.bm25.invoke(query)
        except Exception as exc:
            raise RetrievalError("Sparse BM25 retrieval failed.") from exc
        ranked_docs, scores = reciprocal_rank_fusion(
            [dense_docs, sparse_docs], self.settings.rrf_k
        )
        parent_groups: dict[str, list[tuple[Document, float]]] = {}
        for doc in ranked_docs:
            parent_id = doc.metadata.get("parent_id")
            if parent_id:
                key = (doc.metadata.get("parent_id"), doc.metadata.get("child_index"), doc.page_content)
                parent_groups.setdefault(parent_id, []).append((doc, scores[key]))
        ranked_parents = sorted(
            parent_groups.items(), key=lambda item: sum(score for _, score in item[1]), reverse=True
        )[:self.settings.top_k]
        hits = []
        for parent_id, matched in ranked_parents:
            parent = self.parent_docs.get(parent_id)
            if parent is None:
                continue
            hits.append(RetrievalHit(
                parent=parent,
                score=sum(score for _, score in matched),
                matched_children=[(doc.page_content, score) for doc, score in matched[:3]],
                context=parent.page_content,
            ))
        return hits
