"""Small typed structures shared by ingestion and retrieval."""
from dataclasses import dataclass, field
from langchain_core.documents import Document

@dataclass
class RetrievalHit:
    parent: Document
    score: float
    matched_children: list[tuple[str, float]] = field(default_factory=list)
    context: str = ""

    def source_dict(self, rank: int) -> dict:
        return {
            "rank": rank,
            "source": self.parent.metadata.get("source", "unknown"),
            "page": self.parent.metadata.get("page_number"),
            "rrf_score": round(self.score, 6),
            "matched_children": [
                {"text": text, "score": round(score, 6)}
                for text, score in self.matched_children[:3]
            ],
            "parent_text": self.parent.page_content,
        }
