"""Environment-backed configuration with validation."""
import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")


def _int_env(name: str, default: int, minimum: int = 1, maximum: int = 1_000_000) -> int:
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")
    return value


@dataclass(frozen=True)
class Settings:
    api_key: str
    chat_model: str
    embedding_model: str
    parent_chunk_size: int
    parent_overlap: int
    child_chunk_size: int
    child_overlap: int
    top_k: int
    dense_fetch_k: int
    bm25_fetch_k: int
    rrf_k: int
    data_dir: Path

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @classmethod
    def from_env(cls) -> "Settings":
        parent_size = _int_env("PARENT_CHUNK_SIZE", 1800, 100, 20_000)
        parent_overlap = _int_env("PARENT_CHUNK_OVERLAP", 150, 0, 19_999)
        child_size = _int_env("CHILD_CHUNK_SIZE", 450, 50, 10_000)
        child_overlap = _int_env("CHILD_CHUNK_OVERLAP", 75, 0, 9_999)
        if parent_overlap >= parent_size:
            raise ValueError("PARENT_CHUNK_OVERLAP must be smaller than PARENT_CHUNK_SIZE.")
        if child_size >= parent_size:
            raise ValueError("CHILD_CHUNK_SIZE must be smaller than PARENT_CHUNK_SIZE.")
        if child_overlap >= child_size:
            raise ValueError("CHILD_CHUNK_OVERLAP must be smaller than CHILD_CHUNK_SIZE.")
        data_dir = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data"))).expanduser()
        if not data_dir.is_absolute():
            data_dir = (BASE_DIR / data_dir).resolve()
        return cls(
            api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            chat_model=os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash").strip(),
            embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001").strip(),
            parent_chunk_size=parent_size,
            parent_overlap=parent_overlap,
            child_chunk_size=child_size,
            child_overlap=child_overlap,
            top_k=_int_env("RETRIEVAL_TOP_K", 4, 1, 50),
            dense_fetch_k=_int_env("DENSE_FETCH_K", 20, 1, 200),
            bm25_fetch_k=_int_env("BM25_FETCH_K", 20, 1, 200),
            rrf_k=_int_env("RRF_K", 60, 1, 10_000),
            data_dir=data_dir,
        )
