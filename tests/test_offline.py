"""Offline unit tests for fixed chunking and RRF helpers."""
import unittest
from langchain_core.documents import Document
from rag.chunking import split_parent_child
from rag.config import Settings

class ChunkingTests(unittest.TestCase):
    def test_parent_child_sizes_and_metadata(self):
        settings = Settings(
            api_key="", chat_model="gemini-2.5-flash",
            embedding_model="models/gemini-embedding-001",
            parent_chunk_size=500, parent_overlap=50,
            child_chunk_size=120, child_overlap=20,
            top_k=3, dense_fetch_k=10, bm25_fetch_k=10, rrf_k=60,
            data_dir=__import__("pathlib").Path("./data"),
        )
        page = Document(
            page_content=("Telangana investment summit creates opportunities. " * 60),
            metadata={"source": "test.pdf", "page_number": 1},
        )
        parents, children = split_parent_child([page], settings)
        self.assertTrue(parents)
        self.assertTrue(children)
        self.assertTrue(all(len(d.page_content) <= 500 for d in parents.values()))
        self.assertTrue(all(len(d.page_content) <= 120 for d in children))
        self.assertTrue(all(d.metadata.get("parent_id") in parents for d in children))

if __name__ == "__main__":
    unittest.main()
