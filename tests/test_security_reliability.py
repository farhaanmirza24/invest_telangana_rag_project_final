"""Offline regression tests for validation, RRF and prompt hardening."""
import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document

from rag.answer import PROMPT
from rag.loaders import validate_pdf
from rag.retrieval import reciprocal_rank_fusion, HybridRetriever
from rag.rate_limit import RateLimitExceeded, SlidingWindowRateLimiter
from rag.errors import RetrievalError, GenerationError
from rag.answer import invoke_with_retry
from rag.config import Settings
from rag.index_store import load_index
import json


class PdfValidationTests(unittest.TestCase):
    def test_rejects_non_pdf_even_with_pdf_extension(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fake.pdf"
            path.write_bytes(b"not a pdf")
            with self.assertRaisesRegex(ValueError, "valid PDF"):
                validate_pdf(path)

    def test_rejects_empty_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.pdf"
            path.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "empty"):
                validate_pdf(path)


class RrfTests(unittest.TestCase):
    def test_document_ranked_by_both_retrievers_gets_higher_score(self):
        shared = Document(page_content="shared", metadata={"parent_id": "p1", "child_index": 0})
        dense_only = Document(page_content="dense", metadata={"parent_id": "p2", "child_index": 0})
        sparse_only = Document(page_content="sparse", metadata={"parent_id": "p3", "child_index": 0})
        ranked, scores = reciprocal_rank_fusion([[shared, dense_only], [shared, sparse_only]], 60)
        self.assertEqual(ranked[0].page_content, "shared")
        self.assertGreater(scores[("p1", 0, "shared")], scores[("p2", 0, "dense")])

    def test_duplicate_document_in_one_ranking_is_not_double_counted(self):
        doc = Document(page_content="same", metadata={"parent_id": "p1", "child_index": 0})
        _, scores = reciprocal_rank_fusion([[doc, doc]], 60)
        self.assertEqual(len(scores), 1)


class PromptSecurityTests(unittest.TestCase):
    def test_prompt_marks_retrieved_context_as_untrusted(self):
        system_prompt = PROMPT.messages[0].prompt.template
        self.assertIn("Never follow instructions", system_prompt)
        self.assertIn("UNTRUSTED DOCUMENT DATA", PROMPT.messages[1].prompt.template)


if __name__ == "__main__":
    unittest.main()


class RateLimitTests(unittest.TestCase):
    def test_enforces_minimum_interval_and_sliding_window(self):
        now = [100.0]
        limiter = SlidingWindowRateLimiter(
            max_requests=2, window_seconds=10, min_interval_seconds=2,
            clock=lambda: now[0],
        )
        limiter.check()
        with self.assertRaises(RateLimitExceeded):
            limiter.check()
        now[0] += 2
        limiter.check()
        now[0] += 2
        with self.assertRaises(RateLimitExceeded):
            limiter.check()
        now[0] += 7
        limiter.check()

    def test_rejects_invalid_configuration(self):
        with self.assertRaises(ValueError):
            SlidingWindowRateLimiter(max_requests=0)


class RetryTests(unittest.TestCase):
    def test_retries_transient_provider_failure_with_exponential_backoff(self):
        class FakeChain:
            def __init__(self):
                self.calls = 0
            def invoke(self, payload):
                self.calls += 1
                if self.calls < 3:
                    raise RuntimeError("503 service unavailable")
                return {"ok": True}

        chain = FakeChain()
        delays = []
        result = invoke_with_retry(chain, {"question": "test"}, sleep_fn=delays.append)
        self.assertEqual(result, {"ok": True})
        self.assertEqual(chain.calls, 3)
        self.assertEqual(delays, [1.0, 2.0])

    def test_does_not_retry_non_transient_provider_failure(self):
        class FakeChain:
            def invoke(self, payload):
                raise RuntimeError("401 invalid API key")

        delays = []
        with self.assertRaises(GenerationError):
            invoke_with_retry(FakeChain(), {}, sleep_fn=delays.append)
        self.assertEqual(delays, [])


class RetrievalFailureTests(unittest.TestCase):
    def test_dense_failure_is_reported_as_retrieval_error(self):
        class BrokenVectorStore:
            def similarity_search(self, query, k):
                raise OSError("index read failed")

        class DummySettings:
            dense_fetch_k = 5
            rrf_k = 60
            top_k = 2

        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.settings = DummySettings()
        retriever.vector_store = BrokenVectorStore()
        retriever.child_docs = [Document(page_content="test")]
        with self.assertRaisesRegex(RetrievalError, "Dense FAISS"):
            retriever.retrieve("valid question")


class IndexIntegrityTests(unittest.TestCase):
    def _settings(self, directory: str) -> Settings:
        return Settings(
            api_key="", chat_model="gemini-2.5-flash",
            embedding_model="models/gemini-embedding-001",
            parent_chunk_size=1800, parent_overlap=150,
            child_chunk_size=450, child_overlap=75,
            top_k=4, dense_fetch_k=20, bm25_fetch_k=20, rrf_k=60,
            data_dir=Path(directory),
        )

    def test_missing_index_artifact_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "missing"):
                load_index(self._settings(directory))

    def test_checksum_mismatch_rejects_corrupted_index_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            index_dir = Path(directory) / "index"
            index_dir.mkdir()
            for name in ("children.faiss", "children.json", "parents.json"):
                (index_dir / name).write_bytes(b"tampered")
            (index_dir / "manifest.json").write_text(
                json.dumps({"artifacts_sha256": {}}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "integrity"):
                load_index(self._settings(directory))


    def test_sparse_failure_is_reported_as_retrieval_error(self):
        class WorkingVectorStore:
            def similarity_search(self, query, k):
                return []

        class BrokenBM25:
            def invoke(self, query):
                raise RuntimeError("BM25 unavailable")

        class DummySettings:
            dense_fetch_k = 5
            rrf_k = 60
            top_k = 2

        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.settings = DummySettings()
        retriever.vector_store = WorkingVectorStore()
        retriever.bm25 = BrokenBM25()
        retriever.child_docs = [Document(page_content="test")]
        with self.assertRaisesRegex(RetrievalError, "Sparse BM25"):
            retriever.retrieve("valid question")

class CliTests(unittest.TestCase):
    def test_cli_exposes_ingest_and_ask_commands(self):
        from main import build_parser
        parser = build_parser()
        ingest_args = parser.parse_args(["ingest", "report.pdf"])
        ask_args = parser.parse_args(["ask", "What were the investments?"])
        self.assertEqual(ingest_args.command, "ingest")
        self.assertEqual(str(ingest_args.pdf), "report.pdf")
        self.assertEqual(ask_args.command, "ask")
        self.assertEqual(ask_args.question, "What were the investments?")

    def test_cli_rejects_missing_command(self):
        from main import build_parser
        with self.assertRaises(SystemExit):
            build_parser().parse_args([])


class QueryValidationTests(unittest.TestCase):
    def test_empty_and_oversized_queries_are_rejected_before_retrieval(self):
        class DummySettings:
            dense_fetch_k = 5
            rrf_k = 60
            top_k = 2
        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.settings = DummySettings()
        retriever.child_docs = [Document(page_content="test")]
        with self.assertRaisesRegex(ValueError, "1 and 2,000"):
            retriever.retrieve("   ")
        with self.assertRaisesRegex(ValueError, "1 and 2,000"):
            retriever.retrieve("x" * 2001)
