"""Command-line interface for the fixed-chunking Hybrid RAG Assistant.

Examples:
    python main.py ingest data/uploads/'Invest Telangana Global Summit 2026 Report.pdf'
    python main.py ask "What were the investment commitments?"
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from rag.answer import generate_answer
from rag.config import Settings
from rag.errors import RetrievalError, GenerationError
from rag.ingestion import ingest_pdf
from rag.retrieval import HybridRetriever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Invest Telangana Global Summit 2026 — Hybrid RAG Assistant"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    ingest = subparsers.add_parser("ingest", help="Validate, chunk, embed and index a PDF")
    ingest.add_argument("pdf", type=Path, help="Path to the source PDF")
    ingest.add_argument("--force", action="store_true", help="Rebuild even if the PDF is unchanged")
    ask = subparsers.add_parser("ask", help="Ask a question against the saved index")
    ask.add_argument("question", help="Question about the indexed report")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        settings = Settings.from_env()
        if not settings.api_key:
            raise EnvironmentError("GEMINI_API_KEY is missing. Add it to your local .env file.")
        if args.command == "ingest":
            result = ingest_pdf(args.pdf, settings, force=args.force)
            print(f"{result['status']}: {result['message']}")
            print(f"Parent chunks: {result.get('parents', 0)} | Child chunks: {result.get('children', 0)}")
            return 0

        question = args.question.strip()
        if not question or len(question) > 2000:
            raise ValueError("Question must contain between 1 and 2,000 characters.")
        retriever = HybridRetriever(settings)
        hits = retriever.retrieve(question)
        answer = generate_answer(question, hits, settings)
        print("\n" + answer)
        if hits:
            print("\nSources:")
            for rank, hit in enumerate(hits, start=1):
                print(f"  [{rank}] {hit.parent.metadata.get('source', 'unknown')} — page {hit.parent.metadata.get('page_number', '?')} (RRF {hit.score:.6f})")
        return 0
    except (ValueError, FileNotFoundError, EnvironmentError, RetrievalError, GenerationError) as exc:
        logging.warning("Request could not be completed: %s", exc)
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception:
        logging.exception("Unexpected CLI failure")
        print("Error: the operation failed. Check the application log and configuration.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
