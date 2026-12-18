"""Streamlit app: upload PDFs, ingest in-app, hybrid search, grounded Gemini chat."""
import logging
import re
import tempfile
from dataclasses import replace
from pathlib import Path

import streamlit as st

from rag.answer import generate_answer
from rag.config import Settings
from rag.ingestion import ingest_pdf
from rag.retrieval import HybridRetriever
from rag.loaders import MAX_PDF_BYTES
from rag.rate_limit import RateLimitExceeded, SlidingWindowRateLimiter
from rag.errors import RetrievalError, is_rate_limit_error

logging.basicConfig(level=logging.INFO)
st.set_page_config(page_title="Invest Telangana Hybrid RAG", page_icon="📊", layout="wide")
settings = Settings.from_env()

@st.cache_resource(show_spinner=False)
def get_retriever(index_dir: str, api_key: str, model: str, embedding_model: str):
    # Build from the explicit cache key; do not close over stale global settings.
    active = replace(settings, api_key=api_key, chat_model=model,
                     embedding_model=embedding_model, data_dir=Path(index_dir).parent)
    return HybridRetriever(active)

st.title("Invest Telangana Global Summit 2026")
st.caption("Hybrid RAG assistant · Gemini + FAISS semantic retrieval + BM25 keyword retrieval + RRF")

with st.sidebar:
    st.title("📊 Hybrid RAG")
    st.subheader("🔑 Gemini API")
    if settings.api_key:
        st.text_input("Gemini API key", value="Loaded securely from .env", type="password", disabled=True)
    else:
        st.warning("Add GEMINI_API_KEY to your .env file, then restart Streamlit.")
    st.text_input("Generation model", value=settings.chat_model, disabled=True)
    st.text_input("Embedding model", value=settings.embedding_model, disabled=True)

    st.divider()
    st.subheader("📥 Ingest documents")
    st.caption("Upload the official summit report PDF. Ingestion runs here inside Streamlit.")
    uploaded_files = st.file_uploader(
        "PDF report(s)", type=["pdf"], accept_multiple_files=True
    )

    if st.button(
        "🚀 Ingest PDF(s)",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files or not settings.api_key,
    ):
        settings.index_dir.mkdir(parents=True, exist_ok=True)
        settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        overall = st.progress(0.0, text="Preparing ingestion...")
        results = []
        for file_index, uploaded in enumerate(uploaded_files):
            safe_name = re.sub(r"[^A-Za-z0-9._ -]", "_", Path(uploaded.name).name).strip(" .")
            if not safe_name:
                results.append("❌ Upload rejected: invalid filename.")
                continue
            if not safe_name.lower().endswith(".pdf"):
                results.append(f"❌ {safe_name}: only PDF files are supported.")
                continue
            temp_path = None
            try:
                if uploaded.size > MAX_PDF_BYTES:
                    raise ValueError(f"PDF exceeds the {MAX_PDF_BYTES // (1024 * 1024)} MB upload limit.")
                raw_pdf = uploaded.getvalue()
                if not raw_pdf.startswith(b"%PDF-"):
                    raise ValueError("The uploaded file does not have a valid PDF signature.")
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp:
                    temp.write(raw_pdf)
                    temp_path = Path(temp.name)

                def update_progress(stage: str, fraction: float):
                    total_fraction = (file_index + fraction) / len(uploaded_files)
                    overall.progress(
                        min(total_fraction, 1.0),
                        text=f"{safe_name}: {stage}",
                    )

                result = ingest_pdf(temp_path, settings, progress=update_progress, source_name=safe_name)
                # Keep a copy of the uploaded source with a safe basename.
                destination = settings.uploads_dir / safe_name
                destination.write_bytes(raw_pdf)
                results.append(
                    f"✅ {safe_name}: {result['status']} · "
                    f"{result.get('parents', 0)} parent chunks · "
                    f"{result.get('children', 0)} child chunks"
                )
            except ValueError as exc:
                logging.warning("Rejected upload %s: %s", safe_name, exc)
                results.append(f"❌ {safe_name}: {exc}")
            except Exception:
                logging.exception("Ingestion failed for %s", safe_name)
                results.append(f"❌ {safe_name}: ingestion failed. Check server logs and Gemini configuration.")
            finally:
                if temp_path:
                    temp_path.unlink(missing_ok=True)

        overall.progress(1.0, text="Ingestion completed.")
        st.session_state["ingestion_results"] = results
        get_retriever.clear()
        st.session_state["messages"] = []
        st.rerun()

    for line in st.session_state.get("ingestion_results", []):
        st.caption(line)

    st.divider()
    st.subheader("⚙️ Fixed chunking settings")
    st.caption(f"Parent: {settings.parent_chunk_size} chars · overlap {settings.parent_overlap}")
    st.caption(f"Child: {settings.child_chunk_size} chars · overlap {settings.child_overlap}")
    st.caption("Child chunks are embedded and retrieved; matching parent chunks provide LLM context.")

    st.divider()
    st.subheader("🗂️ Indexed documents")
    manifest_path = settings.index_dir / "manifest.json"
    manifest = {}
    if manifest_path.is_file():
        try:
            import json
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            st.warning("Index manifest is unreadable. Re-ingest the PDF.")
    files_meta = manifest.get("files", {})
    st.caption(
        f"{len(files_meta)} documents · {manifest.get('total_parents', 0)} parent chunks · "
        f"{manifest.get('total_children', 0)} child chunks"
    )
    for filename, meta in files_meta.items():
        st.markdown(f"**{filename}**")
        st.caption(f"{meta.get('parents', 0)} parents · {meta.get('children', 0)} children")

    st.divider()
    st.subheader("🔎 Hybrid retrieval")
    st.caption(f"Top parent chunks: {settings.top_k}")
    st.caption(
        f"Dense fetch: {settings.dense_fetch_k} · BM25 fetch: {settings.bm25_fetch_k} · "
        f"RRF k: {settings.rrf_k}"
    )
    if st.button("🧹 Clear chat", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state["messages"] = []

if not settings.api_key:
    st.info("Configure GEMINI_API_KEY in .env to enable ingestion and chat.")
    st.stop()

required_index_files = ("children.faiss", "children.json", "parents.json", "manifest.json")
missing_index_files = [
    name for name in required_index_files if not (settings.index_dir / name).is_file()
]
if missing_index_files:
    st.warning("The saved knowledge base is incomplete. Missing: " + ", ".join(missing_index_files))
    st.info(
        "Upload **Invest Telangana Global Summit 2026 Report.pdf** in the sidebar "
        "and click **Ingest PDF(s)** to rebuild the index."
    )
    st.stop()

try:
    retriever = get_retriever(
        str(settings.index_dir), settings.api_key, settings.chat_model, settings.embedding_model
    )
except Exception:
    logging.exception("Could not load hybrid retriever")
    st.error("Could not load the knowledge base. Please re-ingest the PDF from the sidebar.")
    st.stop()

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("📎 Retrieved sources"):
                for source in message["sources"]:
                    st.markdown(
                        f"**[Source {source['rank']}] {source['source']} · "
                        f"Page {source['page']} · RRF {source['rrf_score']}**"
                    )
                    for child in source["matched_children"]:
                        st.caption(f"Matched child: {child['text']}")
                    st.write(source["parent_text"])

# Per-session guard: at most 10 questions per minute and at least 2 seconds apart.
if "query_rate_limiter" not in st.session_state:
    st.session_state["query_rate_limiter"] = SlidingWindowRateLimiter(
        max_requests=10, window_seconds=60, min_interval_seconds=2
    )

question = st.chat_input("Ask about investments, sectors, policies, projects...")
if question:
    normalized_question = question.strip()
    if not normalized_question:
        st.warning("Please enter a question before submitting.")
        st.stop()
    if len(normalized_question) > 2000:
        st.warning("Please keep your question under 2,000 characters.")
        st.stop()
    try:
        st.session_state["query_rate_limiter"].check()
    except RateLimitExceeded as exc:
        wait_seconds = max(1, int(exc.retry_after + 0.99))
        st.warning(f"{exc.reason} Try again in about {wait_seconds} seconds.")
        st.stop()

    question = normalized_question
    history = list(st.session_state["messages"])
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Running BM25 + FAISS hybrid retrieval..."):
                hits = retriever.retrieve(question)
            with st.spinner("Generating a grounded answer with Gemini..."):
                answer = generate_answer(question, hits, settings, history)
            st.markdown(answer)
            sources = [hit.source_dict(i) for i, hit in enumerate(hits, start=1)]
            if sources:
                with st.expander("📎 Retrieved sources"):
                    for source in sources:
                        st.markdown(
                            f"**[Source {source['rank']}] {source['source']} · "
                            f"Page {source['page']} · RRF {source['rrf_score']}**"
                        )
                        for child in source["matched_children"]:
                            st.caption(f"Matched child: {child['text']}")
                        st.write(source["parent_text"])
            st.session_state["messages"].append({
                "role": "assistant", "content": answer, "sources": sources
            })
        except ValueError as exc:
            st.warning(str(exc))
        except RetrievalError:
            logging.exception("Hybrid retrieval failed")
            st.error("The knowledge-base search failed. Check the saved index and application logs; re-ingest the PDF if needed.")
        except Exception as exc:
            logging.exception("Question answering failed")
            cause = getattr(exc, "__cause__", None)
            if is_rate_limit_error(exc) or (cause is not None and is_rate_limit_error(cause)):
                st.error("Gemini API quota/rate limit reached after retries. Wait before retrying or check your Google AI Studio quota.")
            elif "GEMINI_API_KEY" in str(exc).upper():
                st.error("Gemini API key is missing or invalid. Check your local .env configuration.")
            else:
                st.error("The request failed after the available retries. Check model availability, network connectivity, and server logs.")
