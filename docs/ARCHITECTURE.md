# Architecture — Invest Telangana Hybrid RAG Assistant

## Design constraints

The assignment's **fixed parent-child chunking strategy is retained**. The defaults are parent size 1,800 characters with 150-character overlap, and child size 450 characters with 75-character overlap. Child chunks are embedded and retrieved; parent chunks provide the broader context passed to Gemini. Do not replace this with a different chunking algorithm for the submission.

## Ingestion flow

1. Validate the PDF extension, `%PDF-` signature, file size (20 MB maximum), page count (500 maximum), encryption state and extractable text.
2. Load page-level documents with LangChain `PyPDFLoader`.
3. Split into fixed parent chunks and then fixed child chunks with `RecursiveCharacterTextSplitter`.
4. Generate child embeddings with Google Gemini and build a FAISS vector index.
5. Persist the native FAISS index, child records, parent records and a manifest containing SHA-256 checksums.
6. Publish the manifest last as the index commit marker. On load, verify required artifacts, checksums, row mappings and vector/document counts.

## Query flow

1. Validate the question (1–2,000 characters).
2. Retrieve semantic candidates from FAISS and lexical candidates from BM25.
3. Combine rankings with Reciprocal Rank Fusion: `score(d) = Σ 1 / (k + rank_r(d))`, where the default `k` is 60.
4. Deduplicate child hits and aggregate their scores by parent ID.
5. Expand the best-ranked parents and pass their content to Gemini.
6. Ask Gemini to answer only from retrieved report evidence, preserve qualifications, and cite source labels/pages.

## Security and reliability

- Gemini credentials are read from `.env`; `.env` must never be committed.
- Retrieved report passages and conversation history are explicitly treated as untrusted data in the generation prompt.
- Native FAISS plus JSON metadata is used instead of deserializing a pickle docstore.
- SHA-256 checksums and structural checks reject incomplete or altered saved indexes.
- Per-session Streamlit throttling limits rapid user submissions; Gemini transient provider failures use bounded exponential retry.
- User-facing errors are concise; detailed unexpected exceptions are written to application logs.

## Runtime interfaces

- `streamlit run app.py`: browser UI, document upload, ingestion and chat.
- `python main.py ingest <pdf>`: command-line ingestion.
- `python main.py ask "<question>"`: command-line retrieval and answer generation.

All three interfaces use the same `Settings`, ingestion, retrieval and generation modules; the CLI does not implement a second RAG pipeline.
