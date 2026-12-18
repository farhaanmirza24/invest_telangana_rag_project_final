# Invest Telangana Global Summit 2026 — Hybrid RAG Assistant

A modular, Gemini-powered Retrieval-Augmented Generation application using **fixed parent-child chunking**, LangChain, FAISS dense retrieval, BM25 sparse retrieval, Reciprocal Rank Fusion (RRF), parent-context expansion and Streamlit.

## Assignment requirements

1. **PDF ingestion with fixed chunking:** PyPDFLoader → fixed parent chunks → fixed child chunks → Gemini embeddings → persistent FAISS index.
2. **Hybrid query retrieval:** dense FAISS + sparse BM25 → RRF fusion → deduplicated parent context.
3. **Basic application:** Streamlit upload/ingestion, question answering and source excerpts.

The required fixed chunking strategy is retained: **parent 1,800 characters / overlap 150; child 450 characters / overlap 75**. These values remain the project defaults and are visible in the sidebar and configuration. No alternative chunking strategy has been substituted.

## Architecture

```text
PDF → validation → PyPDFLoader → fixed parent/child chunking
                                      │
                         ┌────────────┴─────────────┐
                         │                          │
                   Parent chunks              Child chunks
                 (1800 / overlap 150)      (450 / overlap 75)
                         │                          │
                  Context storage             Gemini embeddings
                                                    │
                                           ┌────────┴────────┐
                                           │                 │
                                         FAISS             BM25
                                      dense search     keyword search
                                           └────────┬────────┘
                                                    │
                                          Reciprocal Rank Fusion
                                                    │
                                          Deduplicate / group by
                                               parent ID
                                                    │
                                          Parent context expansion
                                                    │
                                          Gemini grounded answer
                                                    │
                                         Streamlit UI / CLI output
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for ingestion, retrieval, persistence, security and runtime details.

## Features

- PDF signature, size, page-count, encryption and extractable-text validation.
- Fixed parent-child chunking using `RecursiveCharacterTextSplitter`.
- Gemini embedding generation and Gemini answer generation.
- FAISS semantic retrieval and BM25 lexical retrieval.
- Custom Reciprocal Rank Fusion with per-ranking duplicate protection.
- Parent-context expansion and matched-child source excerpts.
- Native FAISS plus JSON persistence; no pickle docstore deserialization.
- SHA-256 artifact verification and index consistency checks.
- Manifest-last index publication to avoid treating a partial index as committed.
- Prompt hardening: retrieved passages and conversation history are treated as untrusted data.
- Bounded retry with exponential backoff for transient Gemini failures.
- Per-session query throttling in the Streamlit interface.
- Shared RAG modules used by both Streamlit and command-line interfaces.
- Offline unit tests for chunking, RRF, PDF validation, prompt security, rate limits, retries, index integrity and CLI parsing.

## Project structure

```text
invest_telangan_rag_project/
├── app.py
├── main.py
├── ingest.py
├── query.py
├── rag/
│   ├── __init__.py
│   ├── config.py
│   ├── models.py
│   ├── loaders.py
│   ├── chunking.py
│   ├── index_store.py
│   ├── ingestion.py
│   ├── retrieval.py
│   ├── answer.py
│   ├── errors.py
│   └── rate_limit.py
├── data/
│   ├── uploads/   # original source PDF
│   └── index/     # children.faiss, children.json, parents.json, manifest.json
├── docs/ARCHITECTURE.md
├── examples/sample_questions.md
├── tests/
│   ├── test_offline.py
│   └── test_security_reliability.py
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## Setup

### Requirements

- Python 3.10 or later
- Google Gemini API key
- pip

### 1. Clone and enter the repository

```bash
git clone https://github.com/farhaanmirza24/invest_telangan_rag_project_final.git
cd invest_telangan_rag_project_final
```

### 2. Create and activate a virtual environment

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For development and linting tools:

```bash
pip install -r requirements-dev.txt
```

### 4. Configure Gemini

```bash
cp .env.example .env
```

Set your own key in `.env`:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

Create a key at [Google AI Studio](https://aistudio.google.com/apikey). Never commit `.env` or expose the key in screenshots/logs.

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

If the repository contains a valid prebuilt `data/index/`, it is loaded after the API key is configured. If the index is missing or needs rebuilding, upload the official report in the sidebar and select **Ingest PDF(s)**.

## Command-line usage

The CLI uses the same configuration and RAG modules as the Streamlit app; it does not create a separate retrieval implementation.

Ingest a PDF:

```bash
python main.py ingest "data/uploads/Invest Telangana Global Summit 2026 Report.pdf"
```

Force a rebuild even if the source file is unchanged:

```bash
python main.py ingest "path/to/report.pdf" --force
```

Ask a question using the saved index:

```bash
python main.py ask "What were the total investment commitments announced at the summit?"
```

Convenience wrappers are also available:

```bash
python ingest.py "path/to/report.pdf"
python query.py "What sectors received major investments?"
```

## Fixed chunking configuration

| Chunk  |             Size |        Overlap | Purpose                                  |
| ------ | ---------------: | -------------: | ---------------------------------------- |
| Parent | 1,800 characters | 150 characters | Preserves broader context for generation |
| Child  |   450 characters |  75 characters | Provides precise retrieval units         |

Children are embedded and searched. Retrieved children are mapped to their parent chunks, which are passed to Gemini. Re-ingest the PDF if chunking or embedding configuration changes; do not reuse an index built with incompatible settings.

## Hybrid retrieval and RRF

- **FAISS dense retrieval:** retrieves passages by semantic similarity using Gemini embeddings.
- **BM25 sparse retrieval:** retrieves passages using lexical term matching, useful for company names, locations, acronyms and figures.
- **RRF:** combines rankings without requiring dense and sparse scores to share a scale.

\[
RRF(d)=\sum\_{r\in R}\frac{1}{k+rank_r(d)}
\]

The default smoothing constant is `k = 60`. Child scores are grouped by parent ID, and duplicate child hits within an individual ranking are counted only once.

## Configuration reference

| Variable                 | Default                       | Purpose                           |
| ------------------------ | ----------------------------- | --------------------------------- |
| `GEMINI_API_KEY`         | Required                      | Gemini authentication             |
| `GEMINI_CHAT_MODEL`      | `gemini-3.5-flash-lite`       | Answer generation                 |
| `GEMINI_EMBEDDING_MODEL` | `models/gemini-embedding-001` | Embeddings                        |
| `PARENT_CHUNK_SIZE`      | `1800`                        | Fixed parent chunk size           |
| `PARENT_CHUNK_OVERLAP`   | `150`                         | Parent overlap                    |
| `CHILD_CHUNK_SIZE`       | `450`                         | Fixed child chunk size            |
| `CHILD_CHUNK_OVERLAP`    | `75`                          | Child overlap                     |
| `RETRIEVAL_TOP_K`        | `4`                           | Parent contexts returned          |
| `DENSE_FETCH_K`          | `20`                          | FAISS candidates                  |
| `BM25_FETCH_K`           | `20`                          | BM25 candidates                   |
| `RRF_K`                  | `60`                          | RRF smoothing constant            |
| `DATA_DIR`               | `./data`                      | Persistent upload/index directory |

The chunking values above are the assignment's selected fixed strategy. Configuration validation checks integer ranges and overlap/size relationships. Changing chunking or embedding settings requires rebuilding the index.

## Persistence and recovery

| Artifact         | Purpose                                                            |
| ---------------- | ------------------------------------------------------------------ |
| `children.faiss` | Native FAISS vector index                                          |
| `children.json`  | Child text and metadata mapped to FAISS rows                       |
| `parents.json`   | Parent text and metadata                                           |
| `manifest.json`  | Document metadata, counts, chunking settings and SHA-256 checksums |

The loader validates required files, checksums, row mappings and vector/document counts before using an index. If an artifact is missing or corrupt, rebuild the index from the original PDF using Streamlit ingestion or the CLI `ingest` command.

## Security and reliability

- PDF extension and signature validation; 20 MB and 500-page limits; encrypted, malformed and text-empty PDFs are rejected.
- API keys are read from environment variables and `.env` is ignored by Git.
- Prompt instructions explicitly treat user input, history and retrieved PDF content as untrusted data.
- Native FAISS and JSON are used rather than loading a pickle docstore.
- SHA-256 checksums and index structure checks detect missing, altered or inconsistent artifacts.
- Streamlit query throttling limits rapid repeated requests per session.
- Gemini transient failures are retried up to three attempts with exponential backoff; non-transient failures are not repeatedly retried.
- Expected failures use actionable messages; unexpected failures are logged without displaying secrets to users.

Prompt instructions are a defense-in-depth measure, not a guarantee that prompt injection is impossible.

## Tests

Run the offline test suite:

```bash
python -m unittest discover -s tests -v
```

The tests cover fixed parent-child chunking and metadata, PDF validation, RRF ranking and deduplication, prompt security markers, rate limiting, retry policy, dense/sparse retrieval failure handling, missing/corrupted index checks and CLI argument parsing.

These are offline unit tests; they do not make live Gemini API calls. End-to-end validation requires a valid API key and available Gemini quota. Manual sample questions are in [`examples/sample_questions.md`](examples/sample_questions.md).

## Manual evaluation checklist

- [ ] Ingest the official report from Streamlit.
- [ ] Ingest the same PDF with the CLI and verify unchanged-file handling.
- [ ] Ask an exact-name/figure question and a semantic question.
- [ ] Ask a question not answered in the report and verify abstention.
- [ ] Verify source labels and page references against the PDF.
- [ ] Restart Streamlit and verify index persistence.
- [ ] Temporarily remove an index artifact in a local test copy and verify actionable recovery instructions.
- [ ] Send rapid questions and verify the per-session limit.
- [ ] Test a transient Gemini failure and confirm bounded retry/logging.
- [ ] Run the offline test suite before committing.

## Author

**Mirza Farhaan Baig**  
GitHub: [farhaanmirza24](https://github.com/farhaanmirza24)  
Repository: [invest_telangana_rag_project_final](https://github.com/farhaanmirza24/invest_telangana_rag_project_final)
