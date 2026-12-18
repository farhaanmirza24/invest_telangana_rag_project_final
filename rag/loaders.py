"""Validated PDF loading using LangChain's PyPDFLoader."""
from pathlib import Path
from pypdf import PdfReader
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

MAX_PDF_BYTES = 20 * 1024 * 1024
MAX_PDF_PAGES = 500


def validate_pdf(path: str | Path) -> Path:
    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        raise FileNotFoundError("The uploaded PDF could not be found.")
    if file_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")
    size = file_path.stat().st_size
    if size == 0:
        raise ValueError("The uploaded PDF is empty.")
    if size > MAX_PDF_BYTES:
        raise ValueError(f"PDF exceeds the {MAX_PDF_BYTES // (1024 * 1024)} MB upload limit.")
    with file_path.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise ValueError("The uploaded file is not a valid PDF document.")
    try:
        reader = PdfReader(str(file_path), strict=True)
        if reader.is_encrypted:
            raise ValueError("Password-protected PDFs are not supported.")
        page_count = len(reader.pages)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("The PDF is damaged or cannot be parsed.") from exc
    if page_count == 0:
        raise ValueError("The PDF contains no pages.")
    if page_count > MAX_PDF_PAGES:
        raise ValueError(f"PDF exceeds the {MAX_PDF_PAGES}-page limit.")
    return file_path


def load_pdf(path: str | Path) -> list[Document]:
    file_path = validate_pdf(path)
    try:
        pages = PyPDFLoader(str(file_path)).load()
    except Exception as exc:
        raise ValueError("Could not extract text from the PDF.") from exc
    documents = []
    for page_doc in pages:
        text = " ".join((page_doc.page_content or "").split())
        if not text:
            continue
        metadata = dict(page_doc.metadata)
        metadata["page_number"] = int(metadata.get("page", 0)) + 1
        metadata["source"] = file_path.name
        documents.append(Document(page_content=text, metadata=metadata))
    if not documents:
        raise ValueError("No extractable text was found. Scanned PDFs require OCR before ingestion.")
    return documents
