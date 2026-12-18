"""Fixed-size parent-child chunking using LangChain text splitters."""
from uuid import uuid4
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag.config import Settings

def split_parent_child(
    pages: list[Document], settings: Settings
) -> tuple[dict[str, Document], list[Document]]:
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.parent_chunk_size,
        chunk_overlap=settings.parent_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.child_chunk_size,
        chunk_overlap=settings.child_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )

    parents: dict[str, Document] = {}
    children: list[Document] = []
    parent_docs = parent_splitter.split_documents(pages)

    for parent_index, parent in enumerate(parent_docs):
        parent_id = str(uuid4())
        parent_metadata = dict(parent.metadata)
        parent_metadata.update({"parent_id": parent_id, "parent_index": parent_index})
        parent_doc = Document(page_content=parent.page_content, metadata=parent_metadata)
        parents[parent_id] = parent_doc

        child_docs = child_splitter.split_documents([parent_doc])
        for child_index, child in enumerate(child_docs):
            metadata = dict(child.metadata)
            metadata.update({
                "parent_id": parent_id,
                "child_index": child_index,
                "source": parent_metadata.get("source", "unknown"),
                "page_number": parent_metadata.get("page_number"),
            })
            children.append(Document(page_content=child.page_content, metadata=metadata))

    if not parents or not children:
        raise ValueError("Chunking produced no usable parent or child chunks.")
    return parents, children
