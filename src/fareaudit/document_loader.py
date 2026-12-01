"""Load the local TLC corpus as LangChain documents and split it for indexing."""

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from .config import PROJECT_ROOT


KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"


def load_data() -> list[Document]:
    documents = [
        Document(
            page_content=file.read_text(encoding="utf-8"),
            metadata=_source_metadata(file, "markdown"),
        )
        for file in sorted(KNOWLEDGE_DIR.rglob("*.md"))
    ]
    for file in sorted(KNOWLEDGE_DIR.rglob("*.pdf")):
        with file.open("rb") as stream:
            reader = PdfReader(stream)
            labels = reader.page_labels
            metadata = _source_metadata(file, "pdf") | {"total_pages": len(reader.pages)}
            for number, page in enumerate(reader.pages):
                # Match the historical PyPDFLoader plain extraction and trimming.
                content = page.extract_text(extraction_mode="plain").strip()
                if content:
                    documents.append(
                        Document(
                            page_content=content,
                            metadata=metadata | {"page": number, "page_label": labels[number]},
                        )
                    )
    return documents


def _source_metadata(file: Path, file_type: str) -> dict[str, str]:
    return {
        "source": file.name,
        "source_path": file.relative_to(KNOWLEDGE_DIR).as_posix(),
        "file_type": file_type,
    }


def split_documents(documents: list[Document]) -> list[Document]:
    return RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100).split_documents(documents)
