"""Shared document lookup for both API surfaces."""

from threading import Lock

from langchain_core.documents import Document

from ..retriever import RetrievalSettings, retriever

# The cached embedding model is shared across requests. Bound concurrent CPU
# encoding and synchronize cold initialization of the Chroma store.
_retrieval_lock = Lock()


def get_documents(query: str, settings: RetrievalSettings | None = None) -> list[Document]:
    with _retrieval_lock:
        return retriever(settings).invoke(query)


def get_retriever(query: str) -> list[dict[str, str | None]]:
    """Return the metadata shape of the historical retrieval endpoint."""
    return [
        {"content": doc.page_content, "source": doc.metadata.get("source")}
        for doc in get_documents(query)
    ]
