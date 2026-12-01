"""The reference TLC document retriever and its explicit MMR settings."""

from typing import Self

from langchain_core.vectorstores import VectorStoreRetriever
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .vector_store import get_retrieval_store


class RetrievalSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    k: int = Field(default=3, ge=1)
    fetch_k: int = Field(default=10, ge=1)
    lambda_mult: float = Field(default=0.8, ge=0, le=1)

    @model_validator(mode="after")
    def check_candidate_pool(self) -> Self:
        if self.fetch_k < self.k:
            raise ValueError("fetch_k must be at least k")
        return self


REFERENCE_RETRIEVAL = RetrievalSettings()


def retriever(settings: RetrievalSettings | None = None) -> VectorStoreRetriever:
    """Build an MMR retriever over the cached store using the selected settings."""
    settings = settings or REFERENCE_RETRIEVAL
    return get_retrieval_store().as_retriever(search_type="mmr", search_kwargs=settings.model_dump())
