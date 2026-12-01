
from functools import lru_cache

from chromadb.config import Settings
from langchain_chroma import Chroma

from .config import PROJECT_ROOT
from .document_loader import load_data, split_documents
from .embeddings import get_embeddings_model

CHROMA_DIR = PROJECT_ROOT / "chroma_db"

COLLECTION_NAME = "fareaudit_knowledge"


def get_vector_store():

    model =get_embeddings_model()

    db= Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=model,
        persist_directory=str(CHROMA_DIR),
        client_settings=Settings(anonymized_telemetry=False),
    )

    return db


@lru_cache(maxsize=1)
def get_retrieval_store() -> Chroma:
    """Open the provisioned collection without creating an empty replacement."""
    if not (CHROMA_DIR / "chroma.sqlite3").is_file():
        raise FileNotFoundError("The FareAudit Chroma index must be provisioned before retrieval.")
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings_model(),
        persist_directory=str(CHROMA_DIR),
        client_settings=Settings(anonymized_telemetry=False),
        create_collection_if_not_exists=False,
    )

def index_documents():
    documents = load_data()

    chunks= split_documents(documents)

    db =get_vector_store()

    # Supprime les anciens chunks de la collection
    db.reset_collection()

    ids=[f"chunk-{i}"  for i in range(len(chunks))]
    db.add_documents(chunks , ids=ids)
    get_retrieval_store.cache_clear()

    print(f"Documents chargés : {len(documents)}")
    print(f"Chunks indexés : {len(chunks)}")

    return db

