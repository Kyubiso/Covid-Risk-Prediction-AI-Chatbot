from __future__ import annotations

from functools import lru_cache

from src.rag.build_index import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_EMBEDDING_MODEL,
    load_sentence_transformer_model,
)
from src.utils.paths import VECTOR_STORE_DIR


def _load_dependencies():
    try:
        import chromadb
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "Required RAG dependencies are missing. Install requirements first."
        ) from exc
    return chromadb, SentenceTransformer


@lru_cache(maxsize=4)
def load_query_encoder(model_name: str = DEFAULT_EMBEDDING_MODEL):
    _, sentence_transformer_cls = _load_dependencies()
    return load_sentence_transformer_model(sentence_transformer_cls, model_name)


@lru_cache(maxsize=1)
def load_collection(
    vector_store_dir: str = str(VECTOR_STORE_DIR),
    collection_name: str = DEFAULT_COLLECTION_NAME,
):
    chromadb_module, _ = _load_dependencies()
    client = chromadb_module.PersistentClient(path=vector_store_dir)
    return client.get_collection(name=collection_name)


def retrieve_medical_context(
    query: str,
    top_k: int = 5,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> dict[str, object]:
    collection = load_collection(collection_name=collection_name)
    query_encoder = load_query_encoder(embedding_model)
    query_embedding = query_encoder.encode(query, normalize_embeddings=True).tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    matches = []
    for document, metadata, distance in zip(documents, metadatas, distances, strict=False):
        matches.append(
            {
                "document": document,
                "metadata": metadata,
                "distance": distance,
            }
        )

    return {
        "status": "ok",
        "query": query,
        "top_k": top_k,
        "matches": matches,
    }
