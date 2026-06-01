from __future__ import annotations

from functools import lru_cache

from src.rag.build_index import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_EMBEDDING_MODEL,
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


def build_embedding_function(sentence_transformer_cls, model_name: str):
    model = sentence_transformer_cls(model_name)

    class LocalEmbeddingFunction:
        def __call__(self, input: list[str]) -> list[list[float]]:
            return self.embed_documents(input)

        def name(self) -> str:
            return f"sentence-transformers::{model_name}"

        def embed_documents(self, input: list[str]) -> list[list[float]]:
            embeddings = model.encode(input, normalize_embeddings=True)
            return embeddings.tolist()

        def embed_query(self, input: str) -> list[float]:
            embedding = model.encode(input, normalize_embeddings=True)
            return embedding.tolist()

    return LocalEmbeddingFunction()


@lru_cache(maxsize=1)
def load_collection(
    vector_store_dir: str = str(VECTOR_STORE_DIR),
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
):
    chromadb_module, sentence_transformer_cls = _load_dependencies()
    embedding_function = build_embedding_function(sentence_transformer_cls, embedding_model)
    client = chromadb_module.PersistentClient(path=vector_store_dir)
    return client.get_collection(
        name=collection_name,
        embedding_function=embedding_function,
    )


def retrieve_medical_context(
    query: str,
    top_k: int = 5,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> dict[str, object]:
    collection = load_collection(collection_name=collection_name)
    results = collection.query(
        query_texts=[query],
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
