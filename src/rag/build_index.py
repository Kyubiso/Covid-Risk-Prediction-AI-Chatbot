from __future__ import annotations

import argparse
import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from src.utils.paths import KNOWLEDGE_BASE_DIR, VECTOR_STORE_DIR, ensure_project_directories


DEFAULT_DOCUMENTS_DIR = KNOWLEDGE_BASE_DIR / "HO_Documentation"
DEFAULT_COLLECTION_NAME = "covid_medical_docs"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    text: str
    metadata: dict[str, str | int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a ChromaDB index from medical PDF documents."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_DOCUMENTS_DIR,
        help="Directory that contains source PDF files.",
    )
    parser.add_argument(
        "--vector-store-dir",
        type=Path,
        default=VECTOR_STORE_DIR,
        help="Directory where ChromaDB persistence files will be stored.",
    )
    parser.add_argument(
        "--collection-name",
        type=str,
        default=DEFAULT_COLLECTION_NAME,
        help="ChromaDB collection name.",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=DEFAULT_EMBEDDING_MODEL,
        help="SentenceTransformer embedding model name.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1200,
        help="Target chunk size in characters.",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=200,
        help="Chunk overlap in characters.",
    )
    return parser.parse_args()


def _load_dependencies():
    try:
        import chromadb
        from pypdf import PdfReader
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "Required RAG dependencies are missing. Install requirements first."
        ) from exc
    return chromadb, PdfReader, SentenceTransformer


def normalize_whitespace(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_pdf_pages(pdf_path: Path, pdf_reader_cls) -> list[tuple[int, str]]:
    reader = pdf_reader_cls(str(pdf_path))
    pages: list[tuple[int, str]] = []
    for page_index, page in enumerate(reader.pages, start=1):
        extracted = page.extract_text() or ""
        normalized = normalize_whitespace(extracted)
        if normalized:
            pages.append((page_index, normalized))
    return pages


def split_text_into_chunks(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    step = chunk_size - chunk_overlap
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start += step
    return chunks


def build_chunks_for_pdf(
    pdf_path: Path,
    pdf_reader_cls,
    chunk_size: int,
    chunk_overlap: int,
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    pages = extract_pdf_pages(pdf_path, pdf_reader_cls)
    for page_number, page_text in pages:
        page_chunks = split_text_into_chunks(
            page_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for page_chunk_index, chunk_text in enumerate(page_chunks):
            chunk_key = f"{pdf_path.name}|page={page_number}|chunk={page_chunk_index}|{chunk_text[:80]}"
            chunk_id = hashlib.md5(chunk_key.encode("utf-8")).hexdigest()
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    metadata={
                        "source_file": pdf_path.name,
                        "source_path": str(pdf_path),
                        "page_number": page_number,
                        "page_chunk_index": page_chunk_index,
                    },
                )
            )
    return chunks


def collect_chunks(
    input_dir: Path,
    pdf_reader_cls,
    chunk_size: int,
    chunk_overlap: int,
) -> list[DocumentChunk]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Document directory not found: {input_dir}")

    pdf_files = sorted(input_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in: {input_dir}")

    all_chunks: list[DocumentChunk] = []
    for pdf_path in pdf_files:
        all_chunks.extend(
            build_chunks_for_pdf(
                pdf_path=pdf_path,
                pdf_reader_cls=pdf_reader_cls,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return all_chunks


@lru_cache(maxsize=4)
def load_sentence_transformer_model(sentence_transformer_cls, model_name: str):
    try:
        return sentence_transformer_cls(model_name, local_files_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Embedding model '{model_name}' is not available in the local cache. "
            "Build or test the RAG pipeline in an environment where the model was already downloaded."
        ) from exc


def build_embedding_function(sentence_transformer_cls, model_name: str):
    model = load_sentence_transformer_model(sentence_transformer_cls, model_name)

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


def index_chunks(
    chromadb_module,
    vector_store_dir: Path,
    collection_name: str,
    chunks: list[DocumentChunk],
    embedding_function,
) -> None:
    vector_store_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb_module.PersistentClient(path=str(vector_store_dir))
    existing_collections = {collection.name for collection in client.list_collections()}
    if collection_name in existing_collections:
        client.delete_collection(collection_name)

    collection = client.create_collection(
        name=collection_name,
        embedding_function=embedding_function,
        metadata={"description": "COVID medical documentation chunks"},
    )

    ids = [chunk.chunk_id for chunk in chunks]
    documents = [chunk.text for chunk in chunks]
    metadatas = [chunk.metadata for chunk in chunks]

    batch_size = 128
    for start in range(0, len(chunks), batch_size):
        end = start + batch_size
        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )


def print_summary(
    input_dir: Path,
    vector_store_dir: Path,
    collection_name: str,
    chunks: list[DocumentChunk],
) -> None:
    source_files = sorted({chunk.metadata["source_file"] for chunk in chunks})
    print("RAG index build finished")
    print(f"Source directory: {input_dir}")
    print(f"Vector store directory: {vector_store_dir}")
    print(f"Collection name: {collection_name}")
    print(f"Source file count: {len(source_files)}")
    print(f"Chunk count: {len(chunks)}")
    print("Indexed files:")
    for file_name in source_files:
        print(f"- {file_name}")


def main() -> None:
    args = parse_args()
    ensure_project_directories()

    chromadb_module, pdf_reader_cls, sentence_transformer_cls = _load_dependencies()
    chunks = collect_chunks(
        input_dir=args.input_dir,
        pdf_reader_cls=pdf_reader_cls,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    embedding_function = build_embedding_function(
        sentence_transformer_cls=sentence_transformer_cls,
        model_name=args.embedding_model,
    )
    index_chunks(
        chromadb_module=chromadb_module,
        vector_store_dir=args.vector_store_dir,
        collection_name=args.collection_name,
        chunks=chunks,
        embedding_function=embedding_function,
    )
    print_summary(
        input_dir=args.input_dir,
        vector_store_dir=args.vector_store_dir,
        collection_name=args.collection_name,
        chunks=chunks,
    )


if __name__ == "__main__":
    main()
