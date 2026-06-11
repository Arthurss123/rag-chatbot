import logging
from functools import lru_cache
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import settings

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    log.info(f"loading embedding model: {settings.embedding_model}")
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": 32,
        },
    )


@lru_cache(maxsize=1)
def get_vectorstore() -> FAISS:
    vectorstore_path = Path(settings.vectorstore_dir)

    if not vectorstore_path.exists():
        raise FileNotFoundError(
            f"vectorstore not found: {vectorstore_path}, run ingest first"
        )

    required_files = ["index.faiss", "index.pkl"]
    missing = [f for f in required_files if not (vectorstore_path / f).exists()]
    if missing:
        raise FileNotFoundError(f"missing vectorstore files: {missing}")

    log.info(f"loading faiss index from {vectorstore_path}...")
    vectorstore = FAISS.load_local(
        str(vectorstore_path),
        get_embeddings(),
        allow_dangerous_deserialization=True,  # index.pkl usa pickle; só carregue indexes gerados por você
    )
    log.info("faiss index loaded")
    return vectorstore


def get_retriever():
    vectorstore = get_vectorstore()
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": settings.retriever_k},
    )


def similarity_search(query: str) -> list[dict]:
    vectorstore = get_vectorstore()
    docs = vectorstore.similarity_search(query, k=settings.retriever_k)

    return [
        {
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page", 0) + 1,  # 0-indexed → 1-indexed
        }
        for doc in docs
    ]
