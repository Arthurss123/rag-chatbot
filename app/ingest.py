import os
import time
import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from app.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def load_documents():
    data_path = Path(settings.data_dir)

    if not data_path.exists():
        raise FileNotFoundError(f"data dir not found: {data_path}")

    pdf_files = list(data_path.glob("**/*.pdf"))
    if not pdf_files:
        raise ValueError(f"no pdfs found in {data_path}")

    log.info(f"found {len(pdf_files)} pdf(s) in {data_path}")
    for f in pdf_files:
        log.info(f"  {f.name}")

    loader = PyPDFDirectoryLoader(str(data_path))
    docs = loader.load()

    log.info(f"loaded {len(docs)} pages")
    return docs


def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator=True,
        length_function=len,
    )

    chunks = splitter.split_documents(docs)

    log.info(
        f"split: {len(docs)} pages -> {len(chunks)} chunks "
        f"(size={settings.chunk_size}, overlap={settings.chunk_overlap})"
    )

    avg_size = sum(len(c.page_content) for c in chunks) / len(chunks)
    log.info(f"avg chunk size: {avg_size:.0f} chars")

    return chunks


def build_embeddings():
    log.info(f"loading embedding model: {settings.embedding_model}")

    embeddings = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": 32,
        },
    )

    log.info("embedding model ready")
    return embeddings


def build_and_save_vectorstore(chunks, embeddings):
    vectorstore_path = Path(settings.vectorstore_dir)
    vectorstore_path.mkdir(parents=True, exist_ok=True)

    log.info(f"embedding {len(chunks)} chunks...")

    start = time.time()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    elapsed = time.time() - start

    log.info(f"index built in {elapsed:.1f}s")
    log.info(f"saving to {vectorstore_path}...")

    vectorstore.save_local(str(vectorstore_path))

    faiss_file = vectorstore_path / "index.faiss"
    pkl_file = vectorstore_path / "index.pkl"

    if faiss_file.exists() and pkl_file.exists():
        size_mb = (faiss_file.stat().st_size + pkl_file.stat().st_size) / 1_048_576
        log.info(f"saved ({size_mb:.2f} MB)")
    else:
        raise RuntimeError("failed to save faiss index")

    return vectorstore


def run_ingestion():
    log.info("ingestion started")

    total_start = time.time()

    docs = load_documents()
    chunks = split_documents(docs)
    embeddings = build_embeddings()
    build_and_save_vectorstore(chunks, embeddings)

    total_elapsed = time.time() - total_start
    log.info(f"done in {total_elapsed:.1f}s")


if __name__ == "__main__":
    run_ingestion()
