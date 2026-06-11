import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.schemas import (
    ChatRequest,
    ChatResponse,
    SourceDocument,
    IngestResponse,
    HealthResponse,
)
from app.chain import ask
from app.ingest import run_ingestion
from app.retriever import get_vectorstore, get_embeddings

log = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("starting api...")

    vectorstore_path = Path(settings.vectorstore_dir)
    if not vectorstore_path.exists() or not (vectorstore_path / "index.faiss").exists():
        log.warning("vectorstore not found, run POST /ingest first")
    else:
        log.info("preloading embeddings and vectorstore...")
        get_embeddings()
        get_vectorstore()
        log.info("ready")

    yield

    log.info("shutting down")


app = FastAPI(
    title="RAG Chatbot",
    description=(
        "Chatbot que responde perguntas sobre documentos PDF "
        "usando RAG (Retrieval-Augmented Generation) com LangChain + Groq + FAISS."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Em produção: troque ["*"] pelos domínios permitidos
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Status da API",
    tags=["Utilitários"],
)
async def health():
    vectorstore_path = Path(settings.vectorstore_dir)
    vectorstore_ready = (
        vectorstore_path.exists()
        and (vectorstore_path / "index.faiss").exists()
    )
    return HealthResponse(
        status="ok",
        vectorstore_ready=vectorstore_ready,
        model=settings.llm_model,
    )


@app.post(
    "/chat",
    response_model=ChatResponse,
    summary="Faz uma pergunta sobre os documentos",
    tags=["RAG"],
)
async def chat(request: ChatRequest):
    vectorstore_path = Path(settings.vectorstore_dir)
    if not vectorstore_path.exists() or not (vectorstore_path / "index.faiss").exists():
        raise HTTPException(
            status_code=503,
            detail="Vectorstore não encontrado. Rode POST /ingest primeiro.",
        )

    try:
        result = ask(
            request.question,
            history=[m.model_dump() for m in request.history],
        )
    except Exception as e:
        log.error(f"error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    return ChatResponse(
        answer=result["answer"],
        sources=[SourceDocument(**s) for s in result["sources"]],
        model=settings.llm_model,
    )


@app.post(
    "/ingest",
    response_model=IngestResponse,
    summary="Reindexar documentos",
    tags=["Utilitários"],
)
async def ingest():
    data_path = Path(settings.data_dir)
    pdf_files = list(data_path.glob("**/*.pdf"))

    if not pdf_files:
        raise HTTPException(
            status_code=422,
            detail=f"Nenhum PDF encontrado em '{data_path}'.",
        )

    start = time.time()

    try:
        from app.ingest import load_documents, split_documents, build_embeddings, build_and_save_vectorstore

        docs = load_documents()
        chunks = split_documents(docs)
        embeddings = build_embeddings()
        build_and_save_vectorstore(chunks, embeddings)

        get_vectorstore.cache_clear()
        get_embeddings.cache_clear()

        get_embeddings()
        get_vectorstore()

    except Exception as e:
        log.error(f"ingest error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    elapsed = round(time.time() - start, 1)

    return IngestResponse(
        message="Ingestão concluída.",
        documents_loaded=len(docs),
        chunks_created=len(chunks),
        elapsed_seconds=elapsed,
    )
