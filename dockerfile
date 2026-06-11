# =============================================================
# Dockerfile — RAG Chatbot
# Build:   docker build -t rag-chatbot .
# Run:     docker run -p 8000:8000 --env-file .env rag-chatbot
# =============================================================

# Base: Python slim (menor footprint que a versão padrão)
FROM python:3.11-slim

# Metadados
LABEL maintainer="seu-email@exemplo.com"
LABEL description="RAG Chatbot com LangChain + Groq + FAISS"

# ---------------------------------------------------------------------------
# Variáveis de ambiente do container
# ---------------------------------------------------------------------------
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Desabilita progress bars do HuggingFace no build
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    # Cache do modelo de embedding dentro do container
    TRANSFORMERS_CACHE=/app/.cache/huggingface

WORKDIR /app

# ---------------------------------------------------------------------------
# Dependências do sistema
# ---------------------------------------------------------------------------
# Instaladas antes do pip para aproveitar o cache do Docker.
# Se só o requirements.txt mudar, essa camada não rebuilda.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Dependências Python
# ---------------------------------------------------------------------------
# Copia só o requirements primeiro — se o código mudar mas as
# dependências não, o Docker reutiliza essa camada do cache.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# Código da aplicação
# ---------------------------------------------------------------------------
COPY app/ ./app/

# Cria as pastas necessárias (data e vectorstore são montadas via volume)
RUN mkdir -p data vectorstore .cache/huggingface

# ---------------------------------------------------------------------------
# Usuário não-root (boa prática de segurança)
# ---------------------------------------------------------------------------
RUN useradd --create-home appuser \
    && chown -R appuser:appuser /app
USER appuser

# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" \
    || exit 1

CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1"]