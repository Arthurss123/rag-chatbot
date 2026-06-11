import logging
from functools import lru_cache

from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain_core.documents import Document

from app.config import settings
from app.retriever import get_retriever

log = logging.getLogger(__name__)


RAG_PROMPT_TEMPLATE = """Você é um assistente especializado em responder perguntas com base em documentos fornecidos.

REGRAS:
- Responda APENAS com base no CONTEXTO abaixo
- Se a resposta não estiver no contexto, diga exatamente: "Não encontrei essa informação nos documentos disponíveis."
- Nunca invente informações ou use conhecimento externo aos documentos
- Seja direto e objetivo
- Responda sempre em português
- Se houver HISTÓRICO, use-o para entender o contexto da conversa, mas baseie a resposta no CONTEXTO

CONTEXTO:
{context}

{history_block}PERGUNTA:
{question}

RESPOSTA:"""

PROMPT = PromptTemplate(
    template=RAG_PROMPT_TEMPLATE,
    input_variables=["context", "question", "history_block"],
)


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    log.info(f"llm: {settings.llm_model}")
    return ChatGroq(
        model=settings.llm_model,
        api_key=settings.groq_api_key,
        temperature=0.0,
        max_tokens=1024,
    )


def format_context(docs: list[Document]) -> str:
    parts = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", 0) + 1  # 0-indexed → 1-indexed
        filename = source.split("\\")[-1].split("/")[-1]
        parts.append(f"[Fonte {i}: {filename}, página {page}]\n{doc.page_content}")

    return "\n\n---\n\n".join(parts)


def extract_sources(docs: list[Document]) -> list[dict]:
    seen = set()
    sources = []

    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", 0) + 1  # 0-indexed → 1-indexed
        filename = source.split("\\")[-1].split("/")[-1]

        key = (filename, page)
        if key not in seen:
            seen.add(key)
            sources.append({"file": filename, "page": page})

    return sources


def format_history(history: list[dict]) -> str:
    if not history:
        return ""

    lines = ["HISTÓRICO DA CONVERSA:"]
    for msg in history:
        role_label = "Usuário" if msg["role"] == "user" else "Assistente"
        lines.append(f"{role_label}: {msg['content']}")
    lines.append("")

    return "\n".join(lines) + "\n"


def ask(question: str, history: list[dict] | None = None) -> dict:
    if not question or not question.strip():
        return {"answer": "Por favor, envie uma pergunta válida.", "sources": []}

    history = history or []
    log.info(f"query: {question[:80]} | history: {len(history)}")

    retriever = get_retriever()
    relevant_docs = retriever.invoke(question)
    sources = extract_sources(relevant_docs)
    context = format_context(relevant_docs)
    history_block = format_history(history)

    log.info(f"retrieved {len(relevant_docs)} chunks | sources: {sources}")

    llm = get_llm()
    chain = PROMPT | llm | StrOutputParser()

    answer = chain.invoke({
        "context": context,
        "question": question,
        "history_block": history_block,
    })

    log.info("response generated")
    return {"answer": answer, "sources": sources}
