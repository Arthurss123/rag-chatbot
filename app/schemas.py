from pydantic import BaseModel, Field
from typing import Literal


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"] = Field(description="Quem enviou a mensagem")
    content: str = Field(description="Conteúdo da mensagem", max_length=2000)


class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Pergunta em linguagem natural",
        examples=["O que é FAISS e para que serve?"],
    )
    history: list[HistoryMessage] = Field(
        default=[],
        max_length=10,
        description=(
            "Histórico das últimas mensagens da conversa. "
            "Máximo de 10 pares (20 mensagens). "
            "Deixe vazio para uma pergunta sem contexto anterior."
        ),
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "question": "E quais são as limitações dele?",
                    "history": [
                        {"role": "user", "content": "O que é FAISS?"},
                        {"role": "assistant", "content": "FAISS é uma biblioteca para busca eficiente de vetores..."},
                    ],
                }
            ]
        }
    }


class SourceDocument(BaseModel):
    file: str = Field(description="Nome do arquivo PDF")
    page: int = Field(description="Número da página (1-indexed)")


class ChatResponse(BaseModel):
    answer: str = Field(description="Resposta gerada pelo LLM")
    sources: list[SourceDocument] = Field(description="Documentos usados para gerar a resposta")
    model: str = Field(description="Modelo LLM utilizado")


class IngestResponse(BaseModel):
    message: str
    documents_loaded: int = Field(description="Total de páginas carregadas")
    chunks_created: int = Field(description="Total de chunks gerados")
    elapsed_seconds: float = Field(description="Tempo de execução em segundos")


class HealthResponse(BaseModel):
    status: str
    vectorstore_ready: bool = Field(description="Index FAISS carregado e pronto")
    model: str = Field(description="Modelo LLM configurado")
