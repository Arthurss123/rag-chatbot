import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient


@pytest.fixture
def sample_docs():
    from langchain_core.documents import Document
    return [
        Document(
            page_content="FAISS é uma biblioteca para busca eficiente de vetores.",
            metadata={"source": "data/manual.pdf", "page": 0},
        ),
        Document(
            page_content="RAG combina recuperação de documentos com geração de texto.",
            metadata={"source": "data/manual.pdf", "page": 1},
        ),
    ]


@pytest.fixture
def mock_vectorstore(sample_docs):
    vs = MagicMock()
    vs.similarity_search.return_value = sample_docs
    retriever_mock = MagicMock()
    retriever_mock.invoke.return_value = sample_docs
    vs.as_retriever.return_value = retriever_mock
    return vs


class TestFormatContext:
    def test_formata_com_fonte_e_pagina(self, sample_docs):
        from app.chain import format_context
        result = format_context(sample_docs)
        assert "manual.pdf" in result
        assert "página 1" in result
        assert "FAISS" in result

    def test_separa_chunks_com_divisor(self, sample_docs):
        from app.chain import format_context
        result = format_context(sample_docs)
        assert "---" in result

    def test_lista_vazia_retorna_string_vazia(self):
        from app.chain import format_context
        assert format_context([]) == ""


class TestFormatHistory:
    def test_sem_historico_retorna_vazio(self):
        from app.chain import format_history
        assert format_history([]) == ""

    def test_formata_mensagens_corretamente(self):
        from app.chain import format_history
        history = [
            {"role": "user", "content": "O que é RAG?"},
            {"role": "assistant", "content": "RAG é uma técnica..."},
        ]
        result = format_history(history)
        assert "Usuário: O que é RAG?" in result
        assert "Assistente: RAG é uma técnica..." in result
        assert "HISTÓRICO" in result

    def test_role_usuario_e_assistente(self):
        from app.chain import format_history
        history = [{"role": "user", "content": "pergunta"}]
        result = format_history(history)
        assert "Usuário:" in result

        history = [{"role": "assistant", "content": "resposta"}]
        result = format_history(history)
        assert "Assistente:" in result


class TestExtractSources:
    def test_extrai_fonte_e_pagina(self, sample_docs):
        from app.chain import extract_sources
        sources = extract_sources(sample_docs)
        assert len(sources) == 2
        assert sources[0]["file"] == "manual.pdf"
        assert sources[0]["page"] == 1  # 0-indexed → 1-indexed

    def test_deduplica_mesma_pagina(self):
        from langchain_core.documents import Document
        from app.chain import extract_sources
        docs = [
            Document(page_content="a", metadata={"source": "doc.pdf", "page": 0}),
            Document(page_content="b", metadata={"source": "doc.pdf", "page": 0}),
        ]
        sources = extract_sources(docs)
        assert len(sources) == 1

    def test_sem_metadata_usa_desconhecido(self):
        from langchain_core.documents import Document
        from app.chain import extract_sources
        docs = [Document(page_content="sem metadata", metadata={})]
        sources = extract_sources(docs)
        assert sources[0]["file"] == "unknown"


class TestAskValidation:
    def test_pergunta_vazia_retorna_mensagem(self):
        from app.chain import ask
        result = ask("")
        assert "válida" in result["answer"].lower()
        assert result["sources"] == []

    def test_pergunta_so_espacos_retorna_mensagem(self):
        from app.chain import ask
        result = ask("   ")
        assert "válida" in result["answer"].lower()


class TestAskPipeline:
    @patch("app.chain.get_retriever")
    @patch("app.chain.get_llm")
    def test_retorna_resposta_e_fontes(self, mock_llm_fn, mock_retriever_fn, sample_docs):
        from app.chain import ask
        from langchain_core.messages import AIMessage

        retriever = MagicMock()
        retriever.invoke.return_value = sample_docs
        mock_retriever_fn.return_value = retriever

        # StrOutputParser espera AIMessage; bind() pode ser chamado internamente
        llm_mock = MagicMock()
        llm_mock.invoke.return_value = AIMessage(content="FAISS é usado para busca vetorial.")
        llm_mock.bind.return_value = llm_mock
        mock_llm_fn.return_value = llm_mock

        with patch("langchain_core.runnables.base.RunnableSequence.invoke",
                   return_value="FAISS é usado para busca vetorial."):
            result = ask("O que é FAISS?")

        assert result["answer"] == "FAISS é usado para busca vetorial."
        assert "sources" in result
        assert isinstance(result["sources"], list)

    @patch("app.chain.get_retriever")
    @patch("app.chain.get_llm")
    def test_passa_historico_no_contexto(self, mock_llm_fn, mock_retriever_fn, sample_docs):
        from app.chain import ask
        from langchain_core.messages import AIMessage

        retriever = MagicMock()
        retriever.invoke.return_value = sample_docs
        mock_retriever_fn.return_value = retriever

        llm_mock = MagicMock()
        llm_mock.invoke.return_value = AIMessage(content="Resposta com histórico.")
        llm_mock.bind.return_value = llm_mock
        mock_llm_fn.return_value = llm_mock

        captured = {}

        def fake_invoke(self, input_, *args, **kwargs):
            if isinstance(input_, dict):
                captured.update(input_)
            return "Resposta com histórico."

        with patch("langchain_core.runnables.base.RunnableSequence.invoke", fake_invoke):
            history = [{"role": "user", "content": "Contexto anterior"}]
            result = ask("Pergunta de follow-up", history=history)

        assert result["answer"] == "Resposta com histórico."
        assert "history_block" in captured
        assert "HISTÓRICO" in captured["history_block"]
        assert "Contexto anterior" in captured["history_block"]


@pytest.fixture
def client():
    from pathlib import Path
    with (
        patch("app.main.get_embeddings"),
        patch("app.main.get_vectorstore"),
        patch("pathlib.Path.exists", return_value=True),
    ):
        from app.main import app
        with TestClient(app) as c:
            yield c


class TestHealthEndpoint:
    def test_retorna_status_ok(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "vectorstore_ready" in data
        assert "model" in data


class TestChatEndpoint:
    @patch("app.main.ask")
    def test_retorna_resposta_valida(self, mock_ask, client):
        mock_ask.return_value = {
            "answer": "FAISS é uma biblioteca de busca vetorial.",
            "sources": [{"file": "manual.pdf", "page": 1}],
        }
        response = client.post("/chat", json={"question": "O que é FAISS?"})
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "FAISS é uma biblioteca de busca vetorial."
        assert len(data["sources"]) == 1
        assert "model" in data

    def test_rejeita_pergunta_muito_curta(self, client):
        response = client.post("/chat", json={"question": "ab"})
        assert response.status_code == 422

    def test_rejeita_request_sem_question(self, client):
        response = client.post("/chat", json={})
        assert response.status_code == 422

    @patch("app.main.ask")
    def test_aceita_historico_no_request(self, mock_ask, client):
        mock_ask.return_value = {"answer": "Resposta.", "sources": []}
        response = client.post("/chat", json={
            "question": "E as limitações?",
            "history": [
                {"role": "user", "content": "O que é FAISS?"},
                {"role": "assistant", "content": "É uma biblioteca de vetores."},
            ],
        })
        assert response.status_code == 200

    def test_rejeita_role_invalido_no_historico(self, client):
        response = client.post("/chat", json={
            "question": "Pergunta válida aqui",
            "history": [{"role": "admin", "content": "mensagem"}],
        })
        assert response.status_code == 422
