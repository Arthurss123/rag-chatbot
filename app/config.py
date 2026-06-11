from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    groq_api_key: str = Field(..., description="Chave da API do Groq")
    llm_model: str = Field(default="llama3-70b-8192")
    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    chunk_size: int = Field(default=500)
    chunk_overlap: int = Field(default=150)
    retriever_k: int = Field(default=4)
    data_dir: str = Field(default="data")
    vectorstore_dir: str = Field(default="vectorstore")


settings = Settings()
