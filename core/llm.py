from functools import lru_cache

from langchain_ollama import ChatOllama, OllamaEmbeddings
from core.config import settings


def get_llm(model: str | None = None, temperature: float | None = None, provider: str | None = None):
    prov = provider or settings.llm_provider
    temp = temperature if temperature is not None else settings.ollama_temperature

    if prov == "openrouter" and settings.openrouter_api_key:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=settings.openrouter_api_key,
            model=model or settings.openrouter_model,
            temperature=temp,
        )

    return ChatOllama(
        base_url=settings.ollama_base_url,
        model=model or settings.ollama_model,
        temperature=temp,
    )


@lru_cache
def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
    )
