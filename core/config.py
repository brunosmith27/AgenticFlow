from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Ollama (local)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    ollama_temperature: float = 0.1

    # OpenRouter (cloud — free tier available)
    openrouter_api_key: str = ""
    openrouter_model: str = "meta-llama/llama-4-scout:free"

    # General
    llm_provider: str = "ollama"  # "ollama" or "openrouter"
    embedding_model: str = "all-MiniLM-L6-v2"
    chroma_persist_dir: str = str(Path(__file__).parent.parent / "data" / "vectorstore")
    chroma_collection: str = "agenticflow_memory"
    max_iterations: int = 10
    verbose: bool = True

    model_config = {"env_prefix": "AF_", "env_file": ".env"}


settings = Settings()
