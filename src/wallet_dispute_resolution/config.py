from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    project_name: str = "03-wallet-dispute-resolution"
    postgres_dsn: str = "postgresql://ai_admin:ai_password@localhost:5433/wallet_disputes"
    postgres_admin_dsn: str = "postgresql://ai_admin:ai_password@localhost:5433/aistack"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "wallet_dispute_evidence"
    redis_url: str = "redis://localhost:6379/0"
    redis_stream_key: str = "wallet:disputes:stream"
    hitl_payout_threshold_usd: float = 500.0
    phoenix_collector_endpoint: str = "http://localhost:6006/v1/traces"
    default_model: str = "ollama/qwen2.5:3b"
    reasoning_benchmark_model: str = "ollama/qwen3:8b"
    embedding_model: str = "ollama/nomic-embed-text"
    ollama_api_base: str = "http://localhost:11434"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()