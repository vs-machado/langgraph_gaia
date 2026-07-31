from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model: str
    deepseek_api_key: str
    max_agent_steps: int = 5
    gaia_evaluator_url: str = "https://agents-course-unit4-scoring.hf.space"
    attachment_work_dir: Path = Path(".gaia_attachments")
    serper_api_key: str | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"
    langfuse_tracing_environment: str = "development"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    @property
    def graph_recursion_limit(self) -> int:
        """Reserve graph structure headroom around the configured agent turns."""
        return self.max_agent_steps * 2 + 2


settings = Settings()
