from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model: str
    deepseek_api_key: str
    max_super_steps: int = 5
    local_evaluator_url: str = "http://127.0.0.1:8000"
    attachment_work_dir: Path = Path(".gaia_attachments")

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()
