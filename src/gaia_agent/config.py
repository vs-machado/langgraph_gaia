from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model: str
    deepseek_api_key: str
    max_super_steps: int = 5

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()
