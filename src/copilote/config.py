from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration lue depuis les variables d'environnement (fichier .env en local)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "dev"
    database_url: str = "postgresql://copilote:copilote@localhost:5432/copilote"
    git_sha: str = "local"
    model_path: str = "models/rul_model.joblib"


@lru_cache
def get_settings() -> Settings:
    return Settings()
