from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration lue depuis les variables d'environnement (fichier .env en local)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "dev"
    database_url: str = "postgresql://copilote:copilote@localhost:5432/copilote"
    git_sha: str = "local"
    model_path: str = "models/rul_model.joblib"
    # Données NASA C-MAPSS de test, pour la démonstration /agent/demo/{moteur}
    demo_data_dir: str = "data/raw/cmapss"

    # Azure OpenAI (assistant documentaire et agent)
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_chat_deployment: str = "gpt-5.4-mini"
    azure_openai_embedding_deployment: str = "text-embedding-3-small"
    # Effort de raisonnement du modèle de chat (none, low, medium, high). « low » : nécessaire
    # pour appliquer correctement les règles chiffrées, coût et latence modérés.
    azure_openai_reasoning_effort: str = "low"


@lru_cache
def get_settings() -> Settings:
    return Settings()
