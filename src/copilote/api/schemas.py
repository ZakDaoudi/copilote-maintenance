"""Schémas d'entrée partagés par les routes de l'API."""

from pydantic import BaseModel, ConfigDict, Field


class Cycle(BaseModel):
    """Un cycle de fonctionnement : numéro de cycle et mesures des capteurs (s2, s3, ...)."""

    model_config = ConfigDict(extra="allow")
    cycle: int = Field(ge=1)


class RulRequest(BaseModel):
    cycles: list[Cycle] = Field(min_length=1, max_length=500)
