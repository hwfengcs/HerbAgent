"""Strict Pydantic v2 API contracts for HerbAgent."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="Natural-language drug/compound mechanism query")
    thinking: Literal["auto", "fast", "standard", "slow"] = Field(
        default="auto", description="Adaptive reasoning-effort routing mode"
    )
    engine: Literal["mas", "react"] = Field(default="mas", description="Orchestration architecture")
    options: dict = Field(default_factory=dict, description="Optional ablation or algorithm overrides")


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    model: str
    herbs: int
    tools: int


class RepurposeRequest(BaseModel):
    disease: str = Field(..., min_length=1, max_length=200, description="Target disease name (CN or EN)")
    top_k: int = Field(default=10, ge=1, le=50)


class SynergyRequest(BaseModel):
    drug_a: str = Field(..., min_length=1, max_length=200, description="First herb, formula, or compound")
    drug_b: str = Field(..., min_length=1, max_length=200, description="Second herb, formula, or compound")
