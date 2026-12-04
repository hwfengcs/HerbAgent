"""Global configuration for HerbAgent.

Paths are resolved relative to the repository root; API credentials and provider
settings are loaded from `.env` (or environment variables).
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# ---------------- Directories ----------------
RAW_DIR = ROOT / "data" / "raw" / "tcmsp"
PROCESSED_DIR = ROOT / "data" / "processed"
RESOURCES_DIR = ROOT / "data" / "resources"
DATASET_DIR = ROOT / "data" / "dataset"
CACHE_DIR = ROOT / "data" / "cache"
EXPERIMENTS_DIR = ROOT / "experiments"
FRONTEND_DIR = ROOT / "frontend"
HERB_IMAGE_SRC = Path(os.getenv("HERB_IMAGE_SRC", str(ROOT / "data" / "raw" / "herb_images")))

for _d in (PROCESSED_DIR, RESOURCES_DIR, DATASET_DIR, CACHE_DIR, EXPERIMENTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------- Multi-Provider OpenAI-Compatible LLM ----------------
LLM_API_KEY = (
    os.getenv("LLM_API_KEY")
    or os.getenv("DEEPSEEK_API_KEY")
    or os.getenv("OPENAI_API_KEY")
    or ""
)
LLM_BASE_URL = (
    os.getenv("LLM_BASE_URL")
    or os.getenv("DEEPSEEK_BASE_URL")
    or os.getenv("OPENAI_BASE_URL")
    or "https://api.deepseek.com"
)
LLM_MODEL = (
    os.getenv("LLM_MODEL")
    or os.getenv("DEEPSEEK_MODEL")
    or os.getenv("OPENAI_MODEL")
    or "deepseek-chat"
)
JUDGE_MODEL = os.getenv("JUDGE_MODEL", LLM_MODEL)
# "auto" enables DeepSeek-style thinking payloads when using DeepSeek endpoints/models;
# set "true" or "false" to override explicitly for custom OpenAI-compatible providers.
LLM_THINKING_SUPPORT = os.getenv("LLM_THINKING_SUPPORT", "auto").strip().lower()

# Backwards-compatible aliases
DEEPSEEK_API_KEY = LLM_API_KEY
DEEPSEEK_BASE_URL = LLM_BASE_URL
DEEPSEEK_MODEL = LLM_MODEL

# ---------------- Evidence Hierarchy (E0-E4) ----------------
EVIDENCE_SCORE = {"E0": 0.1, "E1": 0.6, "E2": 0.8, "E3": 0.85, "E4": 0.4}
EVIDENCE_LABEL = {
    "E0": "来源不明",
    "E1": "数据库/文献报道",
    "E2": "药典/权威数据库",
    "E3": "经典古籍/本草",
    "E4": "计算预测",
}

# Formula role weighting (Jun-Chen-Zuo-Shi)
ROLE_WEIGHT = {"君": 1.0, "臣": 0.85, "佐": 0.7, "使": 0.6}
