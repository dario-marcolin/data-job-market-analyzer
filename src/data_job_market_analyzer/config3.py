"""Paths, environment variables and constants."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REFERENCE_DIR = DATA_DIR / "reference"
GOLD_DIR = DATA_DIR / "gold"

DB_PATH = PROCESSED_DIR / "jobs.duckdb"
LLM_CACHE_PATH = RAW_DIR / "llm_cache.jsonl"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
LLM_CACHE_URL = os.getenv("LLM_CACHE_URL", "")
LLM_CACHE_SHA256 = os.getenv("LLM_CACHE_SHA256", "")

# Phase 3 settings (tune in notebooks/clustering.ipynb)
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # 384 dims, ONNX via fastembed
SKILL_DISTANCE_THRESHOLD = 0.15  # cosine distance; strict, spelling variants only
TITLE_MIN_CLUSTER_SIZE = 8
UMAP_SEED = 42
