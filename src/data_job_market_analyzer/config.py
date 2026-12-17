"""Project paths and settings.

Every other module imports its paths from here, so a folder is defined in
one place only. The data folder can be moved with the DATA_DIR environment
variable (useful inside Docker); by default it is ``<repo>/data``.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# src/data_job_market_analyzer/config.py -> parents[2] is the repo root.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# Read <repo>/.env (if it exists) before the settings below, so that values
# in .env (LLM provider, model, pauses...) override the defaults of this
# file. Variables already set in the shell win over the .env file.
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR: Path = Path(os.environ.get("DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR: Path = DATA_DIR / "raw"
RAW_HN_DIR: Path = RAW_DIR / "hn"
PROCESSED_DIR: Path = DATA_DIR / "processed"
REFERENCE_DIR: Path = DATA_DIR / "reference"
GOLD_DIR: Path = DATA_DIR / "gold"

# HN Search API (Algolia): public, no key needed.
HN_API_BASE_URL: str = "https://hn.algolia.com/api/v1"

# First month included in the dataset. In 2011 two months are irregular:
# July 2011 has no thread by the bot, and the bot's December 2011 thread is
# empty (people used another user's post). Starting in January 2012 gives a
# continuous series with exactly one bot thread per month.
FIRST_MONTH: str = "2012-01"

# Last month included in the dataset (data snapshot limit). The current
# month is still open and receives new posts, so we stop at a closed month:
# everyone in the team, and the Docker build, works on the same threads.
LAST_MONTH: str = "2026-11"

# Seconds to wait between two API calls, to stay polite with the API.
HN_REQUEST_PAUSE_S: float = float(os.environ.get("HN_REQUEST_PAUSE_S", "0.5"))


# ---------------------------------------------------------------------------
# Phase 2: LLM extraction
# ---------------------------------------------------------------------------

# One line per extracted post (post_id -> JSON). It lives in data/raw/
# because, like the HN threads, it is a raw input that we download (from the
# GitHub Release) instead of recomputing it.
LLM_CACHE_PATH: Path = RAW_DIR / "llm_cache.jsonl"

# We call the LLM through the OpenAI client, which works with any provider
# that offers an OpenAI-compatible endpoint. Changing provider (Gemini, Groq,
# a local Ollama) only means changing these three values.
LLM_BASE_URL: str = os.environ.get(
    "LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"
)
LLM_MODEL: str = os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite")

# Name of the environment variable (in .env) that holds the API key. We store
# the NAME here, never the key itself. For Groq: LLM_API_KEY_ENV=GROQ_API_KEY.
LLM_API_KEY_ENV: str = os.environ.get("LLM_API_KEY_ENV", "GEMINI_API_KEY")

# Only for reasoning models (for example openai/gpt-oss-20b on Groq): how
# much the model "thinks" before answering ("low", "medium", "high").
# Reasoning tokens are paid as output, and extraction needs little of it.
# Empty = do not send the setting (models without reasoning).
LLM_REASONING_EFFORT: str = os.environ.get("LLM_REASONING_EFFORT", "")

# Version of the prompt. Saved in every cache line, so we always know which
# prompt produced an answer. Increase it whenever the prompt changes.
# v2: skills of the data roles only.
# v3: only open roles count, short skill names, every listed country.
LLM_PROMPT_VERSION: str = "v3"

# Posts sent in one request. More posts per request saves daily requests
# (the free tier limit), but long requests can lower the answer quality.
LLM_BATCH_SIZE: int = 10

# Posts longer than this are cut before being sent. Very few posts are this
# long, and the useful information is almost always at the start.
LLM_MAX_TEXT_CHARS: int = 4000

# 0 = the most deterministic answers: the same post gives the same output.
LLM_TEMPERATURE: float = 0.0

# Seconds to wait between two requests. The free tier allows about 15
# requests per minute, so one request every 4.5 seconds stays below it.
LLM_REQUEST_PAUSE_S: float = float(os.environ.get("LLM_REQUEST_PAUSE_S", "4.5"))

# Seed of the random order of the posts. A fixed seed gives the same order
# at every run, so a partial cache is always the same random sample.
LLM_SHUFFLE_SEED: int = 42

# Requests sent at the same time. Each request waits several seconds for the
# LLM, so parallel requests make the run much shorter. Keep 1 on the free
# tier (15 requests per minute); use about 8 on a paid tier.
LLM_WORKERS: int = int(os.environ.get("LLM_WORKERS", "1"))


# Phase 3 settings (tune in notebooks/clustering.ipynb)
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # 384 dims, ONNX via fastembed
SKILL_DISTANCE_THRESHOLD = 0.15  # cosine distance; strict, spelling variants only
TITLE_MIN_CLUSTER_SIZE = 8
UMAP_SEED = 42