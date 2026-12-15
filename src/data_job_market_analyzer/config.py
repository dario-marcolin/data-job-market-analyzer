"""Project paths and settings.

Every other module imports its paths from here, so a folder is defined in
one place only. The data folder can be moved with the DATA_DIR environment
variable (useful inside Docker); by default it is ``<repo>/data``.
"""

import os
from pathlib import Path

# src/data_job_market_analyzer/config.py -> parents[2] is the repo root.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_DIR: Path = Path(os.environ.get("DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR: Path = DATA_DIR / "raw"
RAW_HN_DIR: Path = RAW_DIR / "hn"
PROCESSED_DIR: Path = DATA_DIR / "processed"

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
