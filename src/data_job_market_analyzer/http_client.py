"""Shared HTTP client: timeouts, retries with backoff, and logging.

All network calls of the project go through :func:`get_json`, so the rules
required by the course brief (timeouts, retries, rate-limit handling,
logging) are written once and reused everywhere.
"""

import logging
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

# (connect timeout, read timeout) in seconds. A whole HN thread can be a few
# MB, so the read timeout is generous.
DEFAULT_TIMEOUT: tuple[float, float] = (10.0, 60.0)

# Status codes worth retrying: 429 = rate limited, 5xx = temporary server error.
RETRY_STATUS_CODES: tuple[int, ...] = (429, 500, 502, 503, 504)

_session: requests.Session | None = None


def _build_session() -> requests.Session:
    """Create a session that retries failed requests with exponential backoff.

    With ``backoff_factor=1`` the waits between attempts are about 1, 2, 4,
    8 and 16 seconds. On a 429 answer, urllib3 waits for the server's
    ``Retry-After`` header when it is present.
    """
    retry = Retry(
        total=5,
        backoff_factor=1.0,
        status_forcelist=RETRY_STATUS_CODES,
        allowed_methods=("GET",),
        respect_retry_after_header=True,
        raise_on_status=False,  # we raise ourselves below, with a clear log
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers.update({"User-Agent": "data-job-market-analyzer (student project)"})
    return session


def get_session() -> requests.Session:
    """Return the shared session, creating it on first use."""
    global _session
    if _session is None:
        _session = _build_session()
    return _session


def get_json(
    url: str,
    params: dict[str, Any] | None = None,
    timeout: tuple[float, float] = DEFAULT_TIMEOUT,
) -> Any:
    """GET ``url`` and return the decoded JSON body.

    Raises ``requests.HTTPError`` if the answer is still an error after all
    retries, and ``requests.RequestException`` on network failures.
    """
    logger.debug("GET %s params=%s", url, params)
    try:
        response = get_session().get(url, params=params, timeout=timeout)
    except requests.RequestException:
        logger.exception("Request failed after retries: %s", url)
        raise

    if not response.ok:
        logger.error("HTTP %s for %s", response.status_code, response.url)
        response.raise_for_status()

    logger.debug(
        "HTTP %s for %s (%.1f KB)",
        response.status_code,
        response.url,
        len(response.content) / 1024,
    )
    return response.json()
