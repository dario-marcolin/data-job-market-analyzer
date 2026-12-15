# Phase 1 – Data collection and cleaning

Status: **done** (15 Dec 2026), branch `phase1`.

## General notes

- Phase 1 is only a **first filter**. It turns the raw HN threads into clean text and keeps the posts that *might* be data roles. The output is still **dirty on purpose**: many candidates are not real data roles, and the regex fields (`hdr_*`) are raw text and sometimes wrong.
- The real cleaning happens in **Phase 2**: the LLM confirms if a post is a data role and extracts role, skills, seniority, remote, country and salary. Validation rules then check its output.
- In the pre-filter we prefer to keep too many posts rather than lose real ones: a false positive only costs some LLM quota; a lost post is lost for good.
- The volume of posts drops from mid-2022. This happens **before** ChatGPT (Nov 2022) and at the same time as interest-rate rises and tech layoffs, so we describe changes before/after ChatGPT but do not claim that ChatGPT caused them. We compare **shares**, not counts.

## To do for teammates

1. Download `hn_raw_2012-01_2026-11.zip` from the shared Drive, check it with `shasum -a 256 hn_raw_2012-01_2026-11.zip` (expected: `d180723590c34ef797c8911f59182387504f663e36b99d5e66243ebddbeb7098`), then extract it inside `data/raw/`. You must get `data/raw/hn/2012-01.json` ... `data/raw/hn/2026-11.json` (179 files).
2. Run, in this order, from the repo root:
   ```
   uv sync
   uv run python -m data_job_market_analyzer.clean
   uv run python -m data_job_market_analyzer.parse_header
   uv run pytest
   ```
   You do **not** need to run `collect` (it calls the API; the zip is our shared snapshot).
3. Open `notebooks/01_phase1_data_overview.ipynb` (kernel: `.venv`) and run all cells.

## Results

| Step | Rows in | Rows out | Dropped |
|---|---|---|---|
| Load top-level posts | 93,372 | 93,372 | 0 |
| Drop deleted posts | 93,372 | 93,370 | 2 |
| Drop texts under 100 characters | 93,370 | 92,836 | 534 |
| Drop duplicates within a month | 92,836 | 92,699 | 137 |
| Keyword pre-filter (data candidates) | 92,699 | **20,966** | 71,733 |

The first line is parsed by regex for 16,953 of the 20,966 candidates (81%). Volumes match public figures (about 853 posts per month in 2021, about 279 in 2026).

## Files, step by step

### Step 0 – Settings: `src/data_job_market_analyzer/config.py`
All paths (`data/raw/hn/`, `data/processed/`) and settings in one place.
- **Dataset window: January 2012 – November 2026** (`FIRST_MONTH`, `LAST_MONTH`). November 2026 is the last closed month; the current month still receives posts. 2011 is excluded because it is irregular (July 2011 has no thread by the bot, the bot's December 2011 thread is empty).

### Step 1 – HTTP client: `src/data_job_market_analyzer/http_client.py`
One function, `get_json()`, used for every network call: timeouts, 5 retries with exponential backoff on 429/5xx (respects `Retry-After`), logging instead of `print()`. These are requirements of the course brief.

### Step 2 – Download: `src/data_job_market_analyzer/collect.py`
- One search call per bot account lists the monthly stories; we keep the "Ask HN: Who is hiring?" ones. One call to `/items/<id>` per month returns the whole thread (posts + replies).
- Each month is saved **as-is** in `data/raw/hn/YYYY-MM.json`, so cleaning can be re-run without downloading again. Existing files are skipped.
- Decisions: two bot accounts (`whoishiring`, plus `_whoishiring` for April and May 2015); title match ignores case ("Who is Hiring?" in 2011-2012).
- **Shared snapshot**: the raw files are shared as a zip on Drive, so the whole team works on the same data.

### Step 3 – Cleaning: `src/data_job_market_analyzer/clean.py`
Input: raw JSON. Output: `data/processed/posts_clean.parquet` (all clean posts), `candidates.parquet` (possible data roles), `pipeline_log.csv` (rows in/out per step).
1. Keep only top-level comments (the job posts), ignore replies.
2. Drop deleted posts.
3. HTML to text with BeautifulSoup: `<p>` becomes a new line (so the first line stays separate), links become full URLs, entities are decoded.
4. Drop texts under 100 characters (meta comments such as "[flagged]").
5. Drop exact duplicates **within the same month** only (a company posting every month is really hiring every month).
6. Keyword pre-filter on the **whole text**, not only the first line (old posts often list roles in the body): role titles are a strong signal, topics (machine learning, NLP, LLM...) a weak one. The flag is a column (`is_data_candidate`), so we can measure the filter.
- Decision: we keep **both** tables (all posts and candidates); all posts are the denominator for shares.

### Step 4 – First-line parsing: `src/data_job_market_analyzer/parse_header.py`
Separate step: `candidates.parquet` → `candidates_parsed.parquet`, with `hdr_*` columns (company, role, location, remote, contract type, salary, visa, URL) and `header_parsed`.
- The order of the fields is not fixed, so each field is recognised **by its content**, with simple rules tested in a fixed order; a field that matches nothing is taken as the location.
- Only the remote field is normalised (`remote` / `hybrid` / `onsite` / `multiple`); everything else stays raw text for Phase 2.
- Known limits: the `|` convention appears only around 2016 (before 2015 almost nothing is parsed); a field like "Oakland, CA (Onsite)" loses its location; only the first field of each type is kept.

### Step 5 – Tests: `tests/`
`test_collect.py`, `test_clean.py`, `test_parse_header.py`: 41 tests on small hand-written examples, no network and no real data. Run with `uv run pytest`.

### Step 6 – Notebook: `notebooks/01_phase1_data_overview.ipynb`
First look at the data: pipeline log, posts per month, share of candidates over time, pre-filter keywords (a check of our own list, not a market statistic), text length, adoption of the `|` format, parser coverage, remote type by year, random examples.

## Next: Phase 2
LLM extraction (Groq) on the 20,966 candidates: Pydantic schema, prompt, cache by `post_id`, validation, gold set of about 100 hand-labelled posts.
