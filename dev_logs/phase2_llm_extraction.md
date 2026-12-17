# Phase 2 – LLM extraction

Status: **pipeline done** (15-16 Dec 2026), branch `phase2`. Still open: gold
set evaluation, GitHub Release of the cache.

## How to get the data (teammates)

You do **not** need to run anything to start Phase 3: the final tables are on
the shared Drive.

**Option A – use the files (recommended).** Download them from the Drive and
put them here:

| File | Folder | Used by |
|---|---|---|
| `posts.parquet` | `data/processed/` | Phase 3 and the analysis |
| `post_skills.parquet` | `data/processed/` | Phase 3 and the analysis |
| `posts_clean.parquet` | `data/processed/` | notebook 02 |
| `candidates_parsed.parquet` | `data/processed/` | notebooks 02 and 03 |
| `extractions_validated.parquet` | `data/processed/` | notebook 02 |
| `validation_log.csv` | `data/processed/` | notebook 02 |
| `llm_cache.jsonl` | `data/raw/` | option B only |

Keep `llm_cache.jsonl` even if you use option A: it is the one file we cannot
rebuild for free.

**Option B – rebuild the tables yourself.** Only if you change the code of
Phase 1 or 2.

1. Do the Phase 1 steps (see `phase1_data_collection_and_cleaning.md`).
2. Put `llm_cache.jsonl` in `data/raw/` and check it:
   `shasum -a 256 data/raw/llm_cache.jsonl` (expected:
   `40541dfe3a2d37a224e4350d0191b0e7170fd68e0707b6a817a0d56e4f7128ef`).
3. Run, from the repo root:
   ```
   uv run python -m data_job_market_analyzer.validate
   uv run python -m data_job_market_analyzer.enrich
   uv run pytest
   ```

Never run `extract_llm`: it calls the paid LLM API. The cache already holds all its answers.

To check the data, open `notebooks/02_phase2_extraction_overview.ipynb` (what
the LLM extracted) and `notebooks/03_phase2_data_quality.ipynb` (missing values
and consistency checks).

## In short

An LLM reads each of the 20,966 candidate posts of Phase 1 and fills a fixed
schema: is it a data role, role titles, skills, seniority, remote, countries,
salary. Simple rules then check the answers, and the result becomes two tables:
`posts.parquet` (one row per **data-role** post) and `post_skills.parquet` (one
row per post and skill). The non-data candidates stay only in
`extractions_validated.parquet`.

## Steps and files

| Step | File | Output |
|---|---|---|
| Schema of one answer | `schema.py` | – |
| Extraction (batches of 10 posts, cache, resume) | `extract_llm.py` | `data/raw/llm_cache.jsonl` |
| Validation rules | `validate.py` | `extractions_validated.parquet`, `validation_log.csv` |
| Final tables | `enrich.py` | `posts.parquet`, `post_skills.parquet` |
| Gold set sample | `make_gold_sample.py` | `data/gold/gold_labels.csv` (labelled by hand) |

Notebooks: `02_phase2_extraction_overview.ipynb` (what was extracted) and
`03_phase2_data_quality.ipynb` (missing values, consistency). Tests: `uv run pytest`.

## Main decisions

- **Model**: Gemini 3.1 Flash-Lite through its OpenAI-compatible endpoint (the
  code works with any such provider: Groq, Ollama... via `.env`). The Groq and
  Gemini free tiers were too slow for 21k posts (several days); one paid run
  cost about 7 USD and took about 30 minutes (8 parallel requests).
- **The LLM runs once, offline.** Its answers are saved in a cache file that is
  shared (GitHub Release + Drive). Nobody else, and not the Docker build, calls
  the LLM.
- **Prompt v3** after two test runs: only open roles count, skills only for the
  data roles, short skill names, every listed country.
- **Raw values**: titles and skills are copied as written. Normalising them is
  Phase 3-4 (clustering, skill dictionary, role families).
- **Regex as fallback**: one value per field in `posts.parquet`, with a
  `*_source` column (`llm` or `regex`). The company comes only from the regex.
- **No currency conversion and no country table**: salaries are analysed in
  USD only (yearly), and a small dictionary names the 11 most frequent
  countries; the others are "Other".
- **Missing values**: list fields (titles, skills, seniority, countries) use an
  empty list, single fields (company, remote, salary) a missing value. Nothing
  is imputed.
- **Generic titles are kept** ("Software Engineer" in a data team): about 17% of
  the confirmed posts. They are decided later with the role families.

## Results

- 17,549 data roles out of 20,966 candidates (84%), that is 18.9% of all 92,699
  posts. Strong-signal candidates confirmed at 87%, weak ones at 76%.
- Validation: 116 data roles without a title set to non-data, 101 currencies
  taken from the country, 31 salaries removed (no currency or not plausible),
  2 currencies/periods without an amount removed.
- 54,913 (post, skill) rows, 5,427 distinct raw skills; 6,062 distinct titles.

## Limits to remember

- Field coverage changes over time: little company/remote data in 2012-2014,
  fewer countries after 2020 (remote posts). Shares must be computed on the
  posts where the field is known.
- Salaries: almost none before 2022, about 25% of the posts in 2025-2026.
- Missing values in the data posts: company 19%, remote 17%, country 11%,
  skills 31%, seniority 65%, salary 92%.
- The LLM can be wrong; the gold set (60 posts) will measure how often.
