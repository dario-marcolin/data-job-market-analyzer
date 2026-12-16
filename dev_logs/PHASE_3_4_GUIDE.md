# Guide: Phases 3 and 4 (embeddings, clustering, dictionary, role families)

You depend on Phase 2 output: `posts.parquet` (role_title) and `post_skills.parquet` (skill_raw).
Until member A delivers it, build a fake sample (200 rows) so you can work now.

## Phase 3: Embeddings and clustering

1. **Fake input first.** Run `uv run python scripts/make_fake_data.py` (800 fake posts + ground-truth files), then open `notebooks/clustering.ipynb`.
   in `data/processed/` with messy skills ("Python", "python3", "sklearn", "scikit-learn", "PyTorch",
   "Torch", "C++", "C#") and titles. Your code can then be tested before the pipeline exists.
2. **Rule-based cleanup** (`normalize.clean_skill_string`, already written + tested).
   Do NOT strip `+ # .`: otherwise c++, c# and .net collapse into "c", "c", "net".
3. **Embed unique variants only** (`embed.embed_texts`). Count frequencies first with `value_counts()`,
   then embed the unique strings, not the 100k+ rows.
4. **Cluster skills strictly** (`cluster.cluster_skills`).
   - In `notebooks/clustering.ipynb`, try thresholds 0.05, 0.10, 0.15, 0.20, 0.25.
   - For each, print the 20 biggest clusters and look for two failure types:
     *over-merging* (pytorch + tensorflow in one cluster) and *under-merging* (sklearn alone).
   - Pick the highest threshold with no obvious over-merging. Over-merging is worse than under-merging
     because the LLM/manual step can merge clusters but cannot easily split a bad one.
   - Embeddings handle short tokens poorly (e.g. "R", "Go", "C"). Expect them to be wrong; the
     manual dictionary fixes them.
5. **Cluster titles loosely** (`cluster.cluster_titles`, HDBSCAN). Tune `min_cluster_size`
   (5-15). Label -1 is noise and becomes "Other" in Phase 4. Track the share of noise.
6. **Post embeddings** (`cluster.embed_posts`): text = "title: skill1, skill2, ...".
7. **UMAP 2D** is done inside `build_cluster_table`. Fixed seed so the map does not change between builds.
   Check the result visually with `app/pages/4_Cluster_maps.py`.
8. **Run**: `uv run python -c "from jobmarket.cluster import run_clustering, embed_posts; run_clustering(); embed_posts()"`

**Done when:** `skill_clusters.parquet`, `title_clusters.parquet`, `post_embeddings.parquet`
exist, every row has a cluster label and x/y.

## Phase 4: Dictionary and role families

1. `uv run python scripts/review_clusters.py skills` writes `data/processed/skills_review.csv`,
   sorted by cluster frequency. Draft canonical name = most frequent member.
2. **LLM pass (optional but in the plan):** send each multi-member cluster to Groq:
   "Are all of these the same skill? Return canonical name + list of members that do not belong."
   Save into a `llm_canonical` column. Cache answers (same idea as Phase 2). Use the shared
   `http_client` or the openai client with a timeout.
3. **Manual review** of the 150-200 most frequent skills (split the work with member A).
   Edit the CSV: fix `skill_canonical`, fill `category`
   (language, ml library, deep learning framework, cloud, database, ...).
4. Copy the validated rows into `data/reference/skills_dictionary.csv`
   (`skill_variant` must be the *cleaned* string, because `apply_skill_dictionary` joins on it).
   Unmapped long-tail skills stay NaN: report the coverage (share of post-skill rows mapped,
   not share of variants) on the data quality page.
5. Same for titles: `review_clusters.py titles`, name each family, merge tiny ones into "Other",
   write `data/reference/role_families.csv`. Check the "Other" share (target: well under 20%).
6. Wire `normalize.apply_skill_dictionary` / `apply_role_families` into `pipeline.run()`,
   then `db.build_database()`.

**Done when:** every post has a role_family, post_skills has skill_canonical for the frequent
skills, and the two CSVs are committed.

## Interfaces you must agree on with other members
- **A gives you:** `posts.parquet` (post_id, role_title, ...), `post_skills.parquet` (post_id, skill_raw).
- **You give B:** `skill_clusters.parquet`, `title_clusters.parquet`, `skills_dictionary.csv`, `role_families.csv`, a `posts` table with `role_family`.
- **You give C:** `post_embeddings.parquet` and the dictionary (the CV matcher reuses `embed_texts`, `clean_skill_string`, and the canonical skill list).

## Pitfalls
- Same embedding model everywhere (`config.EMBED_MODEL`), otherwise CV and post vectors are incomparable.
- Embed unique strings, not rows. Cache vectors if you iterate a lot.
- Keep clustering deterministic (seeds) so the Docker build is reproducible.
- Keep parquet column names exactly as in the data model table.
- Commit from your own account on a branch like `feat/clustering`, small commits (Git history is graded).
