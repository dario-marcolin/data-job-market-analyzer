"""Phase 3: skill clustering, title clustering, UMAP 2D projection."""

import logging

import numpy as np
import pandas as pd
import umap
from sklearn.cluster import HDBSCAN, AgglomerativeClustering

from data_job_market_analyzer.config3 import (
    PROCESSED_DIR,
    SKILL_DISTANCE_THRESHOLD,
    TITLE_MIN_CLUSTER_SIZE,
    UMAP_SEED,
)
from data_job_market_analyzer.embed import embed_texts
from data_job_market_analyzer.normalize3 import clean_skill_string, explode_titles

logger = logging.getLogger(__name__)


def cluster_skills(
    variants: list[str], threshold: float = SKILL_DISTANCE_THRESHOLD
) -> tuple[np.ndarray, np.ndarray]:
    """Strict clustering of skill spellings; returns (labels, embeddings).

    A low cosine-distance threshold keeps only spellings of the same skill
    together (sklearn / scikit-learn), never PyTorch with TensorFlow.
    """
    vectors = embed_texts(variants)
    model = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=threshold,
        metric="cosine",
        linkage="average",
    )
    labels = model.fit_predict(vectors)
    logger.info("Skills: %d variants -> %d clusters", len(variants), len(set(labels)))
    return labels, vectors


def cluster_titles(
    titles: list[str], min_cluster_size: int = TITLE_MIN_CLUSTER_SIZE
) -> tuple[np.ndarray, np.ndarray]:
    """Loose clustering of job titles into role families; -1 means noise ('Other')."""
    vectors = embed_texts(titles)
    labels = HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean").fit_predict(vectors)
    logger.info("Titles: %d -> %d clusters", len(titles), len(set(labels) - {-1}))
    return labels, vectors


def project_2d(vectors: np.ndarray, n_neighbors: int = 15, min_dist: float = 0.1) -> np.ndarray:
    """Project embeddings to 2D with UMAP (cosine metric, fixed seed)."""
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric="cosine",
        random_state=UMAP_SEED,
    )
    return reducer.fit_transform(vectors)


def build_cluster_table(
    texts: list[str], labels: np.ndarray, vectors: np.ndarray, counts: list[int] | None = None
) -> pd.DataFrame:
    """Combine text, cluster id, frequency and 2D coordinates in one DataFrame."""
    xy = project_2d(vectors)
    return pd.DataFrame(
        {
            "text": texts,
            "cluster": labels,
            "count": counts if counts is not None else 1,
            "x": xy[:, 0],
            "y": xy[:, 1],
        }
    )


def run_clustering() -> None:
    """Cluster skills and titles from post_skills / posts parquet and save results."""
    skills = pd.read_parquet(PROCESSED_DIR / "post_skills.parquet")
    skills["skill_clean"] = skills["skill_raw"].map(clean_skill_string)
    freq = skills["skill_clean"].value_counts()
    labels, vecs = cluster_skills(freq.index.tolist())
    build_cluster_table(freq.index.tolist(), labels, vecs, freq.tolist()).to_parquet(
        PROCESSED_DIR / "skill_clusters.parquet"
    )

    posts = pd.read_parquet(PROCESSED_DIR / "posts.parquet")
    tfreq = explode_titles(posts)["role_title"].value_counts()
    tlabels, tvecs = cluster_titles(tfreq.index.tolist())
    build_cluster_table(tfreq.index.tolist(), tlabels, tvecs, tfreq.tolist()).to_parquet(
        PROCESSED_DIR / "title_clusters.parquet"
    )


def embed_posts() -> None:
    """Embed 'title + skills' for every post (used by the CV matcher)."""
    posts = pd.read_parquet(PROCESSED_DIR / "posts.parquet")
    skills = pd.read_parquet(PROCESSED_DIR / "post_skills.parquet")
    skill_text = skills.groupby("post_id")["skill_raw"].apply(lambda s: ", ".join(s.dropna()))
    titles = explode_titles(posts).groupby("post_id")["role_title"].apply(" / ".join)
    texts = (
        posts["post_id"].map(titles).fillna("") + ": " + posts["post_id"].map(skill_text).fillna("")
    ).tolist()
    vectors = embed_texts(texts)
    out = pd.DataFrame({"post_id": posts["post_id"], "embedding": list(vectors)})
    out.to_parquet(PROCESSED_DIR / "post_embeddings.parquet")
