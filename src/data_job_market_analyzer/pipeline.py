"""Run Phases 1-4 end to end; called at docker build time (never at container start)."""

import logging

from jobmarket import clean, cluster, collect, db, enrich

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def run() -> None:
    """Execute every pipeline step in order."""
    logger.info("Phase 1: collect and clean")
    collect.list_threads()  # TODO member A: loop download_thread
    clean.build_candidates()
    logger.info("Phase 2: merge LLM cache, validate, enrich")
    enrich.enrich()  # TODO member A: download cache (checksum), merge by post_id
    logger.info("Phase 3: embeddings and clustering")
    cluster.run_clustering()
    cluster.embed_posts()
    logger.info("Phase 4: apply skill dictionary and role families")
    # TODO: normalize.apply_* then write post_skills / posts parquet again
    db.build_database()


if __name__ == "__main__":
    run()
