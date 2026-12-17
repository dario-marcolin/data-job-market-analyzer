"""Phase 2 (offline): run the LLM extraction and write data/raw/llm_cache.jsonl."""

from jobmarket.extract_llm import run_extraction

if __name__ == "__main__":
    run_extraction()
