"""Phase 7: CV parsing, skill detection, top-k retrieval, weighted score (member C)."""


def extract_cv_text(pdf_bytes: bytes) -> str:
    """Extract text from an uploaded PDF CV."""
    raise NotImplementedError


def detect_skills(cv_text: str) -> list[str]:
    """Find canonical skills in a CV: dictionary first, then embeddings above a threshold."""
    raise NotImplementedError
