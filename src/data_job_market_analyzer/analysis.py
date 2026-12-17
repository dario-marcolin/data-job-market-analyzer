"""Phase 5: functions returning the DataFrames behind each chart (member B)."""

import pandas as pd


def skill_trends(by: str = "quarter") -> pd.DataFrame:
    """Share of posts mentioning each skill per period."""
    raise NotImplementedError


def rising_skills(role_family: str | None = None) -> pd.DataFrame:
    """Skills whose share rose or fell most before vs after Nov 2022."""
    raise NotImplementedError
