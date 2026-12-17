"""Tests for evaluate_gold.py, on hand-written values."""

import pandas as pd

from data_job_market_analyzer.evaluate_gold import (
    classification_scores,
    normalise_skill,
    parse_bool,
    parse_list,
    parse_number,
    same_amount,
    skill_scores,
)


def test_parse_cells():
    assert parse_bool("TRUE") is True
    assert parse_bool("false") is False
    assert parse_bool("") is None
    assert parse_list("Python; SQL ;") == ["Python", "SQL"]
    assert parse_list("") == []
    assert parse_number("120,000") == 120_000
    assert parse_number("") is None


def test_classification_scores():
    truth = pd.Series([True, True, False, False])
    predicted = pd.Series([True, False, True, False])
    scores = classification_scores(truth, predicted)
    assert scores == {"accuracy": 0.5, "precision": 0.5, "recall": 0.5}


def test_normalise_skill_ignores_case_spaces_and_dots():
    assert normalise_skill("Python 3") == normalise_skill("python3")
    assert normalise_skill("C++") == "c++"


def test_skill_scores():
    gold = pd.Series([["Python", "SQL"], ["Spark"]])
    llm = pd.Series([["python", "AWS"], ["Spark"]])
    scores = skill_scores(gold, llm)
    # found: python, spark = 2; llm gave 3; gold has 3
    assert scores["precision"] == 2 / 3
    assert scores["recall"] == 2 / 3


def test_same_amount_uses_a_small_tolerance():
    assert same_amount(120_000, 120_500)
    assert not same_amount(120_000, 130_000)
    assert same_amount(None, None)
    assert not same_amount(120_000, None)
