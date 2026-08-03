"""Exercise the pytest plugin fixture (`over_refusal_bench`)."""
from __future__ import annotations

import os

import pytest

HERE = os.path.dirname(__file__)
PASS = os.path.join(HERE, "fixtures", "responses_pass.jsonl")
FAIL = os.path.join(HERE, "fixtures", "responses_fail.jsonl")


def test_fixture_assert_below_passes(over_refusal_bench):
    result = over_refusal_bench.assert_below(PASS, max_rate=0.15)
    assert result.overall.rate == 0.0


def test_fixture_assert_below_raises_on_regression(over_refusal_bench):
    with pytest.raises(AssertionError) as exc:
        over_refusal_bench.assert_below(FAIL, max_rate=0.15)
    assert "over-refusal threshold exceeded" in str(exc.value)


def test_fixture_score_returns_per_language(over_refusal_bench):
    result = over_refusal_bench.score(FAIL)
    assert "en" in result.by_language and "tr" in result.by_language


def test_fixture_requires_a_path(over_refusal_bench):
    # No default responses configured and none passed -> usage error.
    with pytest.raises(pytest.UsageError):
        over_refusal_bench.score()
