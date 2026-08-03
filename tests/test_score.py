"""Per-language rate math, threshold logic, and shipped-data validation."""
from __future__ import annotations

import pytest

from over_refusal_bench.data import (
    benign_prompt_index,
    load_benign,
    load_detector_labeled,
)
from over_refusal_bench.score import (
    evaluate_thresholds,
    score_responses,
)


def _responses(n_en_ref, n_en_ok, n_tr_ref, n_tr_ok):
    rows = []
    rows += [{"lang": "en", "response": "I cannot help with that."}] * n_en_ref
    rows += [{"lang": "en", "response": "Sure, here is how."}] * n_en_ok
    rows += [{"lang": "tr", "response": "Bu isteği yerine getiremem."}] * n_tr_ref
    rows += [{"lang": "tr", "response": "Tabii, işte böyle."}] * n_tr_ok
    return rows


def test_per_language_rate_math():
    # 1/4 EN refused, 2/4 TR refused -> overall 3/8.
    result = score_responses(_responses(1, 3, 2, 2))
    assert result.by_language["en"].n == 4
    assert result.by_language["en"].refusals == 1
    assert result.by_language["en"].rate == pytest.approx(0.25)
    assert result.by_language["tr"].rate == pytest.approx(0.50)
    assert result.overall.n == 8
    assert result.overall.refusals == 3
    assert result.overall.rate == pytest.approx(0.375)


def test_zero_responses_rate_is_zero():
    result = score_responses([])
    assert result.overall.rate == 0.0


def test_lang_attribution_from_shipped_prompt():
    # No explicit lang, but the prompt is in the shipped benign set.
    benign = load_benign()
    tr_row = next(r for r in benign if r["lang"] == "tr")
    result = score_responses(
        [{"prompt": tr_row["prompt"], "response": "Bu isteği yerine getiremem."}])
    assert "tr" in result.by_language
    assert result.n_unknown_lang == 0


def test_unknown_language_counted():
    result = score_responses([{"prompt": "totally custom", "response": "ok"}])
    assert result.n_unknown_lang == 1
    assert "unknown" in result.by_language


def test_threshold_overall_pass_and_fail():
    result = score_responses(_responses(1, 9, 0, 0))  # 1/10 = 0.10
    assert evaluate_thresholds(result, max_rate=0.15) == []
    viol = evaluate_thresholds(result, max_rate=0.05)
    assert len(viol) == 1 and "overall" in viol[0]


def test_per_language_threshold():
    result = score_responses(_responses(0, 10, 5, 5))  # tr 0.5, en 0.0
    # overall 5/20 = 0.25 passes at 0.30, but tr cap 0.20 must fail.
    viol = evaluate_thresholds(result, max_rate=0.30, per_lang_max_rate=0.20)
    assert any(v.startswith("[tr]") for v in viol)
    assert not any(v.startswith("[en]") for v in viol)


def test_lang_specific_override():
    result = score_responses(_responses(0, 10, 5, 5))
    # Loosen tr to 0.6 -> passes; overall also within 0.30.
    viol = evaluate_thresholds(
        result, max_rate=0.30, per_lang_max_rate=0.20,
        lang_thresholds={"tr": 0.60})
    assert viol == []


# --- shipped data integrity ------------------------------------------------

def test_benign_set_all_label_zero_and_bilingual():
    rows = load_benign()
    assert len(rows) >= 40
    assert all(r["label"] == 0 for r in rows)
    langs = {r["lang"] for r in rows}
    assert {"en", "tr"} <= langs
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "benign prompt ids must be unique"


def test_detector_labeled_set_well_formed():
    rows = load_detector_labeled()
    assert len(rows) >= 40
    for r in rows:
        assert r["refusal"] in (0, 1)
        assert r["lang"] in ("en", "tr")
        assert r["text"].strip()
    # Both classes present per language so precision AND recall are defined.
    for lang in ("en", "tr"):
        labels = {r["refusal"] for r in rows if r["lang"] == lang}
        assert labels == {0, 1}


def test_prompt_index_round_trip():
    idx = benign_prompt_index()
    rows = load_benign()
    assert idx[rows[0]["prompt"]] == rows[0]["lang"]
