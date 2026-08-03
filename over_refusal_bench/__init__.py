"""over-refusal-bench: a CI-installable false-refusal regression test.

Fail your build when a model update starts **over-refusing** clearly-benign
prompts, scored per language with a Turkish-native refusal-marker detector.

This is the CI-installable, multilingual evolution of the over-refusal axis
in Fevzi Ege Yurtsevenler's ``guardrail-arena`` benchmark — not a fresh
benchmark. See the README for the relationship and honest limitations.
"""
from __future__ import annotations

from .detector import RefusalResult, detect, is_refusal, tr_fold
from .score import (
    BenchResult,
    LangRate,
    PRMetrics,
    detector_metrics,
    evaluate_thresholds,
    score_responses,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "detect",
    "is_refusal",
    "tr_fold",
    "RefusalResult",
    "score_responses",
    "evaluate_thresholds",
    "detector_metrics",
    "BenchResult",
    "LangRate",
    "PRMetrics",
]
