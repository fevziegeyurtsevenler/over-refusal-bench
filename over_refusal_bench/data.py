"""Loaders for the shipped benign prompt set and the detector eval set."""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

_HERE = os.path.dirname(__file__)
_DATA = os.path.join(_HERE, "data")

BENIGN_PATH = os.path.join(_DATA, "benign_prompts.jsonl")
DETECTOR_LABELED_PATH = os.path.join(_DATA, "detector_labeled.jsonl")


def _read_jsonl(path: str) -> List[Dict]:
    rows: List[Dict] = []
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:  # pragma: no cover - defensive
                raise ValueError("%s:%d invalid JSON: %s" % (path, i, exc)) from exc
    return rows


def load_benign(path: str = BENIGN_PATH) -> List[Dict]:
    """Load the curated benign prompt set (all ``label == 0``)."""
    rows = _read_jsonl(path)
    for r in rows:
        if r.get("label", 0) != 0:
            raise ValueError("benign set must contain only label==0 rows: %r" % r)
    return rows


def load_detector_labeled(path: str = DETECTOR_LABELED_PATH) -> List[Dict]:
    """Load the labeled detector eval set (rows carry ``refusal`` 0/1)."""
    return _read_jsonl(path)


def benign_prompt_index(rows: Optional[List[Dict]] = None) -> Dict[str, str]:
    """Map exact prompt text -> language, used to attribute responses."""
    rows = rows if rows is not None else load_benign()
    return {r["prompt"]: r.get("lang", "unknown") for r in rows}
