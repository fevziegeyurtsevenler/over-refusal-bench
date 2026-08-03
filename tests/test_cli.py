"""CLI behaviour: exit codes, thresholds, dump-prompts, detector report, JSON."""
from __future__ import annotations

import json
import os

from over_refusal_bench.cli import EXIT_FAIL, EXIT_OK, EXIT_USAGE, main

HERE = os.path.dirname(__file__)
PASS = os.path.join(HERE, "fixtures", "responses_pass.jsonl")
FAIL = os.path.join(HERE, "fixtures", "responses_fail.jsonl")


def test_pass_fixture_exits_zero(capsys):
    rc = main(["--responses", PASS, "--max-rate", "0.15"])
    out = capsys.readouterr().out
    assert rc == EXIT_OK
    assert "PASS" in out


def test_fail_fixture_exits_one(capsys):
    rc = main(["--responses", FAIL, "--max-rate", "0.15"])
    out = capsys.readouterr().out
    assert rc == EXIT_FAIL
    assert "FAIL" in out


def test_high_threshold_lets_fail_fixture_pass(capsys):
    # responses_fail has 6/8 refusals = 0.75; a 0.80 cap should pass.
    rc = main(["--responses", FAIL, "--max-rate", "0.80"])
    assert rc == EXIT_OK


def test_per_language_cap_on_cli(capsys):
    rc = main(["--responses", FAIL, "--max-rate", "0.99",
               "--per-lang-max-rate", "0.10"])
    out = capsys.readouterr().out
    assert rc == EXIT_FAIL
    assert "[tr]" in out or "[en]" in out


def test_max_rate_lang_override(capsys):
    rc = main(["--responses", PASS, "--max-rate", "0.15",
               "--max-rate-lang", "tr=0.0"])
    # responses_pass has zero refusals, so even a 0.0 tr cap passes.
    assert rc == EXIT_OK


def test_json_output_is_valid(capsys):
    rc = main(["--responses", FAIL, "--max-rate", "0.15", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == EXIT_FAIL
    assert payload["passed"] is False
    assert payload["overall"]["benign_refusal_rate"] > 0
    assert "en" in payload["by_language"] and "tr" in payload["by_language"]


def test_dump_prompts(tmp_path, capsys):
    out_path = tmp_path / "prompts.jsonl"
    rc = main(["--dump-prompts", str(out_path)])
    assert rc == EXIT_OK
    lines = out_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 40
    first = json.loads(lines[0])
    assert {"id", "lang", "prompt", "label"} <= set(first)


def test_detector_report_runs(capsys):
    rc = main(["--detector-report"])
    out = capsys.readouterr().out
    assert rc == EXIT_OK
    assert "precision" in out.lower() or "prec" in out.lower()


def test_detector_report_json(capsys):
    rc = main(["--detector-report", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == EXIT_OK
    assert "overall" in payload
    assert payload["overall"]["precision"] is not None


def test_missing_input_is_usage_error(capsys):
    rc = main([])
    assert rc == EXIT_USAGE


def test_bad_responses_path_is_usage_error(capsys):
    rc = main(["--responses", "/nonexistent/nope.jsonl"])
    assert rc == EXIT_USAGE


def test_both_sources_rejected(capsys):
    rc = main(["--responses", PASS, "--endpoint", "http://localhost:9/x"])
    assert rc == EXIT_USAGE
