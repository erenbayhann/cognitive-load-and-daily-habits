"""Unit tests for the one-command pipeline (no step is actually run)."""
import importlib

import pytest

from src.run_all import STEPS, select


def test_every_step_is_a_module_with_main():
    for module, _ in STEPS:
        assert callable(getattr(importlib.import_module(f"src.{module}"), "main"))


def test_checks_come_right_after_what_they_check():
    names = [m for m, _ in STEPS]
    for check, built_by in [("validate_chatgpt", "chatgpt_parse"), ("validate_tiktok", "tiktok_parse"),
                            ("validate_spotify", "spotify_parse"), ("validate", "build_daily")]:
        assert names.index(built_by) < names.index(check)
    assert names.index("validate") < names.index("analysis") < names.index("figures")


def test_select_resume_and_skip():
    names = [m for m, _ in select(STEPS, "analysis", ["robustness"])]
    assert names[0] == "analysis" and "robustness" not in names and names[-1] == "figures"
    with pytest.raises(SystemExit):
        select(STEPS, "no_such_step", [])
