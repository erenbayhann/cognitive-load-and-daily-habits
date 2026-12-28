"""Unit tests for the specification curve helpers, on hand-made data only."""
from itertools import product

import numpy as np
import pandas as pd

from src import difficulty
from src.analysis import SPECS
from src.robustness import DAY_STARTS, INDEXES, MAIN, SESSION_GAPS, plot
from tests.test_chatgpt import messages


def test_main_choices_are_part_of_the_grid():
    assert MAIN["day_start"] in DAY_STARTS and MAIN["session_gap"] in SESSION_GAPS
    assert MAIN["index"] in INDEXES and MAIN["controls"] in SPECS


def test_precomputed_signals_give_the_same_difficulty():
    m = messages(("2026-01-01 10:00", "user"), ("2026-01-01 10:01", "assistant"),
                 ("2026-01-01 10:03", "user"))
    m["text"] = ["TypeError in my code", "", "bu matrisin özdeğerleri"]
    m["n_code_blocks"] = 0
    user = m[m.role == "user"]
    signals = difficulty.message_signals(user.text, user.n_code_blocks)
    with_signals = difficulty.daily_difficulty(m, signals=signals)
    without = difficulty.daily_difficulty(m)
    pd.testing.assert_frame_equal(with_signals, without)


def test_plot_draws_a_grid_of_specifications(tmp_path):
    rows = [{"day_start": d, "session_gap": g, "index": i, "controls": c, "rho": 0.2 + 0.001 * k,
             "ci_low": 0.1, "ci_high": 0.3}
            for k, (d, g, i, c) in enumerate(product(DAY_STARTS, SESSION_GAPS, INDEXES, SPECS))]
    spec = pd.DataFrame(rows)
    spec["main"] = np.arange(len(spec)) == 5
    path = tmp_path / "spec.png"
    plot(spec, path=path)
    assert path.stat().st_size > 0
