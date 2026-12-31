"""Run the whole project, from raw exports to figures, with one command.

Each step is a module of this package, run as `python -m src.<module>` in its own
process, in the order below. The pipeline stops at the first step that fails:
a failed check (any `validate*` step) means the data is not fit for the steps
after it, so nothing downstream is computed from it.

Usage:
    python -m src.run_all                 # everything
    python -m src.run_all --from analysis # resume from a step
    python -m src.run_all --skip robustness --notebooks
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

from src.paths import ROOT

STEPS = [
    ("chatgpt_parse", "parse the ChatGPT export into a message table"),
    ("validate_chatgpt", "check the message table"),
    ("chatgpt_features", "sessions and daily ChatGPT features"),
    ("difficulty", "difficulty signals per message and day"),
    ("load_index", "daily cognitive load index and variants"),
    ("tiktok_parse", "daily TikTok logins and videos (time zone check)"),
    ("validate_tiktok", "check that logins track watching"),
    ("health_parse", "steps and headphone audio from Apple Health"),
    ("starbucks_parse", "daily coffee"),
    ("spotify_parse", "Spotify plays and daily listening"),
    ("validate_spotify", "check Spotify against Health headphone time"),
    ("chatgpt_music", "music during ChatGPT sessions"),
    ("build_daily", "merge all sources into one daily table"),
    ("validate", "check the daily table"),
    ("analysis", "correlations, controls, timing, stability, effect sizes"),
    ("robustness", "specification curve (192 specifications)"),
    ("ml", "busy-day prediction and feature importance"),
    ("day_types", "cluster days into types"),
    ("figures", "draw every figure"),
]
NOTEBOOKS = ["01_index.ipynb", "02_eda.ipynb", "04_ml.ipynb"]


def run_step(module: str) -> float:
    """Run one step; return its duration in seconds, or raise on failure."""
    start = time.perf_counter()
    subprocess.run([sys.executable, "-m", f"src.{module}"], cwd=ROOT, check=True)
    return time.perf_counter() - start


def run_notebooks() -> None:
    for name in NOTEBOOKS:
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                        "--inplace", name], cwd=ROOT / "notebooks", check=True)


def select(steps: list[tuple[str, str]], start: str | None, skip: list[str]) -> list[tuple[str, str]]:
    names = [m for m, _ in steps]
    for name in [start, *skip]:
        if name is not None and name not in names:
            raise SystemExit(f"Unknown step {name!r}. Steps: {', '.join(names)}")
    chosen = steps[names.index(start):] if start else steps
    return [(m, d) for m, d in chosen if m not in skip]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="start", help="first step to run")
    parser.add_argument("--skip", nargs="*", default=[], help="steps to leave out")
    parser.add_argument("--notebooks", action="store_true", help="also re-execute the notebooks")
    args = parser.parse_args(argv)

    steps = select(STEPS, args.start, args.skip)
    total = 0.0
    for k, (module, description) in enumerate(steps, start=1):
        print(f"\n[{k}/{len(steps)}] {module}: {description}", flush=True)
        try:
            seconds = run_step(module)
        except subprocess.CalledProcessError:
            sys.exit(f"\nStopped: step '{module}' failed. Fix it, then resume with --from {module}")
        total += seconds
        print(f"    done in {seconds:.0f} s", flush=True)
    if args.notebooks:
        print("\nRe-executing notebooks", flush=True)
        run_notebooks()
    print(f"\nAll {len(steps)} steps finished in {total / 60:.1f} min")


if __name__ == "__main__":
    main()
