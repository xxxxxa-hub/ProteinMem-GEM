#!/usr/bin/env python3
"""Self-contained verification of the shipped ProteinMem results.

Recomputes every reported endpoint from `results/<protein>/rep<N>.csv` alone and
checks it against the frozen `analysis/rep_endpoints.csv`. Also re-checks the
budget contract (20 rounds x 5 designs, 100 unique variants, finite rewards) and
the ProteinMem flag settings recorded in each `run_config_rep<N>.json`.

No API keys, no GPU, no network. Runs in a few seconds:

    python analysis/verify_endpoints.py

Exit status is 0 when everything matches and 1 otherwise.

"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FROZEN = Path(__file__).resolve().parent / "rep_endpoints.csv"

PROTEINS = ("gb1", "ube4b", "bgl3", "gfp")
REPS = range(1, 6)
TOLERANCE = 1e-6

# Frozen ProteinMem configuration; see README for what each flag does.
REQUIRED_FLAGS = (
    "all_gpt56_luna",
    "balanced_portfolio",
    "archive_surrogate",
    "unified_parent_acquisition",
    "task_calibrated_stratified",
    "continuous_stagnation_tempering",
    "protected_core_residual_tempering",
    "prior_anchor_warmup",
    "reward_aware_advisory",
    "ek_edit_patch",
    "deterministic_debate_summaries",
    "skip_advisory_judge",
)
REQUIRED_NUMERIC = {
    "stagnation_ess_min": 1.0,
    "stagnation_ess_max": 2.5,
    "stagnation_ess_scale": 3.0,
    "task_diverse_visit_weight": 0.35,
    "task_diverse_position_weight": 0.20,
}
RELOCATION_SHARE = {
    "gb1": 1 / 3, "bgl3": 1 / 3, "gfp": 1 / 3, "ube4b": 2 / 3,
}


def signature(mutations: str) -> tuple:
    """Order-independent identity of a mutation set."""
    return tuple(sorted(token.strip() for token in str(mutations).split(",") if token.strip()))


def check_run(protein: str, rep: int, problems: list) -> float | None:
    prefix = f"{protein}/rep{rep}"
    csv_path = RESULTS / protein / f"rep{rep}.csv"
    cfg_path = RESULTS / protein / f"run_config_rep{rep}.json"

    for path in (csv_path, cfg_path):
        if not path.is_file():
            problems.append(f"{prefix}: missing {path.relative_to(ROOT)}")
            return None

    frame = pd.read_csv(csv_path)
    if len(frame) != 100:
        problems.append(f"{prefix}: {len(frame)} measurements, expected 100")
    if frame["round"].value_counts().to_dict() != {r: 5 for r in range(1, 21)}:
        problems.append(f"{prefix}: not exactly 20 rounds x 5 designs")
    if frame["mutations"].map(signature).nunique() != len(frame):
        problems.append(f"{prefix}: duplicate measured variants")
    if not frame["score"].map(math.isfinite).all():
        problems.append(f"{prefix}: non-finite reward present")

    config = json.loads(cfg_path.read_text())
    cli = config.get("cli_args", {})
    if config.get("n_rounds") != 20 or config.get("n_designs_per_round") != 5:
        problems.append(f"{prefix}: budget is not 20 x 5")
    if set(config.get("models", {}).values()) != {"gpt-5.6-luna"}:
        problems.append(f"{prefix}: unexpected model set")
    for flag in REQUIRED_FLAGS:
        if cli.get(flag) is not True:
            problems.append(f"{prefix}: flag {flag} is not set")
    for key, expected in REQUIRED_NUMERIC.items():
        if not math.isclose(float(cli.get(key, float("nan"))), expected, abs_tol=1e-9):
            problems.append(f"{prefix}: {key}={cli.get(key)}, expected {expected}")
    if not math.isclose(
        float(cli.get("task_relocation_share", float("nan"))),
        RELOCATION_SHARE[protein], abs_tol=1e-9,
    ):
        problems.append(f"{prefix}: task_relocation_share mismatch")

    return float(frame["score"].max())


def main() -> int:
    problems: list[str] = []
    endpoints: dict[tuple[str, int], float] = {}

    for protein in PROTEINS:
        for rep in REPS:
            value = check_run(protein, rep, problems)
            if value is not None:
                endpoints[(protein, rep)] = value

    frozen = pd.read_csv(FROZEN)
    frozen_map = {
        (row.protein, int(row.rep)): float(row.endpoint)
        for row in frozen.itertuples()
    }

    print("| protein | rep1 | rep2 | rep3 | rep4 | rep5 | mean +/- SD |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for protein in PROTEINS:
        values = [endpoints.get((protein, rep)) for rep in REPS]
        if any(value is None for value in values):
            print(f"| {protein} | (incomplete) |")
            continue
        cells = " | ".join(f"{value:.6f}" for value in values)
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=1))
        print(f"| {protein} | {cells} | {mean:.6f} +/- {sd:.6f} |")
        for rep, value in zip(REPS, values):
            expected = frozen_map.get((protein, rep))
            if expected is None:
                problems.append(f"{protein}/rep{rep}: absent from rep_endpoints.csv")
            elif abs(value - expected) > TOLERANCE:
                problems.append(
                    f"{protein}/rep{rep}: recomputed {value:.6f} != frozen {expected:.6f}"
                )

    print()
    if problems:
        print(f"FAILED with {len(problems)} problem(s):")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    print(f"OK: {len(endpoints)}/20 runs verified; every endpoint matches "
          f"analysis/rep_endpoints.csv within {TOLERANCE:g}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
