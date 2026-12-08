"""Recompute the paper's archived scores with the released reward ensembles."""

import csv
from pathlib import Path

import numpy as np
import torch

from reward_model import batch_encode, load_reward_mlp

ROOT = Path(__file__).resolve().parents[1]
ENSEMBLE_SIZES = {"gfp": 10, "ube4b": 10, "gb1": 3, "bgl3": 10}


@torch.inference_mode()
def main():
    for protein, expected_size in ENSEMBLE_SIZES.items():
        folder = ROOT / "reward_models" / f"{protein}_reward_models"
        checkpoints = sorted(folder.glob("*.ckpt"))
        if len(checkpoints) != expected_size:
            raise ValueError(f"Expected {expected_size} checkpoints in {folder}")
        rows = []
        for rep in range(1, 6):
            with (ROOT / "results" / protein / f"rep{rep}.csv").open() as stream:
                run = list(csv.DictReader(stream))
            if len(run) != 100:
                raise ValueError(f"{protein} replicate {rep} has {len(run)} evaluations")
            rows.extend(run)
        sequences = [row["aa_seq"] for row in rows]
        encoded = batch_encode(sequences)
        predictions = []
        for checkpoint in checkpoints:
            model = load_reward_mlp(str(checkpoint), len(sequences[0]))
            predictions.append(model(encoded).flatten().numpy())
        scores = np.mean(predictions, axis=0)
        expected = np.array([float(row["score"]) for row in rows])
        np.testing.assert_allclose(scores, expected, atol=1e-5, rtol=0)
        print(f"{protein}: {len(rows)} scores, max error {max(abs(scores - expected)):.3g}")


if __name__ == "__main__":
    main()
