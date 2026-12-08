"""Frozen mutation-local ESM2 novelty for the U96 diverse-parent ablation."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from mcts_proteinmem import search


CHECKPOINT = "esm2_t6_8M_UR50D"
CHECKPOINT_SHA256 = (
    "46f002a9870c9bdecd0ea887acb1f9a38a6b561e8f8bf8a6990b679b9d31b928"
)
LAYER = 6
_EMBEDDERS = {}


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _apply_mutations(wt, mutations):
    sequence = list(wt)
    for position, (old, new) in search.mutation_map(mutations).items():
        if sequence[position - 1] != old:
            raise ValueError(f"WT mismatch at {position}: {old}")
        sequence[position - 1] = new
    return "".join(sequence)


def _unit(vector):
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector


def mutation_union_cosine_distance(
    left_tokens,
    right_tokens,
    left_mutated,
    right_mutated,
):
    union = sorted(set(left_mutated) | set(right_mutated))
    if not union:
        return 0.0
    offsets = np.asarray(union, dtype=int) - 1
    left = _unit(np.asarray(left_tokens)[offsets].mean(axis=0))
    right = _unit(np.asarray(right_tokens)[offsets].mean(axis=0))
    return float(1.0 - np.clip(np.dot(left, right), -1.0, 1.0))


class MutationLocalESM2:
    """Lazily loaded frozen ESM2 with per-run measured-sequence caching."""

    checkpoint = CHECKPOINT

    def __init__(self, wt):
        import esm
        import torch

        checkpoint_path = (
            Path.home() / ".cache/torch/hub/checkpoints/esm2_t6_8M_UR50D.pt"
        )
        if not checkpoint_path.is_file():
            raise RuntimeError(f"missing locked checkpoint: {checkpoint_path}")
        observed = _sha256(checkpoint_path)
        if observed != CHECKPOINT_SHA256:
            raise RuntimeError(
                f"locked checkpoint hash mismatch: {observed}"
            )
        model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
        self.wt = wt
        self.model = model.eval().cpu()
        self.converter = alphabet.get_batch_converter()
        self.torch = torch
        self.cache = {}

    def tokens(self, mutations):
        key = search.signature(mutations)
        if key not in self.cache:
            sequence = _apply_mutations(self.wt, mutations)
            _, _, tokens = self.converter([(",".join(key), sequence)])
            with self.torch.inference_mode():
                representation = self.model(
                    tokens, repr_layers=[LAYER], return_contacts=False
                )["representations"][LAYER][0, 1 : len(sequence) + 1]
            array = representation.float().cpu().numpy().astype(
                np.float32, copy=False
            )
            if not np.isfinite(array).all():
                raise RuntimeError("non-finite locked ESM2 representation")
            self.cache[key] = array
        return self.cache[key]

    def distance(self, first, second):
        return mutation_union_cosine_distance(
            self.tokens(first),
            self.tokens(second),
            search.mutation_map(first),
            search.mutation_map(second),
        )


def runtime_embedder(wt):
    if wt not in _EMBEDDERS:
        _EMBEDDERS[wt] = MutationLocalESM2(wt)
    return _EMBEDDERS[wt]


def reward_coverage_esm_frontier(records, wt, selected=(), embedder=None):
    """Reward/lineage/local-ESM Pareto frontier over measured parents."""
    rows = search._clean_history(records)
    selected_signatures = {
        search.signature(item.get("mutations") if isinstance(item, dict) else item)
        for item in selected
    }
    candidates = [
        row for row in rows
        if search.signature(row["mutations"]) not in selected_signatures
    ]
    if not candidates:
        return [], []
    references = [rows[0]] + [
        item if isinstance(item, dict) else {"mutations": item}
        for item in selected
    ]
    embedder = embedder or runtime_embedder(wt)
    counts = search.lineage_descendant_counts(rows)
    trace = []
    for row in candidates:
        key = search.signature(row["mutations"])
        trace.append({
            "mutations": row["mutations"],
            "score": float(row["score"]),
            "descendants": counts.get(key, 0),
            "esm_novelty": min(
                embedder.distance(row["mutations"], ref["mutations"])
                for ref in references
            ),
        })
    frontier_signatures = set()
    for item in trace:
        dominated = any(
            other["score"] >= item["score"]
            and other["descendants"] <= item["descendants"]
            and other["esm_novelty"] >= item["esm_novelty"]
            and (
                other["score"] > item["score"]
                or other["descendants"] < item["descendants"]
                or other["esm_novelty"] > item["esm_novelty"]
            )
            for other in trace if other is not item
        )
        if not dominated:
            frontier_signatures.add(search.signature(item["mutations"]))
    return [
        row for row in candidates
        if search.signature(row["mutations"]) in frontier_signatures
    ], trace


def pareto_reward_esm_parent_distribution(
    records,
    wt,
    selected=(),
    target=4,
    embedder=None,
):
    frontier, _ = reward_coverage_esm_frontier(
        records, wt, selected=selected, embedder=embedder
    )
    if not frontier:
        return []
    distribution = search.ess_tempered_parent_distribution(
        frontier, target=target
    )
    frontier_size = len({
        search.signature(row["mutations"]) for row in frontier
    })
    return [{
        **row,
        "esm_pareto_frontier_size": frontier_size,
        "esm_pareto_target_ess": min(int(target), frontier_size),
        "esm_checkpoint": CHECKPOINT,
    } for row in distribution]
