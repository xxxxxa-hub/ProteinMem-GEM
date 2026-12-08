"""Quality-diversity DPP parent selection for exchangeable proposals."""

from __future__ import annotations

import copy
from itertools import combinations
from typing import Sequence

import numpy as np

from mcts_proteinmem.kernel_acquisition import (
    hamming_distances,
    mutation_codes_to_variant,
)
from mcts_proteinmem.search import parse_mutations, signature


def _unique_records(records: Sequence[dict]) -> list[dict]:
    unique = {}
    for record in records:
        try:
            mutations = parse_mutations(record.get("mutations"))
            reward = float(record["score"])
        except (KeyError, TypeError, ValueError):
            continue
        key = signature(mutations)
        candidate = {**record, "mutations": mutations, "score": reward}
        if key not in unique or reward > unique[key]["score"]:
            unique[key] = candidate
    return sorted(unique.values(), key=lambda row: (-row["score"], signature(row["mutations"])))


def _mean_pairwise_distance(indices: Sequence[int], distances: np.ndarray) -> float:
    pairs = [float(distances[left, right]) for left, right in combinations(indices, 2)]
    return float(np.mean(pairs)) if pairs else 0.0


def select_quality_diversity_parents(records: Sequence[dict], batch_size: int = 4) -> dict:
    rows = _unique_records(records)
    if len(rows) < batch_size:
        raise ValueError(f"DPP requires {batch_size} unique measured parents")
    variants = [mutation_codes_to_variant(row["mutations"]) for row in rows]
    rewards = np.asarray([row["score"] for row in rows], dtype=float)
    reward_scale = float(np.std(rewards))
    if reward_scale < 1e-8:
        reward_scale = 1.0
    standardized = np.clip((rewards - np.max(rewards)) / reward_scale, -20.0, 0.0)
    qualities = np.exp(standardized / 2.0)
    distances = hamming_distances(variants, variants)
    positive = distances[np.triu_indices(len(rows), k=1)]
    positive = positive[positive > 0]
    lengthscale = float(np.median(positive)) if len(positive) else 1.0
    kernel = np.exp(-distances / lengthscale)
    ensemble = qualities[:, None] * kernel * qualities[None, :]

    selected = []
    steps = []
    current_logdet = 0.0
    canonical_order = sorted(range(len(rows)), key=lambda index: signature(rows[index]["mutations"]))
    for step_index in range(1, batch_size + 1):
        best_index = None
        best_logdet = float("-inf")
        for candidate in canonical_order:
            if candidate in selected:
                continue
            subset = selected + [candidate]
            matrix = ensemble[np.ix_(subset, subset)] + np.eye(len(subset)) * 1e-8
            sign, logdet = np.linalg.slogdet(matrix)
            value = float(logdet) if sign > 0 else float("-inf")
            if best_index is None or value > best_logdet + 1e-12:
                best_index = candidate
                best_logdet = value
        if best_index is None:
            raise RuntimeError("DPP greedy selection found no finite parent")
        marginal = best_logdet - current_logdet
        selected.append(best_index)
        steps.append({
            "step": step_index,
            "selected_index": best_index,
            "mutations": list(rows[best_index]["mutations"]),
            "reward": float(rewards[best_index]),
            "quality": float(qualities[best_index]),
            "logdet": best_logdet,
            "marginal_logdet_gain": marginal,
        })
        current_logdet = best_logdet

    top_reward = list(range(batch_size))
    parents = []
    for step, index in zip(steps, selected):
        parents.append({
            **rows[index],
            "dpp_parent_rank": step["step"],
            "dpp_quality": step["quality"],
            "dpp_logdet": step["logdet"],
            "dpp_marginal_gain": step["marginal_logdet_gain"],
        })
    trace = {
        "policy": "quality_diversity_dpp",
        "reward_scale": reward_scale,
        "lengthscale": lengthscale,
        "jitter": 1e-8,
        "eligible_parents": [list(row["mutations"]) for row in rows],
        "eligible_rewards": rewards.tolist(),
        "qualities": qualities.tolist(),
        "greedy_steps": steps,
        "selected_indices": selected,
        "selected_mean_pairwise_distance": _mean_pairwise_distance(selected, distances),
        "top_reward_indices": top_reward,
        "top_reward_mean_pairwise_distance": _mean_pairwise_distance(top_reward, distances),
    }
    return {"parents": parents, "trace": trace}


def build_dpp_parent_slots(base_slots: Sequence[dict], records: Sequence[dict]) -> tuple[list[dict], dict]:
    archive = next(
        (slot for slot in base_slots if slot.get("operation") == "surrogate_recombine"),
        None,
    )
    if archive is None:
        raise ValueError("DPP parent policy requires the archive-surrogate slot")
    result = select_quality_diversity_parents(records, batch_size=4)
    slots = []
    for index, parent in enumerate(result["parents"], 1):
        slots.append({
            "slot_id": f"dpp_parent_{index}",
            "operation": "dpp_edit",
            "policy": "quality_diversity_dpp",
            "policy_parameters": {
                "quality_scale": "within_run_population_sd",
                "quality_exponent": "half_standardized_reward",
                "kernel": "exp_negative_hamming_over_median_positive_distance",
                "jitter": 1e-8,
                "min_parent_distance": 1,
                "max_parent_distance": 2,
            },
            "parent_mutations": parent["mutations"],
            "parent_reward": parent["score"],
            "min_parent_distance": 1,
            "max_parent_distance": 2,
            "require_position_relocation": False,
            "required_changed_aa_class": None,
            "allowed_changed_aas": "",
            "required_new_positions": [],
            "selection_score": parent["dpp_marginal_gain"],
            "dpp_parent_rank": parent["dpp_parent_rank"],
            "dpp_quality": parent["dpp_quality"],
            "dpp_logdet": parent["dpp_logdet"],
            "dpp_marginal_gain": parent["dpp_marginal_gain"],
            "instruction": (
                "make one or two position-level edits to this selected parent; choose the "
                "edit topology, position, and target residue from the shared history and "
                "experiential knowledge, without a slot-specific chemistry or topology role"
            ),
        })
    slots.append(copy.deepcopy(archive))
    return slots, result["trace"]
