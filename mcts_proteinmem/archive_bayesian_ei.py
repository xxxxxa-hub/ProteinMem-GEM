"""Bayesian expected improvement within ProteinMem's observed-code archive pool."""

from __future__ import annotations

import math
import re
from itertools import combinations
from typing import Iterable, Sequence

import numpy as np

from mcts_proteinmem.search import (
    archive_surrogate_candidate,
    fit_additive_surrogate,
    parse_mutations,
    signature,
)


_MUTATION = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def _mutation_key(code: str) -> tuple[int, str, str]:
    match = _MUTATION.fullmatch(str(code).strip())
    if match is None:
        raise ValueError(f"invalid mutation code: {code!r}")
    source, position, target = match.groups()
    return int(position), target, source


def _variant_key(value: str | Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted(parse_mutations(value), key=_mutation_key))


def _feature_matrix(variants, vocabulary):
    index = {code: column for column, code in enumerate(vocabulary)}
    matrix = np.zeros((len(variants), len(vocabulary)), dtype=float)
    for row, variant in enumerate(variants):
        for code in parse_mutations(variant):
            if code not in index:
                raise ValueError(f"candidate contains unobserved mutation code: {code}")
            matrix[row, index[code]] = 1.0
    return matrix


def expected_improvement(mean, std, incumbent):
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)
    improvement = mean - float(incumbent)
    result = np.maximum(improvement, 0.0)
    positive = std > 1e-12
    z = np.zeros_like(mean)
    z[positive] = improvement[positive] / std[positive]
    cdf = np.asarray([
        0.5 * (1.0 + math.erf(float(value) / math.sqrt(2.0))) for value in z
    ])
    pdf = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    result[positive] = improvement[positive] * cdf[positive] + std[positive] * pdf[positive]
    return result


def archive_candidate_pool(
    records: Sequence[dict],
    min_mut: int,
    max_mut: int,
    seen=(),
    pool_size: int = 14,
    ridge: float = 0.01,
):
    """Reproduce U3's candidate pool without changing its point selector."""
    model = fit_additive_surrogate(records, ridge=ridge, min_rows=10)
    if not model:
        return [], {
            "available": False,
            "reason": "fewer_than_ten_scored_rows_or_empty_vocabulary",
            "mutation_pool": [],
        }
    ranked = sorted(model["effects"], key=lambda code: (-model["effects"][code], code))
    mutation_pool, positions = [], set()
    for code in ranked:
        position = _mutation_key(code)[0]
        if position in positions:
            continue
        mutation_pool.append(code)
        positions.add(position)
        if len(mutation_pool) == int(pool_size):
            break
    excluded = set(seen)
    candidates = []
    for count in range(int(min_mut), min(int(max_mut), len(mutation_pool)) + 1):
        for combo in combinations(mutation_pool, count):
            if signature(combo) not in excluded:
                candidates.append(list(combo))
    candidates.sort(key=_variant_key)
    return candidates, {
        "available": bool(candidates),
        "reason": "" if candidates else "empty_unseen_archive_pool",
        "mutation_pool": mutation_pool,
        "ridge": float(ridge),
        "pool_size": int(pool_size),
    }


def posterior_statistics(records: Sequence[dict], candidates: Sequence[Sequence[str]]):
    vocabulary = sorted(
        {code for row in records for code in parse_mutations(row.get("mutations"))},
        key=_mutation_key,
    )
    if not records or not vocabulary or not candidates:
        raise ValueError("posterior requires history, observed mutation codes, and candidates")
    training = _feature_matrix([row["mutations"] for row in records], vocabulary)
    candidate_features = _feature_matrix(candidates, vocabulary)
    rewards = np.asarray([float(row["score"]) for row in records], dtype=float)
    reward_mean = float(np.mean(rewards))
    reward_scale = float(np.std(rewards))
    if reward_scale < 1e-8:
        reward_scale = 1.0
    targets = (rewards - reward_mean) / reward_scale
    precision = np.eye(len(vocabulary), dtype=float) + training.T @ training
    covariance = np.linalg.solve(precision, np.eye(len(vocabulary), dtype=float))
    theta_mean = covariance @ training.T @ targets
    means = candidate_features @ theta_mean
    variances = np.maximum(
        np.einsum("ij,jk,ik->i", candidate_features, covariance, candidate_features),
        0.0,
    )
    return {
        "vocabulary": vocabulary,
        "training_features": training,
        "candidate_features": candidate_features,
        "reward_mean": reward_mean,
        "reward_scale": reward_scale,
        "incumbent": float(np.max(targets)),
        "posterior_mean": means,
        "posterior_std": np.sqrt(variances),
    }


def select_archive_bayesian_ei(
    records: Sequence[dict],
    min_mut: int,
    max_mut: int,
    seen=(),
    pool_size: int = 14,
    ridge: float = 0.01,
):
    candidates, pool_metadata = archive_candidate_pool(
        records, min_mut, max_mut, seen, pool_size=pool_size, ridge=ridge
    )
    if not candidates:
        return None, {
            **pool_metadata,
            "policy": "archive_bayesian_expected_improvement",
            "fallback": "u3_archive_slot",
            "candidates": [],
        }
    stats = posterior_statistics(records, candidates)
    eis = expected_improvement(
        stats["posterior_mean"], stats["posterior_std"], stats["incumbent"]
    )
    selected_index = min(
        range(len(candidates)),
        key=lambda index: (-float(eis[index]), _variant_key(candidates[index])),
    )
    ridge_choice = archive_surrogate_candidate(
        records, min_mut, max_mut, seen, pool_size=pool_size, ridge=ridge
    )
    candidate_trace = []
    for index, candidate in enumerate(candidates):
        candidate_trace.append({
            "mutations": candidate,
            "posterior_mean": float(stats["posterior_mean"][index]),
            "posterior_std": float(stats["posterior_std"][index]),
            "expected_improvement": float(eis[index]),
            "selected": index == selected_index,
        })
    selected = candidates[selected_index]
    return selected, {
        **pool_metadata,
        "policy": "archive_bayesian_expected_improvement",
        "fallback": None,
        "training_size": len(records),
        "vocabulary": stats["vocabulary"],
        "reward_mean": stats["reward_mean"],
        "reward_scale": stats["reward_scale"],
        "prior_scale": 1.0,
        "likelihood_scale": 1.0,
        "incumbent": stats["incumbent"],
        "tie_break": "canonical_mutation_signature",
        "selected_signature": list(_variant_key(selected)),
        "u3_ridge_signature": list(_variant_key(ridge_choice)) if ridge_choice else None,
        "candidates": candidate_trace,
    }
