"""Direct-feedback EXP3 allocation over proposal mechanisms."""

from __future__ import annotations

import copy
import re
from typing import Sequence

import numpy as np


DEFAULT_ARMS = (
    "exploit_best", "exploit_top2", "counterfactual", "frontier_ucb",
)
_EXP3_SLOT = re.compile(r"^(.+)__exp3_draw(\d+)$")


def normalized_rank_rewards(scores: Sequence[float]) -> np.ndarray:
    """Map scores to average tie-aware ranks in [0, 1]."""
    values = np.asarray(scores, dtype=float)
    if len(values) < 2:
        raise ValueError("at least two scores are required")
    ranks = np.empty(len(values), dtype=float)
    order = np.argsort(values, kind="mergesort")
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return ranks / (len(values) - 1)


def exp3_probabilities(log_weights: Sequence[float], gamma: float = 0.2) -> np.ndarray:
    weights = np.asarray(log_weights, dtype=float)
    centered = weights - np.max(weights)
    softmax = np.exp(centered)
    softmax /= softmax.sum()
    return (1.0 - gamma) * softmax + gamma / len(weights)


def update_exp3_log_weights(
    log_weights: Sequence[float], arm_indices: Sequence[int],
    rewards: Sequence[float], probabilities: Sequence[float], eta: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    weights = np.asarray(log_weights, dtype=float).copy()
    probabilities = np.asarray(probabilities, dtype=float)
    rewards = np.asarray(rewards, dtype=float)
    if len(arm_indices) != len(rewards):
        raise ValueError("each sampled arm requires one reward")
    increments = np.zeros_like(weights)
    batch_size = len(arm_indices)
    for arm_index, reward in zip(arm_indices, rewards):
        increments[arm_index] += eta * reward / (batch_size * probabilities[arm_index])
    weights += increments
    weights -= np.max(weights)
    return weights, increments


def sample_exp3_arms(
    log_weights: Sequence[float], arms: Sequence[str] = DEFAULT_ARMS,
    rep: int = 1, round_id: int = 2, gamma: float = 0.2,
) -> tuple[list[str], np.ndarray, int]:
    probabilities = exp3_probabilities(log_weights, gamma=gamma)
    seed = int(rep) * 100000 + int(round_id) * 100 + 24
    indices = np.random.default_rng(seed).choice(
        len(arms), size=4, replace=True, p=probabilities
    )
    return [arms[int(index)] for index in indices], probabilities, seed


def _parse_exp3_rows(records: Sequence[dict], round_id: int) -> list[tuple[int, str, float]]:
    rows = []
    for record in records:
        if int(record.get("round", 0)) != round_id:
            continue
        match = _EXP3_SLOT.fullmatch(str(record.get("search_slot", "")))
        if match is not None:
            rows.append((int(match.group(2)), match.group(1), float(record["score"])))
    return sorted(rows)


def replay_exp3_history(
    records: Sequence[dict], rep: int, arms: Sequence[str] = DEFAULT_ARMS,
    gamma: float = 0.2, eta: float = 0.05,
) -> dict:
    log_weights = np.zeros(len(arms), dtype=float)
    replayed_rounds = []
    max_round = max((int(record.get("round", 0)) for record in records), default=1)
    arm_to_index = {arm: index for index, arm in enumerate(arms)}
    for round_id in range(2, max_round + 1):
        sampled, probabilities, seed = sample_exp3_arms(
            log_weights, arms, rep=rep, round_id=round_id, gamma=gamma
        )
        rows = _parse_exp3_rows(records, round_id)
        if len(rows) != 4:
            raise ValueError(f"round {round_id} has {len(rows)} EXP3 rows, expected 4")
        actual = [arm for _, arm, _ in rows]
        if actual != sampled:
            raise ValueError(
                f"round {round_id} EXP3 draws do not replay: {actual!r} != {sampled!r}"
            )
        rewards = normalized_rank_rewards([score for _, _, score in rows])
        pre_update = log_weights.copy()
        arm_indices = [arm_to_index[arm] for arm in sampled]
        log_weights, increments = update_exp3_log_weights(
            log_weights, arm_indices, rewards, probabilities, eta=eta
        )
        replayed_rounds.append({
            "round": round_id,
            "sample_seed": seed,
            "sampled_arms": sampled,
            "probabilities": probabilities.tolist(),
            "rank_rewards": rewards.tolist(),
            "pre_update_log_weights": pre_update.tolist(),
            "increments": increments.tolist(),
            "post_update_log_weights": log_weights.tolist(),
        })
    return {"log_weights": log_weights, "rounds": replayed_rounds}


def allocate_exp3_slots(
    base_slots: Sequence[dict], records: Sequence[dict], rep: int, round_id: int,
    arms: Sequence[str] = DEFAULT_ARMS, gamma: float = 0.2, eta: float = 0.05,
) -> tuple[list[dict], dict]:
    by_id = {slot["slot_id"]: slot for slot in base_slots}
    missing = [arm for arm in arms if arm not in by_id]
    if missing or "archive_surrogate" not in by_id:
        raise ValueError(f"EXP3 requires U3 slots; missing {missing!r}")
    replay = replay_exp3_history(records, rep=rep, arms=arms, gamma=gamma, eta=eta)
    log_weights = replay["log_weights"]
    sampled, probabilities, seed = sample_exp3_arms(
        log_weights, arms, rep=rep, round_id=round_id, gamma=gamma
    )
    arm_to_index = {arm: index for index, arm in enumerate(arms)}
    allocated = []
    for draw_index, arm in enumerate(sampled, 1):
        slot = copy.deepcopy(by_id[arm])
        slot.update({
            "slot_id": f"{arm}__exp3_draw{draw_index}",
            "option_group": arm,
            "option_index": draw_index,
            "exp3_arm": arm,
            "exp3_draw_index": draw_index,
            "exp3_probability": float(probabilities[arm_to_index[arm]]),
            "base_policy": slot.get("policy", ""),
            "policy": "exp3_mechanism_allocation",
            "policy_parameters": {"gamma": gamma, "eta": eta, "batch_size": 4},
        })
        allocated.append(slot)
    allocated.append(copy.deepcopy(by_id["archive_surrogate"]))
    trace = {
        "policy": "exp3_mechanism_allocation",
        "arms": list(arms),
        "gamma": gamma,
        "eta": eta,
        "pre_update_log_weights": log_weights.tolist(),
        "probabilities": probabilities.tolist(),
        "sample_seed": seed,
        "sampled_arms": sampled,
        "completed_update_rounds": len(replay["rounds"]),
    }
    return allocated, trace
