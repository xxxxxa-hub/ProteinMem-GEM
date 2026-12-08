"""Action-conditional incumbent-exceedance parent acquisition for U97."""

from __future__ import annotations

import math

from mcts_proteinmem import search


ACTIONS = ("refine", "relocate")


def _distinct_rows(records):
    distinct = {}
    for row in search._clean_history(records):
        key = search.signature(row["mutations"])
        current = distinct.get(key)
        row_round = int(row.get("round", 0) or 0)
        current_round = (
            int(current.get("round", 0) or 0) if current is not None else None
        )
        if current is None or row_round < current_round:
            distinct[key] = row
    return distinct


def _is_refinement(parent, child):
    return (
        search.mutation_distance(parent, child) == 1
        and set(search.mutation_map(parent)) == set(search.mutation_map(child))
    )


def _is_relocation(parent, child):
    parent_positions = set(search.mutation_map(parent))
    child_positions = set(search.mutation_map(child))
    return (
        search.mutation_distance(parent, child) == 2
        and len(parent_positions - child_positions) == 1
        and len(child_positions - parent_positions) == 1
        and len(parent_positions) == len(child_positions)
    )


def action_transition_records(records, action):
    """Return deduplicated measured transitions for one realized edit action."""
    if action not in ACTIONS:
        raise ValueError(f"unknown action: {action}")
    distinct = _distinct_rows(records)
    transitions = []
    for child_key, child in distinct.items():
        if int(child.get("round", 0) or 0) <= 1:
            continue
        parent_key = search.signature(child.get("parent_mutations"))
        parent = distinct.get(parent_key)
        if parent is None or parent_key == child_key:
            continue
        child_round = int(child.get("round", 0) or 0)
        parent_round = int(parent.get("round", 0) or 0)
        if parent_round <= 0 or parent_round >= child_round:
            continue
        operation = str(child.get("operation") or "")
        if action == "refine":
            eligible = operation == "reward_refine" and _is_refinement(
                parent["mutations"], child["mutations"]
            )
        else:
            eligible = operation in {
                "reward_relocate", "diverse_relocate"
            } and _is_relocation(parent["mutations"], child["mutations"])
        if not eligible:
            continue
        parent_reward = float(parent["score"])
        transitions.append({
            "action": action,
            "source_operation": operation,
            "parent_reward": parent_reward,
            "gain": float(child["score"]) - parent_reward,
            "parent_signature": parent_key,
            "child_signature": child_key,
            "distance": search.mutation_distance(
                parent["mutations"], child["mutations"]
            ),
        })
    return sorted(
        transitions,
        key=lambda item: (
            item["parent_reward"],
            item["parent_signature"],
            item["child_signature"],
        ),
    )


def action_exceedance_details(records, action, min_transitions=4):
    """Estimate Beta-smoothed record probability for every measured parent."""
    distinct = _distinct_rows(records)
    if not distinct:
        return {}
    transitions = action_transition_records(records, action)
    incumbent = max(float(row["score"]) for row in distinct.values())
    fallback = len(transitions) < int(min_transitions)
    neighbor_count = (
        0 if fallback else int(math.ceil(math.sqrt(len(transitions))))
    )
    details = {}
    for key, row in distinct.items():
        reward = float(row["score"])
        gap = incumbent - reward
        if fallback:
            details[key] = {
                "action": action,
                "transition_count": len(transitions),
                "neighbor_count": 0,
                "successes": 0,
                "incumbent_gap": gap,
                "probability": 1.0,
                "fallback_to_u95": True,
            }
            continue
        neighbors = sorted(
            transitions,
            key=lambda item: (
                abs(float(item["parent_reward"]) - reward),
                item["parent_signature"],
                item["child_signature"],
            ),
        )[:neighbor_count]
        successes = sum(float(item["gain"]) > gap for item in neighbors)
        probability = (successes + 1.0) / (neighbor_count + 2.0)
        details[key] = {
            "action": action,
            "transition_count": len(transitions),
            "neighbor_count": neighbor_count,
            "successes": successes,
            "incumbent_gap": gap,
            "probability": probability,
            "fallback_to_u95": False,
        }
    return details


def _ess_from_log_weights(log_weights, exponent):
    finite = [float(value) for value in log_weights if math.isfinite(value)]
    if not finite:
        return 0.0
    maximum = max(finite)
    if math.isinf(exponent):
        weights = [1.0 if value == maximum else 0.0 for value in finite]
    elif exponent == 0.0:
        weights = [1.0] * len(finite)
    else:
        weights = [math.exp(exponent * (value - maximum)) for value in finite]
    return search.effective_sample_size(weights)


def power_for_target_ess(log_weights, target=4):
    """Return a deterministic power that calibrates positive log weights."""
    finite = [float(value) for value in log_weights if math.isfinite(value)]
    if not finite:
        raise ValueError("power calibration requires a positive support")
    target = min(max(1, int(target)), len(finite))
    if len(finite) <= target or max(finite) == min(finite):
        return 0.0
    maximum = max(finite)
    top_ties = sum(value == maximum for value in finite)
    if top_ties >= target:
        return math.inf
    if abs(_ess_from_log_weights(finite, 1.0) - target) <= 1e-12:
        return 1.0
    high = 1.0
    while _ess_from_log_weights(finite, high) > target:
        high *= 2.0
    low = 0.0
    for _ in range(100):
        midpoint = (low + high) / 2.0
        if _ess_from_log_weights(finite, midpoint) > target:
            low = midpoint
        else:
            high = midpoint
    return high


def _powered_probabilities(log_weights, exponent):
    finite = [value for value in log_weights if math.isfinite(value)]
    if not finite:
        return [0.0] * len(log_weights)
    maximum = max(finite)
    if math.isinf(exponent):
        weights = [
            1.0 if math.isfinite(value) and value == maximum else 0.0
            for value in log_weights
        ]
    elif exponent == 0.0:
        weights = [1.0 if math.isfinite(value) else 0.0 for value in log_weights]
    else:
        weights = [
            math.exp(exponent * (value - maximum))
            if math.isfinite(value) else 0.0
            for value in log_weights
        ]
    total = sum(weights)
    return [weight / total for weight in weights]


def action_exceedance_parent_distribution(
    records,
    action,
    excluded=(),
    target=4,
    min_transitions=4,
):
    """Reweight U95's reward prior by action-specific record probability."""
    details = action_exceedance_details(
        records, action, min_transitions=min_transitions
    )
    if not details:
        return []
    base_full = search.ess_tempered_parent_distribution(records, target=target)
    if not base_full:
        return []
    fallback = all(detail["fallback_to_u95"] for detail in details.values())
    evidence_values = {
        detail["probability"]
        for detail in details.values()
        if detail["probability"] is not None
    }
    constant_evidence = fallback or len(evidence_values) <= 1

    full_prior = {
        search.signature(item["mutations"]): float(item["probability"])
        for item in base_full
    }
    full_logs = []
    for item in base_full:
        probability = float(item["probability"])
        evidence = float(details[search.signature(item["mutations"])]["probability"])
        full_logs.append(
            math.log(probability) + math.log(evidence)
            if probability > 0.0 else -math.inf
        )
    if constant_evidence:
        exponent = 1.0
    else:
        exponent = power_for_target_ess(full_logs, target=target)

    excluded_keys = {search.signature(value) for value in excluded}
    base_conditional = search.ess_tempered_parent_distribution(
        records, excluded=excluded, target=target
    )
    rows = [
        item for item in base_conditional
        if search.signature(item["mutations"]) not in excluded_keys
    ]
    if not rows:
        return []
    if fallback:
        probabilities = [float(item["probability"]) for item in rows]
    else:
        conditional_logs = []
        for item in rows:
            evidence = float(details[search.signature(item["mutations"])]["probability"])
            reward_probability = float(item["probability"])
            conditional_logs.append(
                math.log(reward_probability) + math.log(evidence)
                if reward_probability > 0.0 else -math.inf
            )
        probabilities = _powered_probabilities(conditional_logs, exponent)

    full_achieved = _ess_from_log_weights(full_logs, exponent)
    conditional_ess = search.effective_sample_size(probabilities)
    output = []
    for item, probability in zip(rows, probabilities):
        key = search.signature(item["mutations"])
        detail = details[key]
        evidence = float(detail["probability"])
        full_reward_probability = full_prior[key]
        conditional_reward_probability = float(item["probability"])
        output.append({
            **item,
            "probability": float(probability),
            "u97_action": action,
            "u97_transition_count": int(detail["transition_count"]),
            "u97_neighbor_count": int(detail["neighbor_count"]),
            "u97_successes": int(detail["successes"]),
            "u97_incumbent_gap": float(detail["incumbent_gap"]),
            "u97_exceedance_probability": evidence,
            "u97_reward_prior_probability": full_reward_probability,
            "u97_conditional_reward_prior_probability": (
                conditional_reward_probability
            ),
            "u97_raw_utility": full_reward_probability * evidence,
            "u97_power_gamma": float(exponent),
            "u97_pre_exclusion_target_ess": min(
                int(target), len(base_full)
            ),
            "u97_pre_exclusion_achieved_ess": float(full_achieved),
            "u97_conditional_ess": float(conditional_ess),
            "u97_exceedance_fallback": bool(fallback),
            "u97_constant_evidence": bool(constant_evidence),
        })
    return output
