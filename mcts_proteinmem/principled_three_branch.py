"""Dynamic three-branch proposal policy used by the U87 experiment."""

from __future__ import annotations

import hashlib
import math
import random
import warnings
from collections import defaultdict


STRATEGIES = (
    "reward_refine",
    "reward_relocate",
    "diverse_relocate",
)
DECAY = math.exp(math.log(0.5) / 6.0)
U97_ACTION_DIAGNOSTICS = (
    "u97_action",
    "u97_transition_count",
    "u97_neighbor_count",
    "u97_successes",
    "u97_incumbent_gap",
    "u97_exceedance_probability",
    "u97_reward_prior_probability",
    "u97_conditional_reward_prior_probability",
    "u97_raw_utility",
    "u97_power_gamma",
    "u97_pre_exclusion_target_ess",
    "u97_pre_exclusion_achieved_ess",
    "u97_conditional_ess",
    "u97_exceedance_fallback",
    "u97_constant_evidence",
)


def proposer_visible_slot(slot):
    """Project a search slot to biological instructions visible to the LLM."""
    return {
        key: value for key, value in slot.items()
        if key not in {
            "reserved_fallback_mutations", "forbidden_reserved_mutations",
        }
        and not key.startswith((
            "u97_", "u99_", "u100_", "u101_", "u102_", "u103_",
            "u106_",
        ))
    }


def cumulative_deficit_allocations(weights, capacities):
    """Allocate integer tokens while keeping cumulative weighted deficits bounded."""
    names = list(weights)
    if not names or any(float(weights[name]) <= 0 for name in names):
        raise ValueError("allocation weights must be positive")
    total_weight = sum(float(weights[name]) for name in names)
    anchor = max(names, key=lambda name: (float(weights[name]), -names.index(name)))
    allocated = {name: 0 for name in names}
    rows = []
    cumulative_capacity = 0
    for capacity in capacities:
        capacity = int(capacity)
        if capacity < 0:
            raise ValueError("allocation capacities must be nonnegative")
        cumulative_capacity += capacity
        target = {
            name: int(math.floor(
                cumulative_capacity * float(weights[name]) / total_weight
            ))
            for name in names if name != anchor
        }
        target[anchor] = cumulative_capacity - sum(target.values())
        rows.append({name: target[name] - allocated[name] for name in names})
        allocated = target
    return rows


def annealed_core_bridge_counts(batch_size, adaptive_round):
    """Return the U101 F/R/D/A multiset for one adaptive round."""
    batch_size = int(batch_size)
    adaptive_round = int(adaptive_round)
    if batch_size < 2 or adaptive_round < 1:
        raise ValueError("U101 requires a positive adaptive round and batch size >= 2")
    archive_count = max(1, round(0.2 * batch_size))
    active_capacity = batch_size - archive_count
    phase_start = 1 if adaptive_round <= 6 else 7
    weights = {"F": 1, "R": 2, "D": 1} if adaptive_round <= 6 else {
        "F": 2, "R": 1, "D": 1,
    }
    active = cumulative_deficit_allocations(
        weights, [active_capacity] * (adaptive_round - phase_start + 1)
    )[-1]
    return {**active, "A": archive_count}


def core_bridge_component(action_ordinal):
    """Apply the preregistered b(j)=floor(.2*j) bridge schedule."""
    ordinal = int(action_ordinal)
    if ordinal < 1:
        raise ValueError("R action ordinal must be positive")
    return (
        "bridge"
        if math.floor(0.2 * ordinal) > math.floor(0.2 * (ordinal - 1))
        else "elite"
    )


def annealed_elite_parent_distribution(records):
    """Return the ESS-four reward distribution over distinct measured parents."""
    from mcts_proteinmem import search

    distribution = search.ess_tempered_parent_distribution(records, target=4)
    achieved = search.effective_sample_size([
        row["probability"] for row in distribution
    ])
    return [
        {
            **row,
            "u101_elite_target_ess": min(4, len(distribution)),
            "u101_parent_ess": achieved,
        }
        for row in distribution
    ]


def _eligible_transition_rows(records):
    """Return measured non-fallback parent-to-child links from supplied history."""
    from mcts_proteinmem import search

    rows = search._clean_history(records)
    reward_by_signature = {}
    for row in rows:
        reward_by_signature.setdefault(
            search.signature(row["mutations"]), float(row["score"])
        )
    transitions = []
    for row in rows:
        parent_signature = search.signature(row.get("parent_mutations"))
        if not parent_signature or parent_signature not in reward_by_signature:
            continue
        source = str(row.get("proposal_source", "")).lower()
        if source and any(
            marker in source for marker in ("fallback", "archive", "surrogate")
        ):
            continue
        parent_reward = reward_by_signature[parent_signature]
        transitions.append({
            "parent_signature": parent_signature,
            "child_signature": search.signature(row["mutations"]),
            "parent_reward": parent_reward,
            "gain": float(row["score"]) - parent_reward,
        })
    return transitions


def core_bridge_parent_distribution(records, elite_distribution):
    """Restrict qE to parents with maximal local incumbent-exceedance evidence."""
    from mcts_proteinmem import search

    elite = [dict(row) for row in elite_distribution]
    transitions = _eligible_transition_rows(records)
    if len(transitions) < 4:
        return [
            {
                **row,
                "u101_bridge_transition_count": len(transitions),
                "u101_bridge_neighbor_count": 0,
                "u101_bridge_score": None,
                "u101_bridge_fallback": True,
            }
            for row in elite
        ]
    incumbent = max(float(row["score"]) for row in elite)
    neighbor_count = int(math.ceil(math.sqrt(len(transitions))))
    scored = []
    for row in elite:
        reward = float(row["score"])
        neighbors = sorted(
            transitions,
            key=lambda item: (
                abs(item["parent_reward"] - reward),
                item["parent_signature"],
                item["child_signature"],
            ),
        )[:neighbor_count]
        gap = incumbent - reward
        successes = sum(item["gain"] > gap for item in neighbors)
        bridge_score = (1 + successes) / (neighbor_count + 2)
        scored.append({
            **row,
            "u101_incumbent_gap": gap,
            "u101_bridge_transition_count": len(transitions),
            "u101_bridge_neighbor_count": len(neighbors),
            "u101_bridge_score": bridge_score,
            "u101_bridge_fallback": False,
        })
    maximum = max(row["u101_bridge_score"] for row in scored)
    total = sum(
        float(row["probability"])
        for row in scored if row["u101_bridge_score"] == maximum
    )
    maximizer_count = sum(
        row["u101_bridge_score"] == maximum for row in scored
    )
    return [
        {
            **row,
            "probability": (
                (float(row["probability"]) / total
                 if total > 0 else 1.0 / maximizer_count)
                if row["u101_bridge_score"] == maximum else 0.0
            ),
        }
        for row in scored
    ]


def _restricted_distribution(distribution, excluded):
    from mcts_proteinmem import search

    excluded = {search.signature(value) for value in excluded}
    rows = [
        dict(row) for row in distribution
        if search.signature(row["mutations"]) not in excluded
    ]
    total = sum(float(row["probability"]) for row in rows)
    if total <= 0:
        return []
    return [{**row, "probability": float(row["probability"]) / total} for row in rows]


def build_annealed_core_bridge_slots(
    records,
    wt,
    min_mutations,
    max_mutations,
    protected=(),
    replicate=0,
    next_round=2,
    batch_size=5,
):
    """Build the four U101 active slots; the frozen archive slot stays in search.py."""
    from mcts_proteinmem import search

    rows = [
        row for row in search._clean_history(records)
        if int(row.get("round", 0) or 0) < int(next_round)
    ]
    if not rows:
        return []
    adaptive_round = int(next_round) - 1
    counts = annealed_core_bridge_counts(batch_size, adaptive_round)
    actions = [
        action for action in ("F", "R", "D") for _ in range(counts[action])
    ]
    seed = _stable_seed(wt, replicate, next_round) ^ 0x101
    elite = annealed_elite_parent_distribution(rows)
    prior_ordinals = {
        action: sum(row.get("u101_action") == action for row in rows)
        for action in ("F", "R", "D")
    }
    selected_by_action = defaultdict(list)
    reward_parents = []
    draws = []
    rng = random.Random(seed + 1)
    for action in actions:
        ordinal = prior_ordinals[action] + len(selected_by_action[action]) + 1
        component = "elite"
        if action == "D":
            excluded = {search.signature(row["mutations"]) for row in reward_parents}
            parent = search.select_acquisition_parent(
                rows,
                reward_weight=1.0,
                visit_weight=0.10,
                position_weight=0.05,
                selected_roots=reward_parents,
                excluded_signatures=excluded,
                max_candidates=20,
            )
            if parent is None:
                raise RuntimeError("U101 diverse parent pool is empty")
            parent = {
                **parent,
                "probability": 1.0,
                "u101_parent_ess": 1.0,
            }
            component = "diverse"
        else:
            available = _restricted_distribution(
                elite, selected_by_action[action]
            )
            if action == "R" and core_bridge_component(ordinal) == "bridge":
                available = core_bridge_parent_distribution(rows, available)
                component = "bridge"
            if not available:
                raise RuntimeError(f"U101 {action} parent pool is exhausted")
            parent = _draw_distribution(available, rng)
            reward_parents.append(parent)
        selected_by_action[action].append(parent["mutations"])
        draws.append((action, ordinal, component, parent))

    offset = adaptive_round % len(search.CHEMISTRY_CLASSES)
    classes = [
        search.CHEMISTRY_CLASSES[(offset + index) % len(search.CHEMISTRY_CLASSES)]
        for index in range(len(draws))
    ]
    seen = {search.signature(row["mutations"]) for row in rows}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        archive = search.archive_surrogate_candidate(
            rows, int(min_mutations), int(max_mutations), seen=seen
        )
    forbidden = set(seen)
    if archive is not None:
        forbidden.add(search.signature(archive))
    incumbent = max(float(row["score"]) for row in rows)
    phase = "early" if adaptive_round <= 6 else "late"
    slots = []
    reservations = set()
    for index, ((action, ordinal, component, parent), chemistry) in enumerate(
        zip(draws, classes), 1
    ):
        class_name, allowed = chemistry
        parent_count = len(search.parse_mutations(parent["mutations"]))
        if action == "F":
            topology, contract, distance = "refine", "same_site_residue", 1
        elif parent_count < int(max_mutations):
            topology, contract, distance = "expand", "one_mutation_addition", 1
        else:
            topology, contract, distance = "relocate", "one_for_one_relocation", 2
        slot = {
            "slot_id": f"u101_pending_{index}",
            "operation": {"F": "reward_refine", "R": "reward_relocate",
                          "D": "diverse_relocate"}[action],
            "policy": "annealed_core_bridge",
            "action_key": action,
            "parent_mutations": parent["mutations"],
            "parent_reward": float(parent["score"]),
            "selection_score": float(
                parent["selection_score"]
                if parent.get("selection_score") is not None
                else parent["score"]
            ),
            "min_parent_distance": distance,
            "max_parent_distance": distance,
            "target_edit_topology": topology,
            "edit_contract": contract,
            "require_position_relocation": topology == "relocate",
            "required_changed_aa_class": class_name,
            "allowed_changed_aas": allowed,
            "required_new_positions": [],
            "instruction": (
                "Propose one unseen legal child of the selected measured parent. "
                "Obey the exact edit contract and supplied amino-acid class; use "
                "measured history and experiential knowledge to choose the site and residue."
            ),
            "u101_phase": phase,
            "u101_action": action,
            "u101_action_ordinal": ordinal,
            "u101_component": component,
            "u101_parent_signature": ",".join(search.signature(parent["mutations"])),
            "u101_parent_probability": float(parent["probability"]),
            "u101_parent_ess": float(parent.get("u101_parent_ess", 1.0)),
            "u101_incumbent_gap": incumbent - float(parent["score"]),
            "u101_bridge_transition_count": parent.get("u101_bridge_transition_count"),
            "u101_bridge_neighbor_count": parent.get("u101_bridge_neighbor_count"),
            "u101_bridge_score": parent.get("u101_bridge_score"),
            "u101_bridge_fallback": parent.get("u101_bridge_fallback", False),
            "u101_chemistry_class": class_name,
            "u101_requested_topology": topology,
            "u101_diverse_reward_weight": 1.0 if action == "D" else None,
            "u101_diverse_visit_weight": 0.10 if action == "D" else None,
            "u101_diverse_position_weight": 0.05 if action == "D" else None,
            "u101_diverse_max_candidates": 20 if action == "D" else None,
            "u101_diverse_pool_size": min(20, len({
                search.signature(row["mutations"]) for row in rows
            })) if action == "D" else None,
        }
        reserved = search.deterministic_fallback(
            slot, wt, int(min_mutations), int(max_mutations), protected,
            forbidden | reservations, seed=seed % 1_000_000_000 + index,
        )
        slot["reserved_fallback_mutations"] = reserved["mutations"]
        reservations.add(search.signature(reserved["mutations"]))
        slots.append(slot)

    random.Random(seed + 2).shuffle(slots)
    for index, slot in enumerate(slots, 1):
        slot["slot_id"] = f"exchangeable_{index}"
        own = search.signature(slot["reserved_fallback_mutations"])
        slot["forbidden_reserved_mutations"] = [
            list(value) for value in sorted(reservations) if value != own
        ]
    return slots


def normalize_strategy_counts(counts, batch_size=4):
    """Validate a covered (refine, reward-relocate, diverse-relocate) count tuple."""
    if isinstance(counts, str):
        counts = counts.split(",")
    try:
        if any(
            isinstance(value, bool)
            or (isinstance(value, float) and not value.is_integer())
            for value in counts
        ):
            raise ValueError
        normalized = tuple(int(value) for value in counts)
    except (TypeError, ValueError) as exc:
        raise ValueError("three-branch counts must be three integers") from exc
    if len(normalized) != len(STRATEGIES):
        raise ValueError("three-branch counts must contain exactly three integers")
    if any(value < 1 for value in normalized):
        raise ValueError("three-branch counts must preserve every branch")
    if sum(normalized) != int(batch_size):
        raise ValueError(f"three-branch counts must sum to batch size {int(batch_size)}")
    return normalized


def refinement_stagnation_state(
    records, threshold=4, tolerance=1e-12, before_round=None
):
    """Return the U99 state from completed measured rounds only.

    A strict record by any proposal resets the controller.  The controller
    switches to the relocation-heavy state after ``threshold`` refinement
    proposals have been measured since that record without another record.
    """
    threshold = int(threshold)
    if threshold < 1:
        raise ValueError("refinement stagnation threshold must be positive")

    round_maxima = {}
    for row in records:
        try:
            round_id = int(row.get("round", 0) or 0)
            score = float(row["score"])
        except (KeyError, TypeError, ValueError):
            continue
        if (
            round_id <= 0
            or (before_round is not None and round_id >= int(before_round))
            or not math.isfinite(score)
        ):
            continue
        round_maxima[round_id] = max(round_maxima.get(round_id, -math.inf), score)

    incumbent = -math.inf
    latest_record_round = 0
    for round_id in sorted(round_maxima):
        score = round_maxima[round_id]
        if score > incumbent + float(tolerance):
            latest_record_round = round_id
        incumbent = max(incumbent, score)

    failed_refinements = 0
    for row in records:
        try:
            round_id = int(row.get("round", 0) or 0)
        except (TypeError, ValueError):
            continue
        if (
            (before_round is None or round_id < int(before_round))
            and round_id > latest_record_round
            and row.get("policy") == "principled_three_branch"
            and row.get("operation") == "reward_refine"
        ):
            failed_refinements += 1

    state = "refine_extra" if failed_refinements < threshold else "relocate_extra"
    return {
        "state": state,
        "failed_refinements_since_record": failed_refinements,
        "latest_record_round": latest_record_round,
        "threshold": threshold,
    }


def _average_descending_ranks(values):
    ordered = sorted(enumerate(values), key=lambda item: item[1], reverse=True)
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        while end < len(ordered) and ordered[end][1] == ordered[cursor][1]:
            end += 1
        average = ((cursor + 1) + end) / 2.0
        for index, _ in ordered[cursor:end]:
            ranks[index] = average
        cursor = end
    return ranks


def strategy_probabilities(records):
    """Replay U86 evidence and return current categorical probabilities."""
    alpha = {strategy: 1.0 for strategy in STRATEGIES}
    beta = {strategy: 1.0 for strategy in STRATEGIES}
    by_round = defaultdict(list)
    for row in records:
        if row.get("policy") != "principled_three_branch":
            continue
        strategy = row.get("operation")
        if strategy in STRATEGIES:
            by_round[int(row.get("round", 0))].append(row)

    for round_id in sorted(by_round):
        batch = by_round[round_id]
        scores = [float(row["score"]) for row in batch]
        ranks = _average_descending_ranks(scores)
        history = [
            float(row["score"]) for row in records
            if int(row.get("round", 0) or 0) < round_id
        ]
        for strategy in STRATEGIES:
            alpha[strategy] = 1.0 + DECAY * (alpha[strategy] - 1.0)
            beta[strategy] = 1.0 + DECAY * (beta[strategy] - 1.0)
        for row, score, rank in zip(batch, scores, ranks):
            batch_gain = (
                1.0 if len(batch) == 1
                else 1.0 - (rank - 1.0) / (len(batch) - 1.0)
            )
            child_quality = (
                1.0 + sum(value <= score for value in history)
            ) / (len(history) + 1.0)
            gain = batch_gain * child_quality
            strategy = row["operation"]
            alpha[strategy] += gain
            beta[strategy] += 1.0 - gain

    means = {
        strategy: alpha[strategy] / (alpha[strategy] + beta[strategy])
        for strategy in STRATEGIES
    }
    total = sum(means.values())
    probabilities = {strategy: means[strategy] / total for strategy in STRATEGIES}
    state = {strategy: (alpha[strategy], beta[strategy]) for strategy in STRATEGIES}
    return probabilities, state


def sample_strategies(probabilities, count, rng):
    """Draw iid categorical strategy identities without imposing a quota."""
    draws = []
    for _ in range(int(count)):
        threshold = rng.random()
        cumulative = 0.0
        chosen = STRATEGIES[-1]
        for strategy in STRATEGIES:
            cumulative += float(probabilities[strategy])
            if threshold <= cumulative:
                chosen = strategy
                break
        draws.append(chosen)
    return draws


def sample_covered_strategies(probabilities, count, rng):
    """Guarantee one token per strategy and sample only residual capacity."""
    count = int(count)
    if count < len(STRATEGIES):
        raise ValueError("covered strategy allocation requires at least three slots")
    draws = list(STRATEGIES)
    draws.extend(sample_strategies(
        probabilities, count - len(STRATEGIES), rng
    ))
    rng.shuffle(draws)
    return draws


def _draw_distribution(distribution, rng):
    if not distribution:
        raise RuntimeError("empty parent distribution")
    threshold = rng.random()
    cumulative = 0.0
    chosen = distribution[-1]
    for item in distribution:
        cumulative += float(item["probability"])
        if threshold <= cumulative:
            chosen = item
            break
    return chosen


def _stable_seed(wt, replicate, round_id):
    payload = f"u87|{wt}|{int(replicate)}|{int(round_id)}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _widened_refinement(slot):
    return {
        **slot,
        "min_parent_distance": 2,
        "max_parent_distance": 2,
        "edit_contract": "same_site_bounded",
        "u87_refinement_widened": True,
    }


def _widened_soft_refinement(slot):
    widened = dict(slot)
    widened.update({
        "min_parent_distance": 2,
        "max_parent_distance": 2,
        "target_edit_topology": "relocate",
        "edit_contract": "one_for_one_relocation",
        "require_position_relocation": True,
        "u93_refinement_widened": True,
        "instruction": (
            "The legal distance-one neighborhood is exhausted. Relocate exactly "
            "one parent mutation to one previously WT position at distance two; "
            "obey the assigned amino-acid class."
        ),
    })
    return widened


def task_calibrated_strategy_counts(batch_size, relocation_share):
    """Allocate F/R/D capacity with one task-level relocation share."""
    batch_size = int(batch_size)
    relocation_share = float(relocation_share)
    if batch_size < 3:
        raise ValueError("task-calibrated stratification requires at least three slots")
    if not 0.0 < relocation_share < 1.0:
        raise ValueError("relocation share must lie strictly between zero and one")
    diverse = max(1, round(0.25 * batch_size))
    reward_capacity = batch_size - diverse
    if reward_capacity < 2:
        diverse = batch_size - 2
        reward_capacity = 2
    relocate = max(1, round(reward_capacity * relocation_share))
    relocate = min(relocate, reward_capacity - 1)
    return {
        "reward_refine": reward_capacity - relocate,
        "reward_relocate": relocate,
        "diverse_relocate": diverse,
    }


def strict_record_stagnation_rounds(records):
    """Count completed rounds since the latest strict reward record."""
    from mcts_proteinmem import search

    round_maxima = defaultdict(list)
    for row in search._clean_history(records):
        round_maxima[int(row.get("round", 0) or 0)].append(float(row["score"]))
    if not round_maxima:
        return 0
    best = -math.inf
    latest_record_round = min(round_maxima)
    for round_id in sorted(round_maxima):
        current = max(round_maxima[round_id])
        if current > best:
            best = current
            latest_record_round = round_id
    return max(round_maxima) - latest_record_round


def continuous_stagnation_target_ess(
    stagnation_rounds,
    minimum=1.1,
    maximum=2.5,
    scale=3.0,
):
    """Map strict-record stagnation continuously to a bounded target ESS."""
    stagnation_rounds = int(stagnation_rounds)
    minimum = float(minimum)
    maximum = float(maximum)
    scale = float(scale)
    if stagnation_rounds < 0:
        raise ValueError("stagnation rounds must be nonnegative")
    if not 1.0 <= minimum <= maximum:
        raise ValueError("ESS bounds must satisfy 1 <= minimum <= maximum")
    if scale <= 0.0:
        raise ValueError("ESS scale must be positive")
    return minimum + (maximum - minimum) * (
        1.0 - math.exp(-stagnation_rounds / scale)
    )


def _draw_without_replacement(pool, rng):
    """Draw once from a probability pool and remove the selected signature."""
    if not pool:
        return None
    total = sum(float(item["probability"]) for item in pool)
    if total <= 0.0:
        maximum = max(float(item["score"]) for item in pool)
        maximizers = [
            item for item in pool if float(item["score"]) == maximum
        ]
        selected = {
            **rng.choice(maximizers),
            "probability": 1.0 / len(maximizers),
        }
    else:
        conditional = [
            {**item, "probability": float(item["probability"]) / total}
            for item in pool
        ]
        selected = _draw_distribution(conditional, rng)
    selected_signature = tuple(selected["mutations"])
    pool[:] = [
        item for item in pool if tuple(item["mutations"]) != selected_signature
    ]
    return selected


def build_task_calibrated_stratified_slots(
    records,
    wt,
    min_mutations,
    max_mutations,
    protected=(),
    prior_anchor_positions=(),
    prior_anchor_warmup=False,
    replicate=0,
    next_round=2,
    batch_size=4,
    relocation_share=1.0 / 3.0,
    continuous_stagnation_tempering=False,
    protected_core_residual_tempering=False,
    stagnation_ess_min=1.1,
    stagnation_ess_max=2.5,
    stagnation_ess_scale=3.0,
    diverse_visit_weight=0.35,
    diverse_position_weight=0.20,
):
    """Build U102, optionally using U103/U106 tempered F/R parents."""
    from mcts_proteinmem import search

    rows = [
        row for row in search._clean_history(records)
        if int(row.get("round", 0) or 0) < int(next_round)
    ]
    if not rows:
        return []
    if protected_core_residual_tempering and not continuous_stagnation_tempering:
        raise ValueError(
            "protected-core residual tempering requires continuous tempering"
        )
    counts = task_calibrated_strategy_counts(batch_size, relocation_share)
    strategies = [
        strategy
        for strategy in STRATEGIES
        for _ in range(counts[strategy])
    ]
    seed = _stable_seed(wt, replicate, next_round) + (
        103 if continuous_stagnation_tempering else 102
    )
    incumbent = max(
        rows,
        key=lambda row: (float(row["score"]), search.signature(row["mutations"])),
    )
    selected = []
    parent_draws = []
    core_used = set()
    parent_rng = random.Random(seed + 1)
    stagnation_rounds = strict_record_stagnation_rounds(rows)
    parent_target_ess = continuous_stagnation_target_ess(
        stagnation_rounds,
        stagnation_ess_min,
        stagnation_ess_max,
        stagnation_ess_scale,
    )
    reward_parent_pools = {}
    if continuous_stagnation_tempering:
        for strategy in ("reward_refine", "reward_relocate"):
            reward_parent_pools[strategy] = search.ess_tempered_parent_distribution(
                rows, target=parent_target_ess
            )
    for strategy in strategies:
        reward_action = strategy in {"reward_refine", "reward_relocate"}
        if (
            protected_core_residual_tempering
            and reward_action
            and strategy not in core_used
        ):
            parent = dict(incumbent)
            parent["probability"] = 1.0
            parent["temperature"] = 0.0
            component = "incumbent_core"
            core_used.add(strategy)
            incumbent_signature = search.signature(incumbent["mutations"])
            reward_parent_pools[strategy] = [
                row for row in reward_parent_pools[strategy]
                if search.signature(row["mutations"]) != incumbent_signature
            ]
        elif continuous_stagnation_tempering and reward_action:
            parent = _draw_without_replacement(
                reward_parent_pools[strategy], parent_rng
            ) or dict(incumbent)
            parent.setdefault("probability", 1.0)
            parent.setdefault("temperature", 0.0)
            component = (
                "stagnation_tempered_residual"
                if protected_core_residual_tempering
                else "stagnation_tempered"
            )
        elif strategy in {"reward_refine", "reward_relocate"} and strategy not in core_used:
            parent = dict(incumbent)
            parent["probability"] = 1.0
            parent["temperature"] = 0.0
            component = "incumbent_core"
            core_used.add(strategy)
        elif strategy == "diverse_relocate":
            excluded = {search.signature(row["mutations"]) for row in selected}
            parent = search.select_acquisition_parent(
                rows,
                reward_weight=1.0,
                visit_weight=float(diverse_visit_weight),
                position_weight=float(diverse_position_weight),
                selected_roots=selected,
                excluded_signatures=excluded,
            ) or incumbent
            parent = dict(parent)
            parent.setdefault("probability", 1.0)
            parent.setdefault("temperature", 0.0)
            component = "diverse_acquisition"
        else:
            excluded = [
                row["mutations"]
                for prior_strategy, row, _ in parent_draws
                if prior_strategy == strategy
            ]
            distribution = search.ess_tempered_parent_distribution(
                rows, excluded=excluded, target=4
            )
            parent = _draw_distribution(distribution, parent_rng) if distribution else dict(incumbent)
            parent.setdefault("probability", 1.0)
            parent.setdefault("temperature", 0.0)
            component = "reward_supplement"
        selected.append(parent)
        parent_draws.append((strategy, parent, component))

    offset = (int(next_round) - 2) % len(search.CHEMISTRY_CLASSES)
    classes = [
        search.CHEMISTRY_CLASSES[(offset + index) % len(search.CHEMISTRY_CLASSES)]
        for index in range(int(batch_size))
    ]
    seen = {search.signature(row["mutations"]) for row in rows}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        archive = search.archive_surrogate_candidate(
            rows, int(min_mutations), int(max_mutations), seen=seen
        )
    forbidden = set(seen)
    if archive is not None:
        forbidden.add(search.signature(archive))

    reservations = set()
    slots = []
    reward_relocation_seen = False
    for index, ((strategy, parent, component), chemistry) in enumerate(
        zip(parent_draws, classes), 1
    ):
        refine = strategy == "reward_refine"
        class_name, allowed = chemistry
        required_positions = []
        anchor_eligible = (
            strategy == "reward_relocate"
            and (
                component == "incumbent_core"
                or (continuous_stagnation_tempering and not reward_relocation_seen)
            )
        )
        if anchor_eligible and prior_anchor_warmup:
            anchor = search.next_unvisited_prior_anchor_position(
                rows, parent["mutations"], prior_anchor_positions,
                len(wt), protected,
            )
            if anchor is not None:
                required_positions = [anchor]
        if strategy == "reward_relocate":
            reward_relocation_seen = True
        slot = {
            "slot_id": f"tcsa_{index}",
            "operation": strategy,
            "policy": "task_calibrated_stratified",
            "action_key": strategy,
            "parent_mutations": parent["mutations"],
            "parent_reward": float(parent["score"]),
            "selection_score": parent.get("selection_score", parent["score"]),
            "min_parent_distance": 1 if refine else 2,
            "max_parent_distance": 1 if refine else 2,
            "target_edit_topology": "refine" if refine else "relocate",
            "edit_contract": "same_site_residue" if refine else "one_for_one_relocation",
            "require_position_relocation": not refine,
            "required_changed_aa_class": class_name,
            "allowed_changed_aas": allowed,
            "required_new_positions": required_positions,
            "instruction": (
                "Propose one unseen legal child of the selected measured parent. "
                + (
                    "Active topology `refine`: preserve the parent's mutated-position "
                    "set and change exactly one residue identity. "
                    if refine else
                    "Active topology `relocate`: remove exactly one parent mutation "
                    "and add exactly one mutation at a previously WT position. "
                )
                + (
                    f"The added mutation must be at position {required_positions[0]}. "
                    if required_positions else ""
                )
                + "Obey the assigned amino-acid class and exact sequence distance. "
                  "Use measured history and experiential knowledge to choose concrete residues."
            ),
            "u102_component": component,
            "u102_relocation_share": float(relocation_share),
            "u102_strategy_counts": dict(counts),
            "u102_parent_probability": float(parent.get("probability", 1.0)),
            "u102_parent_temperature": float(parent.get("temperature", 0.0)),
            "u102_prior_anchor": required_positions[0] if required_positions else None,
            "u102_batch_seed": seed,
        }
        if continuous_stagnation_tempering:
            slot.update({
                "policy": (
                    "protected_core_residual_tempering"
                    if protected_core_residual_tempering
                    else "continuous_stagnation_tempering"
                ),
                "u103_component": component,
                "u103_stagnation_rounds": int(stagnation_rounds),
                "u103_parent_target_ess": float(parent_target_ess),
                "u103_parent_probability": float(parent.get("probability", 1.0)),
                "u103_parent_temperature": float(parent.get("temperature", 0.0)),
                "u103_ess_min": float(stagnation_ess_min),
                "u103_ess_max": float(stagnation_ess_max),
                "u103_ess_scale": float(stagnation_ess_scale),
                "u103_batch_seed": seed,
            })
        if protected_core_residual_tempering:
            slot.update({
                "u106_protected_core_residual_tempering": True,
                "u106_component": component,
            })
        reservation_seed = seed % 1_000_000_000 + index
        try:
            reserved = search.deterministic_fallback(
                slot, wt, int(min_mutations), int(max_mutations), protected,
                forbidden | reservations, seed=reservation_seed,
            )
        except RuntimeError:
            if not refine:
                raise
            slot = _widened_refinement(slot)
            reserved = search.deterministic_fallback(
                slot, wt, int(min_mutations), int(max_mutations), protected,
                forbidden | reservations, seed=reservation_seed,
            )
        slot["reserved_fallback_mutations"] = reserved["mutations"]
        reservations.add(search.signature(reserved["mutations"]))
        slots.append(slot)

    for slot in slots:
        own = search.signature(slot["reserved_fallback_mutations"])
        slot["forbidden_reserved_mutations"] = [
            list(value) for value in sorted(reservations) if value != own
        ]
    return slots


def build_dynamic_three_branch_slots(
    records,
    wt,
    min_mutations,
    max_mutations,
    protected=(),
    replicate=0,
    next_round=2,
    batch_size=4,
    fixed_coverage=False,
    covered_residual_allocation=False,
    refinement_stagnation_controller=False,
    fixed_strategy_counts=None,
    reward_parent_target_ess=4,
    action_conditional_parent_reuse=False,
    soft_three_branch_edits=False,
    esm2_diverse_parent=False,
    action_exceedance_reward_parents=False,
):
    """Build one iid strategy batch with measured-history-only information."""
    from mcts_proteinmem import search

    rows = [
        row for row in search._clean_history(records)
        if int(row.get("round", 0) or 0) < int(next_round)
    ]
    if not rows:
        return []
    batch_size = int(batch_size)
    seed = _stable_seed(wt, replicate, next_round)
    probabilities, posterior = strategy_probabilities(rows)
    allocation_modes = (
        bool(fixed_coverage),
        bool(covered_residual_allocation),
        bool(refinement_stagnation_controller),
        fixed_strategy_counts is not None,
    )
    if sum(allocation_modes) > 1:
        raise ValueError("choose exactly one explicit three-branch allocation mode")
    residual_strategy = None
    controller = {
        "state": None,
        "failed_refinements_since_record": None,
        "latest_record_round": None,
        "threshold": None,
    }
    if fixed_coverage:
        if batch_size != 4:
            raise ValueError("fixed three-branch coverage requires batch size four")
        sampled = [
            "reward_refine",
            "reward_refine",
            "reward_relocate",
            "diverse_relocate",
        ]
    elif refinement_stagnation_controller:
        if batch_size != 4:
            raise ValueError("refinement-stagnation controller requires batch size four")
        controller = refinement_stagnation_state(
            rows, threshold=4, before_round=next_round
        )
        sampled = (
            ["reward_refine", "reward_refine", "reward_relocate", "diverse_relocate"]
            if controller["state"] == "refine_extra"
            else ["reward_refine", "reward_relocate", "reward_relocate", "diverse_relocate"]
        )
    elif fixed_strategy_counts is not None:
        fixed_strategy_counts = normalize_strategy_counts(
            fixed_strategy_counts, batch_size=batch_size
        )
        sampled = []
        for strategy, count in zip(STRATEGIES, fixed_strategy_counts):
            sampled.extend([strategy] * count)
    elif covered_residual_allocation:
        sampled = sample_covered_strategies(
            probabilities, batch_size, random.Random(seed)
        )
        counts = {strategy: sampled.count(strategy) for strategy in STRATEGIES}
        residual = [strategy for strategy, count in counts.items() if count > 1]
        residual_strategy = residual[0] if batch_size == 4 else None
    else:
        sampled = sample_strategies(
            probabilities, batch_size, random.Random(seed)
        )
    order = {strategy: index for index, strategy in enumerate(STRATEGIES)}
    strategies = sorted(sampled, key=order.__getitem__)

    seen = {search.signature(row["mutations"]) for row in rows}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        archive = search.archive_surrogate_candidate(
            rows, int(min_mutations), int(max_mutations), seen=seen
        )
    archive_signature = search.signature(archive) if archive is not None else None
    forbidden = set(seen)
    if archive_signature is not None:
        forbidden.add(archive_signature)

    parent_rng = random.Random(seed + 1)
    selected_parents = []
    parent_draws = []
    for strategy in strategies:
        if action_conditional_parent_reuse and strategy != "diverse_relocate":
            excluded = [
                row["mutations"]
                for previous_strategy, row in parent_draws
                if previous_strategy == strategy
            ]
        else:
            excluded = [row["mutations"] for row in selected_parents]
        if strategy == "diverse_relocate":
            if esm2_diverse_parent:
                from mcts_proteinmem.esm2_novelty import (
                    pareto_reward_esm_parent_distribution,
                )
                distribution = pareto_reward_esm_parent_distribution(
                    rows, wt, selected=selected_parents, target=4
                )
            else:
                distribution = search.pareto_reward_position_parent_distribution(
                    rows, selected=selected_parents, target=4
                )
        else:
            if action_exceedance_reward_parents:
                from mcts_proteinmem.action_exceedance import (
                    action_exceedance_parent_distribution,
                )
                action = "refine" if strategy == "reward_refine" else "relocate"
                distribution = action_exceedance_parent_distribution(
                    rows,
                    action,
                    excluded=excluded,
                    target=int(reward_parent_target_ess),
                )
            else:
                distribution = search.ess_tempered_parent_distribution(
                    rows, excluded=excluded, target=int(reward_parent_target_ess)
                )
        draw = _draw_distribution(distribution, parent_rng)
        selected_parents.append(draw)
        parent_draws.append((strategy, draw))

    offset = (int(next_round) - 2) % len(search.CHEMISTRY_CLASSES)
    classes = [
        search.CHEMISTRY_CLASSES[(offset + index) % len(search.CHEMISTRY_CLASSES)]
        for index in range(batch_size)
    ]
    random.Random(seed + 2).shuffle(classes)

    slots = []
    reservations = set()
    for index, ((strategy, parent), chemistry) in enumerate(
        zip(parent_draws, classes), 1
    ):
        refine = strategy == "reward_refine"
        class_name, allowed = chemistry
        alpha, beta = posterior[strategy]
        slot = {
            "slot_id": f"u87_pending_{index}",
            "operation": strategy,
            "policy": "principled_three_branch",
            "action_key": strategy,
            "parent_mutations": parent["mutations"],
            "parent_reward": float(parent["score"]),
            "selection_score": float(probabilities[strategy]),
            "min_parent_distance": 1 if refine else 2,
            "max_parent_distance": 1 if refine else 2,
            "target_edit_topology": "refine" if refine else "relocate",
            "edit_contract": "same_site_residue" if refine
                             else "one_for_one_relocation",
            "require_position_relocation": not refine,
            "required_changed_aa_class": class_name,
            "allowed_changed_aas": allowed,
            "required_new_positions": [],
            "u87_strategy": strategy,
            "u87_strategy_probability": float(probabilities[strategy]),
            "u87_strategy_alpha": float(alpha),
            "u87_strategy_beta": float(beta),
            "u87_parent_probability": float(parent["probability"]),
            "u87_parent_temperature": float(parent["temperature"]),
            "u87_sampled_class": class_name,
            "u87_batch_seed": seed,
            "u87_draw_index": index,
            "u87_refinement_widened": False,
            "u87_reserved_archive": list(archive or []),
            "u90_fixed_coverage": bool(
                fixed_coverage
                or refinement_stagnation_controller
                or fixed_strategy_counts is not None
            ),
            "u94_covered_residual_allocation": bool(
                covered_residual_allocation
            ),
            "u94_residual_strategy": residual_strategy,
            "u91_reward_parent_target_ess": int(reward_parent_target_ess),
            "u92_action_conditional_parent_reuse": bool(
                action_conditional_parent_reuse
            ),
            "u93_soft_three_branch_edits": bool(soft_three_branch_edits),
            "u93_refinement_widened": False,
            "u96_esm2_diverse_parent": bool(esm2_diverse_parent),
            "u97_action_exceedance_reward_parents": bool(
                action_exceedance_reward_parents
            ),
            "u99_refinement_stagnation_controller": bool(
                refinement_stagnation_controller
            ),
            "u99_controller_state": controller["state"],
            "u99_failed_refinements_since_record": controller[
                "failed_refinements_since_record"
            ],
            "u99_latest_record_round": controller["latest_record_round"],
            "u99_refinement_failure_threshold": controller["threshold"],
            "u100_fixed_strategy_counts": (
                ",".join(str(value) for value in fixed_strategy_counts)
                if fixed_strategy_counts is not None else None
            ),
        }
        if action_exceedance_reward_parents and strategy != "diverse_relocate":
            slot.update({
                key: parent[key]
                for key in U97_ACTION_DIAGNOSTICS
                if key in parent
            })
        slot["u97_action_exceedance_reward_parents"] = bool(
            action_exceedance_reward_parents
        )
        if soft_three_branch_edits:
            slot.pop("edit_contract", None)
            slot["min_parent_distance"] = 1
            slot["max_parent_distance"] = 1 if refine else 2
            slot["target_edit_topology"] = (
                "soft_refine" if refine else "soft_relocate"
            )
            slot["instruction"] = (
                "Propose one unseen legal child of the selected measured parent. "
                + (
                    "Prefer changing one residue at an existing mutation position, "
                    "but any legal distance-one edit is allowed. "
                    if refine else
                    "Change the mutation-position set at distance one or two; prefer "
                    "one-for-one relocation, but a legal expansion or contraction is "
                    "allowed. "
                )
                + "Obey the supplied amino-acid class. Use measured history and "
                  "experiential knowledge to choose concrete legal positions and residues."
            )
        else:
            slot["instruction"] = (
                "Propose one unseen legal child of the selected measured parent. "
                + (
                    "Active topology `refine`: preserve the parent's mutated-position "
                    "set and change exactly the supplied number of residue identities. "
                    if refine else
                    "Active topology `relocate`: remove exactly one parent mutation "
                    "and add exactly one mutation at a previously WT position. "
                )
                + "Obey the supplied amino-acid class and exact sequence distance. "
                  "Use measured history and experiential knowledge to choose the "
                  "concrete legal positions and residues."
            )
        reservation_seed = seed % 1_000_000_000 + index
        try:
            reserved = search.deterministic_fallback(
                slot, wt, int(min_mutations), int(max_mutations), protected,
                forbidden | reservations, seed=reservation_seed,
            )
        except RuntimeError:
            if not refine:
                raise
            slot = (
                _widened_soft_refinement(slot)
                if soft_three_branch_edits
                else _widened_refinement(slot)
            )
            reserved = search.deterministic_fallback(
                slot, wt, int(min_mutations), int(max_mutations), protected,
                forbidden | reservations, seed=reservation_seed,
            )
        slot["reserved_fallback_mutations"] = reserved["mutations"]
        reservations.add(search.signature(reserved["mutations"]))
        slots.append(slot)

    for index, slot in enumerate(slots, 1):
        slot["slot_id"] = f"exchangeable_{index}"
        own = search.signature(slot["reserved_fallback_mutations"])
        slot["forbidden_reserved_mutations"] = [
            list(value) for value in sorted(reservations) if value != own
        ]
    return slots
