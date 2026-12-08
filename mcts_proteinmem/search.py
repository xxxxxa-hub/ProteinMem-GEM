"""Pure search-policy helpers used by ``debate_protein_design.py``.

The policy is intentionally MCTS-lite: reward queries remain exactly five per
round, while those five slots are assigned to distinct branches instead of all
conditioning on the single current best design.
"""

from __future__ import annotations

import math
import random
import re
import hashlib
from collections import Counter
from itertools import combinations, product


ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
_MUT_RE = re.compile(r"([A-Z])(\d+)([A-Z])$")


def parse_mutations(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    codes = [x.strip().upper() for x in (value.split(",") if isinstance(value, str) else value)]
    return [x for x in codes if x]


def mutation_map(value):
    out = {}
    for code in parse_mutations(value):
        match = _MUT_RE.fullmatch(code)
        if not match:
            raise ValueError(f"invalid mutation code: {code}")
        wt, pos, aa = match.groups()
        out[int(pos)] = (wt, aa)
    return out


def signature(value):
    return tuple(sorted(parse_mutations(value), key=lambda x: int(_MUT_RE.fullmatch(x).group(2))))


def mutation_distance(a, b):
    """Number of sequence positions whose final amino acids differ between two variants."""
    ma, mb = mutation_map(a), mutation_map(b)
    positions = set(ma) | set(mb)
    return sum((ma.get(p, (None, None))[1] != mb.get(p, (None, None))[1]) for p in positions)


CHEMISTRY_CLASSES = (
    ("hydrophobic_or_aromatic", "AVILMFWY"),
    ("polar_or_flexible", "STNQCGP"),
    ("charged_or_histidine", "DEKRH"),
)
PARENT_SLOT_IDS = ("exploit_best", "exploit_top2", "counterfactual", "frontier_ucb")


def select_chemistry_bandit_classes(records):
    """Allocate chemistry classes with slot-wise UCB1 and joint class coverage."""
    counts = {slot: [0, 0, 0] for slot in PARENT_SLOT_IDS}
    successes = {slot: [0, 0, 0] for slot in PARENT_SLOT_IDS}
    class_sets = [set(aas) for _, aas in CHEMISTRY_CLASSES]
    for row in records:
        slot = row.get("search_slot")
        if slot not in counts:
            continue
        try:
            parent = mutation_map(row.get("parent_mutations"))
            child = mutation_map(row.get("mutations"))
            changed = {
                aa for pos, (_, aa) in child.items()
                if parent.get(pos, (None, None))[1] != aa
            }
            matched = [i for i, allowed in enumerate(class_sets) if changed & allowed]
            parent_reward = float(row["parent_reward"])
            child_reward = float(row["score"])
        except (KeyError, TypeError, ValueError):
            continue
        if len(matched) != 1:
            continue
        class_id = matched[0]
        counts[slot][class_id] += 1
        successes[slot][class_id] += int(child_reward > parent_reward)

    scores = {}
    for slot in PARENT_SLOT_IDS:
        total = sum(counts[slot])
        slot_scores = []
        for class_id in range(3):
            n = counts[slot][class_id]
            if n == 0:
                slot_scores.append(float("inf"))
            else:
                mean = successes[slot][class_id] / n
                slot_scores.append(mean + math.sqrt(2.0 * math.log(total) / n))
        scores[slot] = slot_scores

    best_assignment = None
    best_score = float("-inf")
    for assignment in product(range(3), repeat=4):
        if len(set(assignment)) != 3:
            continue
        score = sum(scores[slot][class_id]
                    for slot, class_id in zip(PARENT_SLOT_IDS, assignment))
        if best_assignment is None or score > best_score:
            best_assignment = assignment
            best_score = score
    return list(best_assignment)


def position_jaccard(a, b):
    pa, pb = set(mutation_map(a)), set(mutation_map(b))
    if not (pa or pb):
        return 1.0
    return len(pa & pb) / len(pa | pb)


def _clean_history(records):
    rows = []
    for row in records:
        try:
            muts = parse_mutations(row.get("mutations"))
            rows.append({**row, "mutations": muts, "score": float(row["score"])})
        except (KeyError, TypeError, ValueError):
            continue
    return sorted(rows, key=lambda x: (-x["score"], signature(x["mutations"])))


def select_roots(records, max_roots=3, diversity_threshold=0.5, exploration_c=0.35):
    """Select best, structurally diverse, and under-visited high-value roots."""
    rows = _clean_history(records)
    if not rows:
        return []
    best = rows[0]
    roots = [best]
    diverse = next((r for r in rows[1:] if position_jaccard(best["mutations"], r["mutations"]) <= diversity_threshold), None)
    if diverse is not None:
        roots.append(diverse)

    scores = [r["score"] for r in rows]
    lo, hi = min(scores), max(scores)
    parent_visits = Counter(signature(r.get("parent_mutations")) for r in rows if parse_mutations(r.get("parent_mutations")))
    total = max(2, sum(parent_visits.values()) + 1)
    candidates = rows[: min(20, len(rows))]
    for r in candidates:
        visits = parent_visits[signature(r["mutations"])]
        exploit = (r["score"] - lo) / (hi - lo) if hi > lo else 1.0
        novelty = 1.0 - max((position_jaccard(r["mutations"], x["mutations"]) for x in roots), default=0.0)
        r["selection_score"] = exploit + exploration_c * math.sqrt(math.log(total + 1) / (visits + 1)) + 0.2 * novelty
    selected = {signature(x["mutations"]) for x in roots}
    unselected = [r for r in candidates if signature(r["mutations"]) not in selected]
    frontier = max(unselected or candidates, key=lambda r: r["selection_score"])
    if signature(frontier["mutations"]) not in selected:
        roots.append(frontier)
    return roots[:max_roots]


def select_beam_roots(records, beam_size=5):
    """Return the highest-reward unique variants for late-stage exploitation.

    Unlike ``select_roots``, this deliberately does not impose position-set
    diversity. The late beam mirrors PSO's useful behavior: spend one query on
    a one-hop child of each member of the current top-k archive.
    """
    roots, seen = [], set()
    for row in _clean_history(records):
        sig = signature(row["mutations"])
        if sig in seen:
            continue
        roots.append(row)
        seen.add(sig)
        if len(roots) == beam_size:
            break
    return roots


def select_acquisition_parent(records, reward_weight=1.0, visit_weight=0.0,
                              position_weight=0.0, selected_roots=(),
                              excluded_signatures=(), max_candidates=20):
    """Select one observed parent with a common three-term acquisition rule.

    The caller controls the explore--exploit trade-off only through the three
    weights.  All terms are computed from scored history; unseen sequences are
    never eligible parents.
    """
    rows = _clean_history(records)
    if not rows:
        return None
    candidates = select_beam_roots(rows, beam_size=max_candidates)
    excluded = set(excluded_signatures)
    eligible = [r for r in candidates if signature(r["mutations"]) not in excluded]
    if not eligible:
        eligible = candidates

    scores = [r["score"] for r in rows]
    lo, hi = min(scores), max(scores)
    parent_visits = Counter(
        signature(r.get("parent_mutations"))
        for r in rows if parse_mutations(r.get("parent_mutations"))
    )
    total = max(2, sum(parent_visits.values()) + 1)
    references = list(selected_roots)
    scored = []
    for row in eligible:
        candidate = dict(row)
        normalized_reward = ((candidate["score"] - lo) / (hi - lo)
                             if hi > lo else 1.0)
        visits = parent_visits[signature(candidate["mutations"])]
        visit_bonus = math.sqrt(math.log(total + 1) / (visits + 1))
        position_diversity = 0.0
        if references:
            position_diversity = 1.0 - max(
                position_jaccard(candidate["mutations"], root["mutations"])
                for root in references
            )
        candidate["selection_score"] = (
            reward_weight * normalized_reward
            + visit_weight * visit_bonus
            + position_weight * position_diversity
        )
        scored.append(candidate)
    return max(scored, key=lambda row: row["selection_score"])


def select_unified_portfolio_parents(records, exploration_c=0.35,
                                     position_c=0.2, max_candidates=20,
                                     slot2_visit_weight=0.0,
                                     slot2_position_weight=0.0,
                                     slot3_visit_weight=0.0,
                                     slot3_position_weight=0.0,
                                     strong_frontier_first=False):
    """Allocate slots 1--4 with one parameterized parent-acquisition family."""
    first = select_acquisition_parent(
        records, reward_weight=1.0, max_candidates=max_candidates)
    if first is None:
        return []
    first_signature = signature(first["mutations"])
    second = select_acquisition_parent(
        records,
        reward_weight=1.0,
        visit_weight=slot2_visit_weight,
        position_weight=slot2_position_weight,
        selected_roots=[first],
        excluded_signatures={first_signature},
        max_candidates=max_candidates,
    )
    if strong_frontier_first:
        strong_references = [root for root in (first, second, first) if root is not None]
        strong_excluded = {signature(root["mutations"])
                           for root in (first, second) if root is not None}
        fourth = select_acquisition_parent(
            records,
            reward_weight=1.0,
            visit_weight=exploration_c,
            position_weight=position_c,
            selected_roots=strong_references,
            excluded_signatures=strong_excluded,
            max_candidates=max_candidates,
        )
        third = select_acquisition_parent(
            records,
            reward_weight=1.0,
            visit_weight=slot3_visit_weight,
            position_weight=slot3_position_weight,
            selected_roots=[root for root in (first, second, fourth) if root is not None],
            max_candidates=max_candidates,
        )
        return [root for root in (first, second, third, fourth) if root is not None]
    third = select_acquisition_parent(
        records,
        reward_weight=1.0,
        visit_weight=slot3_visit_weight,
        position_weight=slot3_position_weight,
        selected_roots=[root for root in (first, second) if root is not None],
        max_candidates=max_candidates,
    )
    selected = [root for root in (first, second, third) if root is not None]
    excluded = {signature(root["mutations"]) for root in selected}
    fourth = select_acquisition_parent(
        records,
        reward_weight=1.0,
        visit_weight=exploration_c,
        position_weight=position_c,
        selected_roots=selected,
        excluded_signatures=excluded,
        max_candidates=max_candidates,
    )
    return [root for root in (first, second, third, fourth) if root is not None]


def build_exchangeable_epsilon_slots(records, wt_length, protected=(),
                                     prior_anchor_positions=(),
                                     prior_anchor_warmup=False,
                                     replicate=0, next_round=2,
                                     visit_weight=0.10,
                                     position_weight=0.05,
                                     bounded_distance=False):
    """Build four label-exchangeable stratified epsilon-greedy edit draws."""
    best = select_acquisition_parent(records, reward_weight=1.0)
    if best is None:
        return []
    explore = select_acquisition_parent(
        records,
        reward_weight=1.0,
        visit_weight=visit_weight,
        position_weight=position_weight,
        selected_roots=[best],
        excluded_signatures={signature(best["mutations"])},
    ) or best

    batch_seed = int(replicate) * 100000 + int(next_round) * 100
    rng = random.Random(batch_seed)
    parent_draws = [
        ("exploit", best), ("exploit", best), ("exploit", best),
        ("explore", explore),
    ]
    distances = [1, 1, 2, 2]
    c0 = (int(next_round) - 2) % len(CHEMISTRY_CLASSES)
    classes = [
        CHEMISTRY_CLASSES[c0],
        CHEMISTRY_CLASSES[(c0 + 1) % 3],
        CHEMISTRY_CLASSES[(c0 + 2) % 3],
        CHEMISTRY_CLASSES[c0],
    ]
    rng.shuffle(parent_draws)
    if not bounded_distance:
        rng.shuffle(distances)
    rng.shuffle(classes)

    anchor = None
    if prior_anchor_warmup:
        anchor = next_unvisited_prior_anchor_position(
            records, best["mutations"], prior_anchor_positions,
            wt_length, protected,
        )
    anchor_index = None
    if anchor is not None:
        eligible = (
            list(range(len(parent_draws))) if bounded_distance
            else [index for index, distance in enumerate(distances) if distance == 2]
        )
        anchor_index = rng.choice(eligible)

    slots = []
    for index, ((parent_mode, parent), exact_distance, aa_class) in enumerate(
            zip(parent_draws, distances, classes), 1):
        required_positions = [anchor] if index - 1 == anchor_index else []
        min_distance = 1 if bounded_distance else exact_distance
        max_distance = 2 if bounded_distance else exact_distance
        distance_text = (
            "make one or two position-level edits"
            if bounded_distance
            else f"make exactly {exact_distance} position-level edit"
                 f"{'s' if exact_distance != 1 else ''}"
        )
        operation = (
            "exchangeable_bounded_edit" if bounded_distance else "exchangeable_edit"
        )
        policy = (
            "exchangeable_bounded_epsilon_greedy"
            if bounded_distance else "exchangeable_stratified_epsilon_greedy"
        )
        instruction = (
            f"{distance_text} to the selected measured parent; "
            f"at least one changed target residue must belong to the {aa_class[0]} "
            "class; use the shared history and experiential knowledge to choose "
            "the legal topology, positions, and concrete residues"
        )
        if required_positions:
            instruction += f"; include the unvisited prior-anchor position {anchor}"
        slots.append({
            "slot_id": f"exchangeable_{index}",
            "operation": operation,
            "policy": policy,
            "policy_parameters": {
                "epsilon": 0.25,
                "visit_weight": float(visit_weight),
                "position_weight": float(position_weight),
                "distance_distribution": (
                    "common_bounded_1_2" if bounded_distance
                    else "stratified_uniform_1_2"
                ),
                "chemistry_distribution": "permuted_round_robin",
            },
            "parent_mutations": parent["mutations"],
            "parent_reward": parent["score"],
            "min_parent_distance": min_distance,
            "max_parent_distance": max_distance,
            "require_position_relocation": False,
            "required_changed_aa_class": aa_class[0],
            "allowed_changed_aas": aa_class[1],
            "required_new_positions": required_positions,
            "selection_score": parent.get("selection_score"),
            "exchangeable_parent_mode": parent_mode,
            "exchangeable_batch_seed": batch_seed,
            "exchangeable_distance": None if bounded_distance else exact_distance,
            "exchangeable_anchor_position": anchor if required_positions else None,
            "instruction": instruction,
        })
    return slots


def build_exchangeable_bounded_slots(records, wt_length, protected=(),
                                     prior_anchor_positions=(),
                                     prior_anchor_warmup=False,
                                     replicate=0, next_round=2,
                                     visit_weight=0.10,
                                     position_weight=0.05):
    """Build four exchangeable epsilon-greedy draws with one [1, 2] edit rule."""
    return build_exchangeable_epsilon_slots(
        records, wt_length, protected=protected,
        prior_anchor_positions=prior_anchor_positions,
        prior_anchor_warmup=prior_anchor_warmup, replicate=replicate,
        next_round=next_round, visit_weight=visit_weight,
        position_weight=position_weight, bounded_distance=True,
    )


def build_iid_joint_epsilon_slots(records, wt, min_mutations, max_mutations,
                                  protected=(), prior_anchor_positions=(),
                                  prior_anchor_targets=None,
                                  prior_anchor_warmup=False, replicate=0,
                                  next_round=2, visit_weight=0.10,
                                  position_weight=0.05, epsilon=0.5):
    """Draw four independent actions from one joint parent--edit policy."""
    best = select_acquisition_parent(records, reward_weight=1.0)
    if best is None:
        return []
    explore_parent = select_acquisition_parent(
        records,
        reward_weight=1.0,
        visit_weight=visit_weight,
        position_weight=position_weight,
        selected_roots=[best],
    ) or best
    batch_seed = int(replicate) * 100000 + int(next_round) * 100 + 44
    rng = random.Random(batch_seed)
    seen = {
        signature(row.get("mutations")) for row in records
        if parse_mutations(row.get("mutations"))
    }
    observed_positions = {
        position for row in records for position in mutation_map(row.get("mutations"))
    }
    available_anchors = [
        int(position) for position in prior_anchor_positions
        if int(position) not in observed_positions
        and 1 <= int(position) <= len(wt)
        and int(position) not in set(protected)
    ] if prior_anchor_warmup else []
    prior_anchor_targets = prior_anchor_targets or {}
    actions = []
    for draw_index in range(4):
        for rejection_count in range(128):
            draw_rng = random.Random(
                batch_seed * 1000 + draw_index * 100 + rejection_count
            )
            mode = "explore" if draw_rng.random() < float(epsilon) else "exploit"
            sampled_class = draw_rng.choice(CHEMISTRY_CLASSES)
            parent = explore_parent if mode == "explore" else best
            anchor = (draw_rng.choice(available_anchors)
                      if mode == "explore" and available_anchors else None)
            if anchor is not None and anchor in prior_anchor_targets:
                required_class = "prior_example_target"
                allowed = str(prior_anchor_targets[anchor])
            else:
                required_class, allowed = sampled_class
            relocate = mode == "explore"
            slot = {
                "slot_id": f"iid_draw_{draw_index}",
                "operation": "iid_joint_epsilon_edit",
                "policy": "iid_joint_epsilon_greedy",
                "policy_parameters": {
                    "epsilon": float(epsilon),
                    "visit_weight": float(visit_weight),
                    "position_weight": float(position_weight),
                    "chemistry_distribution": "iid_uniform_coarse_three_class",
                },
                "parent_mutations": parent["mutations"],
                "parent_reward": parent["score"],
                "selection_score": parent.get("selection_score"),
                "min_parent_distance": 2 if relocate else 1,
                "max_parent_distance": 2,
                "edit_contract": (
                    "one_for_one_relocation" if relocate else "same_site_bounded"
                ),
                "require_position_relocation": relocate,
                "target_edit_topology": "relocate" if relocate else "same_site",
                "required_changed_aa_class": required_class,
                "allowed_changed_aas": allowed,
                "required_new_positions": [anchor] if anchor is not None else [],
                "iid_joint_mode": mode,
                "iid_joint_batch_seed": batch_seed,
                "iid_joint_draw_index": draw_index,
                "iid_joint_rejection_count": rejection_count,
                "iid_joint_sampled_class": sampled_class[0],
                "iid_joint_anchor_position": anchor,
            }
            try:
                deterministic_fallback(
                    slot, wt, int(min_mutations), int(max_mutations), protected,
                    seen, seed=batch_seed * 100 + draw_index * 10 + rejection_count,
                )
            except RuntimeError:
                continue
            actions.append(slot)
            if anchor is not None:
                available_anchors.remove(anchor)
            break
        else:
            raise RuntimeError(
                f"iid joint policy has no feasible draw for candidate {draw_index}"
            )

    rng.shuffle(actions)
    common_instruction = (
        "Edit the selected measured parent according to the sampled action. "
        "For local refinement, retain all mutation positions and change one or "
        "two target residues. For relocation, revert exactly one mutated site "
        "to WT and introduce one mutation at a previously unmutated legal site. "
        "Use the sampled amino-acid class for the new target residue. Use measured "
        "history and experiential knowledge to choose the legal positions and "
        "concrete residue."
    )
    for label_index, slot in enumerate(actions, 1):
        slot["slot_id"] = f"exchangeable_{label_index}"
        slot["instruction"] = common_instruction
    return actions


TOPOLOGY_ARMS = ("refine", "expand", "contract", "relocate")


def classify_set_relation(parent_mutations, child_mutations):
    """Partition a non-identical bounded edit by its mutation-position sets."""
    parent_positions = set(mutation_map(parent_mutations))
    child_positions = set(mutation_map(child_mutations))
    if child_positions == parent_positions:
        return "refine"
    if parent_positions < child_positions:
        return "expand"
    if child_positions < parent_positions:
        return "contract"
    return "relocate"


def _measured_parent_transitions(records, action=None, residue_class=None):
    """Return auditable child-parent transitions, optionally filtered by arm."""
    transitions = []
    for row in records:
        parent = parse_mutations(row.get("parent_mutations"))
        child = parse_mutations(row.get("mutations"))
        if not parent or not child:
            continue
        topology = row.get("target_edit_topology")
        if topology not in TOPOLOGY_ARMS:
            topology = classify_set_relation(parent, child)
        chemistry = row.get("u75_sampled_class") or row.get("residue_class")
        if action is not None and topology != action:
            continue
        if residue_class is not None and chemistry != residue_class:
            continue
        try:
            parent_reward = float(row.get("parent_reward"))
            child_reward = float(row.get("score"))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(parent_reward) and math.isfinite(child_reward)):
            continue
        transitions.append({
            "parent_mutations": parent,
            "child_mutations": child,
            "parent_reward": parent_reward,
            "child_reward": child_reward,
            "action": topology,
            "residue_class": chemistry,
            "success": child_reward > parent_reward,
        })
    return transitions


def action_context_novelty(records, parent_mutations, action, residue_class):
    """Position-set novelty conditional on an edit action and chemistry class."""
    transitions = _measured_parent_transitions(
        records, action=action, residue_class=residue_class,
    )
    if not transitions:
        return 1.0
    maximum_similarity = max(
        position_jaccard(parent_mutations, item["parent_mutations"])
        for item in transitions
    )
    return float(max(0.0, min(1.0, 1.0 - maximum_similarity)))


def local_beta_ucb_action_details(records, parent, action, residue_class):
    """U75's locally reward-conditioned Beta-UCB action utility."""
    rows = _clean_history(records)
    if not rows:
        raise ValueError("local Beta-UCB requires measured history")
    rewards = [float(row["score"]) for row in rows]
    reward_lo, reward_hi = min(rewards), max(rewards)

    def normalize_reward(value):
        if reward_hi <= reward_lo:
            return 1.0
        return (float(value) - reward_lo) / (reward_hi - reward_lo)

    parent_normalized_reward = normalize_reward(parent["score"])
    all_transitions = _measured_parent_transitions(records)
    arm_transitions = _measured_parent_transitions(
        records, action=action, residue_class=residue_class,
    )
    neighborhood_size = max(4, math.ceil(math.sqrt(len(all_transitions))))
    neighbors = sorted(
        arm_transitions,
        key=lambda item: (
            abs(normalize_reward(item["parent_reward"])
                - parent_normalized_reward),
            signature(item["parent_mutations"]),
            signature(item["child_mutations"]),
        ),
    )[:neighborhood_size]
    successes = sum(bool(item["success"]) for item in neighbors)
    failures = len(neighbors) - successes
    alpha = float(1 + successes)
    beta = float(1 + failures)
    posterior_mean = alpha / (alpha + beta)
    posterior_variance = (
        alpha * beta
        / ((alpha + beta) ** 2 * (alpha + beta + 1.0))
    )
    posterior_std = math.sqrt(posterior_variance)
    novelty = action_context_novelty(
        records, parent["mutations"], action, residue_class,
    )
    utility = min(1.0, posterior_mean + novelty * posterior_std)
    acquisition = parent_normalized_reward + utility
    return {
        "parent_normalized_reward": parent_normalized_reward,
        "action": action,
        "residue_class": residue_class,
        "neighbor_count": len(neighbors),
        "neighborhood_size": neighborhood_size,
        "successes": successes,
        "failures": failures,
        "alpha": alpha,
        "beta": beta,
        "posterior_mean": posterior_mean,
        "posterior_std": posterior_std,
        "novelty": novelty,
        "utility": utility,
        "beta_t": 1.0,
        "acquisition": acquisition,
    }


def _u75_stable_key(seed, *parts):
    payload = "|".join([str(seed), *(str(part) for part in parts)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_joint_action_beta_ucb_slots(
        records, wt, min_mutations, max_mutations, protected=(),
        prior_anchor_positions=(), prior_anchor_targets=None,
        prior_anchor_warmup=False, replicate=0, next_round=2):
    """Build U75 by maximizing one acquisition over parent/action/class."""
    rows = _clean_history(records)
    if not rows:
        return []
    batch_seed = int(replicate) * 100000 + int(next_round) * 100 + 75
    class_offset = (int(next_round) - 2) % len(CHEMISTRY_CLASSES)
    classes = [
        CHEMISTRY_CLASSES[class_offset],
        CHEMISTRY_CLASSES[(class_offset + 1) % len(CHEMISTRY_CLASSES)],
        CHEMISTRY_CLASSES[(class_offset + 2) % len(CHEMISTRY_CLASSES)],
        CHEMISTRY_CLASSES[class_offset],
    ]
    random.Random(batch_seed + 1).shuffle(classes)
    seen = {signature(row["mutations"]) for row in rows}
    observed_positions = {
        position for row in rows for position in mutation_map(row["mutations"])
    }
    protected = set(protected)
    available_anchors = [
        int(position) for position in prior_anchor_positions
        if int(position) not in observed_positions
        and 1 <= int(position) <= len(wt)
        and int(position) not in protected
    ] if prior_anchor_warmup else []
    prior_anchor_targets = prior_anchor_targets or {}
    selected_parents, reservations, actions = set(), set(), []
    detail_cache = {}

    for draw_index, sampled_class in enumerate(classes, 1):
        sampled_class_name, sampled_allowed = sampled_class
        feasible_tokens = []
        for parent in rows:
            parent_signature = signature(parent["mutations"])
            if parent_signature in selected_parents:
                continue
            parent_count = len(mutation_map(parent["mutations"]))
            for action in ("refine", "expand", "relocate"):
                if action == "refine":
                    distances = [
                        distance for distance in (1, 2)
                        if parent_count >= distance
                    ]
                    anchors = [None]
                elif action == "expand":
                    distances = [1] if parent_count < int(max_mutations) else []
                    anchors = list(available_anchors) if available_anchors else [None]
                else:
                    distances = [2] if parent_count >= 1 else []
                    anchors = list(available_anchors) if available_anchors else [None]
                realizations = []
                for distance in distances:
                    for anchor in anchors:
                        if anchor is not None and anchor in prior_anchor_targets:
                            class_name = "prior_example_target"
                            allowed = str(prior_anchor_targets[anchor])
                        else:
                            class_name, allowed = sampled_class_name, sampled_allowed
                        token_seed = int(_u75_stable_key(
                            batch_seed, draw_index, parent_signature, action,
                            sampled_class_name, distance, anchor,
                        )[:15], 16)
                        realizations.append({
                            "slot_id": f"u75_draw_{draw_index}",
                            "operation": "joint_action_beta_ucb",
                            "policy": "joint_action_beta_ucb",
                            "parent_mutations": parent["mutations"],
                            "parent_reward": parent["score"],
                            "min_parent_distance": distance,
                            "max_parent_distance": distance,
                            "edit_contract": "set_relation_topology",
                            "target_edit_topology": action,
                            "require_position_relocation": False,
                            "required_changed_aa_class": class_name,
                            "allowed_changed_aas": allowed,
                            "required_new_positions": (
                                [anchor] if anchor is not None else []
                            ),
                            "u75_sampled_class": sampled_class_name,
                            "u75_anchor_position": anchor,
                            "u75_distance": distance,
                            "u75_batch_seed": batch_seed,
                            "u75_draw_index": draw_index,
                            "u75_token_seed": token_seed,
                        })
                if not realizations:
                    continue
                realizations.sort(key=lambda slot: _u75_stable_key(
                    batch_seed, draw_index, parent_signature, action,
                    sampled_class_name, slot["u75_distance"],
                    slot["u75_anchor_position"],
                ))
                candidate = dict(realizations[0])
                cache_key = (parent_signature, action, sampled_class_name)
                if cache_key not in detail_cache:
                    detail_cache[cache_key] = local_beta_ucb_action_details(
                        rows, parent, action, sampled_class_name,
                    )
                detail = detail_cache[cache_key]
                candidate.update({f"u75_{key}": value for key, value in detail.items()})
                candidate["_u75_realizations"] = realizations
                candidate["u75_tie_key"] = _u75_stable_key(
                    batch_seed, draw_index, parent_signature, action,
                    sampled_class_name,
                )
                feasible_tokens.append(candidate)
        if not feasible_tokens:
            raise RuntimeError(f"U75 has no feasible token for draw {draw_index}")
        feasible_tokens.sort(key=lambda slot: (
            -slot["u75_acquisition"], slot["u75_tie_key"],
        ))
        chosen = None
        for token in feasible_tokens:
            for realization in token.pop("_u75_realizations"):
                realization.update({
                    key: value for key, value in token.items()
                    if key.startswith("u75_")
                    and key not in {
                        "u75_distance", "u75_anchor_position", "u75_token_seed",
                    }
                })
                try:
                    reserved = deterministic_fallback(
                        realization, wt, int(min_mutations),
                        int(max_mutations), protected,
                        seen | reservations, seed=realization["u75_token_seed"],
                    )
                except RuntimeError:
                    continue
                realization["reserved_fallback_mutations"] = reserved["mutations"]
                chosen = realization
                break
            if chosen is not None:
                break
        if chosen is None:
            raise RuntimeError(f"U75 has no supported token for draw {draw_index}")
        actions.append(chosen)
        selected_parents.add(signature(chosen["parent_mutations"]))
        reservations.add(signature(chosen["reserved_fallback_mutations"]))
        anchor = chosen["u75_anchor_position"]
        if anchor is not None:
            available_anchors.remove(anchor)

    for slot in actions:
        own = signature(slot["reserved_fallback_mutations"])
        slot["forbidden_reserved_mutations"] = [
            list(value) for value in sorted(reservations) if value != own
        ]
    actions.sort(key=lambda slot: (
        -slot["u75_acquisition"], signature(slot["parent_mutations"]),
        slot["target_edit_topology"], slot["u75_sampled_class"],
    ))
    instruction = (
        "Propose one unseen legal child of the selected measured parent. Use "
        "exactly the supplied sequence Hamming distance and set-relation topology. "
        "Use the supplied amino-acid class for newly introduced or changed non-WT "
        "residues. Use measured history and experiential knowledge to choose the "
        "concrete legal positions and residues."
    )
    for label_index, slot in enumerate(actions, 1):
        slot["slot_id"] = f"exchangeable_{label_index}"
        slot["instruction"] = instruction
    return actions


def topology_beta_parameters(records):
    """Beta(1,1) posteriors from measured U45 child-versus-parent gains."""
    counts = {
        topology: {"successes": 0, "failures": 0}
        for topology in TOPOLOGY_ARMS
    }
    for row in records:
        if row.get("policy") != "topology_thompson":
            continue
        topology = row.get("ts_topology")
        if topology not in counts:
            continue
        try:
            reward = float(row.get("score"))
            parent_reward = float(row.get("parent_reward"))
        except (TypeError, ValueError):
            continue
        key = "successes" if reward > parent_reward else "failures"
        counts[topology][key] += 1
    return {
        topology: {
            **row,
            "alpha": float(1 + row["successes"]),
            "beta": float(1 + row["failures"]),
        }
        for topology, row in counts.items()
    }


def u59_topology_beta_parameters(records):
    """Beta(1,1) posteriors from measured U59 child-parent improvements."""
    counts = {
        topology: {"successes": 0, "failures": 0}
        for topology in TOPOLOGY_ARMS
    }
    for row in records:
        if row.get("policy") != "ess_topology_thompson_reserved":
            continue
        topology = row.get("u59_topology")
        if topology not in counts:
            continue
        try:
            reward = float(row.get("score"))
            parent_reward = float(row.get("parent_reward"))
        except (TypeError, ValueError):
            continue
        key = "successes" if reward > parent_reward else "failures"
        counts[topology][key] += 1
    return {
        topology: {
            **row,
            "alpha": float(1 + row["successes"]),
            "beta": float(1 + row["failures"]),
        }
        for topology, row in counts.items()
    }


def build_topology_ts_slots(records, wt, min_mutations, max_mutations,
                            protected=(), prior_anchor_positions=(),
                            prior_anchor_targets=None,
                            prior_anchor_warmup=False, replicate=0,
                            next_round=2, visit_weight=0.10,
                            position_weight=0.05, epsilon=0.25):
    """Draw four candidates from one parent law and one topology posterior."""
    best = select_acquisition_parent(records, reward_weight=1.0)
    if best is None:
        return []
    frontier = select_acquisition_parent(
        records, reward_weight=1.0, visit_weight=visit_weight,
        position_weight=position_weight, selected_roots=[best],
    ) or best
    posterior = topology_beta_parameters(records)
    batch_seed = int(replicate) * 100000 + int(next_round) * 100 + 45
    batch_rng = random.Random(batch_seed)
    class_offset = (int(next_round) - 2) % len(CHEMISTRY_CLASSES)
    classes = [
        CHEMISTRY_CLASSES[class_offset],
        CHEMISTRY_CLASSES[(class_offset + 1) % len(CHEMISTRY_CLASSES)],
        CHEMISTRY_CLASSES[(class_offset + 2) % len(CHEMISTRY_CLASSES)],
        CHEMISTRY_CLASSES[class_offset],
    ]
    batch_rng.shuffle(classes)
    seen = {
        signature(row.get("mutations")) for row in records
        if parse_mutations(row.get("mutations"))
    }
    observed_positions = {
        position for row in records for position in mutation_map(row.get("mutations"))
    }
    available_anchors = [
        int(position) for position in prior_anchor_positions
        if int(position) not in observed_positions
        and 1 <= int(position) <= len(wt)
        and int(position) not in set(protected)
    ] if prior_anchor_warmup else []
    prior_anchor_targets = prior_anchor_targets or {}
    actions = []
    for draw_index, sampled_class in enumerate(classes):
        for rejection_count in range(128):
            draw_seed = batch_seed * 1000 + draw_index * 100 + rejection_count
            draw_rng = random.Random(draw_seed)
            parent_mode = "frontier" if draw_rng.random() < float(epsilon) else "best"
            parent = frontier if parent_mode == "frontier" else best
            samples = {
                topology: draw_rng.betavariate(
                    posterior[topology]["alpha"], posterior[topology]["beta"]
                )
                for topology in TOPOLOGY_ARMS
            }
            selected = None
            for topology in sorted(TOPOLOGY_ARMS, key=lambda key: (-samples[key], key)):
                anchor_choices = [None]
                if topology in {"expand", "relocate"} and available_anchors:
                    anchor_choices = list(available_anchors)
                    draw_rng.shuffle(anchor_choices)
                    anchor_choices.append(None)
                for anchor in anchor_choices:
                    if anchor is not None and anchor in prior_anchor_targets:
                        class_name = "prior_example_target"
                        allowed = str(prior_anchor_targets[anchor])
                    else:
                        class_name, allowed = sampled_class
                    slot = {
                        "slot_id": f"ts_draw_{draw_index}",
                        "operation": "topology_ts_edit",
                        "policy": "topology_thompson",
                        "policy_parameters": {
                            "parent_epsilon": float(epsilon),
                            "visit_weight": float(visit_weight),
                            "position_weight": float(position_weight),
                            "topology_prior": "independent_beta_1_1",
                            "topology_credit": "child_reward_strictly_greater_than_parent",
                            "chemistry_distribution": "permuted_round_robin",
                        },
                        "parent_mutations": parent["mutations"],
                        "parent_reward": parent["score"],
                        "selection_score": parent.get("selection_score"),
                        "min_parent_distance": 1,
                        "max_parent_distance": 2,
                        "edit_contract": "set_relation_topology",
                        "target_edit_topology": topology,
                        "require_position_relocation": False,
                        "required_changed_aa_class": class_name,
                        "allowed_changed_aas": allowed,
                        "required_new_positions": [anchor] if anchor is not None else [],
                        "ts_parent_mode": parent_mode,
                        "ts_topology": topology,
                        "ts_batch_seed": batch_seed,
                        "ts_draw_index": draw_index,
                        "ts_rejection_count": rejection_count,
                        "ts_draw_seed": draw_seed,
                        "ts_posterior": posterior,
                        "ts_samples": samples,
                        "ts_sampled_class": sampled_class[0],
                        "ts_anchor_position": anchor,
                    }
                    try:
                        deterministic_fallback(
                            slot, wt, int(min_mutations), int(max_mutations),
                            protected, seen, seed=draw_seed,
                        )
                    except RuntimeError:
                        continue
                    selected = slot
                    break
                if selected is not None:
                    break
            if selected is None:
                continue
            actions.append(selected)
            anchor = selected["ts_anchor_position"]
            if anchor is not None:
                available_anchors.remove(anchor)
            break
        else:
            raise RuntimeError(
                f"topology Thompson policy has no feasible draw {draw_index}"
            )

    batch_rng.shuffle(actions)
    instruction = (
        "Propose one unseen legal child of the measured parent at sequence "
        "Hamming distance one or two. Its mutation-position set must have the "
        "supplied set relation to the parent's mutation-position set. Use the "
        "supplied amino-acid class for every newly introduced or changed non-WT "
        "target residue. Use measured history and experiential knowledge to choose "
        "the concrete legal positions and residues."
    )
    for label_index, slot in enumerate(actions, 1):
        slot["slot_id"] = f"exchangeable_{label_index}"
        slot["instruction"] = instruction
    return actions


def _linear_quantile(values, probability):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("quantile requires at least one value")
    index = (len(ordered) - 1) * float(probability)
    lower = int(math.floor(index))
    upper = int(math.ceil(index))
    if lower == upper:
        return ordered[lower]
    fraction = index - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def tempered_reward_scale(records):
    """Return U47's translation- and scale-equivariant reward temperature."""
    rewards = [row["score"] for row in _clean_history(records)]
    if not rewards:
        return 1e-6
    mean = sum(rewards) / len(rewards)
    sample_variance = (
        sum((reward - mean) ** 2 for reward in rewards)
        / max(1, len(rewards) - 1)
    )
    robust_scale = (
        _linear_quantile(rewards, 0.75) - _linear_quantile(rewards, 0.25)
    ) / 1.349
    return max(math.sqrt(sample_variance), robust_scale, 1e-6)


def tempered_parent_distribution(records, excluded=()):
    """Boltzmann distribution over distinct measured variants."""
    excluded = {signature(value) for value in excluded}
    distinct = {}
    for row in _clean_history(records):
        key = signature(row["mutations"])
        if key not in excluded:
            distinct.setdefault(key, row)
    rows = list(distinct.values())
    if not rows:
        return []
    scale = tempered_reward_scale(records)
    maximum = max(row["score"] for row in rows)
    weighted = [
        (row, math.exp(max(-20.0, min(0.0, (row["score"] - maximum) / scale))))
        for row in rows
    ]
    total = sum(weight for _, weight in weighted)
    return [
        {**row, "probability": weight / total, "temperature": scale}
        for row, weight in weighted
    ]


def effective_sample_size(probabilities):
    """Return inverse concentration for a normalized categorical distribution."""
    total = sum(float(value) for value in probabilities)
    if total <= 0:
        return 0.0
    normalized = [float(value) / total for value in probabilities]
    return 1.0 / sum(value * value for value in normalized)


def ess_reward_temperature(records, target=4):
    """Choose U48's reward temperature by a target effective sample size."""
    distinct = {}
    for row in _clean_history(records):
        distinct.setdefault(signature(row["mutations"]), row)
    rewards = [float(row["score"]) for row in distinct.values()]
    if not rewards:
        return math.inf
    target = min(max(1.0, float(target)), float(len(rewards)))
    maximum = max(rewards)
    if len(rewards) <= target or max(rewards) == min(rewards):
        return math.inf
    top_ties = sum(reward == maximum for reward in rewards)
    if top_ties >= target:
        return 0.0

    def ess_at(temperature):
        weights = [math.exp((reward - maximum) / temperature) for reward in rewards]
        return effective_sample_size(weights)

    high = max(maximum - min(rewards), 1e-12)
    while ess_at(high) < target:
        high *= 2.0
    low = 0.0
    for _ in range(100):
        midpoint = (low + high) / 2.0
        if ess_at(midpoint) < target:
            low = midpoint
        else:
            high = midpoint
    return high


def ess_tempered_parent_distribution(records, excluded=(), target=4):
    """U48 reward distribution calibrated to the adaptive batch capacity."""
    excluded = {signature(value) for value in excluded}
    distinct = {}
    all_rows = _clean_history(records)
    for row in all_rows:
        key = signature(row["mutations"])
        if key not in excluded:
            distinct.setdefault(key, row)
    rows = list(distinct.values())
    if not rows:
        return []
    temperature = ess_reward_temperature(all_rows, target=target)
    maximum = max(float(row["score"]) for row in rows)
    if math.isinf(temperature):
        weights = [1.0] * len(rows)
    elif temperature == 0.0:
        weights = [1.0 if float(row["score"]) == maximum else 0.0 for row in rows]
    else:
        weights = [
            math.exp((float(row["score"]) - maximum) / temperature)
            for row in rows
        ]
    total = sum(weights)
    return [
        {
            **row,
            "probability": weight / total,
            "temperature": temperature,
            "target_ess": min(float(target), float(len({
                signature(item["mutations"]) for item in all_rows
            }))),
        }
        for row, weight in zip(rows, weights)
    ]


def lineage_momentum_scores(records):
    """Return one-step positive lineage extrapolations from measured history."""
    rows = _clean_history(records)
    by_signature = {}
    for row in rows:
        by_signature.setdefault(signature(row["mutations"]), row)
    scores = {}
    for key, row in by_signature.items():
        reward = float(row["score"])
        parent_key = signature(row.get("parent_mutations"))
        parent = by_signature.get(parent_key)
        gain = max(0.0, reward - float(parent["score"])) if parent else 0.0
        scores[key] = reward + gain
    return scores


def measured_transition_pairs(records):
    """Return (measured parent reward, child gain) pairs from history."""
    rows = _clean_history(records)
    distinct = {}
    for row in rows:
        distinct.setdefault(signature(row["mutations"]), row)
    pairs = []
    for child_key, child in distinct.items():
        parent = distinct.get(signature(child.get("parent_mutations")))
        if parent is None or signature(parent["mutations"]) == child_key:
            continue
        pairs.append((
            float(parent["score"]),
            float(child["score"]) - float(parent["score"]),
        ))
    return sorted(pairs)


def measured_transition_records(records):
    """Return deterministic measured parent/child transitions with signatures."""
    rows = _clean_history(records)
    distinct = {}
    for row in rows:
        distinct.setdefault(signature(row["mutations"]), row)
    transitions = []
    for child_key, child in distinct.items():
        parent_key = signature(child.get("parent_mutations"))
        parent = distinct.get(parent_key)
        if parent is None or parent_key == child_key:
            continue
        parent_reward = float(parent["score"])
        transitions.append({
            "parent_reward": parent_reward,
            "gain": float(child["score"]) - parent_reward,
            "parent_signature": parent_key,
            "child_signature": child_key,
        })
    return sorted(
        transitions,
        key=lambda item: (
            item["parent_reward"], item["parent_signature"], item["child_signature"]
        ),
    )


def incumbent_exceedance_details(records, min_transitions=4):
    """Estimate each parent's probability of producing a new measured record."""
    rows = _clean_history(records)
    distinct = {}
    for row in rows:
        distinct.setdefault(signature(row["mutations"]), row)
    transitions = measured_transition_records(rows)
    if not distinct:
        return {}
    incumbent = max(float(row["score"]) for row in distinct.values())
    if len(transitions) < int(min_transitions):
        return {
            key: {
                "incumbent_gap": incumbent - float(row["score"]),
                "neighbor_count": 0,
                "successes": 0,
                "probability": None,
                "score": float(row["score"]),
                "fallback_to_reward": True,
            }
            for key, row in distinct.items()
        }
    neighbor_count = int(math.ceil(math.sqrt(len(transitions))))
    details = {}
    for key, row in distinct.items():
        reward = float(row["score"])
        gap = incumbent - reward
        neighbors = sorted(
            transitions,
            key=lambda item: (
                abs(item["parent_reward"] - reward),
                item["parent_signature"],
                item["child_signature"],
            ),
        )[:neighbor_count]
        successes = sum(float(item["gain"]) > gap for item in neighbors)
        probability = (successes + 1.0) / (neighbor_count + 2.0)
        details[key] = {
            "incumbent_gap": gap,
            "neighbor_count": neighbor_count,
            "successes": successes,
            "probability": probability,
            "score": math.log(probability),
            "fallback_to_reward": False,
        }
    return details


def incumbent_exceedance_scores(records, min_transitions=4):
    """Return U54 acquisition scores, with reward fallback in early rounds."""
    return {
        key: float(detail["score"])
        for key, detail in incumbent_exceedance_details(
            records, min_transitions=min_transitions,
        ).items()
    }


def empirical_ei_details(records, min_transitions=4):
    """Estimate local empirical expected improvement over the incumbent."""
    rows = _clean_history(records)
    distinct = {}
    for row in rows:
        distinct.setdefault(signature(row["mutations"]), row)
    transitions = measured_transition_records(rows)
    if not distinct:
        return {}
    incumbent = max(float(row["score"]) for row in distinct.values())
    if len(transitions) < int(min_transitions):
        return {
            key: {
                "incumbent_gap": incumbent - float(row["score"]),
                "neighbor_count": 0,
                "positive_margins": 0,
                "raw_ei": 0.0,
                "score": float(row["score"]),
                "fallback_to_reward": True,
            }
            for key, row in distinct.items()
        }
    neighbor_count = int(math.ceil(math.sqrt(len(transitions))))
    details = {}
    for key, row in distinct.items():
        reward = float(row["score"])
        gap = incumbent - reward
        neighbors = sorted(
            transitions,
            key=lambda item: (
                abs(item["parent_reward"] - reward),
                item["parent_signature"],
                item["child_signature"],
            ),
        )[:neighbor_count]
        margins = [max(0.0, float(item["gain"]) - gap) for item in neighbors]
        raw_ei = sum(margins) / neighbor_count
        details[key] = {
            "incumbent_gap": gap,
            "neighbor_count": neighbor_count,
            "positive_margins": sum(value > 0.0 for value in margins),
            "raw_ei": raw_ei,
            "score": raw_ei,
            "fallback_to_reward": False,
        }
    if max(detail["raw_ei"] for detail in details.values()) <= 0.0:
        for key, detail in details.items():
            detail["score"] = float(distinct[key]["score"])
            detail["fallback_to_reward"] = True
    return details


def empirical_ei_scores(records, min_transitions=4):
    """Return U55 acquisition scores with exact reward fallbacks."""
    return {
        key: float(detail["score"])
        for key, detail in empirical_ei_details(
            records, min_transitions=min_transitions,
        ).items()
    }


def nonincreasing_isotonic_blocks(pairs):
    """Fit equal-weight non-increasing isotonic blocks with PAVA."""
    grouped = {}
    for x_value, target in pairs:
        x_value = float(x_value)
        total, count = grouped.get(x_value, (0.0, 0))
        grouped[x_value] = (total + float(target), count + 1)
    blocks = []
    for x_value in sorted(grouped):
        total, count = grouped[x_value]
        blocks.append({
            "x_low": x_value,
            "x_high": x_value,
            "total": total,
            "count": count,
            "mean": total / count,
        })
        while len(blocks) >= 2 and blocks[-2]["mean"] < blocks[-1]["mean"]:
            right = blocks.pop()
            left = blocks.pop()
            total = left["total"] + right["total"]
            count = left["count"] + right["count"]
            blocks.append({
                "x_low": left["x_low"],
                "x_high": right["x_high"],
                "total": total,
                "count": count,
                "mean": total / count,
            })
    return blocks


def predict_isotonic_headroom(blocks, reward):
    """Evaluate the fitted step function, clamped beyond observed rewards."""
    if not blocks:
        return 0.0
    reward = float(reward)
    for left, right in zip(blocks, blocks[1:]):
        boundary = (float(left["x_high"]) + float(right["x_low"])) / 2.0
        if reward <= boundary:
            return float(left["mean"])
    return float(blocks[-1]["mean"])


def isotonic_expected_child_scores(records, min_transitions=4):
    """Estimate absolute next-child reward from pooled measured transitions."""
    rows = _clean_history(records)
    distinct = {}
    for row in rows:
        distinct.setdefault(signature(row["mutations"]), row)
    pairs = measured_transition_pairs(rows)
    blocks = (
        nonincreasing_isotonic_blocks(pairs)
        if len(pairs) >= int(min_transitions) else []
    )
    return {
        key: float(row["score"]) + predict_isotonic_headroom(blocks, row["score"])
        for key, row in distinct.items()
    }


def ess_momentum_parent_distribution(records, excluded=(), target=4):
    """ESS-calibrated distribution over U52's lineage-momentum score."""
    all_rows = _clean_history(records)
    momentum = lineage_momentum_scores(all_rows)
    scored = [
        {**row, "score": momentum[signature(row["mutations"])]}
        for row in all_rows
    ]
    excluded = {signature(value) for value in excluded}
    distinct = {}
    original = {}
    for row in all_rows:
        key = signature(row["mutations"])
        original.setdefault(key, row)
        if key not in excluded:
            distinct.setdefault(key, row)
    rows = list(distinct.values())
    if not rows:
        return []
    temperature = ess_reward_temperature(scored, target=target)
    maximum = max(momentum[signature(row["mutations"])] for row in rows)
    if math.isinf(temperature):
        weights = [1.0] * len(rows)
    elif temperature == 0.0:
        weights = [
            1.0 if momentum[signature(row["mutations"])] == maximum else 0.0
            for row in rows
        ]
    else:
        weights = [
            math.exp((momentum[signature(row["mutations"])] - maximum) / temperature)
            for row in rows
        ]
    total = sum(weights)
    return [
        {
            **original[signature(row["mutations"])],
            "probability": weight / total,
            "temperature": temperature,
            "momentum_score": momentum[signature(row["mutations"])],
            "target_ess": min(int(target), len(momentum)),
        }
        for row, weight in zip(rows, weights)
    ]


def ess_isotonic_parent_distribution(records, excluded=(), target=4):
    """ESS-calibrated distribution over U53 expected-child scores."""
    all_rows = _clean_history(records)
    expected = isotonic_expected_child_scores(all_rows)
    scored = [
        {**row, "score": expected[signature(row["mutations"])]}
        for row in all_rows
    ]
    excluded = {signature(value) for value in excluded}
    distinct = {}
    original = {}
    for row in all_rows:
        key = signature(row["mutations"])
        original.setdefault(key, row)
        if key not in excluded:
            distinct.setdefault(key, row)
    rows = list(distinct.values())
    if not rows:
        return []
    temperature = ess_reward_temperature(scored, target=target)
    maximum = max(expected[signature(row["mutations"])] for row in rows)
    if math.isinf(temperature):
        weights = [1.0] * len(rows)
    elif temperature == 0.0:
        weights = [
            1.0 if expected[signature(row["mutations"])] == maximum else 0.0
            for row in rows
        ]
    else:
        weights = [
            math.exp((expected[signature(row["mutations"])] - maximum) / temperature)
            for row in rows
        ]
    total = sum(weights)
    return [
        {
            **original[signature(row["mutations"])],
            "probability": weight / total,
            "temperature": temperature,
            "isotonic_expected_child_score": expected[signature(row["mutations"])],
            "target_ess": min(int(target), len(expected)),
        }
        for row, weight in zip(rows, weights)
    ]


def ess_exceedance_parent_distribution(records, excluded=(), target=4):
    """ESS-calibrated distribution over U54 incumbent-exceedance scores."""
    all_rows = _clean_history(records)
    details = incumbent_exceedance_details(all_rows)
    acquisition = {key: float(value["score"]) for key, value in details.items()}
    scored = [
        {**row, "score": acquisition[signature(row["mutations"])]}
        for row in all_rows
    ]
    excluded = {signature(value) for value in excluded}
    distinct = {}
    original = {}
    for row in all_rows:
        key = signature(row["mutations"])
        original.setdefault(key, row)
        if key not in excluded:
            distinct.setdefault(key, row)
    rows = list(distinct.values())
    if not rows:
        return []
    temperature = ess_reward_temperature(scored, target=target)
    maximum = max(acquisition[signature(row["mutations"])] for row in rows)
    if math.isinf(temperature):
        weights = [1.0] * len(rows)
    elif temperature == 0.0:
        weights = [
            1.0 if acquisition[signature(row["mutations"])] == maximum else 0.0
            for row in rows
        ]
    else:
        weights = [
            math.exp(
                (acquisition[signature(row["mutations"])] - maximum) / temperature
            )
            for row in rows
        ]
    total = sum(weights)
    return [
        {
            **original[signature(row["mutations"])],
            "probability": weight / total,
            "temperature": temperature,
            "incumbent_exceedance_score": acquisition[signature(row["mutations"])],
            "incumbent_exceedance_probability": details[
                signature(row["mutations"])
            ]["probability"],
            "target_ess": min(int(target), len(acquisition)),
        }
        for row, weight in zip(rows, weights)
    ]


def lexicographic_exceedance_parent_distribution(records, excluded=(), target=4):
    """Reward-ESS distribution within the maximum U54 probability tie set."""
    all_rows = _clean_history(records)
    details = incumbent_exceedance_details(all_rows)
    excluded = {signature(value) for value in excluded}
    distinct = {}
    for row in all_rows:
        key = signature(row["mutations"])
        if key not in excluded:
            distinct.setdefault(key, row)
    rows = list(distinct.values())
    if not rows:
        return []
    if all(details[signature(row["mutations"])]["probability"] is None
           for row in rows):
        temperature = ess_reward_temperature(rows, target=target)
        maximum_reward = max(float(row["score"]) for row in rows)
        if math.isinf(temperature):
            weights = [1.0] * len(rows)
        elif temperature == 0.0:
            weights = [
                1.0 if float(row["score"]) == maximum_reward else 0.0
                for row in rows
            ]
        else:
            weights = [
                math.exp((float(row["score"]) - maximum_reward) / temperature)
                for row in rows
            ]
        total = sum(weights)
        return [
            {
                **row,
                "probability": weight / total,
                "temperature": temperature,
                "incumbent_exceedance_score": float(row["score"]),
                "incumbent_exceedance_probability": None,
                "lexicographic_tie_size": len(rows),
                "target_ess": min(int(target), len(rows)),
            }
            for row, weight in zip(rows, weights)
        ]
    maximum_probability = max(
        details[signature(row["mutations"])]["probability"] for row in rows
    )
    ties = [
        row for row in rows
        if details[signature(row["mutations"])]["probability"]
        == maximum_probability
    ]
    temperature = ess_reward_temperature(ties, target=target)
    maximum_reward = max(float(row["score"]) for row in ties)
    if math.isinf(temperature):
        weights = [1.0] * len(ties)
    elif temperature == 0.0:
        weights = [
            1.0 if float(row["score"]) == maximum_reward else 0.0
            for row in ties
        ]
    else:
        weights = [
            math.exp((float(row["score"]) - maximum_reward) / temperature)
            for row in ties
        ]
    total = sum(weights)
    return [
        {
            **row,
            "probability": weight / total,
            "temperature": temperature,
            "incumbent_exceedance_score": details[
                signature(row["mutations"])
            ]["score"],
            "incumbent_exceedance_probability": maximum_probability,
            "lexicographic_tie_size": len(ties),
            "target_ess": min(int(target), len(ties)),
        }
        for row, weight in zip(ties, weights)
    ]


def ess_empirical_ei_parent_distribution(records, excluded=(), target=4):
    """ESS-calibrated distribution over U55 empirical EI scores."""
    all_rows = _clean_history(records)
    details = empirical_ei_details(all_rows)
    acquisition = {key: float(value["score"]) for key, value in details.items()}
    scored = [
        {**row, "score": acquisition[signature(row["mutations"])]}
        for row in all_rows
    ]
    excluded = {signature(value) for value in excluded}
    distinct = {}
    original = {}
    for row in all_rows:
        key = signature(row["mutations"])
        original.setdefault(key, row)
        if key not in excluded:
            distinct.setdefault(key, row)
    rows = list(distinct.values())
    if not rows:
        return []
    temperature = ess_reward_temperature(scored, target=target)
    maximum = max(acquisition[signature(row["mutations"])] for row in rows)
    if math.isinf(temperature):
        weights = [1.0] * len(rows)
    elif temperature == 0.0:
        weights = [
            1.0 if acquisition[signature(row["mutations"])] == maximum else 0.0
            for row in rows
        ]
    else:
        weights = [math.exp(
            (acquisition[signature(row["mutations"])] - maximum) / temperature
        ) for row in rows]
    total = sum(weights)
    return [
        {
            **original[signature(row["mutations"])],
            "probability": weight / total,
            "temperature": temperature,
            "empirical_ei_score": acquisition[signature(row["mutations"])],
            "empirical_ei_raw": details[signature(row["mutations"])]["raw_ei"],
            "target_ess": min(int(target), len(acquisition)),
        }
        for row, weight in zip(rows, weights)
    ]


def lineage_descendant_counts(records):
    """Count unique transitive descendants in the measured single-parent graph."""
    rows = _clean_history(records)
    nodes = {signature(row["mutations"]) for row in rows}
    children = {node: set() for node in nodes}
    for row in rows:
        parent = parse_mutations(row.get("parent_mutations"))
        if not parent:
            continue
        parent_key = signature(parent)
        child_key = signature(row["mutations"])
        if parent_key in nodes and parent_key != child_key:
            children[parent_key].add(child_key)

    def descendants(root):
        found = set()
        stack = list(children.get(root, ()))
        while stack:
            node = stack.pop()
            if node in found or node == root:
                continue
            found.add(node)
            stack.extend(children.get(node, ()))
        return found

    return {node: len(descendants(node)) for node in nodes}


def normalized_local_hamming(first, second):
    """Normalized sequence Hamming distance on positions mutated by either variant."""
    first_map = mutation_map(first)
    second_map = mutation_map(second)
    positions = set(first_map) | set(second_map)
    if not positions:
        return 0.0

    def residue(mapping, other, position):
        if position in mapping:
            return mapping[position][1]
        return other[position][0]

    differences = sum(
        residue(first_map, second_map, position)
        != residue(second_map, first_map, position)
        for position in positions
    )
    return differences / len(positions)


def coverage_diversity_frontier(records, selected=(), eligible_count=None):
    """Return the nondominated low-coverage/high-diversity measured parents."""
    rows = _clean_history(records)
    def mutations_of(item):
        return item.get("mutations") if isinstance(item, dict) else item

    selected_signatures = {signature(mutations_of(item)) for item in selected}
    eligible_signatures = {
        signature(row["mutations"])
        for row in rows[:int(eligible_count)]
    } if eligible_count is not None else None
    candidates = [
        row for row in rows
        if signature(row["mutations"]) not in selected_signatures
        and (eligible_signatures is None
             or signature(row["mutations"]) in eligible_signatures)
    ]
    if not candidates:
        return [], []
    best = rows[0]
    references = [best] + [
        item if isinstance(item, dict) else {"mutations": item}
        for item in selected
    ]
    counts = lineage_descendant_counts(rows)
    trace = []
    for row in candidates:
        key = signature(row["mutations"])
        diversity = min(
            normalized_local_hamming(row["mutations"], reference["mutations"])
            for reference in references
        )
        trace.append({
            "mutations": row["mutations"],
            "descendants": counts.get(key, 0),
            "diversity": diversity,
            "eligible": eligible_signatures is None or key in eligible_signatures,
        })
    frontier_signatures = set()
    for item in trace:
        dominated = any(
            other["descendants"] <= item["descendants"]
            and other["diversity"] >= item["diversity"]
            and (
                other["descendants"] < item["descendants"]
                or other["diversity"] > item["diversity"]
            )
            for other in trace if other is not item
        )
        if not dominated:
            frontier_signatures.add(signature(item["mutations"]))
    frontier = [
        row for row in candidates
        if signature(row["mutations"]) in frontier_signatures
    ]
    return frontier, trace


def reward_coverage_diversity_frontier(records, selected=()):
    """Return the high-reward/low-coverage/high-diversity Pareto frontier."""
    rows = _clean_history(records)
    selected_signatures = {
        signature(item.get("mutations") if isinstance(item, dict) else item)
        for item in selected
    }
    candidates = [
        row for row in rows
        if signature(row["mutations"]) not in selected_signatures
    ]
    if not candidates:
        return [], []
    references = [rows[0]] + [
        item if isinstance(item, dict) else {"mutations": item}
        for item in selected
    ]
    counts = lineage_descendant_counts(rows)
    trace = []
    for row in candidates:
        key = signature(row["mutations"])
        trace.append({
            "mutations": row["mutations"],
            "score": float(row["score"]),
            "descendants": counts.get(key, 0),
            "diversity": min(
                normalized_local_hamming(row["mutations"], ref["mutations"])
                for ref in references
            ),
        })
    frontier_signatures = set()
    for item in trace:
        dominated = any(
            other["score"] >= item["score"]
            and other["descendants"] <= item["descendants"]
            and other["diversity"] >= item["diversity"]
            and (
                other["score"] > item["score"]
                or other["descendants"] < item["descendants"]
                or other["diversity"] > item["diversity"]
            )
            for other in trace if other is not item
        )
        if not dominated:
            frontier_signatures.add(signature(item["mutations"]))
    return [
        row for row in candidates
        if signature(row["mutations"]) in frontier_signatures
    ], trace


def pareto_reward_parent_distribution(records, selected=(), target=4):
    """ESS-calibrated reward sampling on the reward/coverage/diversity frontier."""
    frontier, _ = reward_coverage_diversity_frontier(
        records, selected=selected
    )
    if not frontier:
        return []
    distribution = ess_tempered_parent_distribution(frontier, target=target)
    frontier_size = len({signature(row["mutations"]) for row in frontier})
    return [
        {
            **row,
            "pareto_frontier_size": frontier_size,
            "pareto_target_ess": min(int(target), frontier_size),
        }
        for row in distribution
    ]


def reward_coverage_position_frontier(records, selected=()):
    """High-reward/low-coverage/high-position-novelty Pareto frontier."""
    rows = _clean_history(records)
    selected_signatures = {
        signature(item.get("mutations") if isinstance(item, dict) else item)
        for item in selected
    }
    candidates = [
        row for row in rows
        if signature(row["mutations"]) not in selected_signatures
    ]
    if not candidates:
        return [], []
    references = [rows[0]] + [
        item if isinstance(item, dict) else {"mutations": item}
        for item in selected
    ]
    counts = lineage_descendant_counts(rows)
    trace = []
    for row in candidates:
        key = signature(row["mutations"])
        trace.append({
            "mutations": row["mutations"],
            "score": float(row["score"]),
            "descendants": counts.get(key, 0),
            "position_novelty": min(
                1.0 - position_jaccard(row["mutations"], ref["mutations"])
                for ref in references
            ),
        })
    frontier_signatures = set()
    for item in trace:
        dominated = any(
            other["score"] >= item["score"]
            and other["descendants"] <= item["descendants"]
            and other["position_novelty"] >= item["position_novelty"]
            and (
                other["score"] > item["score"]
                or other["descendants"] < item["descendants"]
                or other["position_novelty"] > item["position_novelty"]
            )
            for other in trace if other is not item
        )
        if not dominated:
            frontier_signatures.add(signature(item["mutations"]))
    return [
        row for row in candidates
        if signature(row["mutations"]) in frontier_signatures
    ], trace


def pareto_reward_position_parent_distribution(records, selected=(), target=4):
    """ESS reward sampling on the reward/coverage/position Pareto frontier."""
    frontier, _ = reward_coverage_position_frontier(
        records, selected=selected
    )
    if not frontier:
        return []
    distribution = ess_tempered_parent_distribution(frontier, target=target)
    frontier_size = len({signature(row["mutations"]) for row in frontier})
    return [
        {
            **row,
            "position_pareto_frontier_size": frontier_size,
            "position_pareto_target_ess": min(int(target), frontier_size),
        }
        for row in distribution
    ]


def median_maxmin_explore_support(records, selected=(), sequence_length=None,
                                  reward_quantile=0.5):
    """Reward-quantile support, max-min diverse against selected batch parents."""
    rows = _clean_history(records)
    distinct = {}
    for row in rows:
        distinct.setdefault(signature(row["mutations"]), row)
    selected_signatures = {
        signature(item.get("mutations") if isinstance(item, dict) else item)
        for item in selected
    }
    candidates = [
        row for key, row in distinct.items() if key not in selected_signatures
    ]
    if not candidates:
        return [], []
    quantile = float(reward_quantile)
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("reward quantile must lie in [0, 1]")
    scores = sorted(float(row["score"]) for row in candidates)
    position = quantile * (len(scores) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    fraction = position - lower
    threshold = scores[lower] + fraction * (scores[upper] - scores[lower])
    eligible = [row for row in candidates if float(row["score"]) >= threshold]
    references = [
        item if isinstance(item, dict) else {"mutations": item}
        for item in selected
    ]
    trace = []
    for row in candidates:
        min_distance = (
            min(mutation_distance(row["mutations"], ref["mutations"])
                for ref in references) / float(sequence_length)
            if references else None
        )
        trace.append({
            "mutations": row["mutations"],
            "score": float(row["score"]),
            "reward_median": threshold,
            "reward_quantile": quantile,
            "reward_threshold": threshold,
            "eligible": row in eligible,
            "min_batch_hamming": min_distance,
        })
    if not references:
        return eligible, trace
    maximum = max(
        item["min_batch_hamming"] for item in trace if item["eligible"]
    )
    support_signatures = {
        signature(item["mutations"]) for item in trace
        if item["eligible"] and item["min_batch_hamming"] == maximum
    }
    return [
        row for row in eligible
        if signature(row["mutations"]) in support_signatures
    ], trace


def _weighted_choice(distribution, rng):
    threshold = rng.random()
    cumulative = 0.0
    for item in distribution:
        cumulative += float(item["probability"])
        if threshold <= cumulative:
            return item
    return distribution[-1]


def sample_tempered_diversity_parents(records, count, seed, ess_calibrated=False,
                                      momentum_ess=False, isotonic_ess=False,
                                      exceedance_ess=False, empirical_ei_ess=False,
                                      lexicographic_exceedance=False,
                                      reward_gated_explore=False,
                                      three_objective_explore=False,
                                      median_maxmin_explore=False,
                                      explore_reward_quantile=0.5,
                                      sequence_length=None,
                                      epsilon_override=None):
    """Sequential no-replacement draws from U47/U48's epsilon mixture."""
    rows = _clean_history(records)
    if not rows:
        return []
    distinct = {}
    for row in rows:
        distinct.setdefault(signature(row["mutations"]), row)
    distinct_rows = list(distinct.values())
    epsilon = (1.0 / math.sqrt(len(rows)) if epsilon_override is None
               else float(epsilon_override))
    rng = random.Random(int(seed))
    selected = []
    draws = []
    for draw_index in range(int(count)):
        if len(selected) < len(distinct_rows):
            excluded = [row["mutations"] for row in selected]
        else:
            excluded = []
        explore = rng.random() < epsilon
        if explore:
            if median_maxmin_explore:
                if sequence_length is None or int(sequence_length) <= 0:
                    raise ValueError(
                        "median max-min exploration requires sequence length"
                    )
                frontier, trace = median_maxmin_explore_support(
                    rows, selected=excluded, sequence_length=int(sequence_length),
                    reward_quantile=explore_reward_quantile,
                )
                if not frontier:
                    frontier, trace = median_maxmin_explore_support(
                        rows, selected=(), sequence_length=int(sequence_length),
                        reward_quantile=explore_reward_quantile,
                    )
            else:
                eligible_count = (max(4, math.ceil(math.sqrt(len(distinct_rows))))
                                  if reward_gated_explore else None)
                frontier_fn = (reward_coverage_diversity_frontier
                               if three_objective_explore else coverage_diversity_frontier)
                frontier_kwargs = ({"selected": excluded} if three_objective_explore else
                                   {"selected": excluded, "eligible_count": eligible_count})
                frontier, trace = frontier_fn(rows, **frontier_kwargs)
                if not frontier:
                    frontier_kwargs = ({} if three_objective_explore else
                                       {"selected": (), "eligible_count": eligible_count})
                    frontier, trace = frontier_fn(rows, **frontier_kwargs)
            frontier = sorted(frontier, key=lambda row: signature(row["mutations"]))
            parent = frontier[rng.randrange(len(frontier))]
            probability = 1.0 / len(frontier)
            mode_trace = trace
        else:
            if lexicographic_exceedance:
                distribution_fn = lexicographic_exceedance_parent_distribution
            elif empirical_ei_ess:
                distribution_fn = ess_empirical_ei_parent_distribution
            elif exceedance_ess:
                distribution_fn = ess_exceedance_parent_distribution
            elif isotonic_ess:
                distribution_fn = ess_isotonic_parent_distribution
            elif momentum_ess:
                distribution_fn = ess_momentum_parent_distribution
            else:
                distribution_fn = (
                    ess_tempered_parent_distribution
                    if ess_calibrated else tempered_parent_distribution
                )
            distribution = distribution_fn(rows, excluded=excluded)
            if not distribution:
                distribution = distribution_fn(rows)
            parent = _weighted_choice(distribution, rng)
            probability = parent["probability"]
            mode_trace = [
                {"mutations": item["mutations"], "probability": item["probability"]}
                for item in distribution
            ]
        canonical_parent = next(
            row for row in distinct_rows
            if signature(row["mutations"]) == signature(parent["mutations"])
        )
        selected.append(canonical_parent)
        draws.append({
            "parent": canonical_parent,
            "mode": "explore" if explore else "exploit",
            "epsilon": epsilon,
            "selection_probability": probability,
            "draw_index": draw_index,
            "mode_trace": mode_trace,
            "explore_eligible_count": (
                max(4, math.ceil(math.sqrt(len(distinct_rows))))
                if reward_gated_explore else (
                    sum(bool(item.get("eligible")) for item in mode_trace)
                    if median_maxmin_explore and explore else len(distinct_rows)
                )
            ),
            "explore_reward_quantile": (
                float(explore_reward_quantile) if median_maxmin_explore else None
            ),
        })
    return draws


def sample_ess_tempered_diversity_parents(records, count, seed):
    """Sequential U48 draws with ESS-calibrated reward exploitation."""
    return sample_tempered_diversity_parents(
        records, count, seed, ess_calibrated=True,
    )


def sample_momentum_ess_diversity_parents(records, count, seed):
    """Sequential U52 draws with lineage-momentum ESS exploitation."""
    return sample_tempered_diversity_parents(
        records, count, seed, momentum_ess=True,
    )


def sample_isotonic_ess_diversity_parents(records, count, seed):
    """Sequential U53 draws with isotonic expected-child ESS exploitation."""
    return sample_tempered_diversity_parents(
        records, count, seed, isotonic_ess=True,
    )


def sample_exceedance_ess_diversity_parents(records, count, seed):
    """Sequential U54 draws with incumbent-exceedance ESS exploitation."""
    return sample_tempered_diversity_parents(
        records, count, seed, exceedance_ess=True,
    )


def sample_empirical_ei_ess_diversity_parents(records, count, seed):
    """Sequential U55 draws with empirical-EI ESS exploitation."""
    return sample_tempered_diversity_parents(
        records, count, seed, empirical_ei_ess=True,
    )


def sample_lexicographic_exceedance_diversity_parents(records, count, seed):
    """Sequential U56 draws with lexicographic exceedance exploitation."""
    return sample_tempered_diversity_parents(
        records, count, seed, lexicographic_exceedance=True,
    )


def sample_lexicographic_exploit_parents(records, count, seed):
    """Sequential U62 draws from U60 exploitation with epsilon fixed to zero."""
    return sample_tempered_diversity_parents(
        records, count, seed, lexicographic_exceedance=True,
        epsilon_override=0.0,
    )


def sample_reward_gated_ess_diversity_parents(records, count, seed):
    """Sequential U57 ESS draws with reward-gated diversity exploration."""
    return sample_tempered_diversity_parents(
        records, count, seed, ess_calibrated=True, reward_gated_explore=True,
    )


def sample_three_objective_ess_diversity_parents(records, count, seed):
    """Sequential U58 ESS draws with a three-objective explore frontier."""
    return sample_tempered_diversity_parents(
        records, count, seed, ess_calibrated=True,
        three_objective_explore=True,
    )


def build_tempered_diversity_slots(records, wt, min_mutations, max_mutations,
                                   protected=(), prior_anchor_positions=(),
                                   prior_anchor_targets=None,
                                   prior_anchor_warmup=False, replicate=0,
                                   next_round=2, ess_calibrated=False,
                                   reserve_fallbacks=False,
                                   reward_gated_explore=False,
                                   three_objective_explore=False):
    """Build four U47--U49/U57 actions from one exchangeable policy."""
    rows = _clean_history(records)
    if not rows:
        return []
    version = 58 if three_objective_explore else (57 if reward_gated_explore else (
        49 if reserve_fallbacks else (48 if ess_calibrated else 47)
    ))
    batch_seed = int(replicate) * 100000 + int(next_round) * 100 + version
    parent_draws = sample_tempered_diversity_parents(
        rows, 4, batch_seed, ess_calibrated=ess_calibrated,
        reward_gated_explore=reward_gated_explore,
        three_objective_explore=three_objective_explore,
    )
    batch_rng = random.Random(batch_seed + 1)
    class_offset = (int(next_round) - 2) % len(CHEMISTRY_CLASSES)
    classes = [
        CHEMISTRY_CLASSES[class_offset],
        CHEMISTRY_CLASSES[(class_offset + 1) % len(CHEMISTRY_CLASSES)],
        CHEMISTRY_CLASSES[(class_offset + 2) % len(CHEMISTRY_CLASSES)],
        CHEMISTRY_CLASSES[class_offset],
    ]
    batch_rng.shuffle(classes)
    seen = {signature(row["mutations"]) for row in rows}
    observed_positions = {
        position for row in rows for position in mutation_map(row["mutations"])
    }
    available_anchors = [
        int(position) for position in prior_anchor_positions
        if int(position) not in observed_positions
        and 1 <= int(position) <= len(wt)
        and int(position) not in set(protected)
    ] if prior_anchor_warmup else []
    prior_anchor_targets = prior_anchor_targets or {}
    actions = []
    reservations = set()
    for draw, sampled_class in zip(parent_draws, classes):
        draw_index = draw["draw_index"]
        draw_seed = batch_seed * 1000 + draw_index
        draw_rng = random.Random(draw_seed)
        parent = draw["parent"]
        parent_count = len(mutation_map(parent["mutations"]))

        def structurally_possible(topology, distance):
            if topology == "refine":
                return parent_count >= distance
            if topology == "expand":
                if parent_count >= int(max_mutations):
                    return False
                return distance == 1 or parent_count >= 1 or (
                    int(max_mutations) - parent_count >= 2
                )
            if topology == "contract":
                if parent_count <= int(min_mutations):
                    return False
                return distance == 1 or parent_count >= 2
            return topology == "relocate" and distance == 2 and parent_count >= 1

        topology_order = [
            topology for topology in TOPOLOGY_ARMS
            if any(structurally_possible(topology, distance) for distance in (1, 2))
        ]
        draw_rng.shuffle(topology_order)
        slot = None
        for topology in topology_order:
            distance_order = [
                distance for distance in (1, 2)
                if structurally_possible(topology, distance)
            ]
            draw_rng.shuffle(distance_order)
            for distance in distance_order:
                if topology in {"expand", "relocate"} and available_anchors:
                    anchor_choices = list(available_anchors)
                    draw_rng.shuffle(anchor_choices)
                else:
                    anchor_choices = [None]
                for anchor in anchor_choices:
                    if anchor is not None and anchor in prior_anchor_targets:
                        class_name = "prior_example_target"
                        allowed = str(prior_anchor_targets[anchor])
                    else:
                        class_name, allowed = sampled_class
                    policy = (
                        "three_objective_ess_reserved" if three_objective_explore else (
                        "reward_gated_ess_reserved" if reward_gated_explore else (
                            "ess_tempered_reserved" if reserve_fallbacks else (
                            "ess_tempered_diversity"
                            if ess_calibrated else "tempered_diversity"
                        )))
                    )
                    candidate_slot = {
                        "slot_id": f"u{version}_draw_{draw_index}",
                        "operation": f"{policy}_edit",
                        "policy": policy,
                        "parent_mutations": parent["mutations"],
                        "parent_reward": parent["score"],
                        "min_parent_distance": distance,
                        "max_parent_distance": distance,
                        "edit_contract": "set_relation_topology",
                        "target_edit_topology": topology,
                        "require_position_relocation": False,
                        "required_changed_aa_class": class_name,
                        "allowed_changed_aas": allowed,
                        "required_new_positions": [anchor] if anchor is not None else [],
                        "u47_parent_mode": draw["mode"],
                        "u47_epsilon": draw["epsilon"],
                        "u47_parent_probability": draw["selection_probability"],
                        "u47_parent_trace": draw["mode_trace"],
                        "u47_topology": topology,
                        "u47_distance": distance,
                        "u47_batch_seed": batch_seed,
                        "u47_draw_index": draw_index,
                        "u47_draw_seed": draw_seed,
                        "u47_sampled_class": sampled_class[0],
                        "u47_anchor_position": anchor,
                    }
                    if ess_calibrated:
                        candidate_slot.update({
                            "u48_parent_mode": draw["mode"],
                            "u48_epsilon": draw["epsilon"],
                            "u48_parent_probability": draw["selection_probability"],
                            "u48_parent_trace": draw["mode_trace"],
                            "u48_target_ess": min(4, len(rows)),
                            "u48_topology": topology,
                            "u48_distance": distance,
                            "u48_batch_seed": batch_seed,
                            "u48_draw_index": draw_index,
                            "u48_draw_seed": draw_seed,
                            "u48_sampled_class": sampled_class[0],
                            "u48_anchor_position": anchor,
                        })
                    try:
                        reserved_candidate = deterministic_fallback(
                            candidate_slot, wt, int(min_mutations), int(max_mutations),
                            protected, seen | reservations, seed=draw_seed,
                        )
                    except RuntimeError:
                        continue
                    if reserve_fallbacks:
                        candidate_slot.update({
                            "reserved_fallback_mutations": reserved_candidate["mutations"],
                            "u49_parent_mode": draw["mode"],
                            "u49_epsilon": draw["epsilon"],
                            "u49_parent_probability": draw["selection_probability"],
                            "u49_parent_trace": draw["mode_trace"],
                            "u49_target_ess": min(4, len(rows)),
                            "u49_topology": topology,
                            "u49_distance": distance,
                            "u49_batch_seed": batch_seed,
                            "u49_draw_index": draw_index,
                            "u49_draw_seed": draw_seed,
                            "u49_sampled_class": sampled_class[0],
                            "u49_anchor_position": anchor,
                        })
                    if reward_gated_explore:
                        candidate_slot.update({
                            "u57_parent_mode": draw["mode"],
                            "u57_epsilon": draw["epsilon"],
                            "u57_parent_probability": draw["selection_probability"],
                            "u57_parent_trace": draw["mode_trace"],
                            "u57_target_ess": min(4, len(rows)),
                            "u57_explore_eligible_count": draw[
                                "explore_eligible_count"
                            ],
                            "u57_topology": topology,
                            "u57_distance": distance,
                            "u57_batch_seed": batch_seed,
                            "u57_draw_index": draw_index,
                            "u57_draw_seed": draw_seed,
                            "u57_sampled_class": sampled_class[0],
                            "u57_anchor_position": anchor,
                        })
                    if three_objective_explore:
                        candidate_slot.update({
                            "u58_parent_mode": draw["mode"],
                            "u58_epsilon": draw["epsilon"],
                            "u58_parent_probability": draw["selection_probability"],
                            "u58_parent_trace": draw["mode_trace"],
                            "u58_target_ess": min(4, len(rows)),
                            "u58_topology": topology,
                            "u58_distance": distance,
                            "u58_batch_seed": batch_seed,
                            "u58_draw_index": draw_index,
                            "u58_draw_seed": draw_seed,
                            "u58_sampled_class": sampled_class[0],
                            "u58_anchor_position": anchor,
                        })
                    slot = candidate_slot
                    break
                if slot is not None:
                    break
            if slot is not None:
                break
        if slot is None:
            raise RuntimeError(f"U{version} has no feasible edit for draw {draw_index}")
        actions.append(slot)
        anchor = slot[
            "u48_anchor_position" if ess_calibrated else "u47_anchor_position"
        ]
        if anchor is not None:
            available_anchors.remove(anchor)
        if reserve_fallbacks:
            reservations.add(signature(slot["reserved_fallback_mutations"]))

    if reserve_fallbacks:
        for slot in actions:
            own = signature(slot["reserved_fallback_mutations"])
            slot["forbidden_reserved_mutations"] = [
                list(value) for value in sorted(reservations) if value != own
            ]

    batch_rng.shuffle(actions)
    instruction = (
        "Propose one unseen legal child of the selected measured parent. Use "
        "exactly the supplied sequence Hamming distance and set-relation topology. "
        "Use the supplied amino-acid class for newly introduced or changed non-WT "
        "residues. Use measured history and experiential knowledge to choose the "
        "concrete legal positions and residues."
    )
    for label_index, slot in enumerate(actions, 1):
        slot["slot_id"] = f"exchangeable_{label_index}"
        slot["instruction"] = instruction
    return actions


def build_ess_tempered_diversity_slots(*args, **kwargs):
    """Build U48 while preserving U47's common edit kernel exactly."""
    return build_tempered_diversity_slots(*args, **kwargs, ess_calibrated=True)


def build_reserved_ess_slots(*args, **kwargs):
    """Build U49 with one distinct within-support reservation per LLM slot."""
    return build_tempered_diversity_slots(
        *args, **kwargs, ess_calibrated=True, reserve_fallbacks=True,
    )


def build_u59_topology_thompson_slots(records, wt, min_mutations,
                                       max_mutations, protected=(),
                                       prior_anchor_positions=(),
                                       prior_anchor_targets=None,
                                       prior_anchor_warmup=False, replicate=0,
                                       next_round=2):
    """Build U59 with U49 parents and one shared topology posterior."""
    rows = _clean_history(records)
    if not rows:
        return []
    parent_seed = int(replicate) * 100000 + int(next_round) * 100 + 49
    batch_seed = int(replicate) * 100000 + int(next_round) * 100 + 59
    parent_draws = sample_ess_tempered_diversity_parents(
        rows, 4, parent_seed,
    )
    posterior = u59_topology_beta_parameters(rows)
    batch_rng = random.Random(parent_seed + 1)
    class_offset = (int(next_round) - 2) % len(CHEMISTRY_CLASSES)
    classes = [
        CHEMISTRY_CLASSES[class_offset],
        CHEMISTRY_CLASSES[(class_offset + 1) % len(CHEMISTRY_CLASSES)],
        CHEMISTRY_CLASSES[(class_offset + 2) % len(CHEMISTRY_CLASSES)],
        CHEMISTRY_CLASSES[class_offset],
    ]
    batch_rng.shuffle(classes)
    seen = {signature(row["mutations"]) for row in rows}
    observed_positions = {
        position for row in rows for position in mutation_map(row["mutations"])
    }
    available_anchors = [
        int(position) for position in prior_anchor_positions
        if int(position) not in observed_positions
        and 1 <= int(position) <= len(wt)
        and int(position) not in set(protected)
    ] if prior_anchor_warmup else []
    prior_anchor_targets = prior_anchor_targets or {}
    actions, reservations = [], set()

    for draw, sampled_class in zip(parent_draws, classes):
        draw_index = draw["draw_index"]
        draw_seed = batch_seed * 1000 + draw_index
        draw_rng = random.Random(draw_seed)
        parent = draw["parent"]
        parent_count = len(mutation_map(parent["mutations"]))

        def structurally_possible(topology, distance):
            if topology == "refine":
                return parent_count >= distance
            if topology == "expand":
                if parent_count >= int(max_mutations):
                    return False
                return distance == 1 or parent_count >= 1 or (
                    int(max_mutations) - parent_count >= 2
                )
            if topology == "contract":
                if parent_count <= int(min_mutations):
                    return False
                return distance == 1 or parent_count >= 2
            return topology == "relocate" and distance == 2 and parent_count >= 1

        feasible = [
            topology for topology in TOPOLOGY_ARMS
            if any(structurally_possible(topology, distance)
                   for distance in (1, 2))
        ]
        samples = {
            topology: draw_rng.betavariate(
                posterior[topology]["alpha"], posterior[topology]["beta"]
            )
            for topology in feasible
        }
        topology_order = sorted(feasible, key=lambda key: (-samples[key], key))
        slot = None
        for topology in topology_order:
            distance_order = [
                distance for distance in (1, 2)
                if structurally_possible(topology, distance)
            ]
            draw_rng.shuffle(distance_order)
            for distance in distance_order:
                if topology in {"expand", "relocate"} and available_anchors:
                    anchor_choices = list(available_anchors)
                    draw_rng.shuffle(anchor_choices)
                else:
                    anchor_choices = [None]
                for anchor in anchor_choices:
                    if anchor is not None and anchor in prior_anchor_targets:
                        class_name = "prior_example_target"
                        allowed = str(prior_anchor_targets[anchor])
                    else:
                        class_name, allowed = sampled_class
                    candidate_slot = {
                        "slot_id": f"u59_draw_{draw_index}",
                        "operation": "ess_topology_thompson_reserved_edit",
                        "policy": "ess_topology_thompson_reserved",
                        "parent_mutations": parent["mutations"],
                        "parent_reward": parent["score"],
                        "min_parent_distance": distance,
                        "max_parent_distance": distance,
                        "edit_contract": "set_relation_topology",
                        "target_edit_topology": topology,
                        "require_position_relocation": False,
                        "required_changed_aa_class": class_name,
                        "allowed_changed_aas": allowed,
                        "required_new_positions": [anchor] if anchor is not None else [],
                        "u59_parent_mode": draw["mode"],
                        "u59_epsilon": draw["epsilon"],
                        "u59_parent_probability": draw["selection_probability"],
                        "u59_parent_trace": draw["mode_trace"],
                        "u59_target_ess": min(4, len(rows)),
                        "u59_topology": topology,
                        "u59_distance": distance,
                        "u59_parent_seed": parent_seed,
                        "u59_batch_seed": batch_seed,
                        "u59_draw_index": draw_index,
                        "u59_draw_seed": draw_seed,
                        "u59_posterior": posterior,
                        "u59_samples": samples,
                        "u59_sampled_class": sampled_class[0],
                        "u59_anchor_position": anchor,
                    }
                    try:
                        reserved = deterministic_fallback(
                            candidate_slot, wt, int(min_mutations),
                            int(max_mutations), protected,
                            seen | reservations, seed=draw_seed,
                        )
                    except RuntimeError:
                        continue
                    candidate_slot["reserved_fallback_mutations"] = reserved[
                        "mutations"
                    ]
                    slot = candidate_slot
                    break
                if slot is not None:
                    break
            if slot is not None:
                break
        if slot is None:
            raise RuntimeError(f"U59 has no feasible edit for draw {draw_index}")
        actions.append(slot)
        anchor = slot["u59_anchor_position"]
        if anchor is not None:
            available_anchors.remove(anchor)
        reservations.add(signature(slot["reserved_fallback_mutations"]))

    for slot in actions:
        own = signature(slot["reserved_fallback_mutations"])
        slot["forbidden_reserved_mutations"] = [
            list(value) for value in sorted(reservations) if value != own
        ]

    batch_rng.shuffle(actions)
    instruction = (
        "Propose one unseen legal child of the selected measured parent. Use "
        "exactly the supplied sequence Hamming distance and set-relation topology. "
        "Use the supplied amino-acid class for newly introduced or changed non-WT "
        "residues. Use measured history and experiential knowledge to choose the "
        "concrete legal positions and residues."
    )
    for label_index, slot in enumerate(actions, 1):
        slot["slot_id"] = f"exchangeable_{label_index}"
        slot["instruction"] = instruction
    return actions


def build_reward_gated_ess_slots(*args, **kwargs):
    """Build U57 with reward-gated diversity and U49's reserved edit law."""
    return build_tempered_diversity_slots(
        *args, **kwargs, ess_calibrated=True, reserve_fallbacks=True,
        reward_gated_explore=True,
    )


def build_three_objective_ess_slots(*args, **kwargs):
    """Build U58 with three-objective exploration and U49's edit law."""
    return build_tempered_diversity_slots(
        *args, **kwargs, ess_calibrated=True, reserve_fallbacks=True,
        three_objective_explore=True,
    )


def build_joint_ess_edit_slots(records, wt, min_mutations, max_mutations,
                               protected=(), prior_anchor_positions=(),
                               prior_anchor_targets=None,
                               prior_anchor_warmup=False, replicate=0,
                               next_round=2, shared_new_position=False,
                               momentum_ess=False, isotonic_headroom=False,
                               incumbent_exceedance=False, empirical_ei=False,
                               lexicographic_exceedance=False,
                               geometry_conditioned=False,
                               no_parent_exploration=False,
                               soft_pareto_geometry=False,
                               topology_semantic_prompt=False,
                               median_maxmin_geometry=False,
                               quartile_maxmin_geometry=False,
                               ess_exploit_geometry=False,
                               mode_conditioned_max_geometry=False,
                               single_residue_refinement=False,
                               active_topology_instruction=False):
    """Build U50--U56 and U60--U69 joint parent/edit policies."""
    rows = _clean_history(records)
    if not rows:
        return []
    version = 69 if active_topology_instruction else (
        68 if single_residue_refinement else (
        67 if mode_conditioned_max_geometry else (
        66 if ess_exploit_geometry else (
        65 if quartile_maxmin_geometry else (64 if median_maxmin_geometry else (
        63 if soft_pareto_geometry else (62 if no_parent_exploration else (
        61 if topology_semantic_prompt else (60 if geometry_conditioned else (
            56 if lexicographic_exceedance else (
        55 if empirical_ei else (54 if incumbent_exceedance else (
        53 if isotonic_headroom else (
        52 if momentum_ess else (51 if shared_new_position else 50)
    ))))))))))))))
    seed_version = 56 if (geometry_conditioned or no_parent_exploration
                          or soft_pareto_geometry or topology_semantic_prompt
                          or median_maxmin_geometry or quartile_maxmin_geometry
                          or ess_exploit_geometry
                          or mode_conditioned_max_geometry
                          or single_residue_refinement
                          or active_topology_instruction) else version
    batch_seed = int(replicate) * 100000 + int(next_round) * 100 + seed_version
    parent_draws = (
        sample_lexicographic_exploit_parents(rows, 4, batch_seed)
        if no_parent_exploration else
        sample_ess_tempered_diversity_parents(rows, 4, batch_seed)
        if ess_exploit_geometry else
        sample_tempered_diversity_parents(
            rows, 4, batch_seed, lexicographic_exceedance=True,
            three_objective_explore=True,
        ) if soft_pareto_geometry else
        sample_tempered_diversity_parents(
            rows, 4, batch_seed, lexicographic_exceedance=True,
            median_maxmin_explore=True, sequence_length=len(wt),
            explore_reward_quantile=0.25 if quartile_maxmin_geometry else 0.5,
        ) if (median_maxmin_geometry or quartile_maxmin_geometry) else
        sample_lexicographic_exceedance_diversity_parents(rows, 4, batch_seed)
        if (lexicographic_exceedance or geometry_conditioned
            or topology_semantic_prompt) else
        sample_empirical_ei_ess_diversity_parents(rows, 4, batch_seed)
        if empirical_ei else
        sample_exceedance_ess_diversity_parents(rows, 4, batch_seed)
        if incumbent_exceedance else
        sample_isotonic_ess_diversity_parents(rows, 4, batch_seed)
        if isotonic_headroom else
        sample_momentum_ess_diversity_parents(rows, 4, batch_seed)
        if momentum_ess else
        sample_ess_tempered_diversity_parents(rows, 4, batch_seed)
    )
    batch_rng = random.Random(batch_seed + 1)
    class_offset = (int(next_round) - 2) % len(CHEMISTRY_CLASSES)
    classes = [
        CHEMISTRY_CLASSES[class_offset],
        CHEMISTRY_CLASSES[(class_offset + 1) % len(CHEMISTRY_CLASSES)],
        CHEMISTRY_CLASSES[(class_offset + 2) % len(CHEMISTRY_CLASSES)],
        CHEMISTRY_CLASSES[class_offset],
    ]
    batch_rng.shuffle(classes)
    seen = {signature(row["mutations"]) for row in rows}
    observed_positions = {
        position for row in rows for position in mutation_map(row["mutations"])
    }
    protected = set(protected)
    available_anchors = [
        int(position) for position in prior_anchor_positions
        if int(position) not in observed_positions
        and 1 <= int(position) <= len(wt)
        and int(position) not in protected
    ] if prior_anchor_warmup else []
    prior_anchor_targets = prior_anchor_targets or {}
    actions, reservations = [], set()

    for draw, sampled_class in zip(parent_draws, classes):
        draw_index = draw["draw_index"]
        draw_seed = batch_seed * 1000 + draw_index
        draw_rng = random.Random(draw_seed)
        parent = draw["parent"]
        parent_count = len(mutation_map(parent["mutations"]))

        if (geometry_conditioned or no_parent_exploration or soft_pareto_geometry
                or topology_semantic_prompt or median_maxmin_geometry
                or quartile_maxmin_geometry or ess_exploit_geometry
                or mode_conditioned_max_geometry
                or single_residue_refinement):
            if parent_count < int(max_mutations):
                action_order = [("expand", 1)]
            elif ((int(min_mutations) == int(max_mutations)
                  or mode_conditioned_max_geometry)
                  and draw["mode"] == "exploit"):
                sampled_distance = (
                    1 if single_residue_refinement
                    else (1 if draw_rng.random() < 0.5 else 2)
                )
                distance_order = [sampled_distance, 3 - sampled_distance]
                action_order = [
                    ("refine", distance) for distance in distance_order
                    if parent_count >= distance
                ]
            else:
                action_order = [("relocate", 2)]
        elif (shared_new_position or momentum_ess or isotonic_headroom
                or incumbent_exceedance or empirical_ei
                or lexicographic_exceedance):
            action_order = [
                ("expand", 1) if parent_count < int(max_mutations)
                else ("relocate", 2)
            ]
        elif draw["mode"] == "exploit":
            sampled_distance = 1 if draw_rng.random() < (2.0 / 3.0) else 2
            distance_order = [sampled_distance, 3 - sampled_distance]
            action_order = [
                ("refine", distance) for distance in distance_order
                if parent_count >= distance
            ]
        else:
            action_order = []
            if parent_count < int(max_mutations):
                action_order.append(("expand", 1))
            if parent_count >= 1:
                action_order.append(("relocate", 2))

        slot = None
        for topology, distance in action_order:
            if topology in {"expand", "relocate"} and available_anchors:
                anchor_choices = list(available_anchors)
                draw_rng.shuffle(anchor_choices)
            else:
                anchor_choices = [None]
            for anchor in anchor_choices:
                if anchor is not None and anchor in prior_anchor_targets:
                    class_name = "prior_example_target"
                    allowed = str(prior_anchor_targets[anchor])
                else:
                    class_name, allowed = sampled_class
                prefix = "u66" if ess_exploit_geometry else (
                    "u65" if quartile_maxmin_geometry else (
                    "u64" if median_maxmin_geometry else (
                    "u63" if soft_pareto_geometry else (
                    "u62" if no_parent_exploration else (
                    "u61" if topology_semantic_prompt else (
                    "u60" if geometry_conditioned else (
                    "u56" if lexicographic_exceedance else (
                    "u55" if empirical_ei else (
                    "u54" if incumbent_exceedance else (
                    "u53" if isotonic_headroom else (
                    "u52" if momentum_ess else (
                    "u51" if shared_new_position else "u50"
                ))))))))))))
                policy = (
                    "ess_exploit_geometry_conditioned"
                    if ess_exploit_geometry else (
                    "quartile_maxmin_geometry_conditioned" if quartile_maxmin_geometry else (
                    "median_maxmin_geometry_conditioned" if median_maxmin_geometry else (
                    "soft_pareto_geometry_conditioned" if soft_pareto_geometry else (
                    "no_exploration_geometry_conditioned"
                    if no_parent_exploration else (
                    "topology_semantic_geometry_conditioned"
                    if topology_semantic_prompt else (
                    "geometry_conditioned_lexicographic"
                    if geometry_conditioned else (
                    "lexicographic_exceedance_new_position"
                    if lexicographic_exceedance else (
                    "empirical_ei_new_position" if empirical_ei else (
                    "incumbent_exceedance_new_position" if incumbent_exceedance else (
                    "isotonic_headroom_new_position" if isotonic_headroom else (
                    "lineage_momentum_new_position" if momentum_ess else (
                    "shared_new_position" if shared_new_position else "joint_ess_edit"
                )))))))))))))
                if mode_conditioned_max_geometry:
                    prefix = "u67"
                    policy = "mode_conditioned_max_geometry"
                if single_residue_refinement:
                    prefix = "u68"
                    policy = "single_residue_refinement"
                if active_topology_instruction:
                    prefix = "u69"
                    policy = "active_topology_instruction"
                candidate_slot = {
                    "slot_id": f"{prefix}_draw_{draw_index}",
                    "operation": policy,
                    "policy": policy,
                    "parent_mutations": parent["mutations"],
                    "parent_reward": parent["score"],
                    "min_parent_distance": distance,
                    "max_parent_distance": distance,
                    "edit_contract": "set_relation_topology",
                    "target_edit_topology": topology,
                    "require_position_relocation": False,
                    "required_changed_aa_class": class_name,
                    "allowed_changed_aas": allowed,
                    "required_new_positions": [anchor] if anchor is not None else [],
                }
                candidate_slot.update({
                    f"{prefix}_parent_mode": draw["mode"],
                    f"{prefix}_epsilon": draw["epsilon"],
                    f"{prefix}_parent_probability": draw["selection_probability"],
                    f"{prefix}_parent_trace": draw["mode_trace"],
                    f"{prefix}_topology": topology,
                    f"{prefix}_distance": distance,
                    f"{prefix}_batch_seed": batch_seed,
                    f"{prefix}_draw_index": draw_index,
                    f"{prefix}_draw_seed": draw_seed,
                    f"{prefix}_sampled_class": sampled_class[0],
                    f"{prefix}_anchor_position": anchor,
                })
                if momentum_ess:
                    candidate_slot["u52_momentum_score"] = lineage_momentum_scores(
                        rows
                    )[signature(parent["mutations"])]
                if isotonic_headroom:
                    candidate_slot["u53_expected_child_score"] = (
                        isotonic_expected_child_scores(rows)[
                            signature(parent["mutations"])
                        ]
                    )
                if incumbent_exceedance:
                    candidate_slot["u54_acquisition_score"] = (
                        incumbent_exceedance_scores(rows)[
                            signature(parent["mutations"])
                        ]
                    )
                if empirical_ei:
                    candidate_slot["u55_acquisition_score"] = empirical_ei_scores(
                        rows
                    )[signature(parent["mutations"])]
                if (lexicographic_exceedance or geometry_conditioned
                        or no_parent_exploration or topology_semantic_prompt
                        or median_maxmin_geometry or quartile_maxmin_geometry) and not (
                            ess_exploit_geometry):
                    detail = incumbent_exceedance_details(rows)[
                        signature(parent["mutations"])
                    ]
                    candidate_slot[f"u{version}_acquisition_score"] = detail["score"]
                    candidate_slot[f"u{version}_exceedance_probability"] = detail[
                        "probability"
                    ]
                try:
                    reservation = deterministic_fallback(
                        candidate_slot, wt, int(min_mutations), int(max_mutations),
                        protected, seen | reservations, seed=draw_seed,
                    )
                except RuntimeError:
                    continue
                candidate_slot["reserved_fallback_mutations"] = reservation["mutations"]
                slot = candidate_slot
                break
            if slot is not None:
                break
        if slot is None:
            raise RuntimeError(
                f"U{version} has no feasible legal edit for draw {draw_index}"
            )
        actions.append(slot)
        reservations.add(signature(slot["reserved_fallback_mutations"]))
        anchor = slot[f"u{version}_anchor_position"]
        if anchor is not None:
            available_anchors.remove(anchor)

    for slot in actions:
        own = signature(slot["reserved_fallback_mutations"])
        slot["forbidden_reserved_mutations"] = [
            list(value) for value in sorted(reservations) if value != own
        ]
    batch_rng.shuffle(actions)
    if topology_semantic_prompt:
        instruction = (
            "Propose one unseen legal child of the selected measured parent under "
            "the supplied exact sequence distance, topology, and amino-acid class. "
            "`refine` preserves the parent's mutated-position set and changes only "
            "residue choices; `expand` preserves all parent mutations and adds a "
            "new mutated position; `relocate` removes a parent mutation and "
            "introduces a mutation at a previously unmutated position. Use measured "
            "history and experiential knowledge to choose the concrete legal "
            "residues and positions."
        )
    elif (shared_new_position or momentum_ess or isotonic_headroom
            or incumbent_exceedance or empirical_ei
            or lexicographic_exceedance) and not (
                geometry_conditioned or no_parent_exploration
                or soft_pareto_geometry or median_maxmin_geometry
                or quartile_maxmin_geometry or ess_exploit_geometry):
        instruction = (
            "Propose one unseen legal child of the selected measured parent. "
            "Introduce a mutation at a position not mutated in the parent under "
            "the supplied exact sequence Hamming distance and set-relation "
            "topology. Use the supplied amino-acid class for the new non-WT "
            "residue. Use measured history and experiential knowledge to choose "
            "the concrete legal position and residue."
        )
    else:
        instruction = (
            "Propose one unseen legal child of the selected measured parent under "
            "the supplied joint search mode, exact sequence Hamming distance, and "
            "set-relation topology. Use the supplied amino-acid class for newly "
            "introduced or changed non-WT residues. Use measured history and "
            "experiential knowledge to choose the concrete positions and residues."
        )
    topology_clauses = {
        "refine": (
            "Active topology `refine`: preserve the parent's mutated-position "
            "set and change exactly the supplied number of residue identities."
        ),
        "expand": (
            "Active topology `expand`: preserve all parent mutations and add "
            "exactly one mutation at a previously WT position."
        ),
        "relocate": (
            "Active topology `relocate`: remove exactly one parent mutation and "
            "add exactly one mutation at a previously WT position."
        ),
    }
    for label_index, slot in enumerate(actions, 1):
        slot["slot_id"] = f"exchangeable_{label_index}"
        if active_topology_instruction:
            slot["instruction"] = (
                "Propose one unseen legal child of the selected measured parent. "
                + topology_clauses[slot["target_edit_topology"]]
                + " Obey the supplied amino-acid class and exact sequence distance. "
                "Use measured history and experiential knowledge to choose the "
                "concrete legal positions and residues."
            )
        else:
            slot["instruction"] = instruction
    return actions


def build_shared_new_position_slots(*args, **kwargs):
    """Build U51 with the same legal new-position contract for every parent."""
    return build_joint_ess_edit_slots(
        *args, **kwargs, shared_new_position=True,
    )


def build_lineage_momentum_new_position_slots(*args, **kwargs):
    """Build U52 with momentum ESS parents and U51's shared edit law."""
    return build_joint_ess_edit_slots(
        *args, **kwargs, shared_new_position=True, momentum_ess=True,
    )


def build_isotonic_headroom_new_position_slots(*args, **kwargs):
    """Build U53 with isotonic ESS parents and U51's shared edit law."""
    return build_joint_ess_edit_slots(
        *args, **kwargs, shared_new_position=True, isotonic_headroom=True,
    )


def build_incumbent_exceedance_new_position_slots(*args, **kwargs):
    """Build U54 with incumbent-exceedance ESS parents and U51 edits."""
    return build_joint_ess_edit_slots(
        *args, **kwargs, shared_new_position=True, incumbent_exceedance=True,
    )


def build_empirical_ei_new_position_slots(*args, **kwargs):
    """Build U55 with empirical-EI ESS parents and U51 edits."""
    return build_joint_ess_edit_slots(
        *args, **kwargs, shared_new_position=True, empirical_ei=True,
    )


def build_lexicographic_exceedance_new_position_slots(*args, **kwargs):
    """Build U56 with lexicographic exceedance parents and U51 edits."""
    return build_joint_ess_edit_slots(
        *args, **kwargs, shared_new_position=True,
        lexicographic_exceedance=True,
    )


def build_geometry_conditioned_lexicographic_slots(*args, **kwargs):
    """Build U60 with exact U56 parents and one geometry-conditioned edit law."""
    return build_joint_ess_edit_slots(
        *args, **kwargs, shared_new_position=True,
        geometry_conditioned=True,
    )


def build_no_exploration_geometry_slots(*args, **kwargs):
    """Build U62 by setting only U60's parent exploration probability to zero."""
    return build_joint_ess_edit_slots(
        *args, **kwargs, shared_new_position=True,
        geometry_conditioned=True, no_parent_exploration=True,
    )


def build_soft_pareto_geometry_slots(*args, **kwargs):
    """Build U63 with U58 exploration support and U60's edit law."""
    return build_joint_ess_edit_slots(
        *args, **kwargs, shared_new_position=True,
        geometry_conditioned=True, soft_pareto_geometry=True,
    )


def build_topology_semantic_geometry_slots(*args, **kwargs):
    """Build U61 with U60 decisions and one explicit topology instruction."""
    return build_joint_ess_edit_slots(
        *args, **kwargs, shared_new_position=True,
        geometry_conditioned=True, topology_semantic_prompt=True,
    )


def build_median_maxmin_geometry_slots(*args, **kwargs):
    """Build U64 with median-gated max-min exploration and U60 edits."""
    return build_joint_ess_edit_slots(
        *args, **kwargs, shared_new_position=True,
        geometry_conditioned=True, median_maxmin_geometry=True,
    )


def build_quartile_maxmin_geometry_slots(*args, **kwargs):
    """Build U65 with lower-quartile-gated max-min exploration and U60 edits."""
    return build_joint_ess_edit_slots(
        *args, **kwargs, shared_new_position=True,
        geometry_conditioned=True, quartile_maxmin_geometry=True,
    )


def build_ess_exploit_geometry_slots(*args, **kwargs):
    """Build U66 with ESS-four reward exploitation and U60 exploration/edits."""
    return build_joint_ess_edit_slots(
        *args, **kwargs, shared_new_position=True,
        geometry_conditioned=True, ess_exploit_geometry=True,
    )


def build_mode_conditioned_max_geometry_slots(*args, **kwargs):
    """Build U67 by applying U60's mode-conditioned law at every maximum."""
    return build_joint_ess_edit_slots(
        *args, **kwargs, shared_new_position=True,
        geometry_conditioned=True, mode_conditioned_max_geometry=True,
    )


def build_single_residue_refinement_slots(*args, **kwargs):
    """Build U68 with U60 topology decisions and exact distance-one refine."""
    return build_joint_ess_edit_slots(
        *args, **kwargs, shared_new_position=True,
        geometry_conditioned=True, single_residue_refinement=True,
    )


def build_active_topology_instruction_slots(*args, **kwargs):
    """Build U69 with U60 decisions and only the active topology clause."""
    return build_joint_ess_edit_slots(
        *args, **kwargs, shared_new_position=True,
        geometry_conditioned=True, active_topology_instruction=True,
    )


def fit_additive_surrogate(records, ridge=0.01, min_rows=5):
    """Fit the in-run additive reward model and expose auditable coefficients."""
    rows = _clean_history(records)
    if len(rows) < min_rows:
        return None
    codes = sorted({code for row in rows for code in parse_mutations(row["mutations"])})
    if not codes:
        return None
    try:
        import numpy as np
    except ImportError:
        return None
    index = {code: i for i, code in enumerate(codes)}
    x = np.zeros((len(rows), len(codes)), dtype=float)
    y = np.asarray([row["score"] for row in rows], dtype=float)
    for i, row in enumerate(rows):
        for code in parse_mutations(row["mutations"]):
            x[i, index[code]] = 1.0
    design = np.column_stack([np.ones(len(rows), dtype=float), x])
    penalty = ridge * np.eye(design.shape[1], dtype=float)
    penalty[0, 0] = 0.0
    try:
        coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    except np.linalg.LinAlgError:
        coefficients = np.linalg.lstsq(design.T @ design + penalty, design.T @ y,
                                       rcond=None)[0]
    predictions = design @ coefficients
    return {
        "intercept": float(coefficients[0]),
        "effects": {code: float(coefficients[i + 1]) for code, i in index.items()},
        "rmse": float(np.sqrt(np.mean((predictions - y) ** 2))),
        "n_rows": len(rows),
    }


def predict_additive_reward(model, mutations):
    """Return prediction and observed-code coverage for one mutation set."""
    if not model:
        return None
    codes = parse_mutations(mutations)
    effects = model["effects"]
    known = [code for code in codes if code in effects]
    return {
        "prediction": float(model["intercept"] + sum(effects[code] for code in known)),
        "known_fraction": float(len(known) / len(codes)) if codes else 1.0,
        "unseen_mutations": [code for code in codes if code not in effects],
    }


def additive_surrogate_context(records, designs=(), effect_limit=12):
    """Compact shared reward context for reward-aware LLM search roles."""
    model = fit_additive_surrogate(records)
    if not model:
        return {"available": False, "reason": "fewer than five scored archive rows"}
    ranked = sorted(model["effects"].items(), key=lambda item: (-item[1], item[0]))
    candidate_predictions = []
    for design in designs or ():
        prediction = predict_additive_reward(model, design.get("mutations"))
        candidate_predictions.append({
            "name": design.get("name", ""),
            "mutations": parse_mutations(design.get("mutations")),
            **prediction,
        })
    return {
        "available": True,
        "training_rows": model["n_rows"],
        "intercept": round(model["intercept"], 6),
        "training_rmse": round(model["rmse"], 6),
        "top_positive_mutation_effects": [
            {"mutation": code, "effect": round(effect, 6)}
            for code, effect in ranked[:effect_limit]
        ],
        "most_negative_mutation_effects": [
            {"mutation": code, "effect": round(effect, 6)}
            for code, effect in list(reversed(ranked))[:effect_limit]
        ],
        "current_candidate_predictions": candidate_predictions,
    }


def archive_surrogate_candidate(records, min_mut, max_mut, seen=(), pool_size=14,
                                ridge=0.01):
    """Select an unseen elite recombination using only this run's paid history.

    Fit an additive mutation-effect model with an unpenalized intercept and a
    weak ridge penalty on mutation coefficients.  The explicit intercept is
    important when the archive mixes mutation counts: subtracting ``y.mean``
    without fitting a baseline biases every mutation coefficient.  Candidate
    combinations are restricted to exact mutations already observed in this
    run, so this remains an archive recombination operator rather than an
    external protein prior or an uncounted oracle query.
    """
    model = fit_additive_surrogate(records, ridge=ridge, min_rows=10)
    if not model:
        return None
    effects = model["effects"]
    codes = sorted(effects)
    ranked = sorted(codes, key=lambda code: (-effects[code], code))
    # Keep one high-effect amino acid per position; alternative amino acids at
    # one position cannot coexist in a physical sequence.
    pool, positions = [], set()
    for code in ranked:
        pos = int(_MUT_RE.fullmatch(code).group(2))
        if pos in positions:
            continue
        pool.append(code)
        positions.add(pos)
        if len(pool) == pool_size:
            break
    seen = set(seen)
    candidates = []
    for count in range(min_mut, min(max_mut, len(pool)) + 1):
        for combo in combinations(pool, count):
            sig = signature(combo)
            if sig in seen:
                continue
            prediction = model["intercept"] + sum(effects[code] for code in combo)
            candidates.append((prediction, sig))
    if not candidates:
        return None
    return list(max(candidates, key=lambda item: (item[0], item[1]))[1])


def ordered_proposer_designs(designs, slots):
    """Protect locked UCB children from an early, LLM-generated archive collision."""
    indexed = list(enumerate(designs, 1))
    if not any(slot.get("policy") == "hierarchical_ucb" for slot in slots):
        return indexed
    order = {slot["slot_id"]: index for index, slot in enumerate(slots)}
    return sorted(
        indexed,
        key=lambda item: (order.get(item[1].get("slot_id"), len(order)), item[0]),
    )


def underused_positions(records, wt_length, protected=(), limit=32):
    counts = Counter()
    for row in records:
        try:
            counts.update(mutation_map(row.get("mutations")).keys())
        except ValueError:
            continue
    legal = [p for p in range(1, wt_length + 1) if p not in set(protected)]
    # Within an equal-visit tier, a golden-ratio permutation spreads the shortlist
    # across the full sequence. Numeric position order made the first global GFP
    # frontier almost entirely residues 1-32, a systematic N-terminal bias.
    phi = 0.6180339887498949
    legal.sort(key=lambda p: (counts[p], (p * phi) % 1.0, p))
    return legal[:limit]


def nearby_underused_positions(records, parent, wt_length, protected=(), radius=16, limit=32):
    """Return least-visited legal positions in a window around a parent motif."""
    parent_positions = set(mutation_map(parent))
    if not parent_positions:
        return underused_positions(records, wt_length, protected, limit)
    counts = Counter()
    for row in records:
        try:
            counts.update(mutation_map(row.get("mutations")).keys())
        except ValueError:
            continue
    protected = set(protected)
    legal = [
        pos for pos in range(1, wt_length + 1)
        if pos not in protected and pos not in parent_positions
        and min(abs(pos - anchor) for anchor in parent_positions) <= radius
    ]
    phi = 0.6180339887498949
    legal.sort(key=lambda pos: (counts[pos], (pos * phi) % 1.0, pos))
    return legal[:limit]


def next_prior_anchor_position(records, parent, anchor_positions, wt_length, protected=()):
    """Choose one least-visited supplied prior position not already in the parent."""
    parent_positions = set(mutation_map(parent))
    protected = set(protected)
    anchors = [
        int(pos) for pos in anchor_positions
        if 1 <= int(pos) <= wt_length and int(pos) not in protected
        and int(pos) not in parent_positions
    ]
    if not anchors:
        return None
    counts = Counter()
    for row in records:
        try:
            counts.update(mutation_map(row.get("mutations")).keys())
        except ValueError:
            continue
    order = {pos: i for i, pos in enumerate(anchors)}
    return min(anchors, key=lambda pos: (counts[pos], order[pos]))


def next_unvisited_prior_anchor_position(records, parent, anchor_positions, wt_length,
                                         protected=()):
    """Choose the first legal supplied anchor that has never been reward-scored."""
    counts = Counter()
    for row in records:
        try:
            counts.update(mutation_map(row.get("mutations")).keys())
        except ValueError:
            continue
    unvisited = [pos for pos in anchor_positions if counts[int(pos)] == 0]
    if not unvisited:
        return None
    return next_prior_anchor_position(records, parent, unvisited, wt_length, protected)


def build_slots(records, wt_length, protected=(), cross_root=False,
                adaptive_beam=False, beam_after=25, balanced_portfolio=False,
                archive_surrogate=False, local_position_widening=False,
                archive_cross_root_hybrid=False,
                unrestricted_slot_chemistry=False,
                prior_anchor_positions=(), prior_anchor_warmup=False,
                prior_anchor_targets=None,
                slot2_count_expansion=False, max_mutations=None,
                unified_parent_acquisition=False, explicit_edit_contracts=False,
                unified_parent_visit_weight=0.35,
                unified_parent_position_weight=0.2,
                unified_parent_slot2_visit_weight=0.0,
                unified_parent_slot2_position_weight=0.0,
                unified_parent_slot3_visit_weight=0.0,
                unified_parent_slot3_position_weight=0.0,
                unified_parent_strong_frontier_first=False,
                unified_slot2_max_distance=1,
                unified_slot2_wide_until_round=0,
                unified_slot2_forced_wide_until_round=0,
                chemistry_stratified_portfolio=False,
                chemistry_bandit_portfolio=False,
                chemistry_bandit_start_round=5,
                hierarchical_thompson=False, hierarchical_ucb=False,
                hierarchical_coarse_classes=False,
                hierarchical_posterior_residue=False,
                hierarchical_five_exchangeable=False,
                exchangeable_epsilon_portfolio=False,
                exchangeable_bounded_portfolio=False,
                u3_parent_bounded_edit=False,
                u3_soft_depth_balance=False,
                u3_soft_topology_balance=False,
                u3_hard_relocation_balance=False,
                iid_joint_epsilon_portfolio=False,
                topology_thompson_portfolio=False,
                topology_thompson_ess_portfolio=False,
                tempered_diversity_portfolio=False,
                ess_tempered_diversity_portfolio=False,
                reserved_ess_portfolio=False,
                reward_gated_diversity_portfolio=False,
                three_objective_diversity_portfolio=False,
                joint_ess_edit_portfolio=False,
                shared_new_position_portfolio=False,
                lineage_momentum_portfolio=False,
                isotonic_headroom_portfolio=False,
                incumbent_exceedance_portfolio=False,
                empirical_ei_portfolio=False,
                lexicographic_exceedance_portfolio=False,
                geometry_conditioned_portfolio=False,
                no_parent_exploration_portfolio=False,
                soft_pareto_geometry_portfolio=False,
                topology_semantic_prompt_portfolio=False,
                median_maxmin_geometry_portfolio=False,
                quartile_maxmin_geometry_portfolio=False,
                ess_exploit_geometry_portfolio=False,
                mode_conditioned_max_geometry_portfolio=False,
                single_residue_refinement_portfolio=False,
                active_topology_instruction_portfolio=False,
                joint_action_beta_ucb_portfolio=False,
                task_calibrated_stratified=False,
                task_relocation_share=None,
                continuous_stagnation_tempering=False,
                protected_core_residual_tempering=False,
                stagnation_ess_min=1.1,
                stagnation_ess_max=2.5,
                stagnation_ess_scale=3.0,
                task_diverse_visit_weight=0.35,
                task_diverse_position_weight=0.20,
                dynamic_three_branch_portfolio=False,
                annealed_core_bridge=False,
                fixed_three_branch_coverage=False,
                covered_residual_three_branch_allocation=False,
                refinement_stagnation_three_branch_controller=False,
                three_branch_counts=None,
                ess2_three_branch_parents=False,
                action_conditional_parent_reuse=False,
                soft_three_branch_edits=False,
                esm2_diverse_parent=False,
                action_exceedance_reward_parents=False,
                randomized_u3_order=False,
                factorial_parent_edit_portfolio=False,
                exchangeable_seed=0,
                hierarchical_seed=0,
                min_mutations=None, wt=None):
    """Return five explicit, heterogeneous search assignments."""
    roots = select_roots(records)
    prior_anchor_targets = prior_anchor_targets or {}
    unused = underused_positions(records, wt_length, protected)
    if not roots:
        themes = [
            "known high-confidence protein prior",
            "packing or fold-stability hypothesis",
            "surface electrostatics or solubility hypothesis",
            "functional-site or dynamics hypothesis",
            "deliberately orthogonal positions/mechanism",
        ]
        return [{
            "slot_id": f"global_{i + 1}", "operation": "global_explore", "parent_mutations": [],
            "parent_reward": None, "max_parent_distance": None,
            "required_new_positions": unused if i == len(themes) - 1 else [],
            "instruction": theme,
        } for i, theme in enumerate(themes)]

    def root(i):
        return roots[min(i, len(roots) - 1)]

    next_round = max((int(r.get("round", 0) or 0) for r in records), default=0) + 1
    aa_classes = list(CHEMISTRY_CLASSES)
    c0 = (next_round - 2) % len(aa_classes)
    slot_aa_classes = [
        aa_classes[c0],
        aa_classes[(c0 + 1) % 3],
        aa_classes[(c0 + 2) % 3],
        aa_classes[c0],
    ]
    if chemistry_stratified_portfolio:
        slot_aa_classes = [
            aa_classes[0],
            aa_classes[0],
            aa_classes[2],
            aa_classes[(next_round - 2) % 2],
        ]
    if chemistry_bandit_portfolio and next_round >= chemistry_bandit_start_round:
        slot_aa_classes = [
            aa_classes[class_id] for class_id in select_chemistry_bandit_classes(records)
        ]
    slot2_distance = unified_slot2_max_distance
    slot2_min_distance = 1
    if unified_slot2_wide_until_round > 0:
        slot2_distance = 2 if next_round <= unified_slot2_wide_until_round else 1
    if (unified_slot2_forced_wide_until_round > 0
            and next_round <= unified_slot2_forced_wide_until_round):
        slot2_min_distance = slot2_distance = 2
    if balanced_portfolio and (
            len(roots) >= 2 or hierarchical_thompson or hierarchical_ucb):
        if hierarchical_thompson or hierarchical_ucb:
            if min_mutations is None or max_mutations is None or wt is None:
                raise ValueError("hierarchical policy requires WT and mutation-count bounds")
            if hierarchical_ucb:
                from mcts_proteinmem.hierarchical_policy import (
                    COARSE_CHEMISTRY_CLASSES, FINE_CHEMISTRY_CLASSES,
                    select_hierarchical_ucb_batch,
                )
                seen_signatures = {
                    signature(row.get("mutations")) for row in records
                    if row.get("mutations") is not None
                }
                reserved_archive = archive_surrogate_candidate(
                    records, int(min_mutations), int(max_mutations), seen_signatures
                ) if archive_surrogate else None
                reserved_signatures = (
                    {signature(reserved_archive)} if reserved_archive is not None else set()
                )
                actions = select_hierarchical_ucb_batch(
                    records, wt, int(min_mutations), int(max_mutations),
                    protected=protected,
                    batch_size=5 if hierarchical_five_exchangeable else 4,
                    kappa=1.0,
                    reserved_signatures=reserved_signatures,
                    chemistry_classes=(
                        COARSE_CHEMISTRY_CLASSES if hierarchical_coarse_classes
                        else FINE_CHEMISTRY_CLASSES
                    ),
                )
                if hierarchical_posterior_residue:
                    from mcts_proteinmem.hierarchical_policy import (
                        select_posterior_residues,
                    )
                    actions = select_posterior_residues(actions, records, kappa=1.0)
                slot_prefix = "hierarchical_ucb"
                score_field = "ucb_score"
            else:
                from mcts_proteinmem.hierarchical_policy import select_hierarchical_batch
                actions = select_hierarchical_batch(
                    records, wt, int(min_mutations), int(max_mutations),
                    protected=protected, batch_size=4,
                    seed=int(hierarchical_seed) * 100 + next_round,
                )
                slot_prefix = "hierarchical_ts"
                score_field = "posterior_sample_score"
            portfolio = []
            operation_names = {
                "refine": "hierarchical_refine",
                "add": "hierarchical_add",
                "relocate": "hierarchical_relocate",
            }
            contracts = {
                "refine": "same_site_residue",
                "add": "one_mutation_addition",
                "relocate": "one_for_one_relocation",
            }
            for index, action in enumerate(actions, 1):
                action_type = action["action_type"]
                target = action["target_position"]
                dropped = action.get("dropped_position")
                class_name = action["residue_class"]
                if action.get("residue_policy"):
                    instruction = (
                        f"apply the posterior-selected {action_type} action at position "
                        f"{target} using the selected residue "
                        f"{action['selected_residue']}; use the shared sequence, history, "
                        "and experiential-knowledge context to explain the proposal"
                    )
                else:
                    instruction = (
                        f"apply the posterior-selected {action_type} action at position {target}; "
                        f"choose the concrete target residue from the {class_name} class using "
                        "the shared sequence, history, and experiential-knowledge context"
                    )
                portfolio.append({
                    "slot_id": f"{slot_prefix}_{index}",
                    "operation": operation_names[action_type],
                    "policy": action["policy"],
                    "policy_parameters": action["policy_parameters"],
                    "action_key": action["action_key"],
                    "feasible_residue_count": action["feasible_residue_count"],
                    "feasible_child_signatures": action["feasible_child_signatures"],
                    "parent_mutations": action["parent_mutations"],
                    "parent_reward": action["parent_reward"],
                    "max_parent_distance": 2 if action_type == "relocate" else 1,
                    "require_position_relocation": action_type == "relocate",
                    "edit_contract": contracts[action_type],
                    "target_position": target,
                    "dropped_position": dropped,
                    "required_new_positions": ([target] if action_type != "refine" else []),
                    "required_changed_positions": ([target] if action_type == "refine" else []),
                    "required_removed_positions": ([dropped] if dropped is not None else []),
                    "required_changed_aa_class": class_name,
                    "allowed_changed_aas": action["allowed_changed_aas"],
                    "selection_score": action[score_field],
                    "posterior_mean": action.get("posterior_mean"),
                    "posterior_std": action.get("posterior_std"),
                    "residue_policy": action.get("residue_policy"),
                    "residue_policy_parameters": action.get("residue_policy_parameters"),
                    "residue_candidate_count": action.get("residue_candidate_count"),
                    "selected_residue": action.get("selected_residue"),
                    "residue_ucb_score": action.get("residue_ucb_score"),
                    "residue_posterior_mean": action.get("residue_posterior_mean"),
                    "residue_posterior_std": action.get("residue_posterior_std"),
                    "reserved_archive_signatures": action.get(
                        "reserved_archive_signatures", []),
                    "instruction": instruction,
                })
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if exchangeable_epsilon_portfolio:
            portfolio = build_exchangeable_epsilon_slots(
                records,
                wt_length,
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
                visit_weight=unified_parent_visit_weight,
                position_weight=unified_parent_position_weight,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if exchangeable_bounded_portfolio:
            portfolio = build_exchangeable_bounded_slots(
                records,
                wt_length,
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
                visit_weight=unified_parent_visit_weight,
                position_weight=unified_parent_position_weight,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if iid_joint_epsilon_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError("iid joint policy requires WT and mutation-count bounds")
            portfolio = build_iid_joint_epsilon_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
                visit_weight=unified_parent_visit_weight,
                position_weight=unified_parent_position_weight,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if topology_thompson_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError("topology Thompson policy requires WT and mutation bounds")
            portfolio = build_topology_ts_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
                visit_weight=unified_parent_visit_weight,
                position_weight=unified_parent_position_weight,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if topology_thompson_ess_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError("ESS topology Thompson policy requires WT and mutation bounds")
            portfolio = build_u59_topology_thompson_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if tempered_diversity_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError("tempered diversity policy requires WT and mutation bounds")
            portfolio = build_tempered_diversity_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if ess_tempered_diversity_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError("ESS-tempered diversity policy requires WT and mutation bounds")
            portfolio = build_ess_tempered_diversity_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if reserved_ess_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError("reserved ESS policy requires WT and mutation bounds")
            portfolio = build_reserved_ess_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if reward_gated_diversity_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError("reward-gated diversity policy requires WT and mutation bounds")
            portfolio = build_reward_gated_ess_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if three_objective_diversity_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError("three-objective diversity policy requires WT and mutation bounds")
            portfolio = build_three_objective_ess_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if joint_ess_edit_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError("joint ESS edit policy requires WT and mutation bounds")
            portfolio = build_joint_ess_edit_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if shared_new_position_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError("shared new-position policy requires WT and mutation bounds")
            portfolio = build_shared_new_position_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if lineage_momentum_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError("lineage momentum policy requires WT and mutation bounds")
            portfolio = build_lineage_momentum_new_position_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if isotonic_headroom_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError("isotonic headroom policy requires WT and mutation bounds")
            portfolio = build_isotonic_headroom_new_position_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if incumbent_exceedance_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError(
                    "incumbent exceedance policy requires WT and mutation bounds"
                )
            portfolio = build_incumbent_exceedance_new_position_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if empirical_ei_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError("empirical EI policy requires WT and mutation bounds")
            portfolio = build_empirical_ei_new_position_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if no_parent_exploration_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError(
                    "no-parent-exploration policy requires WT and mutation bounds"
                )
            portfolio = build_no_exploration_geometry_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if soft_pareto_geometry_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError(
                    "soft-Pareto geometry policy requires WT and mutation bounds"
                )
            portfolio = build_soft_pareto_geometry_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if median_maxmin_geometry_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError(
                    "median max-min geometry policy requires WT and mutation bounds"
                )
            portfolio = build_median_maxmin_geometry_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if quartile_maxmin_geometry_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError(
                    "quartile max-min geometry policy requires WT and mutation bounds"
                )
            portfolio = build_quartile_maxmin_geometry_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if ess_exploit_geometry_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError(
                    "ESS-exploit geometry policy requires WT and mutation bounds"
                )
            portfolio = build_ess_exploit_geometry_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if mode_conditioned_max_geometry_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError(
                    "mode-conditioned maximum geometry policy requires WT and "
                    "mutation bounds"
                )
            portfolio = build_mode_conditioned_max_geometry_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if single_residue_refinement_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError(
                    "single-residue refinement policy requires WT and mutation bounds"
                )
            portfolio = build_single_residue_refinement_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if active_topology_instruction_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError(
                    "active-topology instruction policy requires WT and mutation bounds"
                )
            portfolio = build_active_topology_instruction_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if joint_action_beta_ucb_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError(
                    "joint-action Beta-UCB policy requires WT and mutation bounds"
                )
            portfolio = build_joint_action_beta_ucb_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if task_calibrated_stratified:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError(
                    "task-calibrated stratification requires WT and mutation bounds"
                )
            if task_relocation_share is None:
                raise ValueError("task-calibrated stratification requires relocation share")
            from mcts_proteinmem.principled_three_branch import (
                build_task_calibrated_stratified_slots,
            )
            portfolio = build_task_calibrated_stratified_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
                batch_size=4,
                relocation_share=float(task_relocation_share),
                continuous_stagnation_tempering=(
                    continuous_stagnation_tempering
                ),
                protected_core_residual_tempering=(
                    protected_core_residual_tempering
                ),
                stagnation_ess_min=float(stagnation_ess_min),
                stagnation_ess_max=float(stagnation_ess_max),
                stagnation_ess_scale=float(stagnation_ess_scale),
                diverse_visit_weight=float(task_diverse_visit_weight),
                diverse_position_weight=float(task_diverse_position_weight),
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate",
                    "operation": "surrogate_recombine",
                    "parent_mutations": [],
                    "parent_reward": None,
                    "max_parent_distance": None,
                    "require_position_relocation": False,
                    "required_changed_aa_class": None,
                    "allowed_changed_aas": "",
                    "required_new_positions": [],
                    "selection_score": None,
                    "instruction": (
                        "recombine exact mutations selected from this run's scored archive"
                    ),
                    "policy": (
                        "protected_core_residual_tempering"
                        if protected_core_residual_tempering
                        else (
                            "continuous_stagnation_tempering"
                            if continuous_stagnation_tempering
                            else "task_calibrated_stratified"
                        )
                    ),
                    "action_key": "archive",
                })
            return portfolio
        if annealed_core_bridge:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError(
                    "annealed core-bridge policy requires WT and mutation bounds"
                )
            from mcts_proteinmem.principled_three_branch import (
                build_annealed_core_bridge_slots,
            )
            portfolio = build_annealed_core_bridge_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                replicate=exchangeable_seed,
                next_round=next_round,
                batch_size=5,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate",
                    "operation": "surrogate_recombine",
                    "parent_mutations": [],
                    "parent_reward": None,
                    "max_parent_distance": None,
                    "require_position_relocation": False,
                    "required_changed_aa_class": None,
                    "allowed_changed_aas": "",
                    "required_new_positions": [],
                    "selection_score": None,
                    "instruction": (
                        "recombine exact mutations selected from this run's "
                        "scored archive"
                    ),
                    "policy": "annealed_core_bridge",
                    "action_key": "A",
                    "u101_phase": "early" if next_round <= 7 else "late",
                    "u101_action": "A",
                    "u101_action_ordinal": 1 + sum(
                        row.get("u101_action") == "A" for row in records
                    ),
                    "u101_component": "archive",
                    "u101_requested_topology": "archive_recombine",
                })
            return portfolio
        if dynamic_three_branch_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError(
                    "dynamic three-branch policy requires WT and mutation bounds"
                )
            from mcts_proteinmem.principled_three_branch import (
                build_dynamic_three_branch_slots,
            )
            portfolio = build_dynamic_three_branch_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                replicate=exchangeable_seed,
                next_round=next_round,
                fixed_coverage=fixed_three_branch_coverage,
                covered_residual_allocation=(
                    covered_residual_three_branch_allocation
                ),
                refinement_stagnation_controller=(
                    refinement_stagnation_three_branch_controller
                ),
                fixed_strategy_counts=three_branch_counts,
                reward_parent_target_ess=(2 if ess2_three_branch_parents else 4),
                action_conditional_parent_reuse=action_conditional_parent_reuse,
                soft_three_branch_edits=soft_three_branch_edits,
                esm2_diverse_parent=esm2_diverse_parent,
                action_exceedance_reward_parents=(
                    action_exceedance_reward_parents
                ),
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate",
                    "operation": "surrogate_recombine",
                    "parent_mutations": [],
                    "parent_reward": None,
                    "max_parent_distance": None,
                    "require_position_relocation": False,
                    "required_changed_aa_class": None,
                    "allowed_changed_aas": "",
                    "required_new_positions": [],
                    "selection_score": None,
                    "instruction": (
                        "recombine exact mutations selected from this run's "
                        "scored archive"
                    ),
                })
            return portfolio
        if topology_semantic_prompt_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError(
                    "topology-semantic prompt policy requires WT and mutation bounds"
                )
            portfolio = build_topology_semantic_geometry_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if geometry_conditioned_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError(
                    "geometry-conditioned policy requires WT and mutation bounds"
                )
            portfolio = build_geometry_conditioned_lexicographic_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if lexicographic_exceedance_portfolio:
            if wt is None or min_mutations is None or max_mutations is None:
                raise ValueError(
                    "lexicographic exceedance policy requires WT and mutation bounds"
                )
            portfolio = build_lexicographic_exceedance_new_position_slots(
                records, wt, int(min_mutations), int(max_mutations),
                protected=protected,
                prior_anchor_positions=prior_anchor_positions,
                prior_anchor_targets=prior_anchor_targets,
                prior_anchor_warmup=prior_anchor_warmup,
                replicate=exchangeable_seed,
                next_round=next_round,
            )
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            return portfolio
        if unified_parent_acquisition:
            parents = select_unified_portfolio_parents(
                records,
                exploration_c=unified_parent_visit_weight,
                position_c=unified_parent_position_weight,
                slot2_visit_weight=unified_parent_slot2_visit_weight,
                slot2_position_weight=unified_parent_slot2_position_weight,
                slot3_visit_weight=unified_parent_slot3_visit_weight,
                slot3_position_weight=unified_parent_slot3_position_weight,
                strong_frontier_first=unified_parent_strong_frontier_first,
            )
        else:
            top = select_beam_roots(records, beam_size=2)
            parents = [top[0], top[1], root(0), root(2)] if len(top) == 2 else []
        if len(parents) == 4:
            assignments = [
                ("exploit_best", "local_refine", parents[0], 1, False, slot_aa_classes[0],
                 "one-position controlled neighbor of the highest-reward root"),
                ("exploit_top2", "local_refine", parents[1], slot2_distance,
                 False, slot_aa_classes[1],
                 ("one-position controlled neighbor of rank-2 in the reward archive"
                  if slot2_distance == 1 else
                  "soft one- or two-residue refinement of a high-value alternative root; "
                  "prefer already supported mutation positions")),
                ("counterfactual", "counterfactual", parents[2], 2, True, slot_aa_classes[2],
                 "relocate one mutation to test a causal alternative position"),
                ("frontier_ucb", "frontier_refine", parents[3], 2, True, slot_aa_classes[3],
                 "relocate one mutation while expanding an under-visited high-value frontier"),
            ]
            portfolio = [{
                "slot_id": sid, "operation": op, "parent_mutations": r["mutations"],
                "parent_reward": r["score"], "max_parent_distance": dist,
                "require_position_relocation": relocate,
                "required_changed_aa_class": aa_class[0],
                "allowed_changed_aas": aa_class[1], "required_new_positions": [],
                "selection_score": r.get("selection_score"), "instruction": instruction,
            } for sid, op, r, dist, relocate, aa_class, instruction in assignments]
            if unrestricted_slot_chemistry:
                for slot in portfolio:
                    slot["required_changed_aa_class"] = None
                    slot["allowed_changed_aas"] = ""
            portfolio[1]["min_parent_distance"] = slot2_min_distance
            if (slot2_count_expansion and max_mutations is not None
                    and len(parse_mutations(portfolio[1]["parent_mutations"]))
                    < int(max_mutations)):
                portfolio[1]["edit_contract"] = "one_mutation_addition"
                portfolio[1]["instruction"] = (
                    "retain every parent mutation and add exactly one mutation at a new "
                    "sequence position using the assigned amino-acid class"
                )
            if slot2_min_distance == 2:
                portfolio[1]["instruction"] = (
                    "make exactly two position-level edits to this high-value alternative root; "
                    "the topology may be two retained-site residue changes, one relocation, or "
                    "another legal distance-2 combination"
                )
            if explicit_edit_contracts:
                for slot in portfolio[:2]:
                    slot["edit_contract"] = "same_site_residue"
                    slot["instruction"] = (
                        "change the target amino acid at exactly one existing mutation site; "
                        "preserve the complete mutation-position set"
                    )
                for slot in portfolio[2:4]:
                    slot["edit_contract"] = "one_for_one_relocation"
                    slot["instruction"] = (
                        "remove exactly one parent mutation and add exactly one mutation at a "
                        "different position; preserve every retained target amino acid"
                    )
            if local_position_widening:
                portfolio[2]["required_new_positions"] = nearby_underused_positions(
                    records, portfolio[2]["parent_mutations"], wt_length, protected)
                portfolio[2]["instruction"] += (
                    "; choose the relocated mutation from the supplied under-visited "
                    "positions within ±16 residues of the parent motif"
                )
            anchor_fn = (next_unvisited_prior_anchor_position if prior_anchor_warmup
                         else next_prior_anchor_position)
            anchor = anchor_fn(records, portfolio[2]["parent_mutations"],
                               prior_anchor_positions, wt_length, protected)
            if anchor is not None:
                portfolio[2]["required_new_positions"] = [anchor]
                if anchor in prior_anchor_targets:
                    target = prior_anchor_targets[anchor]
                    portfolio[2]["required_changed_aa_class"] = "prior_example_target"
                    portfolio[2]["allowed_changed_aas"] = target
                    portfolio[2]["instruction"] = (
                        f"relocate one mutation to prior-anchor position {anchor} and use the "
                        f"supplied example target amino acid {target} at that position"
                    )
                elif chemistry_stratified_portfolio or chemistry_bandit_portfolio:
                    chemistry = portfolio[2]["required_changed_aa_class"].replace("_", "-")
                    portfolio[2]["instruction"] = (
                        f"relocate one mutation to prior-anchor position {anchor}; choose the "
                        f"target amino acid from the assigned {chemistry} chemistry "
                        "class using the supplied protein prior and current reward evidence"
                    )
                else:
                    portfolio[2]["required_changed_aa_class"] = None
                    portfolio[2]["allowed_changed_aas"] = ""
                    portfolio[2]["instruction"] = (
                        f"relocate one mutation to prior-anchor position {anchor}; choose the amino "
                        "acid using the supplied protein prior and current reward evidence"
                    )
            if archive_cross_root_hybrid:
                portfolio[2] = {
                    "slot_id": "cross_root", "operation": "cross_root_recombine",
                    "parent_mutations": parents[0]["mutations"],
                    "secondary_parent_mutations": parents[1]["mutations"],
                    "parent_reward": parents[0]["score"],
                    "secondary_parent_reward": parents[1]["score"],
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [],
                    "selection_score": parents[0].get("selection_score"),
                    "instruction": (
                        "recombine retained mutation components from the two "
                        "highest-reward measured roots"
                    ),
                }
            if factorial_parent_edit_portfolio:
                frontier = portfolio[3]
                portfolio[1]["parent_mutations"] = frontier["parent_mutations"]
                portfolio[1]["parent_reward"] = frontier["parent_reward"]
                portfolio[1]["selection_score"] = frontier.get("selection_score")
                portfolio[1]["instruction"] = (
                    "one-position controlled refinement of the novelty-aware "
                    "high-value frontier parent"
                )
            if (u3_parent_bounded_edit or u3_soft_depth_balance
                    or u3_soft_topology_balance or u3_hard_relocation_balance):
                target_depths = [None] * len(portfolio)
                target_topologies = [None] * len(portfolio)
                soft_depth_seed = None
                soft_topology_seed = None
                hard_relocation_assignments = [None] * len(portfolio)
                hard_relocation_seed = None
                if u3_soft_depth_balance:
                    soft_depth_seed = exchangeable_seed * 100000 + next_round * 100 + 41
                    depth_rng = random.Random(soft_depth_seed)
                    target_depths = [1, 1, 2, 2]
                    depth_rng.shuffle(target_depths)
                if u3_soft_topology_balance:
                    soft_topology_seed = exchangeable_seed * 100000 + next_round * 100 + 42
                    topology_rng = random.Random(soft_topology_seed)
                    target_topologies = ["same_site", "same_site", "relocate", "relocate"]
                    topology_rng.shuffle(target_topologies)
                if u3_hard_relocation_balance:
                    hard_relocation_seed = exchangeable_seed * 100000 + next_round * 100 + 43
                    relocation_rng = random.Random(hard_relocation_seed)
                    hard_relocation_assignments = [False, False, True, True]
                    relocation_rng.shuffle(hard_relocation_assignments)
                for slot, target_depth, target_topology, hard_relocation in zip(
                        portfolio, target_depths, target_topologies,
                        hard_relocation_assignments):
                    slot["operation"] = (
                        "u3_soft_depth_edit" if u3_soft_depth_balance else
                        "u3_soft_topology_edit" if u3_soft_topology_balance else
                        "u3_hard_relocation_edit" if u3_hard_relocation_balance else
                        "u3_parent_bounded_edit"
                    )
                    slot["policy"] = (
                        "u3_parent_soft_depth_balance" if u3_soft_depth_balance else
                        "u3_parent_soft_topology_balance" if u3_soft_topology_balance else
                        "u3_parent_hard_relocation_balance" if u3_hard_relocation_balance else
                        "u3_parent_common_bounded_edit"
                    )
                    slot["min_parent_distance"] = 1
                    slot["max_parent_distance"] = 2
                    slot["require_position_relocation"] = False
                    slot.pop("edit_contract", None)
                    if u3_soft_depth_balance:
                        slot["target_parent_distance"] = target_depth
                        slot["soft_depth_batch_seed"] = soft_depth_seed
                    if u3_soft_topology_balance:
                        slot["target_edit_topology"] = target_topology
                        slot["soft_topology_batch_seed"] = soft_topology_seed
                    if u3_hard_relocation_balance:
                        slot["hard_relocation_assignment"] = hard_relocation
                        slot["hard_relocation_batch_seed"] = hard_relocation_seed
                        if hard_relocation:
                            slot["target_edit_topology"] = "relocate"
                            slot["edit_contract"] = "one_for_one_relocation"
                            slot["require_position_relocation"] = True
                    class_name = slot.get("required_changed_aa_class")
                    class_text = (
                        f"; at least one changed target residue must belong to {class_name}"
                        if class_name else ""
                    )
                    anchor_text = (
                        f"; include required position {slot['required_new_positions'][0]}"
                        if slot.get("required_new_positions") else ""
                    )
                    slot["instruction"] = (
                        "make one or two position-level edits to the selected measured parent; "
                        + (
                            f"prefer exactly {target_depth} position-level edit(s), but use the "
                            "other legal depth if needed to produce a unique valid candidate; "
                            if u3_soft_depth_balance else ""
                        )
                        + (
                            "prefer retaining the parent's mutated-position set and changing "
                            "one or two residue identities, but use another legal topology if "
                            "needed for a unique valid candidate; "
                            if target_topology == "same_site" else
                            "prefer dropping at least one parent mutation position and adding at "
                            "least one previously unmutated position, but use another legal "
                            "topology if needed for a unique valid candidate; "
                            if target_topology == "relocate" else ""
                        )
                        + (
                            "drop exactly one parent mutation position and add exactly one "
                            "previously unmutated position; this relocation is mandatory; "
                            if hard_relocation else
                            "choose any unique legal distance-one-to-two edit topology; "
                            if u3_hard_relocation_balance else ""
                        )
                        +
                        "use shared history and experiential knowledge to choose the legal "
                        f"distance, topology, positions, and concrete residues{class_text}{anchor_text}"
                    )
            if randomized_u3_order:
                permutation_seed = exchangeable_seed * 100000 + next_round * 100 + 71
                for original_index, slot in enumerate(portfolio, 1):
                    slot["u71_original_index"] = original_index
                    slot["u71_permutation_seed"] = permutation_seed
                random.Random(permutation_seed).shuffle(portfolio)
                for presented_index, slot in enumerate(portfolio, 1):
                    slot["u71_presented_index"] = presented_index
            if archive_surrogate:
                portfolio.append({
                    "slot_id": "archive_surrogate", "operation": "surrogate_recombine",
                    "parent_mutations": [], "parent_reward": None,
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [], "selection_score": None,
                    "instruction": "recombine exact mutations selected from this run's scored archive",
                })
            else:
                portfolio.append({
                    "slot_id": "cross_root", "operation": "cross_root_recombine",
                    "parent_mutations": parents[0]["mutations"],
                    "secondary_parent_mutations": parents[1]["mutations"],
                    "parent_reward": parents[0]["score"],
                    "secondary_parent_reward": parents[1]["score"],
                    "max_parent_distance": None, "require_position_relocation": False,
                    "required_changed_aa_class": None, "allowed_changed_aas": "",
                    "required_new_positions": [],
                    "selection_score": parents[0].get("selection_score"),
                    "instruction": "recombine retained mutation components from best and position-diverse roots",
                })
            return portfolio
    if adaptive_beam and len(records) >= beam_after:
        beam = select_beam_roots(records, beam_size=5)
        if len(beam) == 5:
            return [{
                "slot_id": f"beam_{i + 1}", "operation": "beam_refine",
                "parent_mutations": r["mutations"], "parent_reward": r["score"],
                "max_parent_distance": 1, "require_position_relocation": False,
                "required_changed_aa_class": aa_classes[(c0 + i) % 3][0],
                "allowed_changed_aas": aa_classes[(c0 + i) % 3][1],
                "required_new_positions": [], "selection_score": r["score"],
                "instruction": (
                    f"one-position neighbor of rank-{i + 1} in the current top-5 archive; "
                    "test a distinct local alternative"
                ),
            } for i, r in enumerate(beam)]
    specs = [
        ("exploit_best", "local_refine", root(0), 1, False, aa_classes[c0],
         "one-position controlled neighbor of the highest-reward root"),
        ("exploit_diverse", "local_refine", root(1), 1, False, aa_classes[(c0 + 1) % 3],
         "one-position neighbor of a position-diverse root"),
        ("counterfactual", "counterfactual", root(0), 2, True, aa_classes[(c0 + 2) % 3],
         "relocate one mutation to test a causal alternative position"),
        ("frontier_ucb", "frontier_refine", root(2), 2, True, aa_classes[c0],
         "relocate one mutation while expanding an under-visited high-value frontier"),
    ]
    slots = [{
        "slot_id": sid, "operation": op, "parent_mutations": r["mutations"],
        "parent_reward": r["score"], "max_parent_distance": dist,
        "require_position_relocation": relocate,
        "required_changed_aa_class": aa_class[0], "allowed_changed_aas": aa_class[1],
        "required_new_positions": [], "selection_score": r.get("selection_score"),
        "instruction": instruction,
    } for sid, op, r, dist, relocate, aa_class, instruction in specs]
    if local_position_widening:
        slots[2]["required_new_positions"] = nearby_underused_positions(
            records, slots[2]["parent_mutations"], wt_length, protected)
        slots[2]["instruction"] += (
            "; choose the relocated mutation from the supplied under-visited "
            "positions within ±16 residues of the parent motif"
        )
    anchor_fn = (next_unvisited_prior_anchor_position if prior_anchor_warmup
                 else next_prior_anchor_position)
    anchor = anchor_fn(records, slots[2]["parent_mutations"], prior_anchor_positions,
                       wt_length, protected)
    if anchor is not None:
        slots[2]["required_new_positions"] = [anchor]
        if anchor in prior_anchor_targets:
            target = prior_anchor_targets[anchor]
            slots[2]["required_changed_aa_class"] = "prior_example_target"
            slots[2]["allowed_changed_aas"] = target
            slots[2]["instruction"] = (
                f"relocate one mutation to prior-anchor position {anchor} and use the "
                f"supplied example target amino acid {target} at that position"
            )
        else:
            slots[2]["required_changed_aa_class"] = None
            slots[2]["allowed_changed_aas"] = ""
            slots[2]["instruction"] = (
                f"relocate one mutation to prior-anchor position {anchor}; choose the amino acid "
                "using the supplied protein prior and current reward evidence"
            )
    if cross_root and len(roots) >= 2:
        slots[3].update({
            "slot_id": "cross_root", "operation": "cross_root_recombine",
            "parent_mutations": root(0)["mutations"],
            "secondary_parent_mutations": root(1)["mutations"],
            "parent_reward": root(0)["score"], "secondary_parent_reward": root(1)["score"],
            "max_parent_distance": None, "require_position_relocation": False,
            "required_changed_aa_class": None, "allowed_changed_aas": "",
            "instruction": "recombine retained mutation components from both distinct roots",
        })
    slots.append({
        "slot_id": "global_explore", "operation": "global_explore", "parent_mutations": [],
        "parent_reward": None, "max_parent_distance": None, "required_new_positions": unused,
        "instruction": "independent hypothesis using at least one under-explored position",
    })
    return slots


def validate_slot(candidate, slot, min_mut, max_mut, previous_signatures=()):
    muts = parse_mutations(candidate.get("mutations"))
    if candidate.get("slot_id") != slot["slot_id"]:
        raise ValueError(f"expected slot_id={slot['slot_id']}")
    if not min_mut <= len(muts) <= max_mut:
        raise ValueError(f"mutation count {len(muts)} outside [{min_mut}, {max_mut}]")
    if signature(muts) in set(previous_signatures):
        raise ValueError("exact repeat of a previously scored variant")
    forbidden_reservations = {
        signature(value) for value in slot.get("forbidden_reserved_mutations", [])
    }
    if signature(muts) in forbidden_reservations:
        raise ValueError("candidate consumes another slot's reserved fallback")
    parent = slot.get("parent_mutations") or []
    if parent:
        if slot.get("operation") == "cross_root_recombine":
            secondary = slot.get("secondary_parent_mutations") or []
            child_codes = set(signature(muts))
            first_codes, second_codes = set(signature(parent)), set(signature(secondary))
            if not (child_codes & first_codes) or not (child_codes & second_codes):
                raise ValueError("cross-root child must retain at least one exact mutation from each parent")
            if child_codes in (first_codes, second_codes):
                raise ValueError("cross-root child is identical to one parent")
        else:
            dist = mutation_distance(parent, muts)
            min_distance = int(slot.get("min_parent_distance", 1))
            if not min_distance <= dist <= int(slot["max_parent_distance"]):
                raise ValueError(
                    f"child-parent distance {dist} outside "
                    f"[{min_distance}, {slot['max_parent_distance']}]"
                )
        parent_map, child_map = mutation_map(parent), mutation_map(muts)
        removed = set(parent_map) - set(child_map)
        added = set(child_map) - set(parent_map)
        changed = {
            pos for pos in set(parent_map) & set(child_map)
            if parent_map[pos][1] != child_map[pos][1]
        }
        contract = slot.get("edit_contract")
        if contract == "set_relation_topology":
            observed_topology = classify_set_relation(parent, muts)
            if observed_topology != slot.get("target_edit_topology"):
                raise ValueError(
                    f"set-relation topology {observed_topology} does not match "
                    f"{slot.get('target_edit_topology')}"
                )
        if contract == "same_site_residue" and (
                removed or added or len(changed) != 1):
            raise ValueError(
                "same-site residue contract requires exactly one target-AA change and "
                "an unchanged mutation-position set")
        if contract == "same_site_bounded" and (
                removed or added or not 1 <= len(changed) <= 2):
            raise ValueError(
                "bounded same-site contract requires one or two target-AA changes "
                "and an unchanged mutation-position set")
        if contract == "one_for_one_relocation" and not (
                len(removed) == 1 and len(added) == 1 and not changed):
            raise ValueError(
                "one-for-one relocation contract requires exactly one removed position, "
                "one added position, and unchanged retained residues")
        if contract == "one_mutation_addition" and not (
                not removed and len(added) == 1 and not changed):
            raise ValueError(
                "one-mutation addition contract requires every parent mutation to be "
                "retained and exactly one new position to be added")
        if slot.get("require_position_relocation") and set(parent_map) == set(child_map):
            raise ValueError("slot requires relocating at least one mutated position")
        required_changed = set(slot.get("required_changed_positions") or [])
        if required_changed and not required_changed <= changed:
            raise ValueError("child omitted the posterior-selected changed position")
        required_removed = set(slot.get("required_removed_positions") or [])
        if required_removed and not required_removed <= removed:
            raise ValueError("child omitted the posterior-selected dropped position")
        allowed = set(slot.get("allowed_changed_aas") or "")
        changed_child_aas = {
            aa for pos, (_, aa) in child_map.items()
            if parent_map.get(pos, (None, None))[1] != aa
        }
        chemistry_is_vacuous = (
            contract == "set_relation_topology"
            and slot.get("target_edit_topology") == "contract"
            and not changed_child_aas
        )
        if allowed and not chemistry_is_vacuous and not (changed_child_aas & allowed):
            raise ValueError(f"changed child residues omit required AA class {slot.get('required_changed_aa_class')}")
    required = set(slot.get("required_new_positions") or [])
    if required and not (set(mutation_map(muts)) & required):
        raise ValueError("global exploration omitted every required under-explored position")
    return True


def deterministic_fallback(slot, wt, min_mut, max_mut, protected, seen, seed):
    """Produce a legal unique child when repeated LLM formatting failures under-fill a round."""
    rng = random.Random(seed)
    protected = set(protected)
    parent = mutation_map(slot.get("parent_mutations") or [])
    required = list(slot.get("required_new_positions") or [])
    reserved = slot.get("reserved_fallback_mutations")
    if reserved and signature(reserved) not in set(seen):
        return {
            "slot_id": slot["slot_id"],
            "name": f"fallback_{slot['slot_id']}",
            "mutations": list(parse_mutations(reserved)),
            "rationale": "pre-reserved legal fallback within the sampled support",
        }
    if slot.get("policy") in {
            "exchangeable_bounded_epsilon_greedy", "u3_parent_common_bounded_edit",
            "u3_parent_soft_depth_balance", "u3_parent_soft_topology_balance",
            "u3_parent_hard_relocation_balance", "iid_joint_epsilon_greedy",
            "topology_thompson", "tempered_diversity",
            "ess_topology_thompson_reserved",
            "ess_tempered_diversity",
            "ess_tempered_reserved", "reward_gated_ess_reserved",
            "three_objective_ess_reserved",
            "joint_ess_edit", "shared_new_position",
            "lineage_momentum_new_position", "isotonic_headroom_new_position",
            "incumbent_exceedance_new_position",
            "empirical_ei_new_position",
            "lexicographic_exceedance_new_position",
            "geometry_conditioned_lexicographic",
            "no_exploration_geometry_conditioned",
            "soft_pareto_geometry_conditioned",
            "topology_semantic_geometry_conditioned",
            "median_maxmin_geometry_conditioned",
            "quartile_maxmin_geometry_conditioned",
            "ess_exploit_geometry_conditioned",
            "mode_conditioned_max_geometry",
            "single_residue_refinement",
            "active_topology_instruction",
            "joint_action_beta_ucb",
            "principled_three_branch", "annealed_core_bridge",
            } and parent:
        positions = list(range(1, len(wt) + 1))
        rng.shuffle(positions)
        required_set = set(required)
        positions.sort(key=lambda position: position not in required_set)
        allowed = set(slot.get("allowed_changed_aas") or ALPHABET)
        actions = {}
        for position in positions:
            if position in protected:
                continue
            old_target = parent.get(position, (wt[position - 1], wt[position - 1]))[1]
            targets = [aa for aa in ALPHABET if aa not in (wt[position - 1], old_target)]
            rng.shuffle(targets)
            targets.sort(key=lambda aa: aa not in allowed)
            if position in parent:
                targets.append(None)
            actions[position] = targets

        def candidate_with(*changes):
            child = dict(parent)
            for position, target in changes:
                if target is None:
                    child.pop(position, None)
                else:
                    child[position] = (wt[position - 1], target)
            mutations = [
                f"{source}{position}{target}"
                for position, (source, target) in sorted(child.items())
            ]
            candidate = {
                "name": f"fallback_{slot['slot_id']}_{seed}",
                "slot_id": slot["slot_id"],
                "operation": slot["operation"],
                "mutations": mutations,
                "rationale": "Deterministic fallback within the shared distance-one-to-two support.",
            }
            try:
                validate_slot(candidate, slot, min_mut, max_mut, seen)
            except ValueError:
                return None
            return candidate

        def first_distance_one():
            for position in positions:
                for target in actions.get(position, []):
                    candidate = candidate_with((position, target))
                    if candidate is not None:
                        return candidate
            return None

        def first_distance_two():
            for first_index, first_position in enumerate(positions):
                for second_position in positions[first_index + 1:]:
                    for first_target in actions.get(first_position, []):
                        for second_target in actions.get(second_position, []):
                            candidate = candidate_with(
                                (first_position, first_target),
                                (second_position, second_target),
                            )
                            if candidate is not None:
                                return candidate
            return None

        def first_same_site():
            parent_positions = [position for position in positions if position in parent]
            for position in parent_positions:
                for target in actions.get(position, []):
                    if target is None:
                        continue
                    candidate = candidate_with((position, target))
                    if candidate is not None:
                        return candidate
            for first_index, first_position in enumerate(parent_positions):
                for second_position in parent_positions[first_index + 1:]:
                    for first_target in actions.get(first_position, []):
                        if first_target is None:
                            continue
                        for second_target in actions.get(second_position, []):
                            if second_target is None:
                                continue
                            candidate = candidate_with(
                                (first_position, first_target),
                                (second_position, second_target),
                            )
                            if candidate is not None:
                                return candidate
            return None

        def first_relocation():
            parent_positions = [position for position in positions if position in parent]
            new_positions = [position for position in positions if position not in parent]
            for removed_position in parent_positions:
                for added_position in new_positions:
                    for target in actions.get(added_position, []):
                        if target is None:
                            continue
                        candidate = candidate_with(
                            (removed_position, None), (added_position, target)
                        )
                        if candidate is not None:
                            return candidate
            return None

        def first_expand(distance):
            parent_positions = [position for position in positions if position in parent]
            new_positions = [position for position in positions if position not in parent]
            if distance == 1:
                for added in new_positions:
                    for target in actions.get(added, []):
                        if target is None:
                            continue
                        candidate = candidate_with((added, target))
                        if candidate is not None:
                            return candidate
                return None
            for added in new_positions:
                for changed in parent_positions:
                    for added_target in actions.get(added, []):
                        if added_target is None:
                            continue
                        for changed_target in actions.get(changed, []):
                            if changed_target is None:
                                continue
                            candidate = candidate_with(
                                (added, added_target), (changed, changed_target)
                            )
                            if candidate is not None:
                                return candidate
            for first_index, first in enumerate(new_positions):
                for second in new_positions[first_index + 1:]:
                    for first_target in actions.get(first, []):
                        if first_target is None:
                            continue
                        for second_target in actions.get(second, []):
                            if second_target is None:
                                continue
                            candidate = candidate_with(
                                (first, first_target), (second, second_target)
                            )
                            if candidate is not None:
                                return candidate
            return None

        def first_contract(distance):
            parent_positions = [position for position in positions if position in parent]
            if distance == 1:
                for removed_position in parent_positions:
                    candidate = candidate_with((removed_position, None))
                    if candidate is not None:
                        return candidate
                return None
            for removed_position in parent_positions:
                for changed_position in parent_positions:
                    if changed_position == removed_position:
                        continue
                    for changed_target in actions.get(changed_position, []):
                        if changed_target is None:
                            continue
                        candidate = candidate_with(
                            (removed_position, None),
                            (changed_position, changed_target),
                        )
                        if candidate is not None:
                            return candidate
            for first_index, first in enumerate(parent_positions):
                for second in parent_positions[first_index + 1:]:
                    candidate = candidate_with((first, None), (second, None))
                    if candidate is not None:
                        return candidate
            return None

        exact_topology = slot.get("target_edit_topology")
        if (slot.get("policy") in {
                "tempered_diversity", "ess_tempered_diversity",
                "ess_tempered_reserved", "reward_gated_ess_reserved",
                "three_objective_ess_reserved",
                "joint_ess_edit", "shared_new_position",
                "lineage_momentum_new_position", "isotonic_headroom_new_position",
                "incumbent_exceedance_new_position", "empirical_ei_new_position",
                "lexicographic_exceedance_new_position",
                "geometry_conditioned_lexicographic",
                "no_exploration_geometry_conditioned",
                "soft_pareto_geometry_conditioned"}
                | {"topology_semantic_geometry_conditioned",
                   "median_maxmin_geometry_conditioned",
                   "quartile_maxmin_geometry_conditioned",
                   "ess_exploit_geometry_conditioned",
                   "mode_conditioned_max_geometry",
                   "single_residue_refinement",
                   "active_topology_instruction",
                   "joint_action_beta_ucb",
                   "principled_three_branch", "annealed_core_bridge"}
                and exact_topology in TOPOLOGY_ARMS):
            exact_distance = int(slot.get("min_parent_distance", 1))
            if exact_topology == "refine":
                candidate = first_same_site()
                if candidate is not None and mutation_distance(
                        slot["parent_mutations"], candidate["mutations"]) == exact_distance:
                    return candidate
                if exact_distance == 2:
                    parent_positions = [position for position in positions if position in parent]
                    for first_index, first in enumerate(parent_positions):
                        for second in parent_positions[first_index + 1:]:
                            for first_target in actions.get(first, []):
                                if first_target is None:
                                    continue
                                for second_target in actions.get(second, []):
                                    if second_target is None:
                                        continue
                                    candidate = candidate_with(
                                        (first, first_target), (second, second_target)
                                    )
                                    if candidate is not None:
                                        return candidate
            elif exact_topology == "expand":
                candidate = first_expand(exact_distance)
                if candidate is not None:
                    return candidate
            elif exact_topology == "contract":
                candidate = first_contract(exact_distance)
                if candidate is not None:
                    return candidate
            elif exact_distance == 2:
                candidate = first_relocation()
                if candidate is not None:
                    return candidate
            raise RuntimeError(
                f"sampled topology-distance support exhausted for {slot['slot_id']}"
            )

        target_topology = slot.get("target_edit_topology")
        if target_topology in {"same_site", "relocate", "soft_refine", "soft_relocate"}:
            if target_topology == "soft_refine":
                topology_order = ["same_site", "distance"]
            elif target_topology == "soft_relocate":
                topology_order = ["relocate", "distance"]
            else:
                topology_order = [
                    target_topology,
                    "relocate" if target_topology == "same_site" else "same_site",
                ]
            for topology in topology_order:
                if topology == "same_site":
                    candidate = first_same_site()
                elif topology == "relocate":
                    candidate = first_relocation()
                else:
                    candidate = first_distance_one()
                if candidate is not None:
                    return candidate

        target_distance = slot.get("target_parent_distance")
        distance_order = [target_distance, 3 - target_distance] if target_distance in (1, 2) else [1, 2]
        for distance in distance_order:
            candidate = first_distance_one() if distance == 1 else first_distance_two()
            if candidate is not None:
                return candidate
        raise RuntimeError(
            f"bounded distance-one-to-two support exhausted for {slot['slot_id']}"
        )
    if slot.get("policy") in {"hierarchical_thompson", "hierarchical_ucb"} and parent:
        target = int(slot["target_position"])
        dropped = slot.get("dropped_position")
        for target_aa in slot.get("allowed_changed_aas") or "":
            child = dict(parent)
            if dropped is not None:
                child.pop(int(dropped), None)
            child[target] = (wt[target - 1], target_aa)
            muts = [f"{wt_aa}{position}{aa}"
                    for position, (wt_aa, aa) in sorted(child.items())]
            if (min_mut <= len(muts) <= max_mut and signature(muts) not in seen):
                return {
                    "name": f"fallback_{slot['slot_id']}_{seed}",
                    "slot_id": slot["slot_id"], "operation": slot["operation"],
                    "mutations": muts,
                    "rationale": (
                        "Deterministic exact-scaffold fallback using an unseen residue "
                        "from the posterior-selected fine class."
                    ),
                }
        raise RuntimeError(
            f"selected hierarchical action has no unseen concrete child: {slot['slot_id']}"
        )
    for _ in range(5000):
        child = dict(parent)
        if parent:
            allowed = slot.get("allowed_changed_aas") or ALPHABET
            if slot.get("operation") == "cross_root_recombine":
                p_codes = parse_mutations(slot["parent_mutations"])
                s_codes = parse_mutations(slot["secondary_parent_mutations"])
                chosen = [rng.choice(p_codes), rng.choice(s_codes)]
                union = list(dict.fromkeys(p_codes + s_codes))
                k = min(max(min_mut, 2), max_mut)
                for code in union:
                    if len(chosen) >= k:
                        break
                    if code not in chosen:
                        chosen.append(code)
                child = mutation_map(chosen[:k])
            elif slot.get("edit_contract") == "one_mutation_addition":
                legal_new = [
                    p for p in range(1, len(wt) + 1)
                    if p not in protected and p not in child
                ]
                required_legal = [p for p in required if p in legal_new]
                if required_legal:
                    legal_new = required_legal
                pos = rng.choice(legal_new)
                choices = [aa for aa in allowed if aa != wt[pos - 1]]
                child[pos] = (wt[pos - 1], rng.choice(choices))
            elif slot.get("require_position_relocation"):
                required_drop = [
                    p for p in slot.get("required_removed_positions", []) if p in child
                ]
                del child[rng.choice(required_drop or sorted(child))]
                legal_new = [
                    p for p in range(1, len(wt) + 1)
                    if p not in protected and p not in child and p not in parent
                ]
                required_legal = [p for p in required if p in legal_new]
                if required_legal:
                    legal_new = required_legal
                pos = rng.choice(legal_new)
                choices = [aa for aa in allowed if aa != wt[pos - 1]]
                child[pos] = (wt[pos - 1], rng.choice(choices))
            else:
                min_distance = int(slot.get("min_parent_distance", 1))
                required_legal = [
                    p for p in required
                    if 1 <= p <= len(wt) and p not in protected and p not in child
                ]
                if min_distance == 2 and required_legal:
                    new_pos = rng.choice(required_legal)
                    if len(parent) >= max_mut:
                        del child[rng.choice(sorted(parent))]
                    else:
                        pos = rng.choice(sorted(parent))
                        wt_aa, old_aa = parent[pos]
                        choices = [aa for aa in allowed if aa not in (wt_aa, old_aa)]
                        child[pos] = (wt_aa, rng.choice(choices))
                    new_choices = [aa for aa in allowed if aa != wt[new_pos - 1]]
                    child[new_pos] = (wt[new_pos - 1], rng.choice(new_choices))
                elif min_distance == 2 and len(parent) >= 2:
                    for pos in rng.sample(sorted(parent), 2):
                        wt_aa, old_aa = parent[pos]
                        choices = [aa for aa in allowed if aa not in (wt_aa, old_aa)]
                        child[pos] = (wt_aa, rng.choice(choices))
                elif min_distance == 2 and len(parent) < max_mut:
                    pos = next(iter(parent))
                    wt_aa, old_aa = parent[pos]
                    choices = [aa for aa in allowed if aa not in (wt_aa, old_aa)]
                    child[pos] = (wt_aa, rng.choice(choices))
                    legal_new = [
                        p for p in range(1, len(wt) + 1)
                        if p not in protected and p not in child
                    ]
                    new_pos = rng.choice(legal_new)
                    new_choices = [aa for aa in allowed if aa != wt[new_pos - 1]]
                    child[new_pos] = (wt[new_pos - 1], rng.choice(new_choices))
                else:
                    required_changed = [
                        p for p in slot.get("required_changed_positions", []) if p in parent
                    ]
                    pos = rng.choice(required_changed or sorted(parent))
                    wt_aa, old_aa = parent[pos]
                    choices = [aa for aa in allowed if aa not in (wt_aa, old_aa)]
                    child[pos] = (wt_aa, rng.choice(choices))
        else:
            k = rng.randint(min_mut, max_mut)
            legal = [p for p in range(1, len(wt) + 1) if p not in protected]
            forced = rng.choice(required) if required else rng.choice(legal)
            positions = [forced] + rng.sample([p for p in legal if p != forced], k - 1)
            child = {p: (wt[p - 1], rng.choice([aa for aa in ALPHABET if aa != wt[p - 1]])) for p in positions}
        muts = [f"{wt_aa}{p}{aa}" for p, (wt_aa, aa) in sorted(child.items())]
        sig = signature(muts)
        if slot.get("operation") == "cross_root_recombine":
            child_codes = set(sig)
            first_codes = set(signature(slot["parent_mutations"]))
            second_codes = set(signature(slot["secondary_parent_mutations"]))
            if (
                not (child_codes & first_codes)
                or not (child_codes & second_codes)
                or child_codes in (first_codes, second_codes)
            ):
                continue
        if min_mut <= len(muts) <= max_mut and sig not in seen:
            return {
                "name": f"fallback_{slot['slot_id']}_{seed}", "slot_id": slot["slot_id"],
                "operation": slot["operation"], "mutations": muts,
                "rationale": "Deterministic legal fallback after LLM validation failures.",
            }
    # A fixed-count one-hop leaf has a finite neighborhood. Confirm that every
    # allowed same-position substitution is exhausted, then explicitly widen
    # the node to a distance-2 mutation relocation. Mutating ``slot`` makes the
    # policy change visible in the persisted search trace and CSV operation.
    if parent and not slot.get("require_position_relocation") and slot.get("operation") in {
        "local_refine", "beam_refine"
    }:
        allowed = slot.get("allowed_changed_aas") or ALPHABET
        for pos in sorted(parent):
            wt_aa, old_aa = parent[pos]
            for aa in allowed:
                if aa in (wt_aa, old_aa):
                    continue
                child = dict(parent)
                child[pos] = (wt_aa, aa)
                muts = [f"{w}{p}{a}" for p, (w, a) in sorted(child.items())]
                if signature(muts) not in seen:
                    return {
                        "name": f"fallback_{slot['slot_id']}_{seed}",
                        "slot_id": slot["slot_id"], "operation": slot["operation"],
                        "mutations": muts,
                        "rationale": "Exhaustive legal one-hop fallback after LLM validation failures.",
                    }
        slot["operation"] = "exhausted_leaf_relocate"
        slot["max_parent_distance"] = 2
        slot["require_position_relocation"] = True
        if slot.get("edit_contract") == "same_site_residue":
            slot["edit_contract"] = "one_for_one_relocation"
        for drop_pos in sorted(parent):
            child = dict(parent)
            del child[drop_pos]
            for pos in range(1, len(wt) + 1):
                if pos in protected or pos in child:
                    continue
                for aa in allowed:
                    if aa == wt[pos - 1]:
                        continue
                    widened = dict(child)
                    widened[pos] = (wt[pos - 1], aa)
                    muts = [f"{w}{p}{a}" for p, (w, a) in sorted(widened.items())]
                    if signature(muts) not in seen:
                        return {
                            "name": f"widened_{slot['slot_id']}_{seed}",
                            "slot_id": slot["slot_id"], "operation": slot["operation"],
                            "mutations": muts,
                            "rationale": (
                                "Progressive widening: the allowed one-hop leaf was exhausted, "
                                "so one mutation was relocated at parent distance two."
                            ),
                        }
    # Exact cross-root recombination also has a finite neighborhood, especially
    # for fixed two-mutation tasks. Once every legal mixture of the two roots
    # has already been scored, widen explicitly to a distance-2 relocation from
    # the primary root. Recording the changed operation keeps this generic
    # fallback visible in the trace instead of silently pretending it remains
    # a cross-root child.
    if parent and slot.get("operation") == "cross_root_recombine":
        slot["operation"] = "exhausted_cross_root_relocate"
        slot["max_parent_distance"] = 2
        slot["require_position_relocation"] = True
        slot["required_changed_aa_class"] = None
        slot["allowed_changed_aas"] = ""
        for drop_pos in sorted(parent):
            child = dict(parent)
            del child[drop_pos]
            for pos in range(1, len(wt) + 1):
                if pos in protected or pos in child:
                    continue
                for aa in ALPHABET:
                    if aa == wt[pos - 1]:
                        continue
                    widened = dict(child)
                    widened[pos] = (wt[pos - 1], aa)
                    muts = [f"{w}{p}{a}" for p, (w, a) in sorted(widened.items())]
                    if min_mut <= len(muts) <= max_mut and signature(muts) not in seen:
                        return {
                            "name": f"widened_{slot['slot_id']}_{seed}",
                            "slot_id": slot["slot_id"], "operation": slot["operation"],
                            "mutations": muts,
                            "rationale": (
                                "Progressive widening: exact cross-root recombinations were "
                                "exhausted, so one primary-root mutation was relocated."
                            ),
                        }
    raise RuntimeError(f"could not construct fallback for {slot['slot_id']}")
