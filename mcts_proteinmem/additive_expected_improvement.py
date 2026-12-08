"""Prompt-preserving additive expected-improvement acquisition."""

from __future__ import annotations

import copy
import itertools
import math
import re
from typing import Iterable, Sequence

import numpy as np

from mcts_proteinmem.additive_posterior import (
    build_feature_matrix,
    canonical_mutation_vocabulary,
    draw_additive_posterior,
)
from mcts_proteinmem.search import (
    mutation_map,
    parse_mutations,
    signature,
    validate_slot,
)


GROUPS = ("exploit_best", "exploit_top2", "counterfactual", "frontier_ucb")
_MUTATION = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def _mutation_key(code: str) -> tuple[int, str, str]:
    match = _MUTATION.fullmatch(str(code).strip())
    if match is None:
        raise ValueError(f"invalid mutation code: {code!r}")
    source, position, target = match.groups()
    return int(position), target, source


def _variant_key(value: str | Iterable[str]) -> str:
    return ",".join(sorted(parse_mutations(value), key=_mutation_key))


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
    result[positive] = (
        improvement[positive] * cdf[positive] + std[positive] * pdf[positive]
    )
    return result


def enumerate_observed_code_neighbors(
    slot: dict,
    records: Sequence[dict],
    wt: str,
    min_mut: int,
    max_mut: int,
    protected: set[int],
    forbidden=(),
) -> list[dict]:
    parent = mutation_map(slot.get("parent_mutations") or [])
    if not parent or slot.get("operation") == "surrogate_recombine":
        return []
    forbidden = set(forbidden)
    observed = sorted(
        {code for row in records for code in parse_mutations(row.get("mutations"))},
        key=_mutation_key,
    )
    by_position = {}
    for code in observed:
        by_position.setdefault(int(code[1:-1]), []).append(code)
    allowed = set(slot.get("allowed_changed_aas") or "")
    required_new = set(slot.get("required_new_positions") or [])
    required_removed = set(slot.get("required_removed_positions") or [])
    candidates = {}

    def consider(child):
        mutations = [
            f"{source}{position}{target}"
            for position, (source, target) in sorted(child.items())
        ]
        candidate_signature = signature(mutations)
        if candidate_signature in forbidden or candidate_signature in candidates:
            return
        try:
            validate_slot(
                {"slot_id": slot["slot_id"], "mutations": mutations},
                slot, min_mut, max_mut, forbidden,
            )
        except ValueError:
            return
        candidates[candidate_signature] = mutations

    if slot.get("require_position_relocation"):
        drops = sorted(required_removed or set(parent))
        for drop in drops:
            retained = dict(parent)
            retained.pop(drop, None)
            for position, codes in sorted(by_position.items()):
                if position in retained or position in protected:
                    continue
                if required_new and position not in required_new and not (set(retained) & required_new):
                    continue
                for code in codes:
                    if allowed and code[-1] not in allowed:
                        continue
                    child = dict(retained)
                    child[position] = (wt[position - 1], code[-1])
                    consider(child)
    else:
        for position, (source, old_target) in sorted(parent.items()):
            for code in by_position.get(position, []):
                if code[-1] == old_target or (allowed and code[-1] not in allowed):
                    continue
                child = dict(parent)
                child[position] = (source, code[-1])
                consider(child)
    return [
        {
            "slot_id": slot["slot_id"],
            "mutations": list(mutations),
            "proposal_kind": "observed_code_recombination",
        }
        for _, mutations in sorted(candidates.items())
    ]


def _candidate_statistics(records, candidates):
    vocabulary = canonical_mutation_vocabulary(records, candidates)
    features = build_feature_matrix([row["mutations"] for row in records], vocabulary)
    rewards = np.asarray([float(row["score"]) for row in records], dtype=float)
    posterior = draw_additive_posterior(features, rewards, seed=0)
    candidate_features = build_feature_matrix(
        [row["mutations"] for row in candidates], vocabulary
    )
    means = candidate_features @ posterior["posterior_mean"]
    dual = np.eye(len(features), dtype=float) + features @ features.T
    projected = np.linalg.solve(dual, features @ candidate_features.T)
    variances = np.maximum(
        np.sum(candidate_features * candidate_features, axis=1)
        - np.sum((features @ candidate_features.T) * projected, axis=0),
        0.0,
    )
    stds = np.sqrt(variances)
    standardized = (rewards - posterior["reward_mean"]) / posterior["reward_scale"]
    incumbent = float(np.max(standardized))
    eis = expected_improvement(means, stds, incumbent)
    return vocabulary, posterior, incumbent, means, stds, eis


def _apply_mutations(wt: str, value: str | Iterable[str]) -> str:
    sequence = list(wt)
    for code in parse_mutations(value):
        match = _MUTATION.fullmatch(code)
        source, position, target = match.groups()
        position = int(position)
        if wt[position - 1] != source:
            raise ValueError(f"mutation {code} does not match WT")
        sequence[position - 1] = target
    return "".join(sequence)


def _trace_option(row, mean, std, ei, proposal_kind):
    return {
        "name": row.get("name", ""),
        "mutations": list(parse_mutations(row["mutations"])),
        "proposal_kind": proposal_kind,
        "posterior_mean": float(mean),
        "posterior_std": float(std),
        "expected_improvement": float(ei),
    }


def select_prompt_preserving_ei(
    records: Sequence[dict],
    designs: Sequence[dict],
    slots: Sequence[dict],
    wt: str,
    min_mut: int,
    max_mut: int,
    protected: set[int],
) -> tuple[list[dict], dict]:
    archives = [copy.deepcopy(row) for row in designs
                if row.get("operation") == "surrogate_recombine"]
    llm_candidates = [row for row in designs
                      if row.get("operation") != "surrogate_recombine"]
    if len(archives) != 1 or len(llm_candidates) != 4:
        raise ValueError("prompt-preserving EI requires four proposals and one archive")
    llm_by_group = {str(row.get("search_slot", "")): row for row in llm_candidates}
    slot_by_group = {str(row.get("slot_id", "")): row for row in slots}
    if set(llm_by_group) != set(GROUPS) or not set(GROUPS) <= set(slot_by_group):
        raise ValueError("prompt-preserving EI requires the four ordinary U3 channels")

    forbidden = {signature(row["mutations"]) for row in records}
    forbidden.update(signature(row["mutations"]) for row in designs)
    enumerated = {
        group: enumerate_observed_code_neighbors(
            slot_by_group[group], records, wt, min_mut, max_mut, protected, forbidden
        )
        for group in GROUPS
    }
    flat = []
    identities = []
    for group in GROUPS:
        flat.append(llm_by_group[group])
        identities.append((group, "u3_proposal"))
        for row in enumerated[group]:
            flat.append(row)
            identities.append((group, "observed_code_recombination"))
    vocabulary, posterior, incumbent, means, stds, eis = _candidate_statistics(records, flat)
    scored = {}
    for row, identity, mean, std, ei in zip(flat, identities, means, stds, eis):
        scored[(identity[0], identity[1], _variant_key(row["mutations"]))] = {
            "row": row, "mean": float(mean), "std": float(std), "ei": float(ei),
        }

    group_options = []
    group_traces = []
    for group in GROUPS:
        llm_key = (group, "u3_proposal", _variant_key(llm_by_group[group]["mutations"]))
        llm = scored[llm_key]
        deterministic = [
            scored[(group, "observed_code_recombination", _variant_key(row["mutations"]))]
            for row in enumerated[group]
        ]
        deterministic.sort(key=lambda item: (-item["ei"], _variant_key(item["row"]["mutations"])))
        options = [("u3_proposal", llm)]
        if deterministic:
            options.append(("observed_code_recombination", deterministic[0]))
        group_options.append(options)
        group_traces.append({
            "option_group": group,
            "u3_option": _trace_option(
                llm["row"], llm["mean"], llm["std"], llm["ei"], "u3_proposal"
            ),
            "enumerated_deterministic_options": [
                _trace_option(item["row"], item["mean"], item["std"], item["ei"],
                              "observed_code_recombination")
                for item in deterministic
            ],
            "best_deterministic_mutations": (
                list(parse_mutations(deterministic[0]["row"]["mutations"]))
                if deterministic else None
            ),
        })

    archive_signature = signature(archives[0]["mutations"])
    feasible = []
    for combination in itertools.product(*group_options):
        keys = tuple(_variant_key(item[1]["row"]["mutations"]) for item in combination)
        signatures = [signature(item[1]["row"]["mutations"]) for item in combination]
        if len(set(signatures)) != 4 or archive_signature in signatures:
            continue
        feasible.append({
            "choices": combination,
            "keys": keys,
            "total_ei": float(sum(item[1]["ei"] for item in combination)),
        })
    if not feasible:
        raise RuntimeError("ordinary U3 proposal batch must remain jointly feasible")
    feasible.sort(key=lambda item: (-item["total_ei"], item["keys"]))
    chosen_batch = feasible[0]

    selected = []
    selected_trace = []
    for group, (kind, item) in zip(GROUPS, chosen_batch["choices"]):
        if kind == "u3_proposal":
            design = copy.deepcopy(item["row"])
        else:
            design = copy.deepcopy(llm_by_group[group])
            mutations = list(parse_mutations(item["row"]["mutations"]))
            design.update({
                "name": f"ei_recombine_{group}",
                "mutations": mutations,
                "mutation_signature": mutations,
                "aa_seq": _apply_mutations(wt, mutations),
                "rationale": (
                    "Measured-history exact-mutation recombination selected by additive "
                    "Bayesian expected improvement under the assigned U3 edit constraints."
                ),
                "proposal_source": "observed_code_recombination",
            })
        design.update({
            "ei_proposal_kind": kind,
            "additive_posterior_mean": item["mean"],
            "additive_posterior_std": item["std"],
            "additive_expected_improvement": item["ei"],
            "proposal_source": f"{design.get('proposal_source', kind)}+additive_ei",
        })
        selected.append(design)
        selected_trace.append({
            "option_group": group,
            "proposal_kind": kind,
            "mutations": list(parse_mutations(design["mutations"])),
            "posterior_mean": item["mean"],
            "posterior_std": item["std"],
            "expected_improvement": item["ei"],
        })
    selected.extend(archives)

    chosen_keys = {
        (group, key) for group, key in zip(GROUPS, chosen_batch["keys"])
    }
    for group_trace in group_traces:
        group = group_trace["option_group"]
        for option in [group_trace["u3_option"], *group_trace["enumerated_deterministic_options"]]:
            option["selected"] = (group, _variant_key(option["mutations"])) in chosen_keys
    batch_traces = [
        {
            "proposal_kinds": [kind for kind, _ in batch["choices"]],
            "mutations": [list(parse_mutations(item["row"]["mutations"]))
                          for _, item in batch["choices"]],
            "total_ei": batch["total_ei"],
            "selected": index == 0,
        }
        for index, batch in enumerate(feasible)
    ]
    trace = {
        "policy": "prompt_preserving_additive_ei",
        "training_size": len(records),
        "vocabulary": vocabulary,
        "reward_mean": posterior["reward_mean"],
        "reward_scale": posterior["reward_scale"],
        "prior_scale": 1.0,
        "likelihood_scale": 1.0,
        "standardized_incumbent": incumbent,
        "tie_break": "maximum_total_ei_then_canonical_batch",
        "groups": group_traces,
        "feasible_batch_count": len(feasible),
        "feasible_batches": batch_traces,
        "selected_batch": selected_trace,
        "selected_total_ei": chosen_batch["total_ei"],
    }
    return selected, trace
