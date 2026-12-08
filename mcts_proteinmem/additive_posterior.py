"""Additive Bayesian posterior sampling for unmeasured LLM alternatives."""

from __future__ import annotations

import copy
import re
from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np

from mcts_proteinmem.search import parse_mutations


_MUTATION = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def _mutation_key(code: str) -> tuple[int, str, str]:
    match = _MUTATION.fullmatch(str(code).strip())
    if match is None:
        raise ValueError(f"invalid mutation code: {code!r}")
    source, position, target = match.groups()
    return int(position), target, source


def _variant_key(value: str | Iterable[str]) -> str:
    return ",".join(sorted(parse_mutations(value), key=_mutation_key))


def canonical_mutation_vocabulary(records: Sequence[dict], designs: Sequence[dict]) -> list[str]:
    codes = {
        code
        for row in list(records) + list(designs)
        for code in parse_mutations(row.get("mutations"))
    }
    return sorted(codes, key=_mutation_key)


def build_feature_matrix(variants: Sequence[str | Iterable[str]], vocabulary: Sequence[str]) -> np.ndarray:
    index = {code: column for column, code in enumerate(vocabulary)}
    matrix = np.zeros((len(variants), len(vocabulary)), dtype=float)
    for row, variant in enumerate(variants):
        for code in parse_mutations(variant):
            matrix[row, index[code]] = 1.0
    return matrix


def draw_additive_posterior(features: np.ndarray, rewards: np.ndarray, seed: int) -> dict:
    features = np.asarray(features, dtype=float)
    rewards = np.asarray(rewards, dtype=float)
    if features.ndim != 2 or len(features) != len(rewards) or not len(rewards):
        raise ValueError("posterior requires a nonempty aligned feature matrix and reward vector")
    reward_mean = float(np.mean(rewards))
    reward_scale = float(np.std(rewards))
    if reward_scale < 1e-8:
        reward_scale = 1.0
    targets = (rewards - reward_mean) / reward_scale
    rng = np.random.default_rng(int(seed))
    prior_noise = rng.normal(size=features.shape[1])
    observation_noise = rng.normal(size=features.shape[0])
    dual = np.eye(len(features), dtype=float) + features @ features.T
    posterior_mean = features.T @ np.linalg.solve(dual, targets)
    correction = np.linalg.solve(
        dual,
        targets + observation_noise - features @ prior_noise,
    )
    sample = prior_noise + features.T @ correction
    projected = np.linalg.solve(dual, features)
    posterior_variance = np.maximum(
        1.0 - np.sum(features * projected, axis=0), 0.0
    )
    return {
        "reward_mean": reward_mean,
        "reward_scale": reward_scale,
        "posterior_mean": posterior_mean,
        "posterior_std": np.sqrt(posterior_variance),
        "sample": sample,
    }


def select_slot_additive_thompson(
    records: Sequence[dict], designs: Sequence[dict], rep: int, round_id: int
) -> tuple[list[dict], dict]:
    candidates = [design for design in designs
                  if design.get("operation") != "surrogate_recombine"]
    archives = [copy.deepcopy(design) for design in designs
                if design.get("operation") == "surrogate_recombine"]
    grouped = defaultdict(list)
    for design in candidates:
        grouped[str(design.get("option_group", design.get("search_slot", "")))].append(design)
    if len(grouped) != 4 or any(len(options) != 2 for options in grouped.values()):
        raise ValueError("additive Thompson selection requires four groups of two alternatives")
    if len(archives) != 1:
        raise ValueError("additive Thompson selection requires one archive candidate")

    vocabulary = canonical_mutation_vocabulary(records, candidates)
    training_features = build_feature_matrix(
        [record["mutations"] for record in records], vocabulary
    )
    rewards = np.asarray([float(record["score"]) for record in records], dtype=float)
    sample_seed = 1_000_000 * int(rep) + 1_000 * int(round_id) + 26
    posterior = draw_additive_posterior(training_features, rewards, sample_seed)

    selected = []
    group_traces = []
    for group in sorted(grouped):
        options = sorted(
            grouped[group],
            key=lambda option: (int(option.get("option_index", 1)), _variant_key(option["mutations"])),
        )
        candidate_features = build_feature_matrix(
            [option["mutations"] for option in options], vocabulary
        )
        means = candidate_features @ posterior["posterior_mean"]
        sampled = candidate_features @ posterior["sample"]
        projected = np.linalg.solve(
            np.eye(len(training_features)) + training_features @ training_features.T,
            training_features @ candidate_features.T,
        )
        variances = np.maximum(
            np.sum(candidate_features * candidate_features, axis=1)
            - np.sum((training_features @ candidate_features.T) * projected, axis=0),
            0.0,
        )
        stds = np.sqrt(variances)
        ranked = sorted(
            range(len(options)),
            key=lambda index: (-float(sampled[index]), _variant_key(options[index]["mutations"])),
        )
        selected_index = ranked[0]
        chosen = copy.deepcopy(options[selected_index])
        chosen.update({
            "additive_posterior_mean": float(means[selected_index]),
            "additive_posterior_std": float(stds[selected_index]),
            "additive_thompson_score": float(sampled[selected_index]),
            "proposal_source": f"{chosen.get('proposal_source', 'llm')}+additive_thompson",
        })
        selected.append(chosen)
        group_traces.append({
            "option_group": group,
            "selected_name": chosen.get("name", ""),
            "selected_option_index": int(chosen.get("option_index", 1)),
            "tie_break": "canonical_mutation_string",
            "options": [
                {
                    "name": option.get("name", ""),
                    "mutations": list(parse_mutations(option["mutations"])),
                    "option_index": int(option.get("option_index", 1)),
                    "posterior_mean": float(means[index]),
                    "posterior_std": float(stds[index]),
                    "sampled_score": float(sampled[index]),
                    "selected": index == selected_index,
                }
                for index, option in enumerate(options)
            ],
        })
    selected.extend(archives)
    trace = {
        "policy": "slot_stratified_additive_thompson",
        "training_size": len(records),
        "vocabulary": vocabulary,
        "reward_mean": posterior["reward_mean"],
        "reward_scale": posterior["reward_scale"],
        "prior_scale": 1.0,
        "likelihood_scale": 1.0,
        "sample_seed": sample_seed,
        "groups": group_traces,
    }
    return selected, trace
