"""Sequence-level kernel acquisition for selecting measured proposals."""

from __future__ import annotations

import copy
import re
from collections import OrderedDict
from typing import Iterable, Sequence

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize


Variant = tuple[tuple[int, str], ...]
_MUTATION = re.compile(r"^[A-Z](\d+)([A-Z])$")


def expand_slots_for_kernel_options(slots: Sequence[dict], option_count: int) -> list[dict]:
    """Copy each non-archive slot into a common-size alternative set."""
    if option_count < 1:
        raise ValueError("option_count must be positive")
    if option_count == 1:
        return [copy.deepcopy(slot) for slot in slots]
    expanded = []
    for slot in slots:
        if slot.get("operation") == "surrogate_recombine":
            expanded.append(copy.deepcopy(slot))
            continue
        for option_index in range(1, option_count + 1):
            option = copy.deepcopy(slot)
            option["option_group"] = slot["slot_id"]
            option["option_index"] = option_index
            option["slot_id"] = f"{slot['slot_id']}__kernel_option{option_index}"
            expanded.append(option)
    return expanded


def mutation_codes_to_variant(codes: str | Iterable[str]) -> Variant:
    if isinstance(codes, str):
        codes = [part.strip() for part in re.split(r"[:,]", codes) if part.strip()]
    mutations = []
    for code in codes:
        match = _MUTATION.fullmatch(str(code).strip())
        if match is None:
            raise ValueError(f"invalid mutation code: {code!r}")
        mutations.append((int(match.group(1)) - 1, match.group(2)))
    positions = [position for position, _ in mutations]
    if len(positions) != len(set(positions)):
        raise ValueError("mutation positions must be unique")
    return tuple(sorted(mutations))


def records_to_training_data(records: Sequence[dict]) -> tuple[list[Variant], np.ndarray]:
    variants = [mutation_codes_to_variant(record["mutations"]) for record in records]
    rewards = np.asarray([float(record["score"]) for record in records], dtype=float)
    return variants, rewards


def _encode_variants(variants: Sequence[Variant]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    width = max((len(variant) for variant in variants), default=0)
    positions = np.full((len(variants), width), -1, dtype=np.int32)
    residues = np.full((len(variants), width), "", dtype="U1")
    counts = np.empty(len(variants), dtype=np.int16)
    for row, variant in enumerate(variants):
        counts[row] = len(variant)
        for column, (position, residue) in enumerate(variant):
            positions[row, column] = position
            residues[row, column] = residue
    return positions, residues, counts


def hamming_distances(left: Sequence[Variant], right: Sequence[Variant]) -> np.ndarray:
    """Return full-sequence Hamming distances between sparse substitutions."""
    left_positions, left_residues, left_counts = _encode_variants(left)
    distances = np.empty((len(left), len(right)), dtype=np.float64)
    for column, variant in enumerate(right):
        shared_positions = np.zeros(len(left), dtype=np.int16)
        shared_substitutions = np.zeros(len(left), dtype=np.int16)
        for position, residue in variant:
            position_match = left_positions == position
            shared_positions += position_match.any(axis=1)
            shared_substitutions += (
                position_match & (left_residues == residue)
            ).any(axis=1)
        distances[:, column] = (
            left_counts + len(variant) - shared_positions - shared_substitutions
        )
    return distances


class HammingRbfGp:
    """Exact GP with an RBF kernel over full-sequence Hamming distance."""

    def fit(self, variants: Sequence[Variant], rewards: np.ndarray) -> "HammingRbfGp":
        if not variants:
            raise ValueError("at least one measured variant is required")
        self.variants = list(variants)
        rewards = np.asarray(rewards, dtype=float)
        self.reward_mean = float(np.mean(rewards))
        self.reward_scale = float(np.std(rewards))
        if self.reward_scale < 1e-8:
            self.reward_scale = 1.0
        targets = (rewards - self.reward_mean) / self.reward_scale
        distances = hamming_distances(self.variants, self.variants)

        def objective(theta: np.ndarray) -> float:
            lengthscale, noise = np.exp(theta)
            covariance = np.exp(-distances / lengthscale)
            covariance.flat[:: len(covariance) + 1] += noise + 1e-8
            try:
                factor = np.linalg.cholesky(covariance)
            except np.linalg.LinAlgError:
                return 1e12
            alpha = cho_solve((factor, True), targets)
            return float(0.5 * targets @ alpha + np.log(np.diag(factor)).sum())

        optimum = minimize(
            objective,
            x0=np.log([2.0, 0.05]),
            method="L-BFGS-B",
            bounds=[(np.log(0.1), np.log(20.0)), (np.log(1e-5), np.log(0.5))],
        )
        self.lengthscale, self.noise = (float(value) for value in np.exp(optimum.x))
        self.optimizer_success = bool(optimum.success)
        covariance = np.exp(-distances / self.lengthscale)
        covariance.flat[:: len(covariance) + 1] += self.noise + 1e-8
        self.factor = np.linalg.cholesky(covariance)
        self.alpha = cho_solve((self.factor, True), targets)
        return self

    def predict(self, variants: Sequence[Variant]) -> tuple[np.ndarray, np.ndarray]:
        cross = np.exp(-hamming_distances(variants, self.variants) / self.lengthscale)
        standardized_mean = np.sum(cross * self.alpha[None, :], axis=1)
        projected = solve_triangular(self.factor, cross.T, lower=True)
        standardized_variance = np.maximum(
            1.0 - np.sum(projected * projected, axis=0), 1e-12
        )
        means = self.reward_mean + self.reward_scale * standardized_mean
        stds = self.reward_scale * np.sqrt(standardized_variance)
        return means, stds


def _mutation_sort_key(design: dict) -> str:
    return ",".join(f"{position}:{residue}" for position, residue in mutation_codes_to_variant(
        design["mutations"]
    ))


def select_slot_stratified_ucb(
    records: Sequence[dict], designs: Sequence[dict], beta: float = 2.0
) -> tuple[list[dict], dict]:
    """Select one UCB-maximizing design per option group and retain archives."""
    variants, rewards = records_to_training_data(records)
    gp = HammingRbfGp().fit(variants, rewards)
    grouped: OrderedDict[str, list[dict]] = OrderedDict()
    archives = []
    for design in designs:
        if design.get("operation") == "surrogate_recombine":
            archives.append(copy.deepcopy(design))
            continue
        group = str(design.get("option_group", design.get("search_slot", "")))
        grouped.setdefault(group, []).append(design)

    selected = []
    group_traces = []
    for group, options in grouped.items():
        candidate_variants = [mutation_codes_to_variant(option["mutations"]) for option in options]
        means, stds = gp.predict(candidate_variants)
        scores = means + float(beta) * stds
        ranked = sorted(
            range(len(options)),
            key=lambda index: (
                -float(scores[index]),
                int(options[index].get("option_index", 1)),
                _mutation_sort_key(options[index]),
            ),
        )
        selected_index = ranked[0]
        chosen = copy.deepcopy(options[selected_index])
        chosen.update({
            "kernel_posterior_mean": float(means[selected_index]),
            "kernel_posterior_std": float(stds[selected_index]),
            "kernel_ucb": float(scores[selected_index]),
            "proposal_source": f"{chosen.get('proposal_source', 'llm')}+rbf_gp_ucb",
        })
        selected.append(chosen)
        group_traces.append({
            "option_group": group,
            "selected_name": chosen.get("name", ""),
            "selected_option_index": int(chosen.get("option_index", 1)),
            "tie_break": "option_index_then_mutation_string",
            "options": [
                {
                    "name": option.get("name", ""),
                    "mutations": list(option["mutations"]),
                    "option_index": int(option.get("option_index", 1)),
                    "posterior_mean": float(means[index]),
                    "posterior_std": float(stds[index]),
                    "ucb": float(scores[index]),
                    "selected": index == selected_index,
                }
                for index, option in enumerate(options)
            ],
        })

    selected.extend(archives)
    trace = {
        "policy": "slot_stratified_hamming_rbf_gp_ucb",
        "training_size": len(variants),
        "reward_mean": gp.reward_mean,
        "reward_scale": gp.reward_scale,
        "lengthscale": gp.lengthscale,
        "noise": gp.noise,
        "optimizer_success": gp.optimizer_success,
        "beta": float(beta),
        "groups": group_traces,
    }
    return selected, trace
