"""Exchangeable hierarchical posterior sampling for ProteinMem proposals."""

from __future__ import annotations

import math
import re

import numpy as np


_MUT_RE = re.compile(r"([A-Z])(\d+)([A-Z])$")

FINE_CHEMISTRY_CLASSES = (
    ("aliphatic", "AVLIM"),
    ("aromatic", "FYW"),
    ("hydroxyl", "ST"),
    ("amide", "NQ"),
    ("acidic", "DE"),
    ("basic", "KR"),
    ("histidine", "H"),
    ("glycine", "G"),
    ("proline", "P"),
    ("cysteine", "C"),
)

COARSE_CHEMISTRY_CLASSES = (
    ("hydrophobic_or_aromatic", "AVILMFWY"),
    ("polar_or_flexible", "STNQCGP"),
    ("charged_or_histidine", "DEKRH"),
)

AMINO_ACID_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def residue_feature_vector(mutations):
    """Encode normalized counts of target residues in a mutant sequence."""
    parsed = _mutation_map(mutations)
    vector = np.zeros(len(AMINO_ACID_ALPHABET), dtype=float)
    if not parsed:
        return vector
    indices = {residue: index for index, residue in enumerate(AMINO_ACID_ALPHABET)}
    for _, residue in parsed.values():
        vector[indices[residue]] += 1.0
    return vector / math.sqrt(len(parsed))


def fit_residue_posterior(records):
    """Fit a unit-prior, unit-noise Bayesian model over mutant residues."""
    clean = []
    for row in records:
        try:
            clean.append((_parse(row.get("mutations")), float(row["score"])))
        except (KeyError, TypeError, ValueError):
            continue
    if not clean:
        raise ValueError("residue posterior requires measured history")
    x = np.stack([residue_feature_vector(mutations) for mutations, _ in clean])
    raw_y = np.asarray([score for _, score in clean], dtype=float)
    scale = float(np.std(raw_y, ddof=1)) if len(raw_y) > 1 else 1.0
    if not np.isfinite(scale) or scale == 0.0:
        scale = 1.0
    y = (raw_y - float(np.mean(raw_y))) / scale
    dual = np.eye(len(clean), dtype=float) + x @ x.T
    dual_inverse = np.linalg.inv(dual)
    alpha = dual_inverse @ y
    return {
        "x": x,
        "y": y,
        "dual_inverse": dual_inverse,
        "alpha": alpha,
        "mean": x.T @ alpha,
        "reward_center": float(np.mean(raw_y)),
        "reward_scale": scale,
        "prior_variance": 1.0,
        "noise_variance": 1.0,
        "n_rows": len(clean),
    }


def residue_posterior_predictive_stats(posterior, mutations, conditioned_on=()):
    """Return latent residue-posterior mean/std after optional mean fantasies."""
    feature = residue_feature_vector(mutations)
    x = posterior["x"]
    inverse = posterior["dual_inverse"]
    kernel = x @ feature
    mean = float(kernel @ posterior["alpha"])
    variance = float(feature @ feature - kernel @ inverse @ kernel)
    selected = [residue_feature_vector(item) for item in conditioned_on or ()]
    if selected:
        selected = np.stack(selected)
        selected_kernels = selected @ x.T
        selected_covariance = selected @ selected.T - (
            selected_kernels @ inverse @ selected_kernels.T
        )
        cross = feature @ selected.T - kernel @ inverse @ selected_kernels.T
        variance -= float(
            cross @ np.linalg.inv(np.eye(len(selected)) + selected_covariance) @ cross
        )
    return mean, math.sqrt(max(variance, 0.0))


def select_posterior_residues(actions, records, kappa=1.0):
    """Choose one feasible residue per preselected action with a shared UCB."""
    posterior = fit_residue_posterior(records)
    selected = []
    conditioned_on = []
    for source in actions:
        available = list(zip(
            source["allowed_changed_aas"], source["feasible_child_signatures"]
        ))
        if not available:
            raise RuntimeError("posterior residue action has no feasible child")
        scored = []
        for residue, child_signature in available:
            mean, std = residue_posterior_predictive_stats(
                posterior, child_signature, conditioned_on=conditioned_on
            )
            scored.append((mean + float(kappa) * std, tuple(child_signature),
                           residue, mean, std))
        score, child_signature, residue, mean, std = min(
            scored, key=lambda item: (-item[0], item[1], item[2])
        )
        action = dict(source)
        action.update({
            "allowed_changed_aas": residue,
            "feasible_residue_count": 1,
            "feasible_child_signatures": [child_signature],
            "_feasible_signature_tuples": {child_signature},
            "residue_policy": "global_residue_ucb",
            "residue_policy_parameters": {
                "prior_variance": 1.0,
                "noise_variance": 1.0,
                "kappa": float(kappa),
                "batch_conditioning": "posterior_mean_fantasy",
            },
            "residue_candidate_count": len(available),
            "selected_residue": residue,
            "residue_ucb_score": float(score),
            "residue_posterior_mean": float(mean),
            "residue_posterior_std": float(std),
        })
        conditioned_on.append(child_signature)
        selected.append(action)
    return selected

def _aa_to_class(chemistry_classes):
    return {
        aa: class_id
        for class_id, (_, residues) in enumerate(chemistry_classes)
        for aa in residues
    }


def _parse(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    values = value.split(",") if isinstance(value, str) else value
    return [str(code).strip().upper() for code in values if str(code).strip()]


def _mutation_map(value):
    parsed = {}
    for code in _parse(value):
        match = _MUT_RE.fullmatch(code)
        if not match:
            raise ValueError(f"invalid mutation code: {code}")
        wt, position, residue = match.groups()
        parsed[int(position)] = (wt, residue)
    return parsed


def _signature(value):
    return tuple(sorted(_parse(value), key=lambda code: int(code[1:-1])))


def _feature_vector(mutations, wt_length, chemistry_classes=FINE_CHEMISTRY_CLASSES):
    parsed = _mutation_map(mutations)
    class_count = len(chemistry_classes)
    aa_to_class = _aa_to_class(chemistry_classes)
    vector = np.zeros(wt_length + class_count + wt_length * class_count, dtype=float)
    if not parsed:
        return vector
    k = len(parsed)
    position_scale = 1.0 / math.sqrt(k)
    interaction_offset = wt_length + class_count
    counts = np.zeros(class_count, dtype=float)
    for position, (_, residue) in parsed.items():
        class_id = aa_to_class[residue]
        vector[position - 1] = position_scale
        counts[class_id] += 1.0
        vector[interaction_offset + (position - 1) * class_count + class_id] = position_scale
    vector[wt_length:wt_length + class_count] = counts / np.linalg.norm(counts)
    return vector / math.sqrt(3.0)


def fit_hierarchical_posterior(records, wt, chemistry_classes=FINE_CHEMISTRY_CLASSES):
    """Fit the unit-prior, unit-noise Bayesian linear model in dual form."""
    clean = []
    for row in records:
        try:
            clean.append((_parse(row.get("mutations")), float(row["score"])))
        except (KeyError, TypeError, ValueError):
            continue
    if not clean:
        raise ValueError("hierarchical posterior requires measured history")
    chemistry_classes = tuple(chemistry_classes)
    x = np.stack([
        _feature_vector(mutations, len(wt), chemistry_classes)
        for mutations, _ in clean
    ])
    raw_y = np.asarray([score for _, score in clean], dtype=float)
    scale = float(np.std(raw_y, ddof=1)) if len(raw_y) > 1 else 1.0
    if not np.isfinite(scale) or scale == 0.0:
        scale = 1.0
    y = (raw_y - float(np.mean(raw_y))) / scale
    dual = np.eye(len(clean), dtype=float) + np.einsum("nd,md->nm", x, x)
    dual_inverse = np.linalg.inv(dual)
    alpha = np.einsum("nm,m->n", dual_inverse, y)
    mean = np.einsum("nd,n->d", x, alpha)
    return {
        "x": x,
        "y": y,
        "dual": dual,
        "dual_inverse": dual_inverse,
        "alpha": alpha,
        "mean": mean,
        "wt_length": len(wt),
        "reward_center": float(np.mean(raw_y)),
        "reward_scale": scale,
        "prior_variance": 1.0,
        "noise_variance": 1.0,
        "n_rows": len(clean),
        "chemistry_classes": chemistry_classes,
    }


def posterior_mean_score(posterior, mutations):
    return float(np.einsum(
        "d,d->", _feature_vector(
            mutations, posterior["wt_length"], posterior["chemistry_classes"]
        ),
        posterior["mean"],
    ))


def _sparse_feature(mutations, wt_length, chemistry_classes=FINE_CHEMISTRY_CLASSES):
    vector = _feature_vector(mutations, wt_length, chemistry_classes)
    indices = np.flatnonzero(vector)
    return indices, vector[indices]


def _kernel_vector(posterior, mutations):
    indices, values = _sparse_feature(
        mutations, posterior["wt_length"], posterior["chemistry_classes"]
    )
    return np.einsum("ni,i->n", posterior["x"][:, indices], values), indices, values


def _sparse_dot(left, right):
    left_indices, left_values = left
    right_indices, right_values = right
    common, left_at, right_at = np.intersect1d(
        left_indices, right_indices, assume_unique=True, return_indices=True
    )
    if not len(common):
        return 0.0
    return float(np.einsum("i,i->", left_values[left_at], right_values[right_at]))


def posterior_predictive_stats(posterior, mutations, conditioned_on=()):
    """Return latent posterior mean/std, optionally after mean-fantasy updates."""
    kernel, indices, values = _kernel_vector(posterior, mutations)
    inverse = posterior["dual_inverse"]
    mean = float(np.einsum("n,n->", kernel, posterior["alpha"]))
    variance = float(
        np.einsum("n,n->", values, values)
        - np.einsum("n,nm,m->", kernel, inverse, kernel)
    )
    conditioned_on = list(conditioned_on or ())
    if conditioned_on:
        selected = [_sparse_feature(
            item, posterior["wt_length"], posterior["chemistry_classes"])
                    for item in conditioned_on]
        selected_kernels = np.stack([
            np.einsum("ni,i->n", posterior["x"][:, selected_indices], selected_values)
            for selected_indices, selected_values in selected
        ])
        raw_selected = np.asarray([
            [_sparse_dot(left, right) for right in selected]
            for left in selected
        ])
        posterior_selected = (
            raw_selected - np.einsum(
                "kn,nm,lm->kl", selected_kernels, inverse, selected_kernels
            )
        )
        raw_cross = np.asarray([
            _sparse_dot((indices, values), item) for item in selected
        ])
        posterior_cross = raw_cross - np.einsum(
            "n,nm,km->k", kernel, inverse, selected_kernels
        )
        conditioned_precision = np.linalg.inv(
            np.eye(len(selected), dtype=float) + posterior_selected
        )
        variance -= float(
            np.einsum(
                "k,kl,l->", posterior_cross, conditioned_precision,
                posterior_cross,
            )
        )
    return mean, math.sqrt(max(variance, 0.0))


def _posterior_sample(posterior, rng):
    dimension = posterior["x"].shape[1]
    prior = rng.normal(size=dimension)
    observation_noise = rng.normal(size=posterior["x"].shape[0])
    projected = np.einsum("nd,d->n", posterior["x"], prior)
    residual = posterior["y"] - projected - observation_noise
    correction = np.einsum(
        "nd,n->d", posterior["x"], np.linalg.solve(posterior["dual"], residual)
    )
    return prior + correction


def _split_weights(weights, wt_length, chemistry_classes=FINE_CHEMISTRY_CLASSES):
    class_count = len(chemistry_classes)
    positions = weights[:wt_length]
    classes = weights[wt_length:wt_length + class_count]
    interactions = weights[wt_length + class_count:].reshape(wt_length, class_count)
    return positions, classes, interactions


def _class_score(counts, weights):
    norm = float(np.linalg.norm(counts))
    return float(np.einsum("i,i->", counts, weights) / norm) if norm else 0.0


def _variant_score(parsed, split_weights, chemistry_classes=FINE_CHEMISTRY_CLASSES):
    if not parsed:
        return 0.0
    position_weights, class_weights, interaction_weights = split_weights
    k = len(parsed)
    counts = np.zeros(len(chemistry_classes), dtype=float)
    aa_to_class = _aa_to_class(chemistry_classes)
    position_total = 0.0
    interaction_total = 0.0
    for position, (_, residue) in parsed.items():
        class_id = aa_to_class[residue]
        counts[class_id] += 1.0
        position_total += position_weights[position - 1]
        interaction_total += interaction_weights[position - 1, class_id]
    return (
        position_total / math.sqrt(k)
        + _class_score(counts, class_weights)
        + interaction_total / math.sqrt(k)
    ) / math.sqrt(3.0)


def _legal_class_ids(wt_residue, current_residue=None,
                     chemistry_classes=FINE_CHEMISTRY_CLASSES):
    legal = []
    for class_id, (_, residues) in enumerate(chemistry_classes):
        alternatives = [aa for aa in residues if aa != wt_residue and aa != current_residue]
        if alternatives:
            legal.append(class_id)
    return legal


def _codes(parsed):
    return [f"{source}{position}{target}"
            for position, (source, target) in sorted(parsed.items())]


def feasible_action_residues(parent_mutations, wt, target_position, class_id,
                             dropped_position=None, seen_signatures=(),
                             chemistry_classes=FINE_CHEMISTRY_CLASSES):
    """Return class residues that realize an unseen child at one fixed scaffold."""
    parent = _mutation_map(parent_mutations)
    target_position = int(target_position)
    seen = set(seen_signatures)
    current = parent.get(target_position, (None, None))[1]
    feasible = []
    for residue in chemistry_classes[int(class_id)][1]:
        if residue == wt[target_position - 1] or residue == current:
            continue
        child = dict(parent)
        if dropped_position is not None:
            if int(dropped_position) not in child:
                continue
            child.pop(int(dropped_position))
        child[target_position] = (wt[target_position - 1], residue)
        if _signature(_codes(child)) not in seen:
            feasible.append(residue)
    return feasible


def _iter_feasible_actions(parents, wt, min_mutations, max_mutations, protected,
                           excluded, seen_signatures, reserved_children,
                           chemistry_classes=FINE_CHEMISTRY_CLASSES):
    protected = set(protected)
    legal_positions = [position for position in range(1, len(wt) + 1)
                       if position not in protected]
    for parent in parents:
        parsed = _mutation_map(parent["mutations"])
        for target in legal_positions:
            if target in parsed:
                current = parsed[target][1]
                for class_id in _legal_class_ids(
                        wt[target - 1], current, chemistry_classes):
                    feasible = feasible_action_residues(
                        parent["mutations"], wt, target, class_id,
                        seen_signatures=seen_signatures,
                        chemistry_classes=chemistry_classes,
                    )
                    concrete = [
                        _signature(_codes({**parsed, target: (wt[target - 1], residue)}))
                        for residue in feasible
                    ]
                    available = [(residue, child_signature)
                                 for residue, child_signature in zip(feasible, concrete)
                                 if child_signature not in reserved_children]
                    if not available:
                        continue
                    child = dict(parsed)
                    child[target] = (wt[target - 1], available[0][0])
                    action = ("refine", _signature(parent["mutations"]), target, class_id, None)
                    if action in excluded:
                        continue
                    yield action, parent, available, child
                continue

            if len(parsed) < max_mutations:
                drop_positions = [None]
                action_type = "add"
            else:
                drop_positions = sorted(parsed)
                action_type = "relocate"
            for drop_position in drop_positions:
                base = dict(parsed)
                if drop_position is not None:
                    base.pop(drop_position)
                for class_id in _legal_class_ids(
                        wt[target - 1], chemistry_classes=chemistry_classes):
                    feasible = feasible_action_residues(
                        parent["mutations"], wt, target, class_id,
                        dropped_position=drop_position,
                        seen_signatures=seen_signatures,
                        chemistry_classes=chemistry_classes,
                    )
                    concrete = []
                    for residue in feasible:
                        candidate = dict(base)
                        candidate[target] = (wt[target - 1], residue)
                        concrete.append(_signature(_codes(candidate)))
                    available = [(residue, child_signature)
                                 for residue, child_signature in zip(feasible, concrete)
                                 if child_signature not in reserved_children]
                    if not available:
                        continue
                    child = dict(base)
                    child[target] = (wt[target - 1], available[0][0])
                    if not min_mutations <= len(child) <= max_mutations:
                        continue
                    action = (action_type, _signature(parent["mutations"]), target,
                              class_id, drop_position)
                    if action in excluded:
                        continue
                    yield action, parent, available, child


def _format_action(score, action, parent, available, policy, parameters,
                   score_field, extra=None,
                   chemistry_classes=FINE_CHEMISTRY_CLASSES):
    action_type, parent_signature, target, class_id, drop_position = action
    class_name, allowed = chemistry_classes[class_id]
    result = {
        "policy": policy,
        "policy_parameters": parameters,
        "action_key": f"{action_type}|{','.join(parent_signature)}|{target}|{class_name}|{drop_position}",
        "action_tuple": action,
        "action_type": action_type,
        "parent_mutations": list(parent_signature),
        "parent_reward": float(parent["score"]),
        "target_position": int(target),
        "residue_class": class_name,
        "allowed_changed_aas": "".join(residue for residue, _ in available),
        "feasible_residue_count": len(available),
        "feasible_child_signatures": [child_signature for _, child_signature in available],
        "_feasible_signature_tuples": {child_signature for _, child_signature in available},
        "dropped_position": drop_position,
        score_field: float(score),
    }
    if extra:
        result.update(extra)
    return result


def _best_action_for_sample(parents, wt, min_mutations, max_mutations, protected,
                            weights, excluded, seen_signatures, reserved_children):
    split = _split_weights(weights, len(wt))
    best = None
    for action, parent, available, child in _iter_feasible_actions(
            parents, wt, min_mutations, max_mutations, protected, excluded,
            seen_signatures, reserved_children):
        score = _variant_score(child, split)
        if best is None or score > best[0]:
            best = (score, action, parent, available)
    if best is None:
        raise RuntimeError("hierarchical action space is exhausted")
    return _format_action(
        *best, policy="hierarchical_thompson",
        parameters={"prior_variance": 1.0, "noise_variance": 1.0},
        score_field="posterior_sample_score",
    )


def select_hierarchical_batch(records, wt, min_mutations, max_mutations,
                              protected=(), batch_size=4, seed=0):
    """Draw a no-replacement batch from one hierarchical Thompson policy."""
    posterior = fit_hierarchical_posterior(records, wt)
    unique = {}
    for row in records:
        try:
            signature = _signature(row.get("mutations"))
            score = float(row["score"])
        except (KeyError, TypeError, ValueError):
            continue
        incumbent = unique.get(signature)
        if incumbent is None or score > float(incumbent["score"]):
            unique[signature] = {**row, "mutations": list(signature), "score": score}
    beam_size = min(20, max(2, math.ceil(math.sqrt(len(unique)))))
    parents = sorted(unique.values(), key=lambda row: (-row["score"], _signature(row["mutations"])))[:beam_size]
    rng = np.random.default_rng(seed)
    selected = []
    excluded = set()
    seen_signatures = set(unique)
    reserved_children = set()
    for _ in range(batch_size):
        weights = _posterior_sample(posterior, rng)
        action = _best_action_for_sample(
            parents, wt, min_mutations, max_mutations, protected, weights, excluded,
            seen_signatures, reserved_children,
        )
        excluded.add(action.pop("action_tuple"))
        reserved_children.update(action.pop("_feasible_signature_tuples"))
        selected.append(action)
    return selected


def _batch_conditioning(posterior, selected_features):
    if not selected_features:
        return None
    inverse = posterior["dual_inverse"]
    selected_kernels = np.stack([
        np.einsum("ni,i->n", posterior["x"][:, indices], values)
        for indices, values in selected_features
    ])
    raw_selected = np.asarray([
        [_sparse_dot(left, right) for right in selected_features]
        for left in selected_features
    ])
    posterior_selected = (
        raw_selected - np.einsum(
            "kn,nm,lm->kl", selected_kernels, inverse, selected_kernels
        )
    )
    return {
        "features": selected_features,
        "inverse": np.linalg.inv(
            np.eye(len(selected_features), dtype=float) + posterior_selected
        ),
        "inverse_times_selected": np.einsum(
            "nm,km->nk", inverse, selected_kernels
        ),
    }


def _best_action_for_ucb(parents, wt, min_mutations, max_mutations, protected,
                         posterior, excluded, seen_signatures, reserved_children,
                         selected_features, kappa=1.0, chunk_size=2048):
    chemistry_classes = posterior["chemistry_classes"]
    conditioning = _batch_conditioning(posterior, selected_features)
    inverse = posterior["dual_inverse"]
    best = None
    chunk = []

    def evaluate(items):
        if not items:
            return None
        kernels = np.stack([item[5] for item in items])
        means = np.einsum("bn,n->b", kernels, posterior["alpha"])
        inverse_kernels = np.einsum("bn,nm->bm", kernels, inverse)
        variances = np.asarray([
            float(np.einsum("i,i->", item[4][1], item[4][1])) for item in items
        ]) - np.einsum("bi,bi->b", inverse_kernels, kernels)
        if conditioning is not None:
            raw_cross = np.asarray([
                [_sparse_dot(item[4], selected)
                 for selected in conditioning["features"]]
                for item in items
            ])
            posterior_cross = (
                raw_cross - np.einsum(
                    "bn,nk->bk", kernels,
                    conditioning["inverse_times_selected"],
                )
            )
            variances -= np.einsum(
                "bi,ij,bj->b", posterior_cross, conditioning["inverse"],
                posterior_cross,
            )
        stds = np.sqrt(np.maximum(variances, 0.0))
        scores = means + float(kappa) * stds
        index = int(np.argmax(scores))
        return (
            float(scores[index]), items[index], float(means[index]),
            float(stds[index]),
        )

    for action, parent, available, child in _iter_feasible_actions(
            parents, wt, min_mutations, max_mutations, protected, excluded,
            seen_signatures, reserved_children, chemistry_classes):
        mutations = _codes(child)
        feature = _sparse_feature(mutations, len(wt), chemistry_classes)
        kernel = np.einsum("ni,i->n", posterior["x"][:, feature[0]], feature[1])
        chunk.append((action, parent, available, child, feature, kernel))
        if len(chunk) >= chunk_size:
            candidate = evaluate(chunk)
            if candidate is not None and (best is None or candidate[0] > best[0]):
                best = candidate
            chunk = []
    candidate = evaluate(chunk)
    if candidate is not None and (best is None or candidate[0] > best[0]):
        best = candidate
    if best is None:
        raise RuntimeError("hierarchical action space is exhausted")

    score, item, mean, std = best
    action, parent, available, child, feature, kernel = item
    formatted = _format_action(
        score, action, parent, available, policy="hierarchical_ucb",
        parameters={
            "prior_variance": 1.0,
            "noise_variance": 1.0,
            "kappa": float(kappa),
            "batch_conditioning": "posterior_mean_fantasy",
        },
        score_field="ucb_score",
        extra={"posterior_mean": mean, "posterior_std": std},
        chemistry_classes=chemistry_classes,
    )
    return formatted, feature


def select_hierarchical_ucb_batch(records, wt, min_mutations, max_mutations,
                                  protected=(), batch_size=4, kappa=1.0,
                                  reserved_signatures=(),
                                  chemistry_classes=FINE_CHEMISTRY_CLASSES):
    """Select a no-replacement batch from one hierarchical linear-UCB policy."""
    chemistry_classes = tuple(chemistry_classes)
    posterior = fit_hierarchical_posterior(records, wt, chemistry_classes)
    unique = {}
    for row in records:
        try:
            signature = _signature(row.get("mutations"))
            score = float(row["score"])
        except (KeyError, TypeError, ValueError):
            continue
        incumbent = unique.get(signature)
        if incumbent is None or score > float(incumbent["score"]):
            unique[signature] = {**row, "mutations": list(signature), "score": score}
    beam_size = min(20, max(2, math.ceil(math.sqrt(len(unique)))))
    parents = sorted(
        unique.values(), key=lambda row: (-row["score"], _signature(row["mutations"]))
    )[:beam_size]
    selected = []
    selected_features = []
    excluded = set()
    seen_signatures = set(unique)
    initial_reserved = set(reserved_signatures)
    reserved_children = set(initial_reserved)
    for _ in range(batch_size):
        action, feature = _best_action_for_ucb(
            parents, wt, min_mutations, max_mutations, protected, posterior,
            excluded, seen_signatures, reserved_children, selected_features,
            kappa=float(kappa),
        )
        excluded.add(action.pop("action_tuple"))
        reserved_children.update(action.pop("_feasible_signature_tuples"))
        action["policy_parameters"]["initial_reservation_count"] = len(initial_reserved)
        action["policy_parameters"]["class_partition"] = (
            "coarse" if chemistry_classes == COARSE_CHEMISTRY_CLASSES else "fine"
        )
        action["reserved_archive_signatures"] = sorted(initial_reserved)
        selected_features.append(feature)
        selected.append(action)
    return selected
