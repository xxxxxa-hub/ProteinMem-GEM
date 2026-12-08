"""Deterministic, reward-blind extraction of per-design proposal/debate evidence."""

import re


FIELD_LIMITS = {
    "strategy": 700,
    "key_defense": 1000,
    "key_critique": 1000,
    "judge_assessment": 600,
}


def _normalize_name(value):
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def _compact(value, limit):
    if isinstance(value, (list, tuple)):
        value = " | ".join(str(item) for item in value if item)
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[:max(0, limit - 3)].rstrip() + "..."


def _find_named(entries, name):
    items = [item for item in (entries or []) if isinstance(item, dict)]
    for item in items:
        if item.get("name") == name:
            return item
    target = _normalize_name(name)
    for item in items:
        if _normalize_name(item.get("name")) == target:
            return item
    return {}


def _labeled(parts, limit):
    return _compact("; ".join(f"{label}: {value}" for label, value in parts if value), limit)


def extract_debate_summaries(designs, debate_trace):
    """Return the legacy Stage-1 summary schema without an LLM call.

    Only an allow-list of proposal/debate fields is read, so rewards attached to a design
    elsewhere cannot leak into this reward-blind stage. The patch editor receives observed
    rewards later, exactly as in the LLM-Summarizer path.
    """
    trace = debate_trace if isinstance(debate_trace, dict) else {}
    opening = trace.get("defender_opening", {})
    attacks = trace.get("attacker_critiques", {})
    rebuttal = trace.get("defender_rebuttal", {})
    judge = trace.get("judge_output", {})

    results = []
    for raw_design in designs or []:
        design = raw_design if isinstance(raw_design, dict) else {}
        name = str(design.get("name", ""))
        defense = _find_named(
            opening.get("defenses", []) if isinstance(opening, dict) else [], name)
        attack = _find_named(
            attacks.get("attacks", []) if isinstance(attacks, dict) else [], name)
        response = _find_named(
            rebuttal.get("defenses", []) if isinstance(rebuttal, dict) else [], name)
        verdict = _find_named(
            judge.get("verdicts", []) if isinstance(judge, dict) else [], name)

        mutations = design.get("mutations", [])
        mutation_text = ", ".join(str(item) for item in mutations) if isinstance(
            mutations, (list, tuple)) else str(mutations or "")
        strategy = _labeled([
            ("mutations", _compact(mutation_text, 150)),
            ("proposer rationale", _compact(design.get("rationale", ""), 500)),
        ], FIELD_LIMITS["strategy"])
        key_defense = _labeled([
            ("defender opening", _compact(defense.get("argument", ""), 300)),
            ("opening weakness", _compact(defense.get("acknowledged_weakness", ""), 120)),
            ("defender rebuttal", _compact(response.get("argument", ""), 300)),
            ("rebuttal weakness", _compact(response.get("acknowledged_weakness", ""), 120)),
        ], FIELD_LIMITS["key_defense"])
        key_critique = _labeled([
            ("attacker weakness", _compact(attack.get("weakness_score", ""), 40)),
            ("specific flaws", _compact(attack.get("specific_flaws", []), 600)),
            ("likely failure mode", _compact(attack.get("likely_failure_mode", ""), 250)),
        ], FIELD_LIMITS["key_critique"])
        judge_assessment = _labeled([
            ("judge verdict", _compact(verdict.get("verdict", ""), 40)),
            ("judge rationale", _compact(verdict.get("rationale", ""), 500)),
        ], FIELD_LIMITS["judge_assessment"])
        results.append({
            "name": name,
            "strategy": strategy,
            "key_defense": key_defense,
            "key_critique": key_critique,
            "judge_assessment": judge_assessment,
            "summary_source": "deterministic_debate_extract_v1",
        })
    return results


def extract_critic_summaries(designs, debate_trace):
    """Extract one balanced Critic record per design without reading reward fields."""
    trace = debate_trace if isinstance(debate_trace, dict) else {}
    critic = trace.get("critic_analysis", {})
    analyses = critic.get("analyses", []) if isinstance(critic, dict) else []
    results = []
    for raw_design in designs or []:
        design = raw_design if isinstance(raw_design, dict) else {}
        name = str(design.get("name", ""))
        analysis = _find_named(analyses, name)
        mutations = design.get("mutations", [])
        mutation_text = ", ".join(str(item) for item in mutations) if isinstance(
            mutations, (list, tuple)) else str(mutations or "")
        results.append({
            "name": name,
            "strategy": _labeled([
                ("mutations", _compact(mutation_text, 150)),
                ("proposer rationale", _compact(design.get("rationale", ""), 500)),
            ], FIELD_LIMITS["strategy"]),
            "key_defense": _labeled([
                ("supporting mechanism", _compact(
                    analysis.get("supporting_mechanism", ""), 900)),
            ], FIELD_LIMITS["key_defense"]),
            "key_critique": _labeled([
                ("main risk", _compact(analysis.get("main_risk", ""), 450)),
                ("likely failure mode", _compact(
                    analysis.get("likely_failure_mode", ""), 300)),
                ("uncertainty", _compact(analysis.get("uncertainty", ""), 180)),
            ], FIELD_LIMITS["key_critique"]),
            "judge_assessment": "",
            "summary_source": "deterministic_critic_extract_v1",
        })
    return results


def direct_critic_memory_records(designs, debate_trace):
    """Join proposal and structured Critic evidence without compression or relabeling.

    Only the declared reward-blind fields are copied. This preserves the Critic's
    native structure for the EK editor while excluding any unexpected score-like
    fields returned by an LLM or attached to a design later in the round.
    """
    trace = debate_trace if isinstance(debate_trace, dict) else {}
    critic = trace.get("critic_analysis", {})
    analyses = critic.get("analyses", []) if isinstance(critic, dict) else []
    results = []
    for raw_design in designs or []:
        design = raw_design if isinstance(raw_design, dict) else {}
        name = str(design.get("name", ""))
        analysis = _find_named(analyses, name)
        mutations = design.get("mutations", [])
        results.append({
            "name": name,
            "mutations": list(mutations) if isinstance(mutations, (list, tuple)) else [],
            "proposer_rationale": str(design.get("rationale", "")),
            "critic_evidence": {
                "supporting_mechanism": str(analysis.get("supporting_mechanism", "")),
                "main_risk": str(analysis.get("main_risk", "")),
                "likely_failure_mode": str(analysis.get("likely_failure_mode", "")),
                "uncertainty": str(analysis.get("uncertainty", "")),
            },
            "summary_source": "direct_structured_critic_v1",
        })
    return results


def extract_proposal_summaries(designs):
    """Return the Stage-1 schema using only validated proposer output.

    The allow-list excludes score fields. Observed rewards reach the Library Editor
    only through its explicit score argument after the paid batch completes.
    """
    results = []
    for raw_design in designs or []:
        design = raw_design if isinstance(raw_design, dict) else {}
        mutations = design.get("mutations", [])
        mutation_text = ", ".join(str(item) for item in mutations) if isinstance(
            mutations, (list, tuple)) else str(mutations or "")
        results.append({
            "name": str(design.get("name", "")),
            "strategy": _labeled([
                ("mutations", _compact(mutation_text, 150)),
                ("proposer rationale", _compact(design.get("rationale", ""), 500)),
            ], FIELD_LIMITS["strategy"]),
            "key_defense": "",
            "key_critique": "",
            "judge_assessment": "",
            "summary_source": "deterministic_proposal_extract_v1",
        })
    return results
