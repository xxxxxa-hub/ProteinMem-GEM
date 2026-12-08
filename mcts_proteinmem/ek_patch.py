"""Deterministic stable-ID merge logic for incremental experiential knowledge."""

import re


ID_PATTERN = re.compile(r"^EK(\d+)$")


def _clean_content(value):
    return " ".join(str(value or "").split()).strip()


def _content_key(value):
    return re.sub(r"[^a-z0-9]+", " ", _clean_content(value).lower()).strip()


def normalize_ek_entries(entries, round_num=0):
    """Coerce legacy strings or structured entries into stable-ID dictionaries."""
    normalized = []
    used_ids = set()
    next_number = 1
    for raw in entries or []:
        if isinstance(raw, str):
            content = _clean_content(raw)
            entry_id = ""
            created_round = round_num
            updated_round = round_num
        elif isinstance(raw, dict):
            content = _clean_content(raw.get("content"))
            entry_id = str(raw.get("id", "")).strip().upper()
            created_round = int(raw.get("created_round", round_num) or round_num)
            updated_round = int(raw.get("updated_round", created_round) or created_round)
        else:
            continue
        if not content:
            continue
        match = ID_PATTERN.fullmatch(entry_id)
        if not match or entry_id in used_ids:
            while f"EK{next_number:03d}" in used_ids:
                next_number += 1
            entry_id = f"EK{next_number:03d}"
        match = ID_PATTERN.fullmatch(entry_id)
        next_number = max(next_number, int(match.group(1)) + 1)
        used_ids.add(entry_id)
        normalized.append({
            "id": entry_id,
            "content": content,
            "created_round": created_round,
            "updated_round": updated_round,
        })
    return normalized


def ek_contents_for_reasoning(entries):
    """Hide patch bookkeeping so downstream roles keep the legacy list-of-text interface."""
    contents = []
    for entry in entries or []:
        value = entry.get("content", "") if isinstance(entry, dict) else entry
        content = _clean_content(value)
        if content:
            contents.append(content)
    return contents


def apply_ek_patch(current_entries, patch_output, max_entries, round_num):
    """Apply localized add/replace/delete operations and return (entries, audit).

    Deletes and replacements are applied before additions regardless of LLM order, so an
    editor can explicitly free capacity and then add a new observation. Untouched entries
    survive byte-for-byte. Invalid operations are ignored and recorded rather than causing
    an implicit full-library rewrite.
    """
    entries = normalize_ek_entries(current_entries, round_num=round_num)
    original_ids = [entry["id"] for entry in entries]
    by_id = {entry["id"]: dict(entry) for entry in entries}
    operations = patch_output.get("operations", []) if isinstance(patch_output, dict) else []
    if not isinstance(operations, list):
        operations = []

    audit = {
        "requested_operations": len(operations),
        "applied_add": 0,
        "applied_replace": 0,
        "applied_delete": 0,
        "ignored": [],
    }

    deferred_adds = []
    touched_existing = set()
    for index, operation in enumerate(operations):
        if not isinstance(operation, dict):
            audit["ignored"].append({"index": index, "reason": "operation is not an object"})
            continue
        action = str(operation.get("op", "")).strip().lower()
        entry_id = str(operation.get("id", "")).strip().upper()
        content = _clean_content(operation.get("content"))
        if action == "add":
            if not content:
                audit["ignored"].append({"index": index, "reason": "add has empty content"})
            else:
                deferred_adds.append((index, content))
            continue
        if action not in {"replace", "delete"}:
            audit["ignored"].append({"index": index, "reason": f"unknown op {action!r}"})
            continue
        if entry_id not in by_id:
            audit["ignored"].append({"index": index, "reason": f"unknown id {entry_id!r}"})
            continue
        if entry_id in touched_existing:
            audit["ignored"].append({"index": index, "reason": f"id {entry_id} edited twice"})
            continue
        if action == "delete":
            touched_existing.add(entry_id)
            del by_id[entry_id]
            audit["applied_delete"] += 1
        elif not content:
            audit["ignored"].append({"index": index, "reason": "replace has empty content"})
        else:
            touched_existing.add(entry_id)
            by_id[entry_id]["content"] = content
            by_id[entry_id]["updated_round"] = round_num
            audit["applied_replace"] += 1

    ordered = [by_id[entry_id] for entry_id in original_ids if entry_id in by_id]
    existing_content = {_content_key(entry["content"]) for entry in ordered}
    used_ids = {entry["id"] for entry in ordered}
    # Never reuse a deleted identifier: IDs are provenance handles across the run. Each
    # round owns a disjoint block of 100 numeric IDs, so even an ID deleted in a prior
    # round (and therefore absent from current_entries) cannot be allocated again.
    round_floor = max(0, int(round_num) - 1) * 100 + 1
    next_number = max(
        max([int(ID_PATTERN.fullmatch(entry_id).group(1)) for entry_id in original_ids] or [0]) + 1,
        round_floor,
    )
    for index, content in deferred_adds:
        key = _content_key(content)
        if key in existing_content:
            audit["ignored"].append({"index": index, "reason": "duplicate content"})
            continue
        if len(ordered) >= max_entries:
            audit["ignored"].append({"index": index, "reason": "capacity requires explicit delete"})
            continue
        while f"EK{next_number:03d}" in used_ids:
            next_number += 1
        entry_id = f"EK{next_number:03d}"
        next_number += 1
        used_ids.add(entry_id)
        existing_content.add(key)
        ordered.append({
            "id": entry_id,
            "content": content,
            "created_round": round_num,
            "updated_round": round_num,
        })
        audit["applied_add"] += 1

    audit["entries_before"] = len(entries)
    audit["entries_after"] = len(ordered)
    audit["untouched_ids"] = [
        entry_id for entry_id in original_ids
        if entry_id in by_id and entry_id not in touched_existing
    ]
    return ordered, audit
