"""Fail-closed provenance checks for checkpointed experiment resumes."""

from __future__ import annotations

import json
from pathlib import Path


def require_exact_resume_config(config_path, current_config):
    """Reject a resume unless its complete configuration matches exactly.

    The stored configuration includes every CLI argument, all model roles, and
    hashes of prompt/search/runtime source files.  Comparing the complete
    object prevents a checkpoint from silently resuming under changed code or
    prompt-affecting flags while retaining the original run_config file.
    """
    path = Path(config_path)
    try:
        stored = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"cannot verify checkpoint provenance from {path}"
        ) from error
    if stored == current_config:
        return
    keys = sorted(
        key for key in set(stored) | set(current_config)
        if stored.get(key) != current_config.get(key)
    )
    raise RuntimeError(
        "checkpoint resume configuration differs from the current invocation "
        f"at: {', '.join(keys) or '<non-mapping configuration>'}"
    )
