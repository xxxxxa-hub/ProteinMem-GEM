"""Small provider adapter for ProteinMEM LLM calls.

Secrets stay outside committed configuration. OpenRouter credentials are read
from ``OPENROUTER_API_KEY`` when present, otherwise from the local, ignored
``openrouter.py`` file requested by the experiment owner. The file is parsed as
data instead of imported, so reading a credential cannot execute arbitrary code.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Mapping, Optional

from openai import OpenAI


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODELS = (
    "google/gemini-3.7-flash",
    "qwen/qwen3.7-flash",
)


def _literal_assignment(path: Path, variable: str) -> Optional[str]:
    """Return one literal string assignment without executing ``path``."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError, UnicodeError):
        return None
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if not any(isinstance(target, ast.Name) and target.id == variable for target in targets):
            continue
        try:
            value = ast.literal_eval(node.value)
        except (ValueError, TypeError):
            return None
        return value.strip() if isinstance(value, str) and value.strip() else None
    return None


def load_openrouter_api_key(
    secret_file: Path,
    environ: Optional[Mapping[str, str]] = None,
) -> str:
    """Load an OpenRouter key without ever logging or returning its source text."""
    env = os.environ if environ is None else environ
    key = str(env.get("OPENROUTER_API_KEY", "")).strip()
    if not key:
        key = _literal_assignment(Path(secret_file), "open_router_key") or ""
    if not key:
        raise RuntimeError(
            "OpenRouter requires OPENROUTER_API_KEY or a local openrouter.py containing "
            "a literal open_router_key assignment."
        )
    return key


def create_client(provider: str, repo_root: Path):
    """Construct the selected SDK client; no credential is retained in run config."""
    if provider == "openrouter":
        key = load_openrouter_api_key(Path(repo_root) / "openrouter.py")
        return OpenAI(base_url=OPENROUTER_BASE_URL, api_key=key)
    if provider == "openai":
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("OPENAI_API_KEY environment variable is not set.")
        return OpenAI(api_key=key)
    raise ValueError(f"Unsupported LLM provider: {provider}")


def request_text(
    client,
    *,
    provider: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    reasoning: Optional[dict] = None,
    max_tokens: int = 8192,
) -> str:
    """Call one provider and normalize its response to plain output text."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if provider == "openrouter":
        extra_body = {"reasoning": dict(reasoning)} if reasoning else {}
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            extra_body=extra_body,
        )
        usage = response.usage.model_dump() if getattr(response, "usage", None) else {}
        print(
            "[OpenRouter usage] "
            f"provider={getattr(response, 'provider', None) or 'unknown'} "
            f"model={getattr(response, 'model', None) or model} "
            f"prompt_tokens={usage.get('prompt_tokens', 'n/a')} "
            f"completion_tokens={usage.get('completion_tokens', 'n/a')} "
            f"cost={usage.get('cost', 'n/a')}",
            flush=True,
        )
        content = response.choices[0].message.content
        if isinstance(content, str) and content.strip():
            return content
        raise ValueError("OpenRouter returned an empty non-text message.")
    if provider == "openai":
        response = client.responses.create(
            model=model,
            reasoning=reasoning or {},
            input=messages,
        )
        usage = response.usage.model_dump() if getattr(response, "usage", None) else {}
        print(
            "[OpenAI usage] "
            f"model={getattr(response, 'model', None) or model} "
            f"input_tokens={usage.get('input_tokens', 'n/a')} "
            f"output_tokens={usage.get('output_tokens', 'n/a')} "
            f"total_tokens={usage.get('total_tokens', 'n/a')}",
            flush=True,
        )
        if isinstance(response.output_text, str) and response.output_text.strip():
            return response.output_text
        raise ValueError("OpenAI returned an empty non-text response.")
    raise ValueError(f"Unsupported LLM provider: {provider}")
