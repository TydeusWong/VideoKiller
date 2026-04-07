from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
from typing import Any, Dict

import yaml


def _load_dotenv_file(dotenv_path: Path = Path(".env")) -> None:
    if not dotenv_path.exists():
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue

        if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
            value = value[1:-1]
        os.environ.setdefault(key, value)


def _apply_dot_override(target: Dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    cursor = target
    for part in parts[:-1]:
        if part not in cursor or not isinstance(cursor[part], dict):
            cursor[part] = {}
        cursor = cursor[part]
    cursor[parts[-1]] = value


def _resolve_env_placeholders(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _resolve_env_placeholders(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_env_placeholders(v) for v in value]
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        env_name = value[2:-1].strip()
        return os.getenv(env_name, "")
    return value


def _apply_llm_api_key_env_overrides(config: Dict[str, Any]) -> None:
    llm_cfg = config.get("llm", {})
    if not isinstance(llm_cfg, dict):
        return

    for provider_name, provider_cfg in llm_cfg.items():
        if provider_name == "active_provider" or not isinstance(provider_cfg, dict):
            continue
        env_name = provider_cfg.get("api_key_env")
        if not env_name or not isinstance(env_name, str):
            continue
        env_value = os.getenv(env_name, "").strip()
        if env_value:
            provider_cfg["api_key"] = env_value


def load_config(config_path: str | Path, overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    _load_dotenv_file()
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    merged = deepcopy(config)
    for key, value in (overrides or {}).items():
        _apply_dot_override(merged, key, value)
    merged = _resolve_env_placeholders(merged)
    _apply_llm_api_key_env_overrides(merged)
    return merged
