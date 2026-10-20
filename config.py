"""Configuration loading: YAML defaults plus optional nested overrides."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


def _deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load the YAML config and apply nested ``overrides`` (``None`` values are ignored)."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if overrides:
        _deep_update(cfg, copy.deepcopy(_drop_none(overrides)))
    return cfg


def _drop_none(d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            v = _drop_none(v)
            if v:
                out[k] = v
        elif v is not None:
            out[k] = v
    return out


def resolve_path(path: str | Path) -> Path:
    """Resolve a config path relative to the project root unless it is already absolute."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def model_path(cfg: dict[str, Any], run_name: str) -> Path:
    return resolve_path(cfg["paths"]["models_dir"]) / f"{run_name}.keras"


def default_run_name(model_name: str) -> str:
    return {"cnn": "malaria_cnn", "mobilenetv2": "malaria_mobilenetv2"}.get(model_name, f"malaria_{model_name}")
