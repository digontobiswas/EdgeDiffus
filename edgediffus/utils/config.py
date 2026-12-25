"""YAML configs with inheritance, environment interpolation and CLI overrides.

A config file may name a parent with ``_base_: other.yaml`` (path relative to
the file). Values of the form ``${env:NAME}`` or ``${env:NAME,default}`` are
replaced from the environment, so the same file works for every user on the
cluster. Overrides are ``dotted.key=value`` strings; the value is parsed as YAML.
"""
from __future__ import annotations

import copy
import os
import re
from typing import Any, Dict, Iterable, Optional

import yaml

_ENV_PATTERN = re.compile(r"\$\{env:([A-Za-z_][A-Za-z0-9_]*)(?:,([^}]*))?\}")
# YAML 1.1 reads "1e-4" or "5e5" as strings (it wants "1.0e-4"); treat them as numbers.
_FLOAT = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+$")


def _coerce(value: Any) -> Any:
    if isinstance(value, str) and _FLOAT.match(value.strip()):
        return float(value)
    if isinstance(value, dict):
        return {k: _coerce(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_coerce(v) for v in value]
    return value


class Cfg(dict):
    """Dictionary with attribute access, recursively."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def to_dict(self) -> Dict[str, Any]:
        return _to_plain(self)


def _to_plain(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _to_plain(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_to_plain(v) for v in node]
    return node


def _wrap(node: Any) -> Any:
    if isinstance(node, dict):
        return Cfg({k: _wrap(v) for k, v in node.items()})
    if isinstance(node, list):
        return [_wrap(v) for v in node]
    return node


def _interpolate(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _interpolate(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_interpolate(v) for v in node]
    if isinstance(node, str):
        def repl(match: "re.Match[str]") -> str:
            name, default = match.group(1), match.group(2)
            value = os.environ.get(name)
            if value is None:
                if default is None:
                    raise KeyError(f"Environment variable {name} is not set (needed by config)")
                return default
            return value

        replaced = _ENV_PATTERN.sub(repl, node)
        if replaced != node and _ENV_PATTERN.fullmatch(node.strip()):
            # A value that was only an env reference is parsed (numbers, bools).
            try:
                return yaml.safe_load(replaced)
            except yaml.YAMLError:
                return replaced
        return replaced
    return node


def deep_merge(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_raw(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    base = data.pop("_base_", None)
    if base is not None:
        bases = base if isinstance(base, list) else [base]
        merged: Dict[str, Any] = {}
        for b in bases:
            merged = deep_merge(merged, _load_raw(os.path.join(os.path.dirname(path), b)))
        data = deep_merge(merged, data)
    return data


def set_dotted(data: Dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = data
    for part in parts[:-1]:
        if part not in node or not isinstance(node[part], dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = value


def load_config(path: str, overrides: Optional[Iterable[str]] = None) -> Cfg:
    data = _load_raw(path)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got: {item}")
        key, raw = item.split("=", 1)
        set_dotted(data, key.strip(), yaml.safe_load(raw))
    return _wrap(_coerce(_interpolate(data)))


def save_config(cfg: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_to_plain(cfg), f, sort_keys=False)
