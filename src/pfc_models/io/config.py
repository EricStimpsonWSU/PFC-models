"""The config file of an experiment directory.

Invariant: an experiment directory always contains the exact config that
produced it, written before the first frame. Reopening an experiment with a
different config is an error - it would mix two experiments in one directory.
"""
from __future__ import annotations

import datetime as _dt
import math
import os
import tomllib
from typing import Any, Mapping

import numpy as np

CONFIG_FILE = "config.toml"


def _key(k: str) -> str:
    bare = k and all(c.isalnum() or c in "-_" for c in k)
    return k if bare else _string(k)


def _string(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def _value(v: Any) -> str:
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return repr(v)
    if isinstance(v, str):
        return _string(v)
    if isinstance(v, (_dt.date, _dt.datetime)):
        return v.isoformat()
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    if isinstance(v, Mapping):
        return "{" + ", ".join(f"{_key(k)} = {_value(x)}" for k, x in v.items()) + "}"
    raise TypeError(f"cannot write {type(v).__name__} to TOML: {v!r}")


def dumps(config: Mapping[str, Any]) -> str:
    """Minimal TOML writer: scalars, strings, dates, lists, nested tables."""
    lines: list[str] = []

    def table(prefix: str, mapping: Mapping[str, Any]) -> None:
        plain = {k: v for k, v in mapping.items() if not isinstance(v, Mapping)}
        nested = {k: v for k, v in mapping.items() if isinstance(v, Mapping)}
        if prefix and (plain or not nested):
            lines.append(f"\n[{prefix}]")
        for k, v in plain.items():
            if v is None:
                raise TypeError(f"TOML has no null; drop or replace key {prefix}.{k}")
            lines.append(f"{_key(k)} = {_value(v)}")
        for k, v in nested.items():
            table(f"{prefix}.{_key(k)}" if prefix else _key(k), v)

    table("", config)
    return "\n".join(lines).lstrip("\n") + "\n"


def write_config(root, config: Mapping[str, Any]) -> None:
    """Write config.toml, or check it matches if the experiment already exists."""
    path = os.path.join(root, CONFIG_FILE)
    text = dumps(config)
    wanted = tomllib.loads(text)
    if os.path.exists(path):
        with open(path, "rb") as fh:
            stored = tomllib.load(fh)
        if dumps(stored) != dumps(wanted):        # textual, so nan == nan
            raise ValueError(f"{path} holds a different config; an experiment directory "
                             "belongs to exactly one config")
        return
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def read_config(root) -> dict[str, Any] | None:
    path = os.path.join(root, CONFIG_FILE)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as fh:
        return tomllib.load(fh)
