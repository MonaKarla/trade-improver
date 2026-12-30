"""Shared loader for the project's JSON configuration files.

Files live in the top-level config/ folder, one per module. An alternate file
can be selected with the environment variable TRADE_IMPROVER_CONFIG_<NAME>
(for example TRADE_IMPROVER_CONFIG_SCANNER=/path/to/scanner.json), an entire
alternate folder with TRADE_IMPROVER_CONFIG_DIR, or an explicit path passed to
load_config(). JSON is part of Python's standard library (Python 3.10+).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import fields
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent


def config_path(name: str, path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    env = os.environ.get(f"TRADE_IMPROVER_CONFIG_{name.upper()}")
    if env:
        return Path(env)
    folder = os.environ.get("TRADE_IMPROVER_CONFIG_DIR")
    return (Path(folder) if folder else DEFAULT_CONFIG_DIR) / f"{name}.json"


def read_json(path: str | Path) -> dict:
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        raise FileNotFoundError(f"Configuration file not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name}: invalid JSON at line {exc.lineno}: {exc.msg}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: top level must be a JSON object.")
    return data


def _check_value(where: str, value: Any, template: Any) -> Any:
    if isinstance(template, bool):
        ok = isinstance(value, bool)
    elif isinstance(template, int):
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif isinstance(template, float):
        ok = (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )
    elif isinstance(template, str):
        ok = isinstance(value, str)
    elif template is None:
        ok = value is None
    elif isinstance(template, (tuple, list)):
        ok = isinstance(value, list)
        if ok:
            items = []
            for i, item in enumerate(value):
                if template:
                    item = _check_value(f"{where}[{i}]", item, template[0])
                items.append(item)
            return tuple(items) if isinstance(template, tuple) else items
    elif isinstance(template, dict):
        ok = isinstance(value, dict)
    else:
        ok = True
    if not ok:
        raise ValueError(f"{where}: expected {type(template).__name__}, got {value!r}")
    return value


def validate_dataclass_values(where: str, cls: type, data: dict, defaults: Any = None) -> dict:
    """Check keys and types against a dataclass; return constructor values.

    Missing keys fall back to the dataclass defaults. Unknown keys are errors.
    """
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected an object.")
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ValueError(f"{where}: unknown setting(s): {', '.join(unknown)}")
    if defaults is None:
        defaults = cls()
    out = {}
    for key, value in data.items():
        template = getattr(defaults, key)
        out[key] = _check_value(f"{where}.{key}", value, template)
    return out


def load_config(name: str, path: str | Path | None = None, *, sections: set[str] | None = None) -> dict:
    p = config_path(name, path)
    data = read_json(p)
    if sections is not None:
        unknown = sorted(set(data) - set(sections))
        if unknown:
            raise ValueError(f"{p.name}: unknown section(s): {', '.join(unknown)}")
    return data


def load_dataclass(name: str, cls: type, *, section: str | None = None,
                   path: str | Path | None = None) -> Any:
    """Build a dataclass from a config file."""
    data = load_config(name, path, sections={section} if section else None)
    p = config_path(name, path).name
    if section is not None:
        if section not in data:
            raise ValueError(f"{p}: missing section '{section}'")
        data = data[section]
    values = validate_dataclass_values(p, cls, data)
    try:
        return cls(**values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{p}: {exc}") from None
