"""Shared loader for the project's JSON configuration files.

Files live in the top-level config/ folder, one per module. An alternate file
can be selected with the environment variable TRADE_IMPROVER_CONFIG_<NAME>
(for example TRADE_IMPROVER_CONFIG_SCANNER=/path/to/scanner.json), an entire
alternate folder with TRADE_IMPROVER_CONFIG_DIR, or an explicit path passed to
load_config(). JSON is part of Python's standard library (Python 3.10+).
"""

from __future__ import annotations

import copy
import json
import math
import os
from dataclasses import MISSING, asdict, fields
from pathlib import Path
from typing import Any, Callable

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent


def config_path(name: str, path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    env = os.environ.get(f"TRADE_IMPROVER_CONFIG_{name.upper()}")
    if env:
        return Path(env)
    folder = os.environ.get("TRADE_IMPROVER_CONFIG_DIR")
    return (Path(folder) if folder else DEFAULT_CONFIG_DIR) / f"{name}.json"


def _unique_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate configuration key: {key!r}")
        out[key] = value
    return out


def _reject_constant(value):
    raise ValueError(f"Non-finite number in configuration: {value}")


def read_json(path: str | Path) -> dict:
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh, object_pairs_hook=_unique_object,
                             parse_constant=_reject_constant)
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


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_settings(
    name: str,
    defaults: dict,
    path: str | Path | None = None,
    *,
    bounds: dict | None = None,
    nullable: dict | None = None,
    validate: Callable[[dict], None] | None = None,
) -> dict:
    """Load module settings and validate them against the code defaults.

    Omitted keys use code defaults. If the bundled file is absent, all code
    defaults are used. A missing alternate file is an error.
    """
    p = config_path(name, path)
    explicit = (
        path is not None
        or bool(os.environ.get(f"TRADE_IMPROVER_CONFIG_{name.upper()}"))
        or bool(os.environ.get("TRADE_IMPROVER_CONFIG_DIR"))
    )
    data = {} if not explicit and not p.exists() else read_json(p)
    bounds = bounds or {}
    nullable = nullable or {}

    def check_bound(where, value, low, high):
        if isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                check_bound(f"{where}[{i}]", item, low, high)
        elif isinstance(value, dict):
            for key, item in value.items():
                check_bound(f"{where}.{key}", item, low, high)
        elif value is not None:
            if low is not None and value < low:
                raise ValueError(f"{where}: must be >= {low}, got {value!r}")
            if high is not None and value > high:
                raise ValueError(f"{where}: must be <= {high}, got {value!r}")

    def merge(where, base, values, top=False, prefix=""):
        if not isinstance(values, dict):
            raise ValueError(f"{where}: expected an object.")
        unknown = sorted(set(values) - set(base))
        if unknown:
            raise ValueError(f"{where}: unknown setting(s): {', '.join(unknown)}")
        out = copy.deepcopy(base)
        for key, value in values.items():
            template = base[key]
            loc = f"{where}.{key}"
            setting = f"{prefix}.{key}" if prefix else key
            if setting in nullable:
                if value is None:
                    out[key] = None
                    continue
                template = nullable[setting]
            checked = (
                merge(loc, template, value, prefix=setting)
                if isinstance(template, dict)
                else _check_value(loc, value, template)
            )
            if top and key in bounds:
                check_bound(loc, checked, *bounds[key])
            out[key] = checked
        return out

    out = merge(p.name, defaults, data, top=True)
    if validate is not None:
        try:
            validate(out)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{p.name}: {exc}") from None
    return out


def configure_dataclass(name: str, *, bounds=None, nullable=None, validate=None):
    """Apply a config file to a dataclass whose fields all have default values.

    The original field values remain the fallback. cls.from_config(path)
    loads another file without changing the active defaults.
    """
    def decorate(cls):
        original = asdict(cls())

        def load(path=None):
            return load_settings(
                name, original, path, bounds=bounds, nullable=nullable, validate=validate
            )

        values = load()
        init_fields = [f for f in fields(cls) if f.init]
        defaults = list(cls.__init__.__defaults__ or ())
        if len(defaults) != len(init_fields):
            raise TypeError(f"{cls.__name__}: all fields must have defaults.")
        for i, f in enumerate(init_fields):
            value = values[f.name]
            if f.default_factory is not MISSING:
                raise TypeError(
                    f"{cls.__name__}.{f.name}: default factories need explicit configuration."
                )
            else:
                f.default = value
                setattr(cls, f.name, value)
                defaults[i] = value
        cls.__init__.__defaults__ = tuple(defaults)

        def from_config(cls_, path=None):
            return cls_(**load(path))

        cls.from_config = classmethod(from_config)
        return cls

    return decorate
