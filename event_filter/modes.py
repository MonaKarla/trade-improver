"""Named, selectable presets for classifying days and windows as SPECIAL.

Mode definitions are read from config/event_filter.json (or an alternate file
selected with TRADE_IMPROVER_CONFIG_EVENT_FILTER). No mode is presented as the
correct rule; each is one configuration option.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable

from config.loader import config_path, read_json, validate_dataclass_values

from .events import Event, EventFilter, EventFilterConfig


@dataclass(frozen=True)
class ModeDefinition:
    name: str
    description: str
    config: EventFilterConfig


_MODES: dict[str, ModeDefinition] = {}
_fallback: str | None = None


def _name(name) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Mode name must be a non-empty string.")
    return name.strip()


def register_mode(
    name: str,
    config: EventFilterConfig,
    description: str,
    *,
    overwrite: bool = False,
) -> ModeDefinition:
    """Add a mode to the registry. Existing names need overwrite=True."""
    name = _name(name)
    if name == "all" or "," in name:
        raise ValueError("Mode name cannot be 'all' or contain a comma.")
    if name in _MODES and not overwrite:
        raise ValueError(f"Event mode {name!r} already exists; pass overwrite=True to replace it.")
    if not isinstance(config, EventFilterConfig):
        raise TypeError("config must be an EventFilterConfig.")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("A mode needs a description.")
    definition = ModeDefinition(name, description.strip(), config)
    _MODES[name] = definition
    return definition


def unregister_mode(name: str) -> None:
    _MODES.pop(_name(name), None)


def fallback_mode() -> str:
    """Mode used when the caller does not pass one (set in the config file)."""
    if _fallback is None:
        raise ValueError("No fallback event mode is configured.")
    return _fallback


def get_mode(name: str | None = None) -> ModeDefinition:
    key = fallback_mode() if name is None else _name(name)
    try:
        return _MODES[key]
    except KeyError:
        raise ValueError(
            f"Unknown event mode {key!r}. Available modes: {', '.join(_MODES)}."
        ) from None


def list_modes() -> list[ModeDefinition]:
    return list(_MODES.values())


def filter_for_mode(events: Iterable[Event], mode: str | None = None) -> EventFilter:
    """Build an EventFilter for a named mode (fallback mode if None)."""
    return EventFilter(events, mode=get_mode(mode).name)


def select_mode(event_filter: EventFilter, mode: str | None = None) -> EventFilter:
    """Return a filter for mode with the same events; unchanged if mode is None."""
    if mode is None:
        return event_filter
    return filter_for_mode(event_filter.events, mode)


def _config_from_json(name: str, raw: dict, lookup: dict[str, ModeDefinition]) -> EventFilterConfig:
    unknown = set(raw) - {"description", "config", "based_on"}
    if unknown:
        raise ValueError(f"Mode {name!r}: unknown keys {sorted(unknown)}.")
    settings = raw.get("config", {})
    if not isinstance(settings, dict):
        raise ValueError(f"Mode {name!r}: 'config' must be an object.")
    base = EventFilterConfig()
    if "based_on" in raw:
        parent = _name(raw["based_on"])
        if parent not in lookup:
            raise ValueError(f"Mode {name!r}: unknown based_on mode {parent!r}.")
        base = lookup[parent].config
    special = {}
    rest = dict(settings)
    for key in ("block_types", "warn_types"):
        if key not in rest:
            continue
        value = rest.pop(key)
        if value is None and key == "block_types":
            special[key] = None
        elif isinstance(value, list) and all(isinstance(v, str) for v in value):
            special[key] = tuple(value)
        else:
            raise ValueError(f"Mode {name!r}: {key} must be a list of event types.")
    values = validate_dataclass_values(f"Mode {name!r}", EventFilterConfig, rest)
    try:
        return replace(base, **special, **values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Mode {name!r}: {exc}") from None


def load_modes(
    path: str | Path | None = None, *, overwrite: bool = False, reset: bool = False
) -> list[ModeDefinition]:
    """Register modes from a JSON file: {"modes": {name: {description, config}}}.

    An optional fallback_mode changes the mode used when none is passed.
    reset=True replaces the whole registry. The whole file is validated
    before anything is registered.
    """
    global _fallback
    p = config_path("event_filter", path)
    data = read_json(p)
    unknown = sorted(set(data) - {"fallback_mode", "modes"})
    if unknown:
        raise ValueError(f"{p.name}: unknown section(s): {', '.join(unknown)}")
    if not isinstance(data.get("modes"), dict):
        raise ValueError(f"{p.name}: 'modes' must be an object.")
    lookup = {} if reset else dict(_MODES)
    pending: list[ModeDefinition] = []
    for raw_name, raw in data["modes"].items():
        name = _name(raw_name)
        if any(d.name == name for d in pending):
            raise ValueError(f"Mode {name!r} is defined more than once.")
        if name == "all" or "," in name:
            raise ValueError("Mode name cannot be 'all' or contain a comma.")
        if name in lookup and not overwrite:
            raise ValueError(
                f"Event mode {name!r} already exists; pass overwrite=True to replace it."
            )
        if not isinstance(raw, dict):
            raise ValueError(f"Mode {name!r} must be an object.")
        description = raw.get("description")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"Mode {name!r} needs a description.")
        definition = ModeDefinition(name, description.strip(), _config_from_json(name, raw, lookup))
        lookup[name] = definition
        pending.append(definition)
    new_fallback = data.get("fallback_mode", None if reset else _fallback)
    if new_fallback is not None:
        new_fallback = _name(new_fallback)
        if new_fallback not in lookup:
            raise ValueError(f"{p.name}: fallback_mode {new_fallback!r} is not a defined mode.")
    if reset:
        _MODES.clear()
    for definition in pending:
        _MODES[definition.name] = definition
    _fallback = new_fallback
    return pending


def save_modes(path: str | Path, modes: Iterable[str] | None = None) -> None:
    """Write selected modes (default: all) as JSON that load_modes can read."""
    names = list(_MODES) if modes is None else [_name(m) for m in modes]
    out = {}
    for name in names:
        d = get_mode(name)
        out[d.name] = {"description": d.description, "config": asdict(d.config)}
    with Path(path).open("w", encoding="utf-8") as fh:
        json.dump({"modes": out}, fh, indent=2)
        fh.write(chr(10))


load_modes(reset=True)
