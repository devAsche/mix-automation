"""v9 deterministic, guardrail-bounded multi-plugin vocal mixing engine."""

from __future__ import annotations

from mix_automation.v9.config import (
    V9Profile,
    V9Stage,
    load_v9_profile,
)
from mix_automation.v9.plugin_slots import (
    ROLE_CHOICES,
    V9_RACK_PRESETS,
    V9PluginRack,
    parse_role_overrides,
    resolve_v9_plugin_rack,
)

ENGINE_NAME = "v9"


def run_v9_automix_for_song(*args, **kwargs):
    """Lazy wrapper around `mix_automation.v9.engine.run_v9_automix_for_song`."""
    from mix_automation.v9.engine import run_v9_automix_for_song as _run

    return _run(*args, **kwargs)


__all__ = [
    "ENGINE_NAME",
    "ROLE_CHOICES",
    "V9_RACK_PRESETS",
    "V9PluginRack",
    "V9Profile",
    "V9Stage",
    "load_v9_profile",
    "parse_role_overrides",
    "resolve_v9_plugin_rack",
    "run_v9_automix_for_song",
]
