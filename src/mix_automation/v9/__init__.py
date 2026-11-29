"""v9 deterministic, guardrail-bounded vocal mixing engine (85-point Studio One foundation)."""

from __future__ import annotations

from mix_automation.v9.config import (
    V9Profile,
    V9Stage,
    load_v9_profile,
)

ENGINE_NAME = "v9"


def run_v9_automix_for_song(*args, **kwargs):
    """Lazy wrapper around `mix_automation.v9.engine.run_v9_automix_for_song`."""
    from mix_automation.v9.engine import run_v9_automix_for_song as _run

    return _run(*args, **kwargs)


__all__ = [
    "ENGINE_NAME",
    "V9Profile",
    "V9Stage",
    "load_v9_profile",
    "run_v9_automix_for_song",
]
