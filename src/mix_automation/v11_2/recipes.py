"""Recipes: one name for a complete set of switches, so any version can be rendered again (``--recipe <name>``).

``recipes/<name>.toml`` wins over the built-in preset of the same name. A recipe file lists every switch it turns on;
a switch it does not mention is off, so a switch added later never changes an old recipe.

    name = "opus_v11_3"
    description = "..."
    ride_strength = 1.0          # optional, needs syllable_ride

    [flags]
    graph_first_parity = true

    [params.parallel_mid]        # optional overrides (v11_2/parallel.py)
    return_rel_db = -12.0
"""

from __future__ import annotations

import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from mix_automation.v11.models import V11FeatureFlags

RECIPE_DIR = Path(__file__).resolve().parents[2].parent / "recipes"
# The strength of every judged M5 render (docs/V11_2_M5_RIDE.md)
JUDGED_RIDE_STRENGTH = 1.0


@dataclass(frozen=True)
class RecipeSpec:
    name: str
    description: str
    feature_flags: V11FeatureFlags
    ride_strength: float | None = None  # None: the planner default
    extra_params: dict[str, Any] = field(default_factory=dict)


def _opus_flags() -> V11FeatureFlags:
    return replace(
        V11FeatureFlags.v11_2_m5(),
        smart_intake=True,
        non_destructive_ride_s1=True,
        opus_local_ride=True,
        parallel_mid_sat=True,
        lowmid_snr_excess_eq=True,
        space_diffuse_match_v2=True,
    )


def _carbon_flags() -> V11FeatureFlags:
    return replace(
        V11FeatureFlags.v11_2_m5(),
        smart_intake=True,
        non_destructive_ride_s1=True,
        carbon_backing_ride=True,
        parallel_mid_body=True,
        light_serial_comp=True,
        lowmid_snr_excess_eq=True,
        space_diffuse_match_v2=True,
        harmony_bus_polish=True,
    )


_BUILTIN: dict[str, tuple[str, Callable[[], V11FeatureFlags], float | None]] = {
    "v11_0": ("v11.0: every v11.1 / v11.2 / v11.3 switch off.", V11FeatureFlags.legacy_v11_0, None),
    "v11_1": ("v11.1: the dataclass default.", V11FeatureFlags, None),
    "v11_2_base": ("v11.2-base (M4.2 + harmony lanes): the current default.", V11FeatureFlags.v11_2_base, None),
    "v11_2_m5": (
        "v11.2-base + the M5 syllable ride at the judged strength, printed into the lead WAV.",
        V11FeatureFlags.v11_2_m5,
        JUDGED_RIDE_STRENGTH,
    ),
    "opus_v11_3": (
        "Opus 5.6 plan (docs/V11_3_PLAN.md): deep serial compression kept, local ride, mid-only saturation.",
        _opus_flags,
        JUDGED_RIDE_STRENGTH,
    ),
    "carbon_v11_3": (
        "Carbon plan (docs/V11_3_CARBON_PLAN.md): ride against the backing, lighter serial compression, FX Mid Body.",
        _carbon_flags,
        JUDGED_RIDE_STRENGTH,
    ),
}


def builtin_recipe(name: str) -> RecipeSpec:
    description, flags, strength = _BUILTIN[name]
    return RecipeSpec(name, description, flags(), strength)


def recipe_from_toml(path: Path) -> RecipeSpec:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    unknown = set(data) - {"name", "description", "ride_strength", "flags", "params"}
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    flags = dict(data.get("flags") or {})
    known = {f.name for f in fields(V11FeatureFlags)}
    if set(flags) - known:
        raise ValueError(f"{path}: unknown switches {sorted(set(flags) - known)}")
    not_bool = sorted(k for k, v in flags.items() if not isinstance(v, bool))
    if not_bool:
        raise ValueError(f"{path}: switches must be true or false: {not_bool}")
    strength = data.get("ride_strength")
    return RecipeSpec(
        name=str(data.get("name", Path(path).stem)),
        description=str(data.get("description", "")),
        feature_flags=replace(V11FeatureFlags.legacy_v11_0(), **flags),
        ride_strength=None if strength is None else float(strength),
        extra_params=dict(data.get("params") or {}),
    )


def available_recipes(recipe_dir: Path = RECIPE_DIR) -> list[str]:
    files = [p.stem for p in Path(recipe_dir).glob("*.toml")] if Path(recipe_dir).is_dir() else []
    return sorted({*_BUILTIN, *files})


def load_recipe(name: str, recipe_dir: Path = RECIPE_DIR) -> RecipeSpec:
    """A recipe by name, or by path when ``name`` ends in ``.toml``."""
    if name.endswith(".toml"):
        return recipe_from_toml(Path(name))
    path = Path(recipe_dir) / f"{name}.toml"
    if path.is_file():
        return recipe_from_toml(path)
    if name in _BUILTIN:
        return builtin_recipe(name)
    raise ValueError(f"unknown recipe {name!r}; available: {', '.join(available_recipes(recipe_dir))}")
