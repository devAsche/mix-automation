"""v9.4 role-based multi-plugin rack, song-style presets, and live VST3 preset capture.

Allows each mixing role (levelling comp 1/2, parallel comp, optical body comp, optional color EQ,
de-esser, mid saturator, peak limiter, doubler, room, main reverb, delay, master glue) to select
among multiple verified real VST3 plugins so different songs can use the best-fitting sonic tools,
while capturing every calibrated native Steinberg `.vstpreset` for 1:1 Studio One 5.5 live export.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

# Every mixing role and the verified plugin keys (or "none" / "dsp_delay") allowed for that role.
ROLE_CHOICES: dict[str, tuple[str, ...]] = {
    "sculpt_eq": ("persistent_q",),
    "level_comp1": ("waves_rcomp", "waves_c1", "vca_compressor", "none"),
    "level_comp2": ("waves_rcomp", "waves_c1", "vca_compressor", "none"),
    "parallel_comp": ("waves_cla76", "vca_compressor", "none"),
    "body_comp": ("uad_la2a", "waves_cla3a", "waves_rcomp", "none"),
    "color_eq": ("none", "slick_eq", "uad_pultec_eqp1a", "uad_pultec_meq5"),
    "resonance_tamer": ("soothe2", "none"),
    "deesser": ("rx10_deess", "soothe2", "none"),
    "mid_saturator": ("saturation_knob", "izotope_trash2", "none"),
    "lead_limiter": ("khs_limiter", "waves_l1", "none"),
    "vocal_bus_clipper": ("khs_clipper", "none"),
    "vocal_bus_glue": ("vca_compressor", "uad_la2a", "waves_rcomp", "none"),
    "doubler": ("vocal_doubler", "waves_doubler2", "none"),
    "room_reverb": ("phoenix_verb", "none"),
    "main_reverb": ("rev_plate_140", "exponential_r2", "none"),
    "delay": ("khs_dual_delay", "waves_h_delay", "dsp_delay", "none"),
    "master_saturator": ("saturation_knob", "none"),
    "master_glue": ("vca_compressor", "waves_rcomp", "none"),
    "master_limiter": ("wave_breaker",),
}

# Mapping from plugin_registry.py keys to DEFAULT_S1_PLUGIN_SPECS keys where historical names differ.
S1_SPEC_KEY_ALIAS: dict[str, str] = {
    "uad_pultec_eqp1a": "uad_pultec",
    "exponential_r2": "r2",
    "izotope_vocalsynth2": "vocalsynth2",
    "waves_h_delay": "h_delay",
    "waves_doubler2": "doubler2",
}

# Reverse alias so Studio One preset checkers can load plugins back from registry keys.
REGISTRY_KEY_FROM_S1: dict[str, str] = {v: k for k, v in S1_SPEC_KEY_ALIAS.items()}

# True Mono Waves variants used automatically on the Mono `Vocal Lead` track
MONO_LEAD_PLUGIN_MAP: dict[str, str] = {
    "waves_rcomp": "waves_rcomp_mono",
    "waves_c1": "waves_c1_mono",
    "waves_cla3a": "waves_cla3a_mono",
    "waves_l1": "waves_l1_mono",
}


def lead_mono_plugin_key(registry_key: str) -> str:
    """Resolve a user-facing plugin key to its true Mono variant for the Mono Vocal Lead track."""
    return MONO_LEAD_PLUGIN_MAP.get(registry_key, registry_key)


def is_mono_only_plugin(registry_key: str) -> bool:
    """Return True when the resolved registry key is a 1-channel Mono-only plugin."""
    return registry_key.endswith("_mono")


def s1_spec_key_for(registry_key: str) -> str:
    """Return the exact `DEFAULT_S1_PLUGIN_SPECS` key for a plugin registry key."""
    return S1_SPEC_KEY_ALIAS.get(registry_key, registry_key)


def registry_key_for(s1_key: str) -> str:
    """Return the `plugin_registry.py` key for a `DEFAULT_S1_PLUGIN_SPECS` key."""
    return REGISTRY_KEY_FROM_S1.get(s1_key, s1_key)


@dataclass(frozen=True)
class V9PluginRack:
    """Concrete plugin selection for every role in a v9 render & Studio One 5.5 live session."""

    sculpt_eq: str = "persistent_q"
    level_comp1: str = "waves_rcomp"
    level_comp2: str = "waves_rcomp"
    parallel_comp: str = "waves_cla76"
    body_comp: str = "uad_la2a"
    color_eq: str = "slick_eq"
    resonance_tamer: str = "soothe2"
    deesser: str = "rx10_deess"
    mid_saturator: str = "none"
    lead_limiter: str = "khs_limiter"
    vocal_bus_clipper: str = "khs_clipper"
    vocal_bus_glue: str = "vca_compressor"
    doubler: str = "vocal_doubler"
    room_reverb: str = "phoenix_verb"
    main_reverb: str = "exponential_r2"
    delay: str = "khs_dual_delay"
    master_saturator: str = "saturation_knob"
    master_glue: str = "vca_compressor"
    master_limiter: str = "wave_breaker"

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def validate_v9_plugin_rack(rack: V9PluginRack) -> V9PluginRack:
    """Validate every role slot against `ROLE_CHOICES`."""
    for role, allowed in ROLE_CHOICES.items():
        val = getattr(rack, role)
        if val not in allowed:
            raise ValueError(
                f"invalid v9 plugin for role {role!r}: {val!r} (allowed: {list(allowed)})"
            )
    return rack


# Named curated racks tailored to song archetypes and engineering workflows.
V9_RACK_PRESETS: dict[str, V9PluginRack] = {
    "ryo_default": V9PluginRack(),
    "clean_c1": V9PluginRack(
        level_comp1="waves_c1",
        level_comp2="waves_c1",
        parallel_comp="waves_cla76",
        body_comp="waves_cla3a",
        color_eq="slick_eq",
        mid_saturator="none",
        lead_limiter="waves_l1",
        main_reverb="exponential_r2",
        delay="khs_dual_delay",
    ),
    "ballad_silky": V9PluginRack(
        level_comp1="waves_rcomp",
        level_comp2="waves_c1",
        parallel_comp="none",
        body_comp="uad_la2a",
        color_eq="slick_eq",
        resonance_tamer="none",
        deesser="soothe2",
        mid_saturator="none",
        lead_limiter="khs_limiter",
        vocal_bus_clipper="none",
        vocal_bus_glue="uad_la2a",
        main_reverb="exponential_r2",
        delay="waves_h_delay",
    ),
    "rock_punch": V9PluginRack(
        level_comp1="waves_rcomp",
        level_comp2="vca_compressor",
        parallel_comp="waves_cla76",
        body_comp="waves_cla3a",
        color_eq="slick_eq",
        deesser="rx10_deess",
        mid_saturator="none",
        lead_limiter="waves_l1",
        main_reverb="exponential_r2",
        delay="khs_dual_delay",
    ),
    "fast_vca": V9PluginRack(
        level_comp1="vca_compressor",
        level_comp2="none",
        parallel_comp="none",
        body_comp="uad_la2a",
        color_eq="slick_eq",
        resonance_tamer="none",
        deesser="rx10_deess",
        mid_saturator="none",
        lead_limiter="khs_limiter",
        vocal_bus_glue="vca_compressor",
        doubler="vocal_doubler",
        room_reverb="phoenix_verb",
        main_reverb="exponential_r2",
        delay="khs_dual_delay",
    ),
}

ARCHETYPE_TO_RACK: dict[str, str] = {
    "lush_ballad": "ballad_silky",
    "standard_pop": "ryo_default",
    "dry_tight": "rock_punch",
}


def parse_role_overrides(items: list[str] | tuple[str, ...] | None) -> dict[str, str]:
    """Parse repeatable CLI `role=plugin_key` strings into an override dict."""
    out: dict[str, str] = {}
    for raw in items or ():
        if "=" not in raw:
            raise ValueError(f"expected 'role=plugin_key', got {raw!r}")
        role, plug = raw.split("=", 1)
        role = role.strip()
        plug = plug.strip()
        if role not in ROLE_CHOICES:
            raise ValueError(f"unknown v9 plugin role {role!r} (valid: {sorted(ROLE_CHOICES)})")
        out[role] = plug
    return out


def resolve_v9_plugin_rack(
    preset_name: str = "ryo_default",
    *,
    archetype: str | None = None,
    json_path: Path | str | None = None,
    overrides: dict[str, str] | None = None,
    fast_comp: bool = False,
) -> tuple[V9PluginRack, str]:
    """Resolve concrete `V9PluginRack` from preset/auto + optional JSON + CLI overrides."""
    resolved_name = preset_name.strip().lower() if preset_name else "ryo_default"
    if resolved_name == "auto":
        resolved_name = ARCHETYPE_TO_RACK.get(archetype or "", "ryo_default")
    if fast_comp and resolved_name == "ryo_default" and json_path is None and not overrides:
        resolved_name = "fast_vca"
    if resolved_name not in V9_RACK_PRESETS:
        raise ValueError(
            f"unknown v9 plugin rack preset {preset_name!r} "
            f"(valid: ['auto', {', '.join(repr(k) for k in V9_RACK_PRESETS)}])"
        )

    rack = V9_RACK_PRESETS[resolved_name]
    merged: dict[str, str] = {}
    if json_path is not None:
        raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"v9 plugins JSON must be an object: {json_path}")
        merged.update({str(k): str(v) for k, v in raw.items()})
    if overrides:
        merged.update({str(k): str(v) for k, v in overrides.items()})
    unknown = sorted(set(merged) - set(ROLE_CHOICES))
    if unknown:
        raise ValueError(f"unknown v9 plugin role(s): {unknown}")
    if merged:
        rack = replace(rack, **merged)
    if fast_comp:
        # Honor --v9-fast-comp for any Waves slots not explicitly overridden by the user
        fast_patch: dict[str, str] = {}
        for role in (
            "level_comp1",
            "level_comp2",
            "parallel_comp",
            "body_comp",
            "lead_limiter",
            "vocal_bus_glue",
            "delay",
        ):
            if role in merged:
                continue
            cur = getattr(rack, role)
            if cur.startswith("waves_"):
                fallback = {
                    "level_comp1": "vca_compressor",
                    "level_comp2": "none",
                    "parallel_comp": "none",
                    "body_comp": "uad_la2a",
                    "lead_limiter": "khs_limiter",
                    "vocal_bus_glue": "vca_compressor",
                    "delay": "khs_dual_delay",
                }[role]
                fast_patch[role] = fallback
        if fast_patch:
            rack = replace(rack, **fast_patch)
    return validate_v9_plugin_rack(rack), resolved_name


@dataclass
class CapturedInsert:
    """Metadata for one captured live VST3 plugin preset on a Studio One channel."""

    channel: str
    slot: int
    role: str
    registry_key: str
    s1_spec_key: str
    plugin_display_name: str
    preset_rel_path: str
    meta: dict[str, Any] = field(default_factory=dict)


class PresetCollector:
    """Captures calibrated native Steinberg `.vstpreset` bytes during a v9 render pass.

    Eliminates duplicate Waves/UAD loading during `.song` export and guarantees that Studio One 5.5
    receives the exact calibrated plugin states with zero JUCE `<VST3PluginState>` wrapper leaks.
    """

    def __init__(self) -> None:
        self.presets: dict[str, bytes] = {}
        self.inserts: list[CapturedInsert] = []
        self._slot_counters: dict[str, int] = {}

    def capture_plugin(
        self,
        channel: str,
        role: str,
        registry_key: str,
        plug: Any,
        *,
        meta: dict[str, Any] | None = None,
    ) -> CapturedInsert:
        """Flush VST3 parameter edits into IComponent state and capture a native `.vstpreset`."""
        import contextlib

        import numpy as np

        from mix_automation.io.song_builder import load_s1_plugin_specs
        from mix_automation.v8 import s1_preset as sp

        specs = load_s1_plugin_specs()
        s1_key = s1_spec_key_for(registry_key)
        if s1_key not in specs:
            raise ValueError(
                f"Studio One ClassID missing for plugin {registry_key!r} (s1 key {s1_key!r})"
            )
        # Flush any post-calibration parameter writes (e.g. Waves RComp/C1 makeup gain,
        # Persistent Q output_gain) into the plugin's IComponent binary state before reading raw_state.
        if callable(plug):
            ch_cnt = 1 if is_mono_only_plugin(registry_key) else 2
            flushed = False
            with contextlib.suppress(Exception):
                plug(np.zeros((ch_cnt, 64), dtype=np.float32), 44100, reset=True)
                flushed = True
            if not flushed:
                with contextlib.suppress(Exception):
                    plug(np.zeros((2 if ch_cnt == 1 else 1, 64), dtype=np.float32), 44100, reset=True)
        spec = specs[s1_key]
        data = sp.vstpreset_from_plugin(plug, spec.class_id)
        if b"<VST3PluginState>" in data:
            raise ValueError(f"JUCE <VST3PluginState> leaked into preset for {registry_key!r}")
        slot = self._slot_counters.get(channel, 0) + 1
        self._slot_counters[channel] = slot
        rel = f"Presets/Channels/{channel}/{slot} - {spec.name}.vstpreset"
        self.presets[rel] = data
        rec = CapturedInsert(
            channel=channel,
            slot=slot,
            role=role,
            registry_key=registry_key,
            s1_spec_key=s1_key,
            plugin_display_name=spec.name,
            preset_rel_path=rel,
            meta=dict(meta or {}),
        )
        self.inserts.append(rec)
        return rec

    def capture_bytes(
        self,
        channel: str,
        role: str,
        registry_key: str,
        preset_bytes: bytes,
        *,
        meta: dict[str, Any] | None = None,
    ) -> CapturedInsert:
        """Record pre-built native `.vstpreset` bytes (e.g., helper Persistent Q filter slots)."""
        from mix_automation.io.song_builder import load_s1_plugin_specs

        specs = load_s1_plugin_specs()
        s1_key = s1_spec_key_for(registry_key)
        spec = specs[s1_key]
        if b"<VST3PluginState>" in preset_bytes:
            raise ValueError(f"JUCE <VST3PluginState> leaked into preset for {registry_key!r}")
        slot = self._slot_counters.get(channel, 0) + 1
        self._slot_counters[channel] = slot
        rel = f"Presets/Channels/{channel}/{slot} - {spec.name}.vstpreset"
        self.presets[rel] = preset_bytes
        rec = CapturedInsert(
            channel=channel,
            slot=slot,
            role=role,
            registry_key=registry_key,
            s1_spec_key=s1_key,
            plugin_display_name=spec.name,
            preset_rel_path=rel,
            meta=dict(meta or {}),
        )
        self.inserts.append(rec)
        return rec

    def save_to_dir(self, out_dir: Path) -> Path:
        """Write all captured `.vstpreset` files and `manifest.json` under `out_dir`."""
        out_dir.mkdir(parents=True, exist_ok=True)
        for rel, blob in self.presets.items():
            p = out_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(blob)
        manifest = {
            "format": "v9_s1_presets/1",
            "inserts": [asdict(x) for x in self.inserts],
        }
        mp = out_dir / "manifest.json"
        mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return mp

    @classmethod
    def load_from_dir(cls, preset_dir: Path) -> tuple[dict[str, bytes], list[CapturedInsert]]:
        """Reload captured `.vstpreset` files and insert manifest saved during a v9 render."""
        mp = preset_dir / "manifest.json"
        raw = json.loads(mp.read_text(encoding="utf-8"))
        inserts = [CapturedInsert(**item) for item in raw.get("inserts", [])]
        presets: dict[str, bytes] = {}
        for item in inserts:
            p = preset_dir / item.preset_rel_path
            if not p.exists():
                raise FileNotFoundError(f"captured preset missing: {p}")
            presets[item.preset_rel_path] = p.read_bytes()
        return presets, inserts
