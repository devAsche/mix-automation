"""v9.2 configuration, ablation stages, and hard engineering guardrails.

v9.2 refines v9.1 to keep section distance stability while pulling vocal dominance into the
backing track (lower vocal offset, chorus-weighted Mid unmasking, wider wet glue, smoother
transients, and firmer 2mix bus glue).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any

V9_VERSION = "v9.4.1"
V9_VERSION_TAG = "v9_4_1"


class V9Stage(str, Enum):
    """Progressive ablation stages for one-element-at-a-time ear verification."""

    STAGE0_CLEAN = "stage0_clean"     # Front clean + local micro-level + EQ + guarded comp
    STAGE1_UNMASK = "stage1_unmask"   # + Mid-only 1-3.5 kHz adaptive backing unmask
    STAGE2_GLUE = "stage2_glue"       # + 2mix saturation + parallel glue + master balance
    STAGE3_FULL = "stage3_full"       # + Backing-driven spatial sends, ducking & chorus open


STAGE_ORDER: tuple[V9Stage, ...] = (
    V9Stage.STAGE0_CLEAN,
    V9Stage.STAGE1_UNMASK,
    V9Stage.STAGE2_GLUE,
    V9Stage.STAGE3_FULL,
)


@dataclass(frozen=True)
class AblationFlags:
    """Boolean feature toggles derived from a V9Stage."""

    enable_unmask: bool
    enable_2mix_glue: bool
    enable_space: bool

    @classmethod
    def from_stage(cls, stage: V9Stage) -> AblationFlags:
        if stage == V9Stage.STAGE0_CLEAN:
            return cls(enable_unmask=False, enable_2mix_glue=False, enable_space=False)
        if stage == V9Stage.STAGE1_UNMASK:
            return cls(enable_unmask=True, enable_2mix_glue=False, enable_space=False)
        if stage == V9Stage.STAGE2_GLUE:
            return cls(enable_unmask=True, enable_2mix_glue=True, enable_space=False)
        return cls(enable_unmask=True, enable_2mix_glue=True, enable_space=True)


# Hard physical guardrails: (lo, hi) for every numeric field in V9Profile.
GUARDRAILS: dict[str, tuple[float, float]] = {
    # Pre-compressor section-local syllable micro-levelling
    "micro_level_strength": (0.0, 0.75),
    "micro_level_max_cut_db": (0.0, 6.0),
    "micro_level_max_boost_db": (0.0, 5.0),
    # Backing-guided EQ limits (reversible optional punch band)
    "hpf_min_hz": (75.0, 110.0),
    "hpf_max_hz": (110.0, 145.0),
    "eq_lowmid_max_cut_db": (0.0, 4.5),
    "eq_notch_cut_db": (0.0, 3.0),
    "eq_dyn_lowmid_range_db": (0.0, 3.0),
    "eq_high_tame_max_cut_db": (0.0, 3.0),
    "eq_punch_hz": (1200.0, 2600.0),
    "eq_punch_db": (0.0, 2.0),
    "eq_punch_q": (0.7, 2.0),
    # Section compressor drive & backing-coupled section balance
    "section_drive_scale": (0.0, 0.85),
    "section_drive_max_db": (0.0, 3.0),
    "section_restore_max_db": (0.0, 2.0),
    "section_balance_follow": (0.0, 1.0),
    "section_chorus_lift_lu": (-0.5, 1.5),
    "section_quiet_tuck_lu": (-1.5, 0.5),
    "section_balance_max_db": (0.0, 3.5),
    # Lead compressors (strictly calibrated GR targets; never runaway)
    "rcomp1_gr_db": (1.0, 3.5),
    "rcomp2_gr_db": (1.0, 3.5),
    "rcomp1_ratio": (2.0, 3.5),
    "rcomp2_ratio": (2.0, 4.0),
    "rcomp_attack_ms": (8.0, 35.0),
    "rcomp_release_ms": (50.0, 220.0),
    "fast_vca_gr_db": (1.5, 5.0),
    "cla76_target_gr_db": (4.0, 12.0),
    "cla76_mix_other": (0.0, 0.14),
    "cla76_mix_chorus": (0.0, 0.22),
    "la2a_gr_other_db": (1.0, 3.5),
    "la2a_gr_chorus_db": (1.5, 5.0),
    # Single-stage de-ess, mid-band saturation, peak limiter
    "deess_target_db": (0.0, 4.0),
    "mid_sat_amount": (0.0, 2.5),
    "mid_sat_wet": (0.0, 0.25),
    "lead_limiter_peak_gr_db": (1.0, 4.0),
    # Backing Mid-only adaptive unmasking (strict <= 1.5 dB ceiling)
    "inst_unmask_max_db": (0.0, 1.5),
    "inst_unmask_verse_scale": (0.2, 1.0),
    # Space guardrails
    "doubler_max_send_db": (-22.0, -14.5),
    "verse_space_attenuation_db": (0.0, 6.0),
    "fx_duck_min_db": (1.5, 6.0),
    "fx_duck_max_db": (3.0, 9.0),
    # Master bus & integrated vocal balance target (active K-LUFS vocal - inst)
    "vocal_target_offset_lu": (-2.0, 2.5),
    "master_sat_amount": (0.0, 1.2),
    "master_glue_gr_db": (1.0, 4.0),
    "master_glue_wet": (0.0, 0.45),
    "master_target_lufs": (-11.0, -8.5),
}


@dataclass(frozen=True)
class V9Profile:
    """Deterministic engineering defaults for v9.2 (all values verified inside GUARDRAILS)."""

    # 1. Section-local syllable micro-levelling (preserves natural verse-vs-chorus energy)
    micro_level_strength: float = 0.55
    micro_level_max_cut_db: float = 4.0
    micro_level_max_boost_db: float = 3.5

    # 2. Backing-guided subtractive & dynamic EQ (zero HF boost; optional reversible punch)
    hpf_min_hz: float = 90.0
    hpf_max_hz: float = 125.0
    eq_lowmid_max_cut_db: float = 2.8
    eq_notch_cut_db: float = 2.0
    eq_dyn_lowmid_range_db: float = 2.0
    eq_high_tame_max_cut_db: float = 2.5
    eq_punch_hz: float = 1800.0
    eq_punch_db: float = 0.0
    eq_punch_q: float = 1.0

    # 3. Section compressor drive & backing-coupled section balance
    section_drive_scale: float = 0.65
    section_drive_max_db: float = 2.5
    section_restore_max_db: float = 1.0
    section_balance_follow: float = 0.85
    section_chorus_lift_lu: float = 0.5
    section_quiet_tuck_lu: float = -0.6
    section_balance_max_db: float = 2.8

    # 4. Smooth, cohesive lead dynamics (firm density so vocal stays intelligible at lower level)
    rcomp1_gr_db: float = 2.4
    rcomp2_gr_db: float = 2.4
    rcomp1_ratio: float = 2.5
    rcomp2_ratio: float = 3.0
    rcomp_attack_ms: float = 14.0
    rcomp_release_ms: float = 100.0
    fast_vca_gr_db: float = 3.5
    cla76_target_gr_db: float = 6.5
    cla76_mix_other: float = 0.05
    cla76_mix_chorus: float = 0.11
    la2a_gr_other_db: float = 2.3
    la2a_gr_chorus_db: float = 3.6

    # 5. Single de-ess, 240Hz-4kHz band-limited parallel saturation, gentle peak limiter
    deess_target_db: float = 2.5
    mid_sat_amount: float = 1.1
    mid_sat_wet: float = 0.14
    lead_limiter_peak_gr_db: float = 2.5

    # 6. Gentle Mid-only adaptive unmasking (lighter in verses so vocal never pops out)
    inst_unmask_max_db: float = 0.75
    inst_unmask_verse_scale: float = 0.45

    # 7. Backing-driven spatial blend (wider Side/Mid & gentler ducking for glue)
    doubler_max_send_db: float = -15.2
    verse_space_attenuation_db: float = 1.2
    fx_duck_min_db: float = 3.0
    fx_duck_max_db: float = 5.0

    # 8. Master-integrated balance & firmer 2mix bus glue (sits vocal inside the track)
    vocal_target_offset_lu: float = -0.35
    master_sat_amount: float = 0.7
    master_glue_gr_db: float = 3.0
    master_glue_wet: float = 0.36
    master_target_lufs: float = -9.5

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def validate_v9_profile(profile: V9Profile) -> V9Profile:
    """Enforce hard engineering guardrails and relational invariants."""
    for name, (lo, hi) in GUARDRAILS.items():
        val = float(getattr(profile, name))
        if not (lo <= val <= hi):
            raise ValueError(f"v9 guardrail violation: {name}={val} outside [{lo}, {hi}]")
    if profile.hpf_min_hz >= profile.hpf_max_hz:
        raise ValueError("v9 guardrail violation: hpf_min_hz must be < hpf_max_hz")
    if profile.cla76_mix_chorus < profile.cla76_mix_other:
        raise ValueError("v9 guardrail violation: cla76_mix_chorus must be >= cla76_mix_other")
    if profile.la2a_gr_chorus_db < profile.la2a_gr_other_db:
        raise ValueError("v9 guardrail violation: la2a_gr_chorus_db must be >= la2a_gr_other_db")
    if profile.fx_duck_max_db < profile.fx_duck_min_db:
        raise ValueError("v9 guardrail violation: fx_duck_max_db must be >= fx_duck_min_db")
    return profile


def load_v9_profile(
    json_path: Path | str | None = None,
    overrides: dict[str, Any] | None = None,
) -> V9Profile:
    """Defaults <- optional JSON <- optional overrides, strictly validated against GUARDRAILS."""
    vals: dict[str, float] = {}
    if json_path is not None:
        raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"v9 profile JSON must be an object: {json_path}")
        vals.update(raw)
    if overrides:
        vals.update(overrides)
    unknown = sorted(set(vals) - set(GUARDRAILS))
    if unknown:
        raise ValueError(f"unknown v9 profile parameter(s): {unknown}")
    prof = replace(V9Profile(), **{k: float(v) for k, v in vals.items()})
    return validate_v9_profile(prof)
