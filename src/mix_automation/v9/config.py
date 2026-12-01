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

V9_VERSION = "v9.9.0"
V9_VERSION_TAG = "v9_9_0"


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
    "micro_level_strength": (0.0, 0.85),
    "micro_level_max_cut_db": (0.0, 6.5),
    "micro_level_max_boost_db": (0.0, 6.0),
    # Backing-guided register-aware EQ limits
    "hpf_min_hz": (65.0, 110.0),
    "hpf_max_hz": (95.0, 145.0),
    "eq_lowmid_max_cut_db": (0.0, 4.5),
    "eq_box_pocket_max_db": (0.0, 2.5),
    "eq_notch_cut_db": (0.0, 3.0),
    "eq_dyn_lowmid_range_db": (0.0, 3.0),
    "eq_high_tame_max_cut_db": (0.0, 3.0),
    "eq_body_restore_max_db": (0.0, 3.0),
    "eq_nasal_max_cut_db": (0.0, 3.0),
    "eq_dyn_nasal_range_db": (0.0, 3.5),
    "eq_forward_push_max_db": (0.0, 3.5),
    "eq_clarity_restore_max_db": (0.0, 3.5),
    "slick_low_body_max_db": (0.0, 2.5),
    "slick_mid_push_max_db": (0.0, 2.0),
    "slick_air_max_db": (0.0, 3.8),
    "eq_punch_hz": (1200.0, 2600.0),
    "eq_punch_db": (0.0, 2.0),
    "eq_punch_q": (0.7, 2.0),
    # Backing-coupled phrase/word-level distance rider (live Studio One .envelopex)
    "phrase_rider_strength": (0.0, 0.85),
    "phrase_rider_max_boost_db": (0.0, 4.0),
    "phrase_rider_max_cut_db": (0.0, 3.5),
    # Vocal bus cohesion glue (live Vocal Bus insert)
    "vocal_bus_glue_gr_db": (0.0, 3.0),
    "vocal_bus_clip_gr_db": (0.0, 2.5),
    "vocal_bus_clip_knee_db": (2.0, 12.0),
    "verse_fader_floor_db": (-3.0, 0.0),
    # Section compressor drive & backing-coupled section balance
    "section_drive_scale": (0.0, 0.85),
    "section_drive_max_db": (0.0, 3.0),
    "section_restore_max_db": (0.0, 2.0),
    "section_balance_follow": (0.0, 1.0),
    "section_chorus_lift_lu": (-0.5, 2.0),
    "section_quiet_tuck_lu": (-1.5, 0.5),
    "section_balance_max_db": (0.0, 4.0),
    # Lead compressors (complementary fast peak-catch + articulation-safe body + parallel crush)
    "rcomp1_gr_db": (1.0, 4.5),
    "rcomp2_gr_db": (1.0, 4.5),
    "rcomp1_ratio": (2.0, 5.0),
    "rcomp2_ratio": (2.0, 4.5),
    "rcomp1_attack_ms": (1.0, 35.0),
    "rcomp1_release_ms": (25.0, 220.0),
    "rcomp_attack_ms": (8.0, 35.0),
    "rcomp_release_ms": (40.0, 220.0),
    "fast_vca_gr_db": (1.5, 5.0),
    "cla76_target_gr_db": (4.0, 15.0),
    "cla76_mix_other": (0.0, 0.25),
    "cla76_mix_chorus": (0.0, 0.38),
    "la2a_gr_other_db": (1.0, 4.0),
    "la2a_gr_chorus_db": (1.5, 5.5),
    # Single-stage resonance guard + de-ess, optional inline/mid saturation, peak limiter
    "soothe_target_db": (0.0, 2.5),
    "deess_target_db": (0.0, 4.0),
    "deess_cutoff_hz": (4500.0, 8500.0),
    "mid_sat_amount": (0.0, 2.5),
    "mid_sat_wet": (0.0, 0.25),
    "lead_limiter_peak_gr_db": (1.0, 4.5),
    # Backing Mid-only adaptive unmasking (strict <= 2.5 dB ceiling)
    "inst_unmask_max_db": (0.0, 2.5),
    "inst_unmask_verse_scale": (0.2, 1.0),
    # Space guardrails (Zero-Mid Doubler & calibrated full-bandwidth room/plate/delay)
    "doubler_max_send_db": (-22.0, -9.5),
    "verse_space_attenuation_db": (0.0, 8.0),
    "fx_duck_min_db": (1.5, 9.0),
    "fx_duck_max_db": (3.0, 12.0),
    "space_wet_trim_db": (-6.0, 6.0),
    "space_backing_follow_max_db": (0.0, 12.0),
    "post_assembly_lock_max_db": (0.0, 2.5),
    # Master bus & integrated vocal balance target (active K-LUFS vocal - inst)
    "vocal_target_offset_lu": (-2.0, 3.0),
    "master_sat_amount": (0.0, 1.2),
    "master_ms_mid_glue_gr_db": (0.0, 3.0),
    "master_glue_gr_db": (1.0, 4.0),
    "master_glue_wet": (0.0, 0.45),
    "master_target_lufs": (-11.0, -8.2),
}


@dataclass(frozen=True)
class V9Profile:
    """Deterministic engineering defaults anchored to v9.6.0 vocal tone (+ v9.6.1 speedup & de-ess fix)."""

    # 1. Section-local consonant-safe syllable micro-levelling
    micro_level_strength: float = 0.72
    micro_level_max_cut_db: float = 5.0
    micro_level_max_boost_db: float = 4.5

    # 2. Body-preserving, clarity-forward, nasal-stabilized register-aware EQ (v9.6.0 approved tone)
    hpf_min_hz: float = 80.0
    hpf_max_hz: float = 105.0
    eq_lowmid_max_cut_db: float = 2.0
    eq_box_pocket_max_db: float = 1.75
    eq_notch_cut_db: float = 1.4
    eq_dyn_lowmid_range_db: float = 1.5
    eq_high_tame_max_cut_db: float = 1.8
    eq_body_restore_max_db: float = 1.8
    eq_nasal_max_cut_db: float = 1.6
    eq_dyn_nasal_range_db: float = 2.2
    eq_forward_push_max_db: float = 2.4
    eq_clarity_restore_max_db: float = 2.4
    slick_low_body_max_db: float = 0.0
    slick_mid_push_max_db: float = 0.0
    slick_air_max_db: float = 2.6
    eq_punch_hz: float = 1800.0
    eq_punch_db: float = 0.0
    eq_punch_q: float = 1.0

    # 2b. Phrase/word-level backing-coupled distance rider + Vocal Bus cohesion glue
    phrase_rider_strength: float = 0.65
    phrase_rider_max_boost_db: float = 3.0
    phrase_rider_max_cut_db: float = 2.5
    vocal_bus_glue_gr_db: float = 1.5
    vocal_bus_clip_gr_db: float = 1.4
    vocal_bus_clip_knee_db: float = 6.0
    verse_fader_floor_db: float = -1.15

    # 3. Section compressor drive & backing-coupled section balance
    section_drive_scale: float = 0.65
    section_drive_max_db: float = 2.5
    section_restore_max_db: float = 1.0
    section_balance_follow: float = 0.85
    section_chorus_lift_lu: float = 0.95
    section_quiet_tuck_lu: float = -0.50
    section_balance_max_db: float = 3.2

    # 4. Complementary pinning + articulation-safe lead dynamics (v9.6.0 anchor)
    rcomp1_gr_db: float = 3.0
    rcomp2_gr_db: float = 3.2
    rcomp1_ratio: float = 4.0
    rcomp2_ratio: float = 3.0
    rcomp1_attack_ms: float = 2.5
    rcomp1_release_ms: float = 45.0
    rcomp_attack_ms: float = 24.0
    rcomp_release_ms: float = 65.0
    fast_vca_gr_db: float = 3.5
    cla76_target_gr_db: float = 11.5
    cla76_mix_other: float = 0.14
    cla76_mix_chorus: float = 0.30
    la2a_gr_other_db: float = 2.4
    la2a_gr_chorus_db: float = 4.2

    # 5. Dynamic resonance smoothing + exact-band de-esser + peak limiter (v9.6.0 anchor)
    soothe_target_db: float = 0.75
    deess_target_db: float = 2.2
    deess_cutoff_hz: float = 6200.0
    mid_sat_amount: float = 0.0
    mid_sat_wet: float = 0.0
    lead_limiter_peak_gr_db: float = 3.2

    # 6. Chorus-weighted Mid-only adaptive backing pocket (1.0-4.2 kHz)
    inst_unmask_max_db: float = 2.10
    inst_unmask_verse_scale: float = 0.40

    # 7. Tempo-locked warm depth space + backing-gap follow + 2-stage distance lock
    doubler_max_send_db: float = -10.5
    verse_space_attenuation_db: float = 3.5
    fx_duck_min_db: float = 3.8
    fx_duck_max_db: float = 5.2
    space_wet_trim_db: float = 0.0
    space_backing_follow_max_db: float = 8.0
    post_assembly_lock_max_db: float = 1.5

    # 8. Density-adaptive vocal placement & 2mix Mid+Parallel bus glue (v9.6.0 tone anchor)
    vocal_target_offset_lu: float = 1.45
    master_sat_amount: float = 0.75
    master_ms_mid_glue_gr_db: float = 1.9
    master_glue_gr_db: float = 3.2
    master_glue_wet: float = 0.36
    master_target_lufs: float = -8.6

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
