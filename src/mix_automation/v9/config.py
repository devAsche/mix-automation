"""v9.11.0 configuration, ablation stages, and hard engineering guardrails.

v9.11.0 focuses on sitting the vocal deeper inside the backing track WHILE sharpening
syllable articulation / granularity (粒立ち):
  - Disables Vocal Bus kHs Clipper by default (fixes 6-7 dB transient flattening bug).
  - Opens RComp1 attack (12-18 ms) & CLA-76 parallel attack (2.5) while easing LA-2A GR
    so word onsets cut cleanly without optical "in-your-face" forward push.
  - Pulls vocal K-LUFS placement ~0.55-0.75 LU deeper while strengthening PAZ low-mid
    bloat clearing (`200-650 Hz`) and keeping `2-6 kHz` articulation intact.
  - Uses shorter early-room pre-delay + gentler spatial ducking so the vocal sits *inside*
    the backing's acoustic stage rather than dry on top.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any

V9_VERSION = "v9.16.0"
V9_VERSION_TAG = "v9_16_0"


class V9Stage(str, Enum):
    """Progressive ablation stages for one-element-at-a-time ear verification."""

    STAGE0_CLEAN = "stage0_clean"     # Front clean + local micro-level + EQ + guarded comp
    STAGE1_UNMASK = "stage1_unmask"   # + Mid-only adaptive backing unmask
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
    "eq_lowmid_tilt_max_cut_db": (0.0, 4.8),
    "eq_box_pocket_max_db": (0.0, 2.5),
    "eq_notch_cut_db": (0.0, 3.0),
    "eq_dyn_lowmid_range_db": (0.0, 3.0),
    "eq_high_tame_max_cut_db": (0.0, 3.0),
    "eq_body_restore_max_db": (0.0, 3.0),
    "eq_nasal_max_cut_db": (0.0, 4.0),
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
    "phrase_rider_max_cut_db": (0.0, 9.0),
    # Vocal bus cohesion glue (live Vocal Bus insert)
    "vocal_bus_glue_gr_db": (0.0, 3.0),
    "vocal_bus_clip_gr_db": (0.0, 2.5),
    "vocal_bus_clip_knee_db": (2.0, 12.0),
    "verse_fader_floor_db": (-8.0, 0.0),
    # Section compressor drive & backing-coupled section balance
    "section_drive_scale": (0.0, 0.85),
    "section_drive_max_db": (0.0, 3.0),
    "section_restore_max_db": (0.0, 2.0),
    "section_balance_follow": (0.0, 1.0),
    "section_chorus_lift_lu": (-0.5, 2.0),
    "section_quiet_tuck_lu": (-2.0, 0.5),
    "section_balance_max_db": (0.0, 5.5),
    # Lead compressors (articulation-preserving transient attack + smooth body)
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
    # Single-stage resonance guard + de-ess, optional mid saturation, peak limiter
    "soothe_target_db": (0.0, 2.5),
    "deess_target_db": (0.0, 4.0),
    "deess_cutoff_hz": (4500.0, 8500.0),
    "mid_sat_amount": (0.0, 2.5),
    "mid_sat_wet": (0.0, 0.25),
    "lead_limiter_peak_gr_db": (1.0, 4.5),
    # Backing Mid-only adaptive unmasking (strict <= 2.5 dB ceiling)
    "inst_unmask_max_db": (0.0, 2.5),
    "inst_unmask_verse_scale": (0.2, 1.0),
    # Space guardrails
    "doubler_max_send_db": (-22.0, -9.5),
    "verse_space_attenuation_db": (0.0, 8.0),
    "fx_duck_min_db": (1.5, 9.0),
    "fx_duck_max_db": (3.0, 12.0),
    "space_wet_trim_db": (-6.0, 6.0),
    "space_backing_follow_max_db": (0.0, 12.0),
    "post_assembly_lock_max_db": (0.0, 2.5),
    # Reversible Phase-2 perceptual closed-loop toggle (0.0 = exact v9.11.0, 1.0 = enabled)
    "perceptual_closed_loop": (0.0, 1.0),
    # v9.14.1 reversible structural calibration knobs (override to v9.14.0 defaults anytime)
    "polish_drr_ballad_db": (11.5, 19.0),
    "polish_drr_rock_db": (13.0, 21.0),
    "tier1_quiet_bias_lu": (-2.0, 0.5),
    "tier1_verse_bias_lu": (-1.5, 0.5),
    "tier1_prechorus_bias_lu": (-1.0, 0.5),
    "cl_eq_lowmid_max_boost_db": (0.0, 2.5),
    # v9.14.2/v9.14.3 reversible temporal/section tonal continuity & adaptive dynamic high guard
    "stem_tonal_match_strength": (0.0, 1.0),
    "section_tonal_match_strength": (0.0, 1.0),
    "dyn_high_guard_adaptive": (0.0, 1.0),
    # v9.15.0 reversible +-3 dB automation discipline & subtractive 1-role EQ simplification
    "max_total_auto_swing_db": (0.5, 9.0),
    "clean_subtractive_eq": (0.0, 1.0),
    # v9.16.0 reversible mic-invariance, acoustic masking density & climax-anchored placement
    "mic_debias_strength": (0.0, 1.0),
    "cl_air_shelf_max_db": (0.0, 3.5),
    "acoustic_density_mode": (0.0, 1.0),
    "climax_anchored_balance": (0.0, 1.0),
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
    """Deterministic engineering defaults for v9.11.0 (tucked blend + crisp articulation)."""

    # 1. Section-local consonant-safe syllable micro-levelling (moderate to preserve 粒立ち)
    micro_level_strength: float = 0.64
    micro_level_max_cut_db: float = 4.5
    micro_level_max_boost_db: float = 4.0

    # 2. Backing-relative low-mid bloat clearing + crisp articulation EQ
    hpf_min_hz: float = 80.0
    hpf_max_hz: float = 105.0
    eq_lowmid_max_cut_db: float = 2.2
    eq_lowmid_tilt_max_cut_db: float = 4.2
    eq_box_pocket_max_db: float = 1.75
    eq_notch_cut_db: float = 1.4
    eq_dyn_lowmid_range_db: float = 1.8
    eq_high_tame_max_cut_db: float = 1.8
    eq_body_restore_max_db: float = 1.5
    eq_nasal_max_cut_db: float = 1.6
    eq_dyn_nasal_range_db: float = 2.2
    eq_forward_push_max_db: float = 2.4
    eq_clarity_restore_max_db: float = 2.4
    slick_low_body_max_db: float = 0.0
    slick_mid_push_max_db: float = 0.0
    slick_air_max_db: float = 2.4
    eq_punch_hz: float = 1800.0
    eq_punch_db: float = 0.0
    eq_punch_q: float = 1.0

    # 2b. Song-coherent phrase/word distance rider + clean Vocal Bus glue (clipper OFF!)
    phrase_rider_strength: float = 0.74
    phrase_rider_max_boost_db: float = 3.0
    phrase_rider_max_cut_db: float = 8.0
    vocal_bus_glue_gr_db: float = 1.4
    vocal_bus_clip_gr_db: float = 0.0
    vocal_bus_clip_knee_db: float = 6.0
    verse_fader_floor_db: float = -1.5

    # 3. Section compressor drive & backing-coupled section balance
    section_drive_scale: float = 0.65
    section_drive_max_db: float = 2.5
    section_restore_max_db: float = 1.0
    section_balance_follow: float = 0.85
    section_chorus_lift_lu: float = 0.45
    section_quiet_tuck_lu: float = -0.60
    section_balance_max_db: float = 1.5

    # 4. Articulation-preserving lead dynamics (open attack -> crisp 粒立ち, gentler LA-2A -> less push)
    rcomp1_gr_db: float = 2.8
    rcomp2_gr_db: float = 2.9
    rcomp1_ratio: float = 3.5
    rcomp2_ratio: float = 2.8
    rcomp1_attack_ms: float = 12.0
    rcomp1_release_ms: float = 50.0
    rcomp_attack_ms: float = 26.0
    rcomp_release_ms: float = 60.0
    fast_vca_gr_db: float = 3.0
    cla76_target_gr_db: float = 8.5
    cla76_mix_other: float = 0.13
    cla76_mix_chorus: float = 0.24
    la2a_gr_other_db: float = 1.6
    la2a_gr_chorus_db: float = 3.2

    # 5. Upper-band harshness guard + clean high-cutoff de-ess + light peak limiter
    soothe_target_db: float = 0.55
    deess_target_db: float = 2.0
    deess_cutoff_hz: float = 6400.0
    mid_sat_amount: float = 0.0
    mid_sat_wet: float = 0.0
    lead_limiter_peak_gr_db: float = 2.2

    # 6. Intelligibility-band (900 Hz - 4.2 kHz) Mid-only backing pocket
    inst_unmask_max_db: float = 1.85
    inst_unmask_verse_scale: float = 0.45

    # 7. Depth-seated early room + smooth plate + gentler ducking (sits vocal IN the track)
    doubler_max_send_db: float = -10.5
    verse_space_attenuation_db: float = 2.4
    fx_duck_min_db: float = 2.6
    fx_duck_max_db: float = 4.0
    space_wet_trim_db: float = 0.0
    space_backing_follow_max_db: float = 5.0
    post_assembly_lock_max_db: float = 1.8
    perceptual_closed_loop: float = 1.0
    polish_drr_ballad_db: float = 14.6
    polish_drr_rock_db: float = 16.8
    tier1_quiet_bias_lu: float = -0.55
    tier1_verse_bias_lu: float = -0.35
    tier1_prechorus_bias_lu: float = -0.15
    cl_eq_lowmid_max_boost_db: float = 1.6
    stem_tonal_match_strength: float = 0.0
    section_tonal_match_strength: float = 0.88
    dyn_high_guard_adaptive: float = 1.0
    max_total_auto_swing_db: float = 3.0
    clean_subtractive_eq: float = 1.0
    mic_debias_strength: float = 1.0
    cl_air_shelf_max_db: float = 2.5
    acoustic_density_mode: float = 1.0
    climax_anchored_balance: float = 1.0

    # 8. Deeper vocal placement + cohesive 2mix bus glue
    vocal_target_offset_lu: float = 0.85
    master_sat_amount: float = 0.75
    master_ms_mid_glue_gr_db: float = 1.8
    master_glue_gr_db: float = 3.0
    master_glue_wet: float = 0.36
    master_target_lufs: float = -8.8

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def density_blend_factor(density_01: float) -> float:
    """Map backing density [0.30..0.75] smoothly to [0.0..1.0] (ballad=0, mid=0.33, Eva=1.0)."""
    return float(min(1.0, max(0.0, (float(density_01) - 0.30) / 0.45)))


def adapt_profile_for_backing_density(
    profile: V9Profile,
    density_01: float,
    *,
    backing_tightness_01: float | None = None,
) -> V9Profile:
    """Scale dense-rock defaults smoothly by backing density + measured physical tightness."""
    eff_density = (
        float(0.55 * float(density_01) + 0.45 * float(backing_tightness_01))
        if backing_tightness_01 is not None
        else float(density_01)
    )
    t = density_blend_factor(eff_density)
    if t >= 0.99:
        return profile

    def _lerp(lo: float, hi: float) -> float:
        return lo + (hi - lo) * t

    comp_scale = _lerp(0.84, 1.0)
    la2a_scale = _lerp(0.66, 1.0)
    par_scale = _lerp(0.66, 1.0)
    adapted = replace(
        profile,
        rcomp1_attack_ms=round(_lerp(18.5, profile.rcomp1_attack_ms), 2),
        rcomp1_gr_db=round(max(1.2, profile.rcomp1_gr_db * comp_scale), 2),
        rcomp2_gr_db=round(max(1.2, profile.rcomp2_gr_db * comp_scale), 2),
        la2a_gr_other_db=round(max(1.2, profile.la2a_gr_other_db * la2a_scale), 2),
        la2a_gr_chorus_db=round(max(1.8, profile.la2a_gr_chorus_db * la2a_scale), 2),
        cla76_mix_other=round(profile.cla76_mix_other * par_scale, 4),
        cla76_mix_chorus=round(profile.cla76_mix_chorus * par_scale, 4),
        lead_limiter_peak_gr_db=round(max(1.4, profile.lead_limiter_peak_gr_db * _lerp(0.70, 1.0)), 2),
        vocal_bus_clip_gr_db=round(profile.vocal_bus_clip_gr_db * _lerp(0.0, 1.0), 2),
        inst_unmask_max_db=round(profile.inst_unmask_max_db * _lerp(0.55, 1.0), 2),
        verse_space_attenuation_db=round(_lerp(1.0, profile.verse_space_attenuation_db), 2),
        space_backing_follow_max_db=round(_lerp(2.2, profile.space_backing_follow_max_db), 2),
        master_ms_mid_glue_gr_db=round(profile.master_ms_mid_glue_gr_db * _lerp(0.70, 1.0), 2),
        master_glue_gr_db=round(max(1.6, profile.master_glue_gr_db * _lerp(0.76, 1.0)), 2),
        master_target_lufs=round(_lerp(-10.1, profile.master_target_lufs), 2),
    )
    return validate_v9_profile(adapted)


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
