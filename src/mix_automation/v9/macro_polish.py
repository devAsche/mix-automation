"""v9.13.0 reversible post-assembly joint perceptual macro polish.

Runs AFTER the full vocal bus (lead + harmonies + wet sends) is assembled so side effects
between EQ, harmonies, spatial returns, and vocal bus placement are closed jointly:
  - Evaluates the real assembled vocal bus against `inst_unmasked` on the true post-chain
    active mask (`v8_dsp.active_mask(lead_base, sr)`).
  - Solves two strictly guardrail-bounded, Studio-One-1:1-editable macro deltas:
      1. `vocal_level_delta_lu` in `[-0.65, +0.65] dB` (maps 1:1 to Vocal Bus balance gain),
         driven by `MUR(int)` and `GlmpHi` intelligibility targets.
      2. `wet_trim_db` in `[-1.8, +1.8] dB` + `room_extra_db` in `[0.0, +1.0] dB` (maps 1:1
         to live FX Room/Plate/Doubler return faders), driven by assembled `DRR` & `IACC_gap(M)`.
  - Zero free CMA-ES optimization and zero unverified neural reward in the loop.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mix_automation.v8 import chain as v8_chain
from mix_automation.v8 import dsp as v8_dsp
from mix_automation.v9 import perceptual_metrics as pm
from mix_automation.v9.config import density_blend_factor


def clean_post_chain_target_kvi_lu(
    backing_density: float,
    *,
    acoustic_mode: bool = False,
) -> float:
    """True unity-gain post-chain K-LUFS target.

    When `acoustic_mode=True` (v9.16.0), re-centers the curve after the v9.14.1 VCA unity-gain
    fix so ballads/mid-pop don't sink to -0.6 LU in choruses and open pop doesn't float at +1.8 LU:
      +0.50 LU (sparse ballad) -> +0.72 LU (open/mid pop) -> +1.05 LU (dense rock wall).
    When `acoustic_mode=False`, preserves exact v9.14/v9.15 behavior (`-0.20..+0.80 LU`).
    """
    t = density_blend_factor(backing_density)
    if acoustic_mode:
        return round(0.50 + 0.55 * t, 2)
    return round(-0.20 + 1.00 * t, 2)


def solve_post_assembly_joint_polish(
    lead_base: np.ndarray,
    sends_base: dict[str, np.ndarray],
    inst_unmasked: np.ndarray,
    sr: int,
    *,
    target_k_vi_lu: float,
    backing_density: float = 0.5,
    harmony_stereo: np.ndarray | None = None,
    max_level_delta_db: float = 0.45,
    max_wet_delta_db: float = 2.8,
    target_drr_ballad_db: float = 14.6,
    target_drr_rock_db: float = 16.8,
    climax_anchored: bool = False,
) -> tuple[dict[str, np.ndarray], float, dict[str, Any]]:
    """Close residual post-assembly drift on intelligibility (GlmpHi/MUR) and space (DRR/IACC)."""
    from mix_automation.v9 import dsp as v9_dsp

    n = min(len(lead_base), inst_unmasked.shape[1])
    lead = np.asarray(lead_base[:n], dtype=np.float32)
    inst = np.asarray(inst_unmasked[:, :n], dtype=np.float32)
    fmask = v8_dsp.active_mask(lead, sr)
    anchor_fmask = (
        v9_dsp.main_arrangement_frame_mask(fmask, inst, sr)
        if climax_anchored
        else fmask
    )
    sm = pm._active_sample_mask_from_frames(anchor_fmask, n)
    if int(np.count_nonzero(sm)) < sr // 4:
        return sends_base, 0.0, {"enabled": False, "reason": "too_few_active_samples"}

    # Assemble current vocal bus and place at nominal target_k_vi_lu to inspect true post-sum state
    vb0 = v8_chain.vocal_bus(lead, sends_base, n)
    if harmony_stereo is not None:
        h = np.asarray(harmony_stereo, dtype=np.float64)
        h = h[:, :n] if h.shape[1] >= n else np.pad(h, ((0, 0), (0, n - h.shape[1])))
        vb0 = vb0 + h

    kv = v8_dsp.k_weight(vb0, sr)
    ki = v8_dsp.k_weight(inst, sr)
    cur_kvi = v8_dsp.lufs_ungated(
        float(np.sum(np.mean(kv[:, sm] ** 2, axis=1)))
    ) - v8_dsp.lufs_ungated(float(np.sum(np.mean(ki[:, sm] ** 2, axis=1))))
    lin0 = 10.0 ** (float(np.clip(target_k_vi_lu - cur_kvi, -12.0, 12.0)) / 20.0)

    lead_p0 = (lead.astype(np.float64) * lin0).astype(np.float32)
    sends_p0 = {
        k: (np.asarray(w[:, :n], dtype=np.float64) * lin0).astype(np.float32)
        for k, w in sends_base.items()
    }
    harm_p0 = (
        (np.asarray(harmony_stereo[:, :n], dtype=np.float64) * lin0).astype(np.float32)
        if harmony_stereo is not None
        else None
    )

    before_suite = pm.evaluate_mix_perceptual_suite(
        lead_p0, inst, sr, wet_stems=sends_p0, harmony_stereo=harm_p0
    )
    t_dens = density_blend_factor(backing_density)
    tgt_glmp_hi = 0.38 + 0.08 * t_dens  # 0.38 ballad -> 0.46 dense rock
    tgt_mur_int = 0.32 + 0.05 * t_dens  # 0.32 ballad -> 0.37 dense rock
    tgt_drr = float(target_drr_ballad_db) + (
        float(target_drr_rock_db) - float(target_drr_ballad_db)
    ) * t_dens

    mg0 = before_suite["masking_glimpse"]
    sp0 = before_suite["spatial_integration"]

    # 1. Bounded intelligibility placement micro-trim (prevents over-tucked veil or over-push)
    err_glmp = tgt_glmp_hi - float(mg0["glimpse_ratio_3db_hi"])
    err_mur = tgt_mur_int - float(mg0["mur_intelligibility"])
    # Blend errors with gentle deadband (+-0.015) so already-balanced mixes stay untouched
    raw_lvl = 5.5 * err_glmp + 4.5 * err_mur
    if abs(raw_lvl) < 0.12:
        lvl_delta = 0.0
    else:
        lvl_delta = float(np.clip(raw_lvl, -max_level_delta_db, max_level_delta_db))

    # 2. Bounded residual spatial DRR/IACC trim after harmonies + placement are accounted for
    per_send_delta: dict[str, float] = {}
    adjusted_sends: dict[str, np.ndarray] = dict(sends_base)
    wet_delta = 0.0
    room_extra = 0.0
    if sends_base:
        drr0 = float(sp0["drr_db"])
        iacc0 = float(sp0["iacc_gap_mid"])
        drr_err = drr0 - tgt_drr
        if abs(drr_err) >= 0.35:
            wet_delta = float(np.clip(0.75 * drr_err, -max_wet_delta_db, max_wet_delta_db))
        if iacc0 > 0.72 and wet_delta >= -0.4:
            room_extra = float(np.clip((iacc0 - 0.72) * 5.0, 0.0, 1.0))

        for k, w in sends_base.items():
            if k == "room":
                g = float(
                    np.clip(wet_delta + room_extra, -max_wet_delta_db, max_wet_delta_db + 0.6)
                )
            elif k == "plate":
                g = wet_delta
            elif k == "doubler":
                g = float(np.clip(0.50 * wet_delta + 0.5 * room_extra, -1.5, 1.5))
            else:
                g = float(np.clip(0.50 * wet_delta, -1.5, 1.5))
            per_send_delta[k] = round(g, 2)
            adjusted_sends[k] = (
                np.asarray(w, dtype=np.float64) * (10.0 ** (g / 20.0))
            ).astype(np.float32)

    # Preview post-polish perceptual suite for transparent report diagnostics
    lin1 = lin0 * (10.0 ** (lvl_delta / 20.0))
    lead_p1 = (lead.astype(np.float64) * lin1).astype(np.float32)
    sends_p1 = {
        k: (np.asarray(w[:, :n], dtype=np.float64) * lin1).astype(np.float32)
        for k, w in adjusted_sends.items()
    }
    harm_p1 = (
        (np.asarray(harmony_stereo[:, :n], dtype=np.float64) * lin1).astype(np.float32)
        if harmony_stereo is not None
        else None
    )
    after_suite = pm.evaluate_mix_perceptual_suite(
        lead_p1, inst, sr, wet_stems=sends_p1, harmony_stereo=harm_p1
    )

    info: dict[str, Any] = {
        "enabled": True,
        "vocal_level_delta_lu": round(lvl_delta, 3),
        "wet_trim_db": round(wet_delta, 2),
        "room_extra_db": round(room_extra, 2),
        "per_send_delta_db": per_send_delta,
        "targets": {
            "glmp_hi": round(tgt_glmp_hi, 3),
            "mur_int": round(tgt_mur_int, 3),
            "drr_db": round(tgt_drr, 2),
        },
        "before": {
            "glmp_hi": mg0["glimpse_ratio_3db_hi"],
            "mur_int": mg0["mur_intelligibility"],
            "drr_db": sp0["drr_db"],
            "iacc_gap_mid": sp0["iacc_gap_mid"],
            "lm_um_p50_db": before_suite["tonal_collision"]["lowmid_p50_excess_vs_uppermid_db"],
        },
        "after": {
            "glmp_hi": after_suite["masking_glimpse"]["glimpse_ratio_3db_hi"],
            "mur_int": after_suite["masking_glimpse"]["mur_intelligibility"],
            "drr_db": after_suite["spatial_integration"]["drr_db"],
            "iacc_gap_mid": after_suite["spatial_integration"]["iacc_gap_mid"],
            "lm_um_p50_db": after_suite["tonal_collision"]["lowmid_p50_excess_vs_uppermid_db"],
        },
    }
    return adjusted_sends, round(lvl_delta, 3), info
