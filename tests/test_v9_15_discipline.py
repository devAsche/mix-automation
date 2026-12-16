"""Unit tests for v9.15.0 +-3 dB volume/automation discipline and subtractive EQ cleanup."""

from __future__ import annotations

import numpy as np
from scipy import signal

from mix_automation.v9 import dsp as v9_dsp
from mix_automation.v9 import perceptual_controller as pc
from mix_automation.v9.config import V9Profile, load_v9_profile

SR = 44100


def _make_voice(spans: list[tuple[float, float, float]], dur_s: float, f0: float = 250.0) -> np.ndarray:
    rng = np.random.default_rng(42)
    t = np.arange(round(dur_s * SR)) / SR
    x = rng.standard_normal(len(t)) * 1e-4
    tone = sum(np.sin(2.0 * np.pi * f0 * k * t) / (k**1.2) for k in range(1, 12))
    for a, b, g in spans:
        m = (t >= a) & (t < b)
        x[m] += g * tone[m]
    return (0.10 * x).astype(np.float32)


def test_v9_15_strict_3db_combined_automation_ceiling_and_reversibility():
    rng = np.random.default_rng(505)
    dur_s = 16.0
    lead = _make_voice([(0.5, 7.5, 1.0), (8.5, 15.5, 1.0)], dur_s)
    n = len(lead)
    inst = rng.standard_normal((2, n)).astype(np.float32) * 0.08
    # Simulate an extreme -15 dB quiet bridge/verse drop
    inst[:, : 8 * SR] *= 0.18
    role_rows = [
        {"label": "01_Quiet", "orig_type": "quiet", "mix_role": "verse", "t0": 0.0, "t1": 8.0},
        {"label": "02_Chorus", "orig_type": "chorus", "mix_role": "chorus", "t0": 8.0, "t1": 16.0},
    ]

    p_15 = V9Profile()
    assert p_15.max_total_auto_swing_db == 3.0
    assert p_15.verse_fader_floor_db == -1.5
    assert p_15.section_balance_max_db == 1.5

    # Even with -1.5 dB verse base fader and -15 dB backing drop, combined breakpoints stay within [-3.0, +3.0] dB!
    _, pts_capped, info_capped = pc.calm_two_tier_distance_control(
        lead,
        inst,
        role_rows,
        {"verse": -1.5, "chorus": 1.2},
        SR,
        tempo_bpm=104.0,
        max_total_swing_db=p_15.max_total_auto_swing_db,
    )
    all_vals = [db for r_pts in pts_capped.values() for _, db in r_pts]
    assert min(all_vals) >= -3.01
    assert max(all_vals) <= 3.01
    assert info_capped["max_total_swing_db"] == 3.0

    # Reversibility: overriding max_total_auto_swing_db=9.0 restores legacy deep cut behavior
    p_leg = load_v9_profile(overrides={"max_total_auto_swing_db": 9.0})
    _, pts_leg, _ = pc.calm_two_tier_distance_control(
        lead,
        inst,
        role_rows,
        {"verse": -3.5, "chorus": 1.5},
        SR,
        tempo_bpm=104.0,
        max_total_swing_db=p_leg.max_total_auto_swing_db,
    )
    assert min(db for _, db in pts_leg["verse"]) < -5.0


def test_v9_15_clean_subtractive_eq_removes_pre_chain_high_stacking_and_is_reversible():
    rng = np.random.default_rng(606)
    t = np.arange(5 * SR) / SR
    muffled = (
        0.16 * np.sin(2.0 * np.pi * 950.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 480.0 * t)
        + 0.02 * np.sin(2.0 * np.pi * 2400.0 * t)
        + 0.008 * np.sin(2.0 * np.pi * 4500.0 * t)
        + 0.002 * rng.standard_normal(len(t))
    ).astype(np.float32)
    inst = (rng.standard_normal((2, len(t))) * 0.04).astype(np.float32)

    p_clean = V9Profile()
    p_v914 = load_v9_profile(overrides={"clean_subtractive_eq": 0.0})
    cfg_clean = v9_dsp.backing_guided_eq_profile(
        muffled, inst, SR, profile=p_clean, section_tag="chorus"
    )
    cfg_v914 = v9_dsp.backing_guided_eq_profile(
        muffled, inst, SR, profile=p_v914, section_tag="chorus"
    )
    assert cfg_clean["source"]["forward_push_db"] == 0.0
    assert cfg_clean["source"]["clarity_restore_db"] == 0.0
    assert cfg_v914["source"]["forward_push_db"] > 0.5
    assert cfg_v914["source"]["clarity_restore_db"] > 0.5

    # Post-chain closed-loop EQ caps stay gentle under clean_subtractive=True
    sos_bp = signal.butter(2, (120.0, 9000.0), btype="bandpass", fs=SR, output="sos")
    inst_m = signal.sosfilt(sos_bp, rng.standard_normal(len(t)) * 0.06).astype(np.float32)
    _, _, diag = pc.solve_closed_loop_tonal_glimpse_eq(
        muffled, np.stack([inst_m, inst_m]), SR, clean_subtractive=True
    )
    assert diag["lowmid_gain_db"] >= -2.41
    assert diag["glimpse_gain_db"] <= 1.51
