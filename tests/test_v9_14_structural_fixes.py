"""Unit tests for v9.14.0 structural bug fixes (all reversible via perceptual_closed_loop)."""

from __future__ import annotations

import numpy as np
from scipy import signal

from mix_automation.v9 import dsp as v9_dsp
from mix_automation.v9 import macro_polish as mp
from mix_automation.v9 import perceptual_controller as pc
from mix_automation.v9.config import V9Profile, load_v9_profile

SR = 44100


def test_v9_14_openloop_vs_closedloop_prevents_triple_high_boost():
    rng = np.random.default_rng(77)
    t = np.arange(5 * SR) / SR
    muffled = (
        0.16 * np.sin(2.0 * np.pi * 950.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 480.0 * t)
        + 0.02 * np.sin(2.0 * np.pi * 2400.0 * t)
        + 0.008 * np.sin(2.0 * np.pi * 4500.0 * t)
        + 0.002 * rng.standard_normal(len(t))
    ).astype(np.float32)
    inst = (rng.standard_normal((2, len(t))) * 0.04).astype(np.float32)

    prof_ol = load_v9_profile(overrides={"perceptual_closed_loop": 0.0})
    prof_cl = V9Profile()
    cfg_ol = v9_dsp.backing_guided_eq_profile(
        muffled, inst, SR, profile=prof_ol, section_tag="chorus"
    )
    cfg_cl = v9_dsp.backing_guided_eq_profile(
        muffled, inst, SR, profile=prof_cl, section_tag="chorus"
    )

    # Closed-loop mode scales down static pre-chain push/clarity so it never triple-stacks highs
    assert cfg_cl["source"]["forward_push_db"] < cfg_ol["source"]["forward_push_db"] - 0.6
    assert cfg_cl["source"]["clarity_restore_db"] < cfg_ol["source"]["clarity_restore_db"] - 0.6


def test_v9_14_tightness_ignores_quiet_break_when_chorus_is_dense():
    rng = np.random.default_rng(91)
    # 5 s quiet piano-like break (-16 dB) + 5 s dense brick-walled chorus!
    chorus_part = np.clip(rng.standard_normal((2, 5 * SR)) * 0.14, -0.16, 0.16)
    quiet_part = rng.standard_normal((2, 5 * SR)) * 0.015
    mixed_song = np.concatenate([quiet_part, chorus_part], axis=1).astype(np.float32)

    d_mixed = pc.measure_backing_dynamic_tightness(mixed_song, SR)
    # Even with a 50% quiet section, top-40% groove detector correctly reads high chorus tightness!
    assert d_mixed["tightness_01"] > 0.65


def test_v9_14_tucked_post_chain_target_kvi_and_dynamic_high_belt_guard():
    assert mp.clean_post_chain_target_kvi_lu(0.32) < 0.0
    assert -0.1 <= mp.clean_post_chain_target_kvi_lu(0.45) <= 0.25
    assert 0.65 <= mp.clean_post_chain_target_kvi_lu(0.76) <= 0.90

    # Verify late-chorus bright spike triggers dynamic 5.4 kHz air-belt guard
    rng = np.random.default_rng(144)
    n = 6 * SR
    t = np.arange(n) / SR
    voc = (
        0.10 * np.sin(2.0 * np.pi * 260.0 * t)
        + 0.04 * np.sin(2.0 * np.pi * 2400.0 * t)
    ).astype(np.float32)
    # Sudden loud bright climax in the last 2 seconds
    voc[4 * SR :] += (
        0.14 * np.sin(2.0 * np.pi * 3200.0 * t[4 * SR :])
        + 0.10 * np.sin(2.0 * np.pi * 5600.0 * t[4 * SR :])
    ).astype(np.float32)
    sos_bp = signal.butter(2, (120.0, 9000.0), btype="bandpass", fs=SR, output="sos")
    inst_m = signal.sosfilt(sos_bp, rng.standard_normal(n) * 0.06).astype(np.float32)
    inst = np.stack([inst_m, inst_m])

    _, cfg, diag = pc.solve_closed_loop_tonal_glimpse_eq(
        voc, inst, SR, backing_density=0.45, target_k_vi_lu=0.05
    )
    assert diag["glimpse_gain_db"] <= 1.8
    assert diag["dyn_high_belt_guard_db"] >= 1.2
    dyn_freqs = [b["frequency_hz"] for b in cfg["bands"] if b["extra"].get("dynamic")]
    assert 5400.0 in dyn_freqs


def test_v9_14_1_reversibility_drr_tier1_arc_and_lowmid_restore():
    # Exact v9.14.0 behavior remains 100% restorable via V9Profile overrides
    p_141 = V9Profile()
    p_140 = load_v9_profile(
        overrides={
            "polish_drr_ballad_db": 12.8,
            "polish_drr_rock_db": 15.2,
            "tier1_quiet_bias_lu": -0.45,
            "tier1_verse_bias_lu": -0.20,
            "tier1_prechorus_bias_lu": 0.0,
            "cl_eq_lowmid_max_boost_db": 0.0,
        }
    )
    assert p_141.polish_drr_ballad_db > p_140.polish_drr_ballad_db + 1.5
    assert p_141.tier1_verse_bias_lu < p_140.tier1_verse_bias_lu
    assert p_140.tier1_verse_bias_lu == -0.20
    assert p_140.cl_eq_lowmid_max_boost_db == 0.0

    # Thin/bright vocal (LM-UM << -2.2 dB) receives bounded low-mid body restore when enabled
    rng = np.random.default_rng(515)
    n = 4 * SR
    t = np.arange(n) / SR
    thin_voc = (
        0.015 * np.sin(2.0 * np.pi * 320.0 * t) + 0.14 * np.sin(2.0 * np.pi * 2800.0 * t)
    ).astype(np.float32)
    inst_m = (
        0.10 * np.sin(2.0 * np.pi * 320.0 * t)
        + 0.03 * np.sin(2.0 * np.pi * 2800.0 * t)
        + 0.01 * rng.standard_normal(n)
    ).astype(np.float32)
    inst = np.stack([inst_m, inst_m])

    _, _cfg_on, d_on = pc.solve_closed_loop_tonal_glimpse_eq(
        thin_voc, inst, SR, backing_density=0.45, max_lowmid_boost_db=1.6
    )
    _, _cfg_off, d_off = pc.solve_closed_loop_tonal_glimpse_eq(
        thin_voc, inst, SR, backing_density=0.45, max_lowmid_boost_db=0.0
    )
    assert d_on["lowmid_gain_db"] >= 0.8
    assert d_on["after_lm_um_p50_db"] > d_on["before_lm_um_p50_db"] + 0.5
    assert d_off["lowmid_gain_db"] == 0.0

    # Macro polish DRR target follows the explicit ballad/rock bounds cleanly
    lead = (0.12 * np.sin(2.0 * np.pi * 260.0 * t)).astype(np.float32)
    sends = {
        "room": rng.standard_normal((2, n)).astype(np.float32) * 0.014,
        "plate": rng.standard_normal((2, n)).astype(np.float32) * 0.011,
    }
    _, _, info_141 = mp.solve_post_assembly_joint_polish(
        lead,
        sends,
        inst,
        SR,
        target_k_vi_lu=0.20,
        backing_density=0.45,
        target_drr_ballad_db=p_141.polish_drr_ballad_db,
        target_drr_rock_db=p_141.polish_drr_rock_db,
    )
    _, _, info_140 = mp.solve_post_assembly_joint_polish(
        lead,
        sends,
        inst,
        SR,
        target_k_vi_lu=0.20,
        backing_density=0.45,
        target_drr_ballad_db=p_140.polish_drr_ballad_db,
        target_drr_rock_db=p_140.polish_drr_rock_db,
    )
    assert info_141["targets"]["drr_db"] > info_140["targets"]["drr_db"] + 1.5
    assert info_141["after"]["drr_db"] > info_140["after"]["drr_db"] + 0.8


def test_v9_14_2_same_role_stem_tonal_match_leaves_clean_takes_untouched_and_tames_outlier():
    from mix_automation.v9.lead_stems import StemPhraseClip, match_same_role_stem_tonal_balance

    n = 4 * SR
    t = np.arange(n) / SR
    body = 0.14 * np.sin(2.0 * np.pi * 420.0 * t) + 0.10 * np.sin(2.0 * np.pi * 900.0 * t)
    normal = (body + 0.03 * np.sin(2.0 * np.pi * 2600.0 * t) + 0.01 * np.sin(2.0 * np.pi * 5800.0 * t)).astype(np.float32)
    bright_outlier = (body + 0.09 * np.sin(2.0 * np.pi * 2600.0 * t) + 0.05 * np.sin(2.0 * np.pi * 5800.0 * t)).astype(np.float32)

    clips_clean = [
        StemPhraseClip(1, "main1", "chorus", 0.0, 4.0, 0.0, "c1"),
        StemPhraseClip(2, "main2", "chorus", 0.0, 4.0, 0.0, "c2"),
        StemPhraseClip(3, "main3", "chorus", 0.0, 4.0, 0.0, "c3"),
    ]
    out_clean, info_clean = match_same_role_stem_tonal_balance([normal, normal, normal], clips_clean, SR)
    assert info_clean["enabled"] is True
    assert info_clean["adjusted"] == []
    assert np.allclose(out_clean[0], normal)

    # One bright outlier among 3 chorus stems -> ONLY stem 3 is gently trimmed, stems 1 & 2 untouched
    out_mix, info_mix = match_same_role_stem_tonal_balance([normal, normal, bright_outlier], clips_clean, SR)
    assert len(info_mix["adjusted"]) == 1
    assert info_mix["adjusted"][0]["stem_index"] == 3
    assert info_mix["adjusted"][0]["applied_um_2k6_db"] < -1.0
    assert info_mix["adjusted"][0]["applied_hi_shelf_4k5_db"] < -1.0
    assert np.allclose(out_mix[0], normal)
    assert np.allclose(out_mix[1], normal)

    # Reversibility: strength=0.0 disables matching completely
    out_off, info_off = match_same_role_stem_tonal_balance(
        [normal, normal, bright_outlier], clips_clean, SR, strength=0.0
    )
    assert info_off["enabled"] is False
    assert np.allclose(out_off[2], bright_outlier)


def test_v9_14_2_adaptive_dyn_high_guard_tracks_signal_level_and_is_reversible():
    rng = np.random.default_rng(919)
    n = 6 * SR
    t = np.arange(n) / SR
    quiet_voc = (0.04 * np.sin(2.0 * np.pi * 320.0 * t) + 0.015 * np.sin(2.0 * np.pi * 3200.0 * t)).astype(np.float32)
    quiet_voc[4 * SR :] += (0.06 * np.sin(2.0 * np.pi * 3250.0 * t[4 * SR :]) + 0.04 * np.sin(2.0 * np.pi * 5400.0 * t[4 * SR :])).astype(np.float32)
    inst_m = (rng.standard_normal(n) * 0.025).astype(np.float32)
    inst = np.stack([inst_m, inst_m])

    _, _, d_adapt = pc.solve_closed_loop_tonal_glimpse_eq(
        quiet_voc, inst, SR, backing_density=0.45, adaptive_dyn_guard=True
    )
    _, _, d_fixed = pc.solve_closed_loop_tonal_glimpse_eq(
        quiet_voc, inst, SR, backing_density=0.45, adaptive_dyn_guard=False
    )
    assert d_fixed["dyn_harsh_thr_dbfs"] == -21.0
    assert d_fixed["dyn_high_belt_thr_dbfs"] == -22.5
    assert d_adapt["adaptive_dyn_guard"] is True
    assert -30.0 <= d_adapt["dyn_high_belt_thr_dbfs"] <= -15.0
    assert d_adapt["dyn_high_belt_thr_dbfs"] != -22.5


def test_v9_14_3_same_role_section_tonal_match_tames_bright_last_chorus_without_touching_clean():
    from mix_automation.v9.lead_stems import (
        _measure_stem_upper_rel_db,
        match_same_role_section_tonal_balance,
    )

    dur_s = 12.0
    n = round(dur_s * SR)
    t = np.arange(n) / SR
    body = 0.14 * np.sin(2.0 * np.pi * 420.0 * t) + 0.10 * np.sin(2.0 * np.pi * 900.0 * t)
    # 3 choruses: 0-4s normal, 4-8s normal, 8-12s +6 dB bright outlier
    sig = (body + 0.025 * np.sin(2.0 * np.pi * 2600.0 * t) + 0.012 * np.sin(2.0 * np.pi * 6000.0 * t)).astype(np.float64)
    sig[8 * SR :] = (
        body[8 * SR :]
        + 0.050 * np.sin(2.0 * np.pi * 2600.0 * t[8 * SR :])
        + 0.024 * np.sin(2.0 * np.pi * 6000.0 * t[8 * SR :])
    )
    rows = [
        {"label": "01_Chorus", "mix_role": "chorus", "orig_type": "chorus", "t0": 0.0, "t1": 4.0},
        {"label": "02_Chorus", "mix_role": "chorus", "orig_type": "chorus", "t0": 4.0, "t1": 8.0},
        {"label": "03_Chorus", "mix_role": "chorus", "orig_type": "chorus", "t0": 8.0, "t1": 12.0},
    ]

    # Clean signal: 0 sections adjusted
    clean = (body + 0.025 * np.sin(2.0 * np.pi * 2600.0 * t) + 0.012 * np.sin(2.0 * np.pi * 6000.0 * t)).astype(np.float32)
    out_c, info_c = match_same_role_section_tonal_balance([clean], rows, SR)
    assert info_c["adjusted"] == []
    assert np.allclose(out_c[0], clean)

    # Outlier last chorus: ONLY 03_Chorus is adjusted, residual gap collapses to <= 2.0 dB
    out_s, info_s = match_same_role_section_tonal_balance([sig.astype(np.float32)], rows, SR)
    assert len(info_s["adjusted"]) == 1
    assert info_s["adjusted"][0]["label"] == "03_Chorus"
    m_early = _measure_stem_upper_rel_db(out_s[0][round(0.7 * SR) : round(3.3 * SR)], SR)
    m_late = _measure_stem_upper_rel_db(out_s[0][round(8.7 * SR) : round(11.3 * SR)], SR)
    assert m_early is not None and m_late is not None
    assert abs(m_late[0] - m_early[0]) <= 1.8
    assert abs(m_late[1] - m_early[1]) <= 1.8

    # Strictly reversible when strength=0.0
    out_off, info_off = match_same_role_section_tonal_balance(
        [sig.astype(np.float32)], rows, SR, strength=0.0
    )
    assert info_off["enabled"] is False
    assert np.allclose(out_off[0], sig.astype(np.float32))
