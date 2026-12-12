"""Unit tests for v10 Orthogonal Tone EQ, Inst Mid Pocket, and Continuous 3-Layer Space."""

from __future__ import annotations

import math

import numpy as np
from scipy import signal

from mix_automation.v10.tone_space import (
    apply_inst_mid_pocket,
    design_continuous_space_plan,
    solve_orthogonal_vocal_eq,
)
from mix_automation.v10.veto_gate import _to_mono

SR = 44100


def _make_clean_reference_pair(dur_s: float = 12.0, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = int(dur_s * SR)
    t = np.arange(n, dtype=np.float64) / SR
    inst_mid = 0.08 * np.sin(2 * math.pi * 65.0 * t) + 0.14 * np.sin(2 * math.pi * 420.0 * t)
    inst_l_noise = rng.standard_normal(n)
    inst_r_noise = rng.standard_normal(n)
    sos_mid = signal.butter(2, [350.0, 3800.0], btype="bandpass", fs=SR, output="sos")
    sos_hi = signal.butter(2, [3800.0, 12000.0], btype="bandpass", fs=SR, output="sos")
    inst_l = inst_mid + 0.16 * signal.sosfilt(sos_mid, inst_l_noise) + 0.08 * signal.sosfilt(sos_hi, inst_l_noise)
    inst_r = inst_mid + 0.16 * signal.sosfilt(sos_mid, inst_r_noise) + 0.08 * signal.sosfilt(sos_hi, inst_r_noise)
    inst = np.column_stack([inst_l, inst_r])

    env = np.zeros(n, dtype=np.float64)
    for start in [0.6, 3.2, 5.8, 8.4]:
        s0, s1 = int(start * SR), int((start + 2.0) * SR)
        seg_n = s1 - s0
        w = np.ones(seg_n)
        ramp = int(0.06 * SR)
        w[:ramp] = np.linspace(0, 1, ramp)
        w[-ramp:] = np.linspace(1, 0, ramp)
        env[s0:s1] = w
    raw_src = (
        0.10 * np.sin(2 * math.pi * 240.0 * t)
        + 0.08 * np.sin(2 * math.pi * 480.0 * t)
        + 0.06 * np.sin(2 * math.pi * 1200.0 * t)
        + 0.07 * np.sin(2 * math.pi * 2800.0 * t)
        + 0.04 * signal.sosfilt(signal.butter(2, [5500.0, 11000.0], btype="bandpass", fs=SR, output="sos"), rng.standard_normal(n))
    )
    lead_m = raw_src * env
    sos_er = signal.butter(2, [350.0, 8000.0], btype="bandpass", fs=SR, output="sos")
    er_l = np.roll(signal.sosfilt(sos_er, lead_m), int(0.011 * SR)) * 0.25
    er_r = np.roll(signal.sosfilt(sos_er, lead_m), int(0.019 * SR)) * 0.25
    vocal = np.column_stack([lead_m + er_l, lead_m - er_r])
    return vocal, inst


def test_orthogonal_eq_carves_boxy_mud_and_lifts_air_for_bright_inst():
    vocal, inst = _make_clean_reference_pair()
    vmono = _to_mono(vocal)
    sos_box = signal.butter(2, [850.0, 1650.0], btype="bandpass", fs=SR, output="sos")
    sos_lp = signal.butter(2, 1900.0, btype="lowpass", fs=SR, output="sos")
    v_dark_boxy = signal.sosfilt(sos_lp, vmono) + 1.4 * signal.sosfilt(sos_box, vmono)

    plan = solve_orthogonal_vocal_eq(v_dark_boxy, inst, SR, f0_median_hz=240.0)
    assert plan.boxy_db <= -1.5, f"Expected boxy cut, got {plan}"
    assert plan.presence_db >= 0.8, f"Expected presence lift, got {plan}"
    assert plan.air_db >= 1.5, f"Expected air lift on bright inst, got {plan}"
    assert len(plan.to_persistent_q_bands()) >= 4


def test_orthogonal_eq_snr_caps_air_boost_on_noisy_stem():
    vocal, inst = _make_clean_reference_pair()
    vmono = _to_mono(vocal)
    rng = np.random.default_rng(123)
    noisy_v = vmono + 0.015 * rng.standard_normal(len(vmono))
    sos_lp = signal.butter(2, 3000.0, btype="lowpass", fs=SR, output="sos")
    noisy_dark = signal.sosfilt(sos_lp, noisy_v) + 0.012 * rng.standard_normal(len(vmono))

    plan = solve_orthogonal_vocal_eq(noisy_dark, inst, SR, f0_median_hz=230.0)
    assert plan.diagnostics["max_hf_boost_db"] <= 2.6, plan.diagnostics
    assert plan.air_db <= plan.diagnostics["max_hf_boost_db"] + 1e-6


def test_inst_mid_pocket_carves_mid_only_and_preserves_stereo_sides():
    vocal, inst = _make_clean_reference_pair()
    vmono = _to_mono(vocal)
    inst_cf = inst.T  # (2, N) channel-first invariance
    out_cf, rep = apply_inst_mid_pocket(inst_cf, vmono, SR, max_dip_db=1.8)
    assert out_cf.shape == inst_cf.shape
    assert rep["applied"] and rep["mean_active_dip_db"] >= 0.4

    side_in = 0.5 * (inst_cf[0] - inst_cf[1])
    side_out = 0.5 * (out_cf[0] - out_cf[1])
    max_side_diff = float(np.max(np.abs(side_in - side_out)))
    assert max_side_diff < 1e-6, f"Side channel altered by {max_side_diff}"


def test_continuous_space_tracks_inst_width_and_sub_independent_brightness():
    _, inst = _make_clean_reference_pair()
    mid = 0.5 * (inst[:, 0] + inst[:, 1])
    side = 0.5 * (inst[:, 0] - inst[:, 1])
    inst_narrow_warm = signal.sosfilt(
        signal.butter(2, 4200.0, btype="lowpass", fs=SR, output="sos"),
        np.column_stack([mid + 0.35 * side, mid - 0.35 * side]),
        axis=0,
    )
    t = np.arange(len(inst), dtype=np.float64) / SR
    inst_wide_bright_sub = np.column_stack([mid + 1.65 * side, mid - 1.65 * side]) + (
        0.55 * np.sin(2.0 * math.pi * 58.0 * t)[:, None]
    )

    p_warm = design_continuous_space_plan(inst_narrow_warm, SR, tempo_bpm=92.0)
    p_wide = design_continuous_space_plan(inst_wide_bright_sub, SR, tempo_bpm=148.0)

    assert p_wide.iacc_inst_mid < p_warm.iacc_inst_mid - 0.25
    assert p_wide.er_initial_send_db > p_warm.er_initial_send_db + 1.5
    assert p_wide.plate_lpf_hz > p_warm.plate_lpf_hz + 1500.0
    assert p_wide.er_lpf_hz > p_warm.er_lpf_hz + 1200.0
    assert p_wide.use_subtle_doubler is True
    assert p_warm.use_subtle_doubler is False
