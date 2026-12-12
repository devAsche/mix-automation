"""Step 1 & Step 2 Anti-Overfitting CI Tests for v10 Veto Gate & Layer 0 Preprocess."""

from __future__ import annotations

import math

import numpy as np
from scipy import signal

from mix_automation.v10.preprocess import (
    Layer0Config,
    preprocess_lead_takes_layer0,
)
from mix_automation.v10.veto_gate import (
    _band_power_db,
    compute_inst_mid_high_brightness,
    evaluate_v10_veto_gate,
)

SR = 44100


def _norm_band(x: np.ndarray, sos: np.ndarray, rms: float) -> np.ndarray:
    y = signal.sosfilt(sos, x)
    return y / (float(np.std(y)) + 1e-12) * rms


def _make_clean_reference_pair(dur_s: float = 18.0, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a musically plausible stereo vocal + stereo J-pop-like backing pair."""
    rng = np.random.default_rng(seed)
    n = int(dur_s * SR)
    t = np.arange(n, dtype=np.float64) / SR

    macro_env = 0.78 + 0.22 * np.sin(2.0 * math.pi * 0.12 * t)
    sub = 0.14 * np.sin(2.0 * math.pi * 65.0 * t) + 0.09 * np.sin(2.0 * math.pi * 110.0 * t)
    nl = rng.standard_normal(n)
    nr = rng.standard_normal(n)
    nc = rng.standard_normal(n)
    sos_low = signal.butter(3, [180.0, 700.0], btype="bandpass", fs=SR, output="sos")
    sos_mid = signal.butter(3, [700.0, 2200.0], btype="bandpass", fs=SR, output="sos")
    sos_hi = signal.butter(3, [2200.0, 5000.0], btype="bandpass", fs=SR, output="sos")
    sos_air = signal.butter(3, [5000.0, 13000.0], btype="bandpass", fs=SR, output="sos")

    inst_l = (
        sub
        + _norm_band(nc, sos_low, 0.08) + _norm_band(nl, sos_low, 0.08)
        + _norm_band(nc, sos_mid, 0.07) + _norm_band(nl, sos_mid, 0.09)
        + _norm_band(nc, sos_hi, 0.05) + _norm_band(nl, sos_hi, 0.07)
        + _norm_band(nl, sos_air, 0.055)
    ) * macro_env
    inst_r = (
        sub
        + _norm_band(nc, sos_low, 0.08) + _norm_band(nr, sos_low, 0.08)
        + _norm_band(nc, sos_mid, 0.07) + _norm_band(nr, sos_mid, 0.09)
        + _norm_band(nc, sos_hi, 0.05) + _norm_band(nr, sos_hi, 0.07)
        + _norm_band(nr, sos_air, 0.055)
    ) * macro_env
    inst = np.column_stack([inst_l, inst_r])

    phrase_env = np.zeros(n, dtype=np.float64)
    phrases = [(1.0, 4.4), (5.0, 8.4), (9.2, 12.6), (13.4, 16.8)]
    fade = int(0.05 * SR)
    for t0, t1 in phrases:
        i0, i1 = int(t0 * SR), int(t1 * SR)
        seg = np.ones(i1 - i0, dtype=np.float64)
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade))
        seg[:fade] *= ramp
        seg[-fade:] *= ramp[::-1]
        phrase_env[i0:i1] = seg

    f0 = 230.0 + 35.0 * np.sin(2.0 * math.pi * 0.35 * t) + 4.0 * np.sin(2.0 * math.pi * 5.2 * t)
    phase = 2.0 * math.pi * np.cumsum(f0) / SR
    v_raw = np.zeros(n, dtype=np.float64)
    for h in range(1, 28):
        w_h = (0.55 if h == 1 else 1.0) / (h ** 0.85)
        if 400.0 <= h * 240.0 <= 900.0:
            w_h *= 1.25
        if 1800.0 <= h * 240.0 <= 4800.0:
            w_h *= 1.35
        if 4800.0 < h * 240.0 <= 11000.0:
            w_h *= 0.95
        v_raw += w_h * np.sin(h * phase)
    v_air = _norm_band(
        rng.standard_normal(n),
        signal.butter(3, [5000.0, 11500.0], btype="bandpass", fs=SR, output="sos"),
        0.038,
    )
    v_mono = (0.14 * v_raw / (np.std(v_raw) + 1e-9) + v_air) * phrase_env * macro_env
    v_mono = signal.sosfilt(signal.butter(3, 120.0, btype="highpass", fs=SR, output="sos"), v_mono)

    sos_er = signal.butter(2, [350.0, 6500.0], btype="bandpass", fs=SR, output="sos")
    er_l = np.zeros(n, dtype=np.float64)
    er_r = np.zeros(n, dtype=np.float64)
    for d_ms, g in [(11.0, 0.36), (19.0, -0.24), (29.0, 0.16)]:
        d = int(d_ms * 1e-3 * SR)
        er_l[d:] += v_mono[:-d] * g
    for d_ms, g in [(15.0, -0.34), (24.0, 0.25), (34.0, -0.17)]:
        d = int(d_ms * 1e-3 * SR)
        er_r[d:] += v_mono[:-d] * g
    er_l = signal.sosfilt(sos_er, er_l)
    er_r = signal.sosfilt(sos_er, er_r)
    vocal = np.column_stack([v_mono + er_l, v_mono + er_r])

    rep0 = evaluate_v10_veto_gate(vocal, inst, SR)
    gain = 10.0 ** ((0.2 - rep0.metrics["canonical_vi_lu"]) / 20.0)
    vocal = vocal * gain

    m_peak = float(np.max(np.abs(vocal + inst))) + 1e-12
    scale = (10.0 ** (-2.0 / 20.0)) / m_peak
    return vocal * scale, inst * scale


def test_step1_clean_reference_passes_all_axes():
    vocal, inst = _make_clean_reference_pair()
    rep = evaluate_v10_veto_gate(vocal, inst, SR, master_audio=vocal + inst)
    assert rep.passed, f"Clean reference should PASS, got violations: {rep.violations}"


def test_step1_synthetic_failure_injection_100pct_recall():
    vocal, inst = _make_clean_reference_pair()

    # 1. Simple floating (+3.5 dB broadband)
    r1 = evaluate_v10_veto_gate(vocal * (10.0 ** (3.5 / 20.0)), inst, SR)
    assert not r1.passed and any(v.axis == "V3_space_glue" for v in r1.violations)

    # 2. Mono dry spatial detachment
    v_mono = 0.5 * (vocal[:, 0] + vocal[:, 1])
    v_dry_mono = np.column_stack([v_mono, v_mono])
    inst_wide = np.column_stack([inst[:, 0] * 1.15 - inst[:, 1] * 0.35, inst[:, 1] * 1.15 - inst[:, 0] * 0.35])
    r2 = evaluate_v10_veto_gate(v_dry_mono, inst_wide, SR)
    assert not r2.passed and any(v.code == "spatial_iacc_detachment" for v in r2.violations)

    # 3. Muffled + boxy
    sos_box = signal.butter(2, [750.0, 1700.0], btype="bandpass", fs=SR, output="sos")
    sos_lp = signal.butter(4, 2400.0, btype="lowpass", fs=SR, output="sos")
    v_muf = signal.sosfilt(sos_lp, vocal, axis=0) + 1.8 * signal.sosfilt(sos_box, vocal, axis=0)
    r3 = evaluate_v10_veto_gate(v_muf, inst, SR)
    assert not r3.passed and any(v.axis == "V2_tonal" for v in r3.violations)

    # 4. Compound trap (muffled + broadband polish boost)
    r4 = evaluate_v10_veto_gate(v_muf * (10.0 ** (2.2 / 20.0)), inst, SR, broadband_polish_gain_db=0.4)
    axes4 = {v.axis for v in r4.violations}
    assert not r4.passed and "V2_tonal" in axes4 and "V4_breath_sanity" in axes4

    # 5. Phrase/word distance jumps
    v_jmp = vocal.copy()
    v_jmp[int(5.0 * SR) : int(8.6 * SR)] *= 10.0 ** (-4.2 / 20.0)
    v_jmp[int(9.0 * SR) : int(12.8 * SR)] *= 10.0 ** (3.5 / 20.0)
    r5 = evaluate_v10_veto_gate(
        v_jmp, inst, SR, clip_spans=[(1.0, 4.4), (5.0, 8.4), (9.2, 12.6), (13.4, 16.8)]
    )
    assert not r5.passed and any(v.axis == "V1_distance" for v in r5.violations)

    # 6. Backing break spike
    inst_brk = inst.copy()
    inst_brk[int(13.4 * SR) : int(16.8 * SR)] *= 10.0 ** (-10.0 / 20.0)
    r6 = evaluate_v10_veto_gate(vocal, inst_brk, SR)
    assert not r6.passed and any(v.code == "local_break_spike" for v in r6.violations)

    # 7. Uncontrolled loud dry breaths
    rng = np.random.default_rng(7)
    v_br = vocal.copy()
    for t_in in [0.65, 4.65, 8.85, 13.05]:
        s0, s1 = int(t_in * SR), int((t_in + 0.28) * SR)
        noise = rng.standard_normal(s1 - s0)
        b_sig = signal.sosfilt(signal.butter(3, [1200.0, 7500.0], btype="bandpass", fs=SR, output="sos"), noise)
        b_sig = b_sig / (np.std(b_sig) + 1e-9) * (np.std(vocal[int(1.2 * SR) : int(4.0 * SR), 0]) * 0.65)
        b_sig *= np.hanning(len(b_sig))
        v_br[s0:s1, 0] += b_sig
        v_br[s0:s1, 1] += b_sig
    r7 = evaluate_v10_veto_gate(v_br, inst, SR)
    assert not r7.passed and any(v.code == "uncontrolled_loud_breaths" for v in r7.violations)

    # 8. Excessive spatial wetness / low DRR (reverb soup wash-out)
    v_mid = 0.5 * (vocal[:, 0] + vocal[:, 1])
    wet_l = np.roll(v_mid, int(0.017 * SR)) * 0.65
    wet_r = -np.roll(v_mid, int(0.023 * SR)) * 0.65
    wet_excess = np.column_stack([wet_l, wet_r])
    v_soaked = np.column_stack([v_mid, v_mid]) + wet_excess
    r8 = evaluate_v10_veto_gate(
        v_soaked,
        inst,
        SR,
        lead_dry_audio=np.column_stack([v_mid, v_mid]),
        wet_fx_audio=wet_excess,
    )
    codes8 = {v.code for v in r8.violations}
    assert not r8.passed and "excessive_spatial_wetness" in codes8 and "excessive_wet_drr" in codes8


def test_sub_independent_inst_brightness_immune_to_heavy_sub():
    _, inst = _make_clean_reference_pair()
    n = len(inst)
    t = np.arange(n, dtype=np.float64) / SR
    b_base = compute_inst_mid_high_brightness(inst, SR)
    inst_sub = inst + 0.65 * np.sin(2.0 * math.pi * 55.0 * t)[:, None]
    b_sub = compute_inst_mid_high_brightness(inst_sub, SR)
    assert b_sub["legacy_hi_vs_total_db"] < b_base["legacy_hi_vs_total_db"] - 4.0
    assert abs(b_sub["mid_high_tilt_db"] - b_base["mid_high_tilt_db"]) < 0.25


def test_step2_layer0_neutralizes_12db_takes_boxiness_proximity_and_breaths():
    vocal, inst = _make_clean_reference_pair()
    vmono = 0.5 * (vocal[:, 0] + vocal[:, 1])
    n = len(vmono)
    rng = np.random.default_rng(99)

    t1 = np.zeros(n)
    t2 = np.zeros(n)
    t3 = np.zeros(n)
    t1[int(0.5 * SR) : int(4.6 * SR)] = vmono[int(0.5 * SR) : int(4.6 * SR)]
    t2[int(4.8 * SR) : int(8.6 * SR)] = vmono[int(4.8 * SR) : int(8.6 * SR)]
    t3[int(9.0 * SR) : int(17.0 * SR)] = vmono[int(9.0 * SR) : int(17.0 * SR)]

    for arr, t_in in [(t1, 0.65), (t3, 13.05)]:
        s0, s1 = int(t_in * SR), int((t_in + 0.26) * SR)
        b = signal.sosfilt(signal.butter(3, [1200.0, 7500.0], btype="bandpass", fs=SR, output="sos"), rng.standard_normal(s1 - s0))
        b = b / (np.std(b) + 1e-9) * (np.std(vmono[int(1.2 * SR) : int(4.0 * SR)]) * 0.70) * np.hanning(s1 - s0)
        arr[s0:s1] += b

    boom = signal.sosfilt(signal.butter(3, 130.0, btype="lowpass", fs=SR, output="sos"), rng.standard_normal(n))
    t1_bad = (t1 + 0.45 * boom * (np.abs(t1) > 1e-4)) * (10.0 ** (-12.0 / 20.0))
    t2_bad = t2 * (10.0 ** (-6.0 / 20.0))
    t3_bad = t3 + 1.5 * signal.sosfilt(signal.butter(2, [850.0, 1500.0], btype="bandpass", fs=SR, output="sos"), t3)

    proc_takes, _, rep = preprocess_lead_takes_layer0(
        [("main 1", t1_bad), ("main 2", t2_bad), ("main 3", t3_bad)],
        inst,
        SR,
        cfg=Layer0Config(),
    )

    rms_post = []
    for arr, (a, b) in zip(proc_takes, [(1.2, 4.2), (5.2, 8.2), (9.4, 12.4)]):
        seg = arr[int(a * SR) : int(b * SR)]
        rms_post.append(20.0 * math.log10(math.sqrt(float(np.mean(seg ** 2)) + 1e-12)))
    assert (max(rms_post) - min(rms_post)) < 2.5, f"Take levels still misaligned: {rms_post}"

    _, rel1_after = _band_power_db(proc_takes[0][int(1.2 * SR) : int(4.2 * SR)], SR)
    assert rel1_after["sub_low"] < -17.0, f"Sub-low boom remained: {rel1_after}"

    _, rel3_before = _band_power_db(t3_bad[int(9.4 * SR) : int(12.4 * SR)], SR)
    _, rel3_after = _band_power_db(proc_takes[2][int(9.4 * SR) : int(12.4 * SR)], SR)
    assert (rel3_after["boxy_nasal"] - rel3_after["presence"]) < (rel3_before["boxy_nasal"] - rel3_before["presence"]) - 1.5

    assert rep["takes"][0]["breaths"]["count"] >= 1
    assert rep["takes"][2]["breaths"]["count"] >= 1
