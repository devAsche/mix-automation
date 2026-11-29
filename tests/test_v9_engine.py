"""Unit tests for v9.2 deterministic, guardrail-bounded vocal mixing (no VST3 required)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal

from mix_automation.v8 import correction_eq as ceq
from mix_automation.v8 import dsp as v8_dsp
from mix_automation.v8 import sections
from mix_automation.v9 import dsp as v9_dsp
from mix_automation.v9.config import (
    STAGE_ORDER,
    AblationFlags,
    V9Profile,
    V9Stage,
    load_v9_profile,
    validate_v9_profile,
)

SR = 44100


def _harmonic_voice(
    spans_levels: list[tuple[float, float, float]],
    dur_s: float,
    f0: float = 220.0,
    sr: int = SR,
    noise_floor: float = 1e-4,
) -> np.ndarray:
    rng = np.random.default_rng(42)
    t = np.arange(int(dur_s * sr)) / sr
    x = rng.standard_normal(len(t)) * noise_floor
    tone = sum(np.sin(2.0 * np.pi * f0 * k * t) / (k**1.1) for k in range(1, 10))
    for a, b, g in spans_levels:
        m = (t >= a) & (t < b)
        ramp = np.sin(np.pi * np.clip((t[m] - a) / max(b - a, 1e-3), 0.0, 1.0)) ** 0.25
        x[m] += g * tone[m] * ramp
    return (0.12 * x).astype(np.float32)


def test_v9_default_profile_passes_guardrails():
    prof = validate_v9_profile(V9Profile())
    assert prof.inst_unmask_max_db <= 1.5
    assert prof.rcomp_release_ms >= 50.0
    assert prof.rcomp1_gr_db <= 3.5 and prof.rcomp2_gr_db <= 3.5
    assert prof.doubler_max_send_db <= -14.5
    assert prof.eq_punch_db == 0.0
    assert prof.vocal_target_offset_lu < 0.0


def test_v9_guardrails_reject_runaway_values():
    with pytest.raises(ValueError, match="guardrail violation"):
        load_v9_profile(overrides={"rcomp_release_ms": 12.0})
    with pytest.raises(ValueError, match="guardrail violation"):
        load_v9_profile(overrides={"rcomp2_gr_db": 12.4})
    with pytest.raises(ValueError, match="guardrail violation"):
        load_v9_profile(overrides={"inst_unmask_max_db": 3.0})
    with pytest.raises(ValueError, match="guardrail violation"):
        load_v9_profile(overrides={"cla76_mix_other": 0.12, "cla76_mix_chorus": 0.05})
    with pytest.raises(ValueError, match="unknown v9 profile"):
        load_v9_profile(overrides={"nonexistent_param": 1.0})


def test_ablation_stage_progression():
    flags = [AblationFlags.from_stage(s) for s in STAGE_ORDER]
    assert flags[0] == AblationFlags(False, False, False)
    assert flags[1] == AblationFlags(True, False, False)
    assert flags[2] == AblationFlags(True, True, False)
    assert flags[3] == AblationFlags(True, True, True)
    assert V9Stage("stage3_full") == V9Stage.STAGE3_FULL


def test_syllable_micro_level_evens_vowels_protects_consonants_and_silence():
    rng = np.random.default_rng(7)
    x = _harmonic_voice([(0.5, 1.5, 2.2), (2.0, 3.0, 0.45), (3.5, 4.5, 1.0)], 6.0, noise_floor=5e-4)
    sib_s, sib_e = int(1.92 * SR), int(2.00 * SR)
    sos = signal.butter(4, (5500.0, 10000.0), btype="bandpass", fs=SR, output="sos")
    sib = signal.sosfilt(sos, rng.standard_normal(sib_e - sib_s)) * 0.12
    x[sib_s:sib_e] += sib.astype(np.float32)

    y, stats = v9_dsp.syllable_micro_level(x, SR, strength=0.6, max_cut_db=4.5, max_boost_db=4.0)
    assert stats["after_p90_p10_db"] < stats["before_p90_p10_db"] - 2.0

    rms_loud_in = float(np.sqrt(np.mean(x[int(0.7 * SR) : int(1.3 * SR)] ** 2)))
    rms_quiet_in = float(np.sqrt(np.mean(x[int(2.2 * SR) : int(2.8 * SR)] ** 2)))
    rms_loud_out = float(np.sqrt(np.mean(y[int(0.7 * SR) : int(1.3 * SR)] ** 2)))
    rms_quiet_out = float(np.sqrt(np.mean(y[int(2.2 * SR) : int(2.8 * SR)] ** 2)))
    assert (rms_loud_out / rms_quiet_out) < (rms_loud_in / rms_quiet_in) * 0.72

    sib_in_rms = float(np.sqrt(np.mean(x[sib_s:sib_e] ** 2)))
    sib_out_rms = float(np.sqrt(np.mean(y[sib_s:sib_e] ** 2)))
    assert sib_out_rms <= sib_in_rms * 1.03

    sil_in = float(np.sqrt(np.mean(x[int(5.2 * SR) : int(5.9 * SR)] ** 2)))
    sil_out = float(np.sqrt(np.mean(y[int(5.2 * SR) : int(5.9 * SR)] ** 2)))
    assert abs(20.0 * np.log10((sil_out + 1e-12) / (sil_in + 1e-12))) < 0.25


def test_syllable_micro_level_section_local_preserves_chorus_over_verse():
    x = _harmonic_voice([(0.5, 5.5, 0.5), (6.5, 11.5, 1.8)], 12.0)
    spans = [(0.0, 6.0), (6.0, 12.0)]
    y_loc, st = v9_dsp.syllable_micro_level(x, SR, strength=0.6, section_spans=spans)
    assert st["mode"] == "section_local"
    v_in = float(np.sqrt(np.mean(x[1 * SR : 5 * SR] ** 2)))
    c_in = float(np.sqrt(np.mean(x[7 * SR : 11 * SR] ** 2)))
    v_out = float(np.sqrt(np.mean(y_loc[1 * SR : 5 * SR] ** 2)))
    c_out = float(np.sqrt(np.mean(y_loc[7 * SR : 11 * SR] ** 2)))
    assert abs(20.0 * np.log10(c_out / v_out) - 20.0 * np.log10(c_in / v_in)) < 0.8


def test_section_drive_never_inverts_verse_above_chorus():
    lead = _harmonic_voice([(0.5, 9.5, 0.6), (10.5, 19.5, 1.6), (20.5, 29.5, 0.6)], 30.0)
    spans = [
        (0.0, 10.0, "01_Verse_PreChorus"),
        (10.0, 20.0, "02_Chorus"),
        (20.0, 30.0, "03_Verse_PreChorus"),
    ]
    smap = sections.build_section_map_from_spans(lead, SR, 120.0, spans)

    rng = np.random.default_rng(1)
    inst = rng.standard_normal((2, len(lead))).astype(np.float32) * 0.04
    inst[:, 10 * SR : 20 * SR] *= 2.0

    pre, post, rows = v9_dsp.section_drive_envelope(lead, inst, smap, SR, tempo_bpm=120.0)
    assert len(rows) == 3
    assert rows[1]["pre_trim_db"] > rows[0]["pre_trim_db"] + 1.5
    assert float(pre[15 * SR]) > float(pre[5 * SR]) + 1.5
    assert abs(float(post[15 * SR])) <= 1.0 + 1e-6


def test_balance_sections_to_backing_fixes_chorus_burial_and_verse_float():
    lead = _harmonic_voice([(0.5, 9.5, 1.0), (10.5, 19.5, 1.0), (20.5, 29.5, 1.0)], 30.0)
    spans = [
        (0.0, 10.0, "01_Verse_PreChorus"),
        (10.0, 20.0, "02_Chorus"),
        (20.0, 30.0, "03_Verse_PreChorus"),
    ]
    smap = sections.build_section_map_from_spans(lead, SR, 120.0, spans)
    rng = np.random.default_rng(5)
    inst = rng.standard_normal((2, len(lead))).astype(np.float32) * 0.04
    inst[:, 10 * SR : 20 * SR] *= 10.0 ** (5.0 / 20.0)

    out, rows = v9_dsp.balance_sections_to_backing(
        lead, inst, smap, SR, tempo_bpm=120.0, follow=0.9, chorus_lift_lu=0.5, max_adjust_db=3.0
    )
    assert rows[1]["adjust_db"] > 1.5 and rows[0]["adjust_db"] < -0.5

    kv = v8_dsp.k_weight(np.stack([out, out]), SR)
    ki = v8_dsp.k_weight(inst, SR)
    v_vi = v8_dsp.lufs_ungated(float(np.sum(np.mean(kv[:, 2 * SR : 8 * SR] ** 2, axis=1)))) - (
        v8_dsp.lufs_ungated(float(np.sum(np.mean(ki[:, 2 * SR : 8 * SR] ** 2, axis=1))))
    )
    c_vi = v8_dsp.lufs_ungated(float(np.sum(np.mean(kv[:, 12 * SR : 18 * SR] ** 2, axis=1)))) - (
        v8_dsp.lufs_ungated(float(np.sum(np.mean(ki[:, 12 * SR : 18 * SR] ** 2, axis=1))))
    )
    assert c_vi > v_vi - 0.5


def test_backing_guided_eq_finds_resonances_never_boosts_and_validates():
    rng = np.random.default_rng(99)
    t = np.arange(8 * SR) / SR
    base = sum(np.sin(2.0 * np.pi * 220.0 * k * t) / (k**1.2) for k in range(1, 25))
    voice = (
        0.08 * base
        + 0.07 * np.sin(2.0 * np.pi * 3200.0 * t)
        + 0.03 * np.sin(2.0 * np.pi * 9200.0 * t)
        + 0.005 * rng.standard_normal(len(t))
    ).astype(np.float32)
    sos_dark = signal.butter(2, 2500.0, btype="lowpass", fs=SR, output="sos")
    inst = signal.sosfilt(sos_dark, rng.standard_normal((2, len(t))) * 0.05).astype(np.float32)

    cfg = v9_dsp.backing_guided_eq_profile(voice, inst, SR)
    validated = ceq.validate(cfg)
    assert validated["format"] == ceq.FORMAT

    bands = validated["bands"]
    assert bands[0]["type"] == "Highpass"
    assert 90.0 <= bands[0]["frequency_hz"] <= 125.0
    assert all(b["gain_db"] <= 0.0 for b in bands)
    freqs = [b["frequency_hz"] for b in bands if b["type"] == "Peaking" and b["gain_db"] < 0]
    assert any(abs(np.log2(f / 3200.0)) < 0.15 for f in freqs)
    assert any(abs(np.log2(f / 9200.0)) < 0.10 for f in freqs)
    assert any(b["extra"].get("dynamic") is True for b in bands)


def test_reversible_punch_eq_only_lifts_target_midband():
    t = np.arange(2 * SR) / SR
    sig = (
        np.sin(2.0 * np.pi * 250.0 * t)
        + np.sin(2.0 * np.pi * 1800.0 * t)
        + np.sin(2.0 * np.pi * 10000.0 * t)
    ).astype(np.float32)
    y0 = v9_dsp.apply_punch_peaking_eq(sig, SR, gain_db=0.0)
    assert np.allclose(y0, sig)
    y1 = v9_dsp.apply_punch_peaking_eq(sig, SR, gain_db=1.5, freq_hz=1800.0, q=1.0)
    freqs = np.fft.rfftfreq(len(sig), 1.0 / SR)
    s_in = np.abs(np.fft.rfft(sig))
    s_out = np.abs(np.fft.rfft(y1))
    i1 = int(np.argmin(np.abs(freqs - 1800.0)))
    i2 = int(np.argmin(np.abs(freqs - 10000.0)))
    d_1k8 = 20.0 * np.log10(s_out[i1] / s_in[i1])
    d_10k = 20.0 * np.log10(s_out[i2] / s_in[i2])
    assert 1.2 <= d_1k8 <= 1.7 and abs(d_10k) < 0.25


def test_adaptive_mid_unmask_preserves_side_and_caps_mid_cut():
    rng = np.random.default_rng(11)
    n = 4 * SR
    t = np.arange(n) / SR
    mid_in = rng.standard_normal(n) * 0.08
    side_in = rng.standard_normal(n) * 0.06
    inst = np.stack([mid_in + side_in, mid_in - side_in]).astype(np.float32)

    vocal = np.zeros(n, dtype=np.float32)
    m = (t >= 1.0) & (t < 3.0)
    vocal[m] = (0.15 * np.sin(2.0 * np.pi * 1800.0 * t[m])).astype(np.float32)

    out, stats = v9_dsp.adaptive_mid_unmask(inst, vocal, SR, max_db=5.0)
    assert stats["max_db"] == pytest.approx(1.5)

    side_out = 0.5 * (out[0] - out[1])
    side_err_db = 10.0 * np.log10(
        (np.sum((side_out - side_in) ** 2) + 1e-20) / (np.sum(side_in**2) + 1e-20)
    )
    assert side_err_db < -90.0

    mid_out = 0.5 * (out[0] + out[1])
    sos = signal.butter(4, (1200.0, 2800.0), btype="bandpass", fs=SR, output="sos")
    m_in_bp = signal.sosfilt(sos, mid_in)
    m_out_bp = signal.sosfilt(sos, mid_out)
    sing_diff_db = 10.0 * np.log10(
        np.mean(m_out_bp[int(1.3 * SR) : int(2.7 * SR)] ** 2)
        / np.mean(m_in_bp[int(1.3 * SR) : int(2.7 * SR)] ** 2)
    )
    sil_diff_db = 10.0 * np.log10(
        np.mean(m_out_bp[int(0.2 * SR) : int(0.8 * SR)] ** 2)
        / np.mean(m_in_bp[int(0.2 * SR) : int(0.8 * SR)] ** 2)
    )
    assert -1.7 <= sing_diff_db <= -0.4
    assert abs(sil_diff_db) < 0.15


def test_adaptive_mid_unmask_ducks_less_in_verse_than_chorus():
    rng = np.random.default_rng(19)
    n = 6 * SR
    t = np.arange(n) / SR
    mid_in = rng.standard_normal(n) * 0.08
    side_in = rng.standard_normal(n) * 0.05
    inst = np.stack([mid_in + side_in, mid_in - side_in]).astype(np.float32)
    vocal = (0.15 * np.sin(2.0 * np.pi * 1800.0 * t)).astype(np.float32)
    chorus_env = np.zeros(n, dtype=np.float32)
    chorus_env[3 * SR :] = 1.0

    out, stats = v9_dsp.adaptive_mid_unmask(
        inst, vocal, SR, max_db=0.9, chorus_env=chorus_env, verse_scale=0.4
    )
    assert stats["verse_scale"] == pytest.approx(0.4)
    sos = signal.butter(4, (1200.0, 2800.0), btype="bandpass", fs=SR, output="sos")
    m_in = signal.sosfilt(sos, mid_in)
    m_out = signal.sosfilt(sos, 0.5 * (out[0] + out[1]))
    gr_verse = -10.0 * np.log10(
        np.mean(m_out[int(0.5 * SR) : int(2.5 * SR)] ** 2)
        / np.mean(m_in[int(0.5 * SR) : int(2.5 * SR)] ** 2)
    )
    gr_chorus = -10.0 * np.log10(
        np.mean(m_out[int(3.5 * SR) : int(5.5 * SR)] ** 2)
        / np.mean(m_in[int(3.5 * SR) : int(5.5 * SR)] ** 2)
    )
    assert gr_chorus > gr_verse + 0.25


def test_backing_space_distinguishes_sparse_ballad_from_dense_rock():
    rng = np.random.default_rng(3)
    n = 6 * SR
    t = np.arange(n) / SR

    pad = 0.05 * np.sin(2.0 * np.pi * 260.0 * t)
    ballad = np.stack([pad, pad * 0.95]).astype(np.float32)

    rock = rng.standard_normal((2, n)).astype(np.float32) * 0.03
    pulse = np.zeros(n)
    for k in range(36):
        i0 = int(k * SR / 6)
        i1 = min(n, i0 + int(0.03 * SR))
        pulse[i0:i1] = 1.0
    rock = (rock * (0.2 + 2.5 * pulse)).astype(np.float32)

    plan_b = v9_dsp.analyze_backing_space(ballad, SR, tempo_bpm=78.0)
    plan_r = v9_dsp.analyze_backing_space(rock, SR, tempo_bpm=155.0)

    assert plan_b.density_01 < plan_r.density_01
    assert plan_b.plate_decay_s > plan_r.plate_decay_s
    assert plan_b.plate_send_db > plan_r.plate_send_db
    assert plan_b.fx_duck_db < plan_r.fx_duck_db
    max_doubler = V9Profile().doubler_max_send_db + 1e-6
    assert plan_r.doubler_send_db + plan_r.doubler_chorus_extra_db <= max_doubler


def test_section_space_automation_ducks_verse_opens_chorus():
    n = 4 * SR
    wet = np.ones((2, n), dtype=np.float32) * 0.5
    chorus_env = np.zeros(n, dtype=np.float32)
    chorus_env[2 * SR :] = 1.0
    out = v9_dsp.apply_section_space_automation(wet, chorus_env, verse_attenuation_db=4.0)
    assert out[0, 3 * SR] == pytest.approx(0.5, rel=1e-5)
    assert out[0, 1 * SR] == pytest.approx(0.5 * 10.0 ** (-4.0 / 20.0), rel=1e-5)


def test_midrange_bandpass_blocks_hf_sizzle():
    t = np.arange(2 * SR) / SR
    sig = (np.sin(2.0 * np.pi * 1000.0 * t) + np.sin(2.0 * np.pi * 10000.0 * t)).astype(np.float32)
    bp = v9_dsp.midrange_bandpass(sig, SR, 240.0, 4000.0)
    freqs = np.fft.rfftfreq(len(bp), 1.0 / SR)
    spec = np.abs(np.fft.rfft(bp))
    e_1k = spec[np.argmin(np.abs(freqs - 1000.0))]
    e_10k = spec[np.argmin(np.abs(freqs - 10000.0))]
    assert 20.0 * np.log10((e_10k + 1e-12) / (e_1k + 1e-12)) < -20.0
