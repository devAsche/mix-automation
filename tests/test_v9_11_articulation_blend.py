"""Unit tests for v9.11.0 tucked blend, crisp articulation (粒立ち), & Katsuairon2 support."""

from __future__ import annotations

import numpy as np
from scipy import signal

from mix_automation.v9 import dsp as v9_dsp
from mix_automation.v9.config import V9Profile, adapt_profile_for_backing_density

SR = 44100


def test_v9_11_disables_clipper_opens_attacks_and_tucks_placement():
    base = V9Profile()
    bal = adapt_profile_for_backing_density(base, 0.322)
    assert base.vocal_bus_clip_gr_db == 0.0
    assert bal.vocal_bus_clip_gr_db == 0.0
    assert base.rcomp1_attack_ms >= 12.0
    assert bal.rcomp1_attack_ms >= 18.0
    assert base.la2a_gr_chorus_db <= 3.2
    assert bal.la2a_gr_chorus_db <= 2.2
    assert base.vocal_target_offset_lu <= 0.90


def test_v9_11_paz_tilt_clears_kokoronashi_bloat_strongly_without_cutting_eva():
    rng = np.random.default_rng(515)
    t = np.arange(6 * SR) / SR
    chesty = (
        0.16 * np.sin(2.0 * np.pi * 290.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 460.0 * t)
        + 0.04 * np.sin(2.0 * np.pi * 2400.0 * t)
        + 0.004 * rng.standard_normal(len(t))
    ).astype(np.float32)
    sos_hi = signal.butter(2, 1600.0, btype="highpass", fs=SR, output="sos")
    bright_inst = signal.sosfilt(sos_hi, rng.standard_normal((2, len(t))) * 0.06).astype(np.float32)

    cfg = v9_dsp.backing_guided_eq_profile(
        chesty, bright_inst, SR, section_tag="chorus", backing_density=0.322
    )
    assert cfg["source"]["lowmid_tilt_cut_db"] <= -2.2
    assert cfg["source"]["body_restore_db"] == 0.0


def test_v9_11_intelligibility_pocket_preserves_backing_lowmids_and_side():
    rng = np.random.default_rng(808)
    n = 4 * SR
    t = np.arange(n) / SR
    mid_in = (
        0.08 * np.sin(2.0 * np.pi * 350.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 2200.0 * t)
        + 0.02 * rng.standard_normal(n)
    )
    side_in = 0.05 * rng.standard_normal(n)
    inst = np.stack([mid_in + side_in, mid_in - side_in]).astype(np.float32)
    voc = (
        0.15 * np.sin(2.0 * np.pi * 350.0 * t) + 0.15 * np.sin(2.0 * np.pi * 2200.0 * t)
    ).astype(np.float32)

    out = v9_dsp.formant_mid_intelligibility_pocket(inst, voc, SR, max_db=2.0, lo_hz=900.0)
    side_out = 0.5 * (out[0] - out[1])
    side_err_db = 10.0 * np.log10(
        (np.sum((side_out - side_in) ** 2) + 1e-20) / (np.sum(side_in**2) + 1e-20)
    )
    assert side_err_db < -90.0

    mid_out = 0.5 * (out[0] + out[1])
    sos_lo = signal.butter(4, (250.0, 500.0), btype="bandpass", fs=SR, output="sos")
    sos_hi = signal.butter(4, (1600.0, 2800.0), btype="bandpass", fs=SR, output="sos")
    lo_diff = 10.0 * np.log10(
        np.mean(signal.sosfilt(sos_lo, mid_out)[SR : 3 * SR] ** 2)
        / np.mean(signal.sosfilt(sos_lo, mid_in)[SR : 3 * SR] ** 2)
    )
    hi_diff = 10.0 * np.log10(
        np.mean(signal.sosfilt(sos_hi, mid_out)[SR : 3 * SR] ** 2)
        / np.mean(signal.sosfilt(sos_hi, mid_in)[SR : 3 * SR] ** 2)
    )
    assert abs(lo_diff) < 0.25
    assert hi_diff < -0.7
