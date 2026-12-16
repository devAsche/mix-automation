"""v9.16.0 tests: Mic-invariance de-biasing, acoustic density, climax-anchored placement & BPM."""

from __future__ import annotations

import numpy as np
from scipy import signal

from mix_automation.v9 import dsp as v9_dsp
from mix_automation.v9 import macro_polish as v9_mp
from mix_automation.v9 import perceptual_controller as v9_pc
from mix_automation.v9.config import V9Profile, load_v9_profile

SR = 48000


def _rbj_low_shelf(freq_hz: float, gain_db: float, sr: int, q: float = 0.71) -> np.ndarray:
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq_hz / sr
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * q)
    sq = 2.0 * np.sqrt(a) * alpha
    b0 = a * ((a + 1.0) - (a - 1.0) * cw + sq)
    b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cw)
    b2 = a * ((a + 1.0) - (a - 1.0) * cw - sq)
    a0 = (a + 1.0) + (a - 1.0) * cw + sq
    a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cw)
    a2 = (a + 1.0) + (a - 1.0) * cw - sq
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _apply_cfg_sos(x: np.ndarray, cfg: dict, sr: int) -> np.ndarray:
    """Apply a Persistent Q v8_correction_eq/1 config deterministically via RBJ biquads."""
    y = np.asarray(x, dtype=np.float64)
    for b in cfg.get("bands") or []:
        if not b.get("enabled", True):
            continue
        if (b.get("extra") or {}).get("dynamic"):
            continue
        btype = b.get("type", "Peaking")
        fc = float(b["frequency_hz"])
        g = float(b.get("gain_db", 0.0))
        q = float(b.get("q", 1.0))
        if btype == "Highpass":
            sos = signal.butter(3, min(fc, 0.45 * sr), btype="highpass", fs=sr, output="sos")
            y = signal.sosfilt(sos, y)
        elif btype == "Peaking" and abs(g) >= 0.05:
            y = v9_pc._apply_peaking_mono(y, fc, g, q, sr).astype(np.float64)
        elif btype == "HighShelf" and abs(g) >= 0.05:
            y = v9_pc._apply_high_shelf_mono(y, fc, g, sr, q=q).astype(np.float64)
        elif btype == "LowShelf" and abs(g) >= 0.05:
            y = signal.sosfilt(_rbj_low_shelf(fc, g, sr, q=q), y)
    return y.astype(np.float32)


def _synth_neutral_vocal(dur_s: float = 4.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(dur_s * SR)
    t = np.arange(n) / SR
    # Harmonic vocal-like spectrum: f0=220 Hz + formants around 550, 1400, 2800 Hz + light breath
    sig = (
        0.04 * np.sin(2 * np.pi * 220 * t)
        + 0.07 * np.sin(2 * np.pi * 440 * t)
        + 0.07 * np.sin(2 * np.pi * 660 * t)
        + 0.09 * np.sin(2 * np.pi * 880 * t)
        + 0.045 * np.sin(2 * np.pi * 1540 * t)
        + 0.035 * np.sin(2 * np.pi * 2860 * t)
        + 0.012 * np.sin(2 * np.pi * 6200 * t)
    )
    breath = signal.sosfilt(
        signal.butter(2, (3500.0, 11000.0), btype="bandpass", fs=SR, output="sos"),
        rng.standard_normal(n) * 0.011,
    )
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 1.5 * t)
    return ((sig + breath) * env).astype(np.float32)


def _band_ratio_db(x: np.ndarray, lo: float, hi: float) -> float:
    f, pxx = signal.welch(np.asarray(x, dtype=np.float64), fs=SR, nperseg=4096)
    e_b = float(np.trapezoid(pxx[(f >= lo) & (f < hi)], f[(f >= lo) & (f < hi)]) + 1e-18)
    e_c = float(np.trapezoid(pxx[(f >= 700) & (f < 3000)], f[(f >= 700) & (f < 3000)]) + 1e-18)
    return float(10.0 * np.log10(e_b / e_c))


def test_v9_16_stage_a_mic_invariance_three_client_mics():
    """Stage-A mic de-biasing compresses spectral error across 3 distinct client mic perturbations."""
    rng = np.random.default_rng(101)
    voc_clean = _synth_neutral_vocal(dur_s=4.0)
    # Warm/dark bass-rich backing (snow-mile Aqu3ra style: strong <550 Hz, soft >2 kHz)
    # that previously caused relative-only EQ to skip low-mid cleanup!
    n = len(voc_clean)
    raw_n = rng.standard_normal(n)
    inst_m = (
        signal.sosfilt(signal.butter(2, 550.0, btype="lowpass", fs=SR, output="sos"), raw_n * 0.16)
        + signal.sosfilt(signal.butter(2, 2400.0, btype="lowpass", fs=SR, output="sos"), raw_n * 0.03)
    ).astype(np.float32)
    inst_st = np.stack([inst_m, inst_m])

    # 3 synthetic client mic/booth perturbations
    mic_sm7b = signal.sosfilt(_rbj_low_shelf(250.0, +5.0, SR), voc_clean)
    mic_sm7b = v9_pc._apply_high_shelf_mono(mic_sm7b, 4500.0, -5.0, SR)

    mic_bright = signal.sosfilt(_rbj_low_shelf(220.0, -3.0, SR), voc_clean)
    mic_bright = v9_pc._apply_high_shelf_mono(mic_bright, 5200.0, +5.5, SR)

    mic_boxy = v9_pc._apply_peaking_mono(voc_clean, 720.0, +5.5, 1.4, SR)

    p_on = V9Profile(mic_debias_strength=1.0)
    p_off = V9Profile(mic_debias_strength=0.0)

    # 1. SM7B dark dynamic + proximity -> triggers LowShelf cut AND HighShelf lift
    cfg_sm7b = v9_dsp.backing_guided_eq_profile(mic_sm7b, inst_st, SR, profile=p_on, backing_density=0.45)
    assert cfg_sm7b["source"]["mic_low_shelf_db"] <= -1.0
    assert cfg_sm7b["source"]["mic_hi_shelf_db"] >= 0.5
    out_sm7b_on = _apply_cfg_sos(mic_sm7b, cfg_sm7b, SR)
    out_sm7b_off = _apply_cfg_sos(
        mic_sm7b, v9_dsp.backing_guided_eq_profile(mic_sm7b, inst_st, SR, profile=p_off, backing_density=0.45), SR
    )
    ref_low = _band_ratio_db(voc_clean, 115.0, 290.0)
    assert abs(_band_ratio_db(out_sm7b_on, 115.0, 290.0) - ref_low) < abs(
        _band_ratio_db(out_sm7b_off, 115.0, 290.0) - ref_low
    )

    # 2. Cheap bright condenser -> triggers negative HighShelf de-biasing
    cfg_br = v9_dsp.backing_guided_eq_profile(mic_bright, inst_st, SR, profile=p_on, backing_density=0.45)
    assert cfg_br["source"]["mic_hi_shelf_db"] <= -0.45

    # 3. Boxy closet booth -> triggers booth boxiness cut in 520-880 Hz
    cfg_bx = v9_dsp.backing_guided_eq_profile(mic_boxy, inst_st, SR, profile=p_on, backing_density=0.45)
    assert cfg_bx["source"]["mic_box_cut_db"] <= -0.5

    # Reversibility: mic_debias_strength=0.0 emits zero mic de-bias cuts/boosts
    cfg_rev = v9_dsp.backing_guided_eq_profile(mic_sm7b, inst_st, SR, profile=p_off, backing_density=0.45)
    assert cfg_rev["source"]["mic_low_shelf_db"] == 0.0
    assert cfg_rev["source"]["mic_box_cut_db"] == 0.0
    assert cfg_rev["source"]["mic_hi_shelf_db"] == 0.0


def test_v9_16_stage_b_closed_loop_air_shelf_tucks_dark_backing_sheen():
    """Closed-loop 7 kHz air shelf tucks detached vocal sheen over warm/dark backings."""
    rng = np.random.default_rng(77)
    n = 4 * SR
    t = np.arange(n) / SR
    # Bright vocal over dark warm backing (snow mile failure mode)
    bright_noise = signal.sosfilt(
        signal.butter(2, (6000.0, 12000.0), btype="bandpass", fs=SR, output="sos"),
        rng.standard_normal(n) * 0.14,
    )
    voc = (0.06 * np.sin(2 * np.pi * 320 * t) + 0.05 * np.sin(2 * np.pi * 2200 * t) + bright_noise).astype(np.float32)
    inst_m = signal.sosfilt(
        signal.butter(2, 2400.0, btype="lowpass", fs=SR, output="sos"),
        rng.standard_normal(n) * 0.12,
    ).astype(np.float32)
    inst_st = np.stack([inst_m, inst_m])

    _, cfg, diag = v9_pc.solve_closed_loop_tonal_glimpse_eq(
        voc, inst_st, SR, backing_density=0.40, max_air_shelf_db=2.5, clean_subtractive=True
    )
    assert diag["air_shelf_gain_db"] <= -0.8
    assert any(b["type"] == "HighShelf" for b in cfg["bands"])

    # Reversibility: max_air_shelf_db=0.0 disables HighShelf and restores exact v9.15 caps
    _, cfg_off, diag_off = v9_pc.solve_closed_loop_tonal_glimpse_eq(
        voc, inst_st, SR, backing_density=0.40, max_air_shelf_db=0.0, clean_subtractive=True
    )
    assert diag_off["air_shelf_gain_db"] == 0.0
    assert not any(b["type"] == "HighShelf" for b in cfg_off["bands"])


def test_v9_16_acoustic_density_separates_open_pop_from_rock_wall():
    """Acoustic density distinguishes open bouncy pop (wide + fast) from dense midrange rock wall."""
    rng = np.random.default_rng(202)
    n = 6 * SR
    t = np.arange(n) / SR
    # Open wide synth-pop: mostly bass + tonal chords, low midrange flatness, wide stereo
    bass = 0.25 * np.sin(2 * np.pi * 90 * t)
    chord_l = 0.06 * np.sin(2 * np.pi * 440 * t) + 0.04 * np.sin(2 * np.pi * 660 * t)
    chord_r = 0.06 * np.sin(2 * np.pi * 554 * t) + 0.04 * np.sin(2 * np.pi * 880 * t)
    open_pop = np.stack([bass + chord_l, bass + chord_r]).astype(np.float32)

    # Dense compressed midrange rock wall: broadband 500-4500 Hz noise-like wall
    wall = signal.sosfilt(
        signal.butter(2, (350.0, 5500.0), btype="bandpass", fs=SR, output="sos"),
        rng.standard_normal(n),
    )
    wall = np.tanh(wall * 3.0) * 0.25
    rock_wall = np.stack([wall, wall * 0.85]).astype(np.float32)

    p_ac = V9Profile(acoustic_density_mode=1.0)
    sp_pop = v9_dsp.analyze_backing_space(open_pop, SR, tempo_bpm=143.0, profile=p_ac, backing_tightness_01=0.60)
    sp_rock = v9_dsp.analyze_backing_space(rock_wall, SR, tempo_bpm=143.0, profile=p_ac, backing_tightness_01=0.82)
    assert sp_pop.density_01 < sp_rock.density_01 - 0.15
    assert sp_pop.archetype != "dry_tight"


def test_v9_16_climax_anchored_balance_ignores_solo_piano_dropout():
    """Main-arrangement mask excludes -16 dB solo-piano dropout frames so choruses aren't buried."""
    n = 6 * SR
    t = np.arange(n) / SR
    voc = (0.10 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    # First 3s: -16 dB quiet solo piano; last 3s: full band
    inst = np.zeros((2, n), dtype=np.float32)
    inst[:, : 3 * SR] = 0.015 * np.sin(2 * np.pi * 330 * t[: 3 * SR])
    inst[:, 3 * SR :] = 0.15 * np.sin(2 * np.pi * 330 * t[3 * SR :])

    from mix_automation.v8 import dsp as v8_dsp

    fmask = v8_dsp.active_mask(voc, SR)
    anc = v9_dsp.main_arrangement_frame_mask(fmask, inst, SR, dropout_below_p75_db=8.0)
    # Must drop the first half (solo piano) and anchor on the loud second half
    half = len(anc) // 2
    assert int(np.count_nonzero(anc[: half - 4])) == 0
    assert int(np.count_nonzero(anc[half + 4 :])) > 20

    # Ballad K-LUFS target re-centered cleanly above +0.45 LU in acoustic_mode
    assert v9_mp.clean_post_chain_target_kvi_lu(0.30, acoustic_mode=True) >= 0.45
    assert v9_mp.clean_post_chain_target_kvi_lu(0.30, acoustic_mode=False) == -0.20


def test_v9_16_reversibility_to_v9_15():
    """Every v9.16.0 feature can be cleanly disabled via V9Profile overrides to restore v9.15.0."""
    p15 = load_v9_profile(
        overrides={
            "mic_debias_strength": 0.0,
            "cl_air_shelf_max_db": 0.0,
            "acoustic_density_mode": 0.0,
            "climax_anchored_balance": 0.0,
        }
    )
    assert p15.mic_debias_strength == 0.0
    assert p15.cl_air_shelf_max_db == 0.0
    assert p15.acoustic_density_mode == 0.0
    assert p15.climax_anchored_balance == 0.0
