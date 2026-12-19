"""v11.2 percept meters on synthetic sung syllables: direction, invariance, E-layer sensitivity."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal

from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.auditory import sii_core_edges_hz
from mix_automation.v11_2.perceptual import cvar_low, measure_perceptual
from mix_automation.v11_2.syllables import activity_threshold_db, segment_syllables

SR = 44100


def _syllable_track(seed: int = 0, dur_s: float = 8.0) -> tuple[np.ndarray, np.ndarray]:
    """Harmonic 'sung syllables' (220 Hz, falling formant tilt) with short noise attacks.

    Returns (vocal, attack_mask) where attack_mask marks the first 15 ms of every syllable.
    Every 4th syllable is 8 dB weaker (the 'buried words').
    """
    rng = np.random.default_rng(seed)
    n = int(SR * dur_s)
    t = np.arange(n) / SR
    voice = np.zeros(n)
    attack = np.zeros(n, dtype=bool)
    period = 0.26
    on_len = 0.19
    k = 0
    start = 0.3
    while start + on_len < dur_s - 0.2:
        i0, i1 = int(start * SR), int((start + on_len) * SR)
        tt = t[i0:i1] - start
        f0 = 220.0 * (1.0 + 0.03 * np.sin(2 * np.pi * 5.0 * tt))
        ph = 2 * np.pi * np.cumsum(f0) / SR
        tone = sum((1.0 / h**1.2) * np.sin(h * ph) for h in range(1, 30) if h * 220.0 < 12000.0)
        env = np.minimum(1.0, tt / 0.008) * np.minimum(1.0, (on_len - tt) / 0.03)
        gain = 10 ** (-8.0 / 20.0) if k % 4 == 3 else 1.0
        burst = np.zeros_like(tt)
        nb = int(0.015 * SR)
        burst[:nb] = rng.standard_normal(nb) * 0.25
        sos = signal.butter(2, [3000.0, 9000.0], btype="bandpass", fs=SR, output="sos")
        voice[i0:i1] += gain * 0.1 * (tone * env + signal.sosfilt(sos, burst))
        attack[i0 : i0 + nb] = True
        k += 1
        start += period
    voice += 1e-5 * rng.standard_normal(n)
    return voice, attack


def _backing(seed: int = 1, dur_s: float = 8.0, level: float = 0.03) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((2, int(SR * dur_s)))
    b, a = signal.butter(1, 800.0, btype="low", fs=SR)  # pink-ish: warm backing
    return level * (signal.lfilter(b, a, noise, axis=1) * 4.0 + 0.3 * noise)


@pytest.fixture(scope="module")
def track() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v, att = _syllable_track()
    return v, att, _backing()


def test_sii_core_edges_cover_intelligibility_core() -> None:
    lo, hi = sii_core_edges_hz()
    assert 850.0 < lo < 950.0
    assert 3300.0 < hi < 3700.0


def test_otsu_activity_threshold_splits_bimodal_levels() -> None:
    rng = np.random.default_rng(3)
    lv = np.concatenate([rng.normal(-70.0, 2.0, 400), rng.normal(-25.0, 4.0, 600)])
    thr = activity_threshold_db(lv)
    assert -60.0 < thr < -35.0


def test_cvar_low_is_lower_tail_mean() -> None:
    vals = np.arange(20, dtype=float)
    assert cvar_low(vals, 0.15) == pytest.approx(1.0)


def test_segmentation_finds_most_syllables(track) -> None:
    v, _att, _b = track
    sm = segment_syllables(v, SR)
    assert 20 <= len(sm.syllables) <= 30
    for s in sm.syllables:
        assert s.onset_s <= s.nucleus_start_s <= s.nucleus_end_s <= s.end_s + 1e-9


def test_louder_vocal_is_more_audible(track) -> None:
    v, _att, b = track
    sm = segment_syllables(v, SR)
    m0 = measure_perceptual(v, b, SR, raw_vocal=v, syl_map=sm, with_adaptation=False)
    m3 = measure_perceptual(v * 10 ** (3.0 / 20.0), b, SR, raw_vocal=v, syl_map=sm, with_adaptation=False)
    assert m3.a_median_db > m0.a_median_db + 1.5
    assert m3.a_cvar_db > m0.a_cvar_db
    assert m3.g_mean > m0.g_mean
    assert m3.pl_median_db > m0.pl_median_db
    # Pure gain leaves every chain-relative metric unchanged
    assert abs(m3.o_bb_db) < 0.05
    assert abs(m3.h_delta_db) < 0.05
    assert abs(m3.t_delta_erb) < 0.01
    assert abs(m3.n_db) < 0.05


def test_onset_emphasis_raises_o(track) -> None:
    v, att, b = track
    proc = v.copy()
    proc[att] *= 10 ** (6.0 / 20.0)
    sm = segment_syllables(v, SR)
    m = measure_perceptual(proc, b, SR, raw_vocal=v, syl_map=sm, with_adaptation=True)
    assert m.o_bb_db > 1.0
    assert m.o_adapt_mu > 0.0


def test_weak_syllables_drive_the_cvar(track) -> None:
    v, _att, b = track
    sm = segment_syllables(v, SR)
    m = measure_perceptual(v, b, SR, raw_vocal=v, syl_map=sm, with_adaptation=False)
    assert m.a_spread_db > 3.0  # every 4th syllable is 8 dB weaker


@pytest.mark.parametrize(
    "name",
    ["STFT_WIN_S", "STFT_HOP_S", "PLATEAU_DROP_DB", "ONSET_MIN_S", "CVAR_ALPHA", "ERB_STEP"],
)
def test_e_layer_sensitivity_of_differences(track, monkeypatch, name: str) -> None:
    """E constants: +/-50 % must not move the *difference* between two renders by >= 1 JND."""
    v, _att, b = track
    sos = signal.butter(2, 3000.0, btype="high", fs=SR, output="sos")
    brighter = v + (10 ** (2.0 / 20.0) - 1.0) * signal.sosfilt(sos, v)  # +2 dB HF shelf-ish

    def deltas() -> dict[str, float]:
        sm = segment_syllables(v, SR)
        ma = measure_perceptual(v, b, SR, raw_vocal=v, syl_map=sm, with_adaptation=False)
        mb = measure_perceptual(brighter, b, SR, raw_vocal=v, syl_map=sm, with_adaptation=False)
        return {k: getattr(mb, k) - getattr(ma, k) for k in ("a_median_db", "a_cvar_db", "c_median_db", "pl_median_db")}

    nominal = deltas()
    base = getattr(K, name)
    for factor in (0.5, 1.5):
        monkeypatch.setattr(K, name, type(base)(base * factor))
        pert = deltas()
        for key, val in nominal.items():
            assert abs(pert[key] - val) < K.JND_LEVEL_DB, (name, factor, key, val, pert[key])
    monkeypatch.setattr(K, name, base)


def test_k_tracks_consonant_attack_hf(track) -> None:
    v, att, b = track
    sm = segment_syllables(v, SR)
    sos = signal.butter(2, 3000.0, btype="high", fs=SR, output="sos")
    dull = v.copy()
    dull[att] -= (1.0 - 10 ** (-6.0 / 20.0)) * signal.sosfilt(sos, v)[att]
    same = measure_perceptual(v, b, SR, raw_vocal=v, syl_map=sm, with_adaptation=False)
    m = measure_perceptual(dull, b, SR, raw_vocal=v, syl_map=sm, with_adaptation=False)
    assert abs(same.k_att_hf_db) < 0.05
    assert m.k_att_hf_db < -K.JND_LEVEL_DB
