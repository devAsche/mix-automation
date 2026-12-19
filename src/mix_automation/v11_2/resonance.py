"""Separate fixed mic / room resonances from sung formants (v11.2 M4, NumPy reference).

A sung formant is a resonance of the vocal tract behind the articulators; unvoiced fricatives
(/s/, /sh/, /ts/) are excited in front of it, so their spectra cannot show F1-F3. A peak of the
voiced long-term spectrum that also stands out in the unvoiced-fricative long-term spectrum is
therefore fixed colouring of the microphone / room, the only kind a static notch should remove.
Voiced fricatives (/z/) are excluded: their voicing carries formants below f_cross.
The full F0-sampling source-filter decomposition of the design (R3) follows in Rust (M1).
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.auditory import activity_threshold_db, sii_core_edges_hz, to_db


def _ltas_prominence_db(freqs: np.ndarray, ltas: np.ndarray, f_query: np.ndarray, f_lo: float, f_hi: float) -> np.ndarray:
    """Prominence (dB) of the log-frequency LTAS above its rolling-median baseline at ``f_query``."""
    sel = (freqs >= f_lo) & (freqs <= f_hi)
    if np.count_nonzero(sel) < K.MIN_SCORED_SYLLABLES:
        return np.zeros(f_query.size)
    n_grid = max(int(np.ceil(np.log2(f_hi / f_lo) * K.RESONANCE_GRID_PER_OCT)) + 1, int(K.MIN_SCORED_SYLLABLES))
    grid = np.geomspace(f_lo, f_hi, n_grid)
    lvl = np.interp(grid, freqs[sel], to_db(ltas[sel]))
    k = round(K.RESONANCE_BASELINE_OCT * K.RESONANCE_GRID_PER_OCT)
    k += 1 - k % 2
    excess = lvl - signal.medfilt(lvl, kernel_size=max(k, 1))
    return np.interp(np.log2(f_query), np.log2(grid), excess)


def verify_fixed_resonances(
    vocal_mono: np.ndarray,
    sr: int,
    candidates: tuple[tuple[float, float], ...],
    *,
    f_lo: float = K.ANALYSIS_F_LO_HZ,
) -> tuple[tuple[tuple[float, float], ...], dict[str, float]]:
    """Keep only candidate (freq_hz, prominence_db) peaks that are also prominent in unvoiced fricatives.

    Returns (verified peaks as (freq_hz, fricative prominence_db) = estimate of the fixed resonance
    gain, info dict). With too few fricative frames
    nothing can be verified, so nothing is returned (never notch what cannot be shown to be fixed).
    """
    info: dict[str, float] = {"n_fricative_frames": 0.0, "n_voiced_frames": 0.0}
    if not candidates:
        return (), info
    x = np.asarray(vocal_mono, dtype=np.float32)
    n_fft = int(2 ** np.ceil(np.log2(K.RESONANCE_FFT_S * sr)))
    hop = n_fft // 2
    freqs, _t, z = signal.stft(x, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop, boundary=None, padded=False)
    power = np.abs(z) ** 2
    frame_db = to_db(np.sum(power, axis=0))
    active = frame_db > activity_threshold_db(frame_db)
    f_cross, split = sii_core_edges_hz()
    hi = freqs >= split
    fric = active & (np.sum(power[hi], axis=0) > np.sum(power[~hi], axis=0))
    voiced = active & ~fric
    low_db = to_db(np.sum(power[freqs < f_cross], axis=0))
    if np.any(active):
        fric &= low_db < activity_threshold_db(low_db[active])
    info["n_fricative_frames"] = float(np.count_nonzero(fric))
    info["n_voiced_frames"] = float(np.count_nonzero(voiced))
    if np.count_nonzero(fric) < K.SIBILANT_MIN_FRAMES or np.count_nonzero(voiced) < K.SIBILANT_MIN_FRAMES:
        return (), info
    f_q = np.asarray([c[0] for c in candidates], dtype=np.float64)
    f_hi = float(np.max(f_q)) * 2.0 ** K.RESONANCE_BASELINE_OCT
    prom_fric = _ltas_prominence_db(freqs, np.mean(power[:, fric], axis=1), f_q, f_lo, min(f_hi, float(freqs[-1])))
    kept = tuple(
        (float(f), round(float(pf), K.REPORT_DECIMALS))
        for (f, _p), pf in zip(candidates, prom_fric, strict=True)
        if pf >= K.JND_SPECTRAL_RIPPLE_DB
    )
    for (f, _p), pf in zip(candidates, prom_fric, strict=True):
        info[f"fric_prominence_db@{f:.0f}"] = round(float(pf), K.REPORT_DECIMALS)
    return kept, info
