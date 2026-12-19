"""Auditory front-end shared by the v11.2 percept meters (NumPy reference implementation).

- ERB-number band bank pooled from a short STFT (excitation-pattern approximation).
- SII band-importance density mapped onto that bank.
- Dau et al. (1996) envelope stage + adaptation loops on an ERB filterbank (numba).

Rust ``mixcore`` (M1) must reproduce these functions; keep them free of hidden constants.
"""

from __future__ import annotations

from dataclasses import dataclass

import numba
import numpy as np
from scipy import signal

from mix_automation.v11_2 import constants as K


def erb_number(f_hz: np.ndarray | float) -> np.ndarray:
    f = np.asarray(f_hz, dtype=np.float64)
    return K.ERB_RATE_SCALE * np.log10(K.ERB_FREQ_COEF_PER_KHZ * f / K.HZ_PER_KHZ + 1.0)


def erb_number_to_hz(e: np.ndarray | float) -> np.ndarray:
    ev = np.asarray(e, dtype=np.float64)
    return (10.0 ** (ev / K.ERB_RATE_SCALE) - 1.0) * K.HZ_PER_KHZ / K.ERB_FREQ_COEF_PER_KHZ


def erb_bandwidth_hz(f_hz: np.ndarray | float) -> np.ndarray:
    f = np.asarray(f_hz, dtype=np.float64)
    return K.ERB_BW_AT_ZERO_HZ * (K.ERB_FREQ_COEF_PER_KHZ * f / K.HZ_PER_KHZ + 1.0)


def stft_geometry(sr: int) -> tuple[int, int]:
    """(n_fft, hop) in samples for the ledger STFT window / hop at ``sr``."""
    n_fft = int(2 ** np.ceil(np.log2(K.STFT_WIN_S * sr)))
    hop = max(1, round(K.STFT_HOP_S * sr))
    return n_fft, hop


def stft_power(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (freqs_hz, frame_times_s, power[n_bins, n_frames]) of a mono signal.

    Frame ``j`` covers samples ``[j*hop, j*hop + n_fft)``; its time stamp is the frame centre.
    """
    n_fft, hop = stft_geometry(sr)
    xm = np.asarray(x, dtype=np.float64)
    if xm.size < n_fft:
        xm = np.pad(xm, (0, n_fft - xm.size))
    freqs, _t, z = signal.stft(
        xm, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop, boundary=None, padded=False
    )
    n_frames = z.shape[1]
    times = (np.arange(n_frames) * hop + n_fft / 2.0) / float(sr)
    return freqs, times, (np.abs(z) ** 2).astype(np.float64)


@dataclass(frozen=True)
class ErbBank:
    """Contiguous ERB-spaced bands pooled from STFT bins (power-preserving rectangular pooling)."""

    lo_hz: np.ndarray
    hi_hz: np.ndarray
    center_hz: np.ndarray
    pool: np.ndarray        # [n_bands, n_bins] 0/1 pooling matrix
    importance: np.ndarray  # SII importance per band (sums to 1 over the SII range)

    @property
    def n_bands(self) -> int:
        return int(self.center_hz.size)

    def select(self, f_lo: float, f_hi: float) -> np.ndarray:
        """Boolean band mask: band centre inside [f_lo, f_hi)."""
        return (self.center_hz >= f_lo) & (self.center_hz < f_hi)


def sii_third_oct_edges() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fc = np.asarray(K.SII_THIRD_OCT_CENTERS_HZ, dtype=np.float64)
    imp = np.asarray(K.SII_THIRD_OCT_IMPORTANCE, dtype=np.float64)
    lo = fc * 2.0 ** (-K.THIRD_OCT_HALF_WIDTH_OCT)
    hi = fc * 2.0 ** K.THIRD_OCT_HALF_WIDTH_OCT
    return lo, hi, imp


def sii_core_edges_hz() -> tuple[float, float]:
    """Edges of the intelligibility core: contiguous 1/3-oct bands with importance >= fraction * max."""
    lo, hi, imp = sii_third_oct_edges()
    sel = np.flatnonzero(imp >= K.SII_CORE_FRACTION * float(np.max(imp)))
    return float(lo[sel[0]]), float(hi[sel[-1]])


def _band_importance(lo_hz: np.ndarray, hi_hz: np.ndarray) -> np.ndarray:
    """Distribute 1/3-oct SII importance onto arbitrary bands by log-frequency overlap."""
    t_lo, t_hi, imp = sii_third_oct_edges()
    width_oct = np.log2(t_hi / t_lo)
    out = np.zeros(lo_hz.size, dtype=np.float64)
    for k in range(imp.size):
        ov_lo = np.maximum(lo_hz, t_lo[k])
        ov_hi = np.minimum(hi_hz, t_hi[k])
        ov = np.where(ov_hi > ov_lo, np.log2(np.maximum(ov_hi, K.EPS_POWER) / np.maximum(ov_lo, K.EPS_POWER)), 0.0)
        out += imp[k] * ov / width_oct[k]
    total = float(np.sum(out))
    return out / total if total > 0.0 else out


def build_erb_bank(freqs_hz: np.ndarray, sr: int) -> ErbBank:
    """ERB_STEP-spaced bands between ANALYSIS_F_LO_HZ and min(ANALYSIS_F_HI_HZ, Nyquist).

    Bands that would receive no STFT bin are merged into their upper neighbour so every band
    pools at least one bin.
    """
    f_hi = min(K.ANALYSIS_F_HI_HZ, float(freqs_hz[-1]))
    e_lo = float(erb_number(K.ANALYSIS_F_LO_HZ))
    e_hi = float(erb_number(f_hi))
    n_raw = max(1, int(np.floor((e_hi - e_lo) / K.ERB_STEP)))
    edges = erb_number_to_hz(np.linspace(e_lo, e_lo + n_raw * K.ERB_STEP, n_raw + 1))
    merged: list[float] = [float(edges[0])]
    for e in edges[1:]:
        has_bin = np.any((freqs_hz >= merged[-1]) & (freqs_hz < e))
        if has_bin:
            merged.append(float(e))
    if len(merged) < 2:
        merged = [float(edges[0]), float(edges[-1])]
    lo = np.asarray(merged[:-1])
    hi = np.asarray(merged[1:])
    pool = ((freqs_hz[None, :] >= lo[:, None]) & (freqs_hz[None, :] < hi[:, None])).astype(np.float64)
    center = np.sqrt(lo * hi)
    return ErbBank(lo_hz=lo, hi_hz=hi, center_hz=center, pool=pool, importance=_band_importance(lo, hi))


def band_excitation(power: np.ndarray, bank: ErbBank) -> np.ndarray:
    """Pooled band power [n_bands, n_frames]."""
    return bank.pool @ power


def to_db(p: np.ndarray | float) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(np.asarray(p, dtype=np.float64), K.EPS_POWER))


def activity_threshold_db(level_db: np.ndarray) -> float:
    """Exact Otsu split of frame levels (dB) into a quiet class and a singing class.

    Frames at the digital-silence floor are excluded so they cannot pull the split down.
    """
    v = np.asarray(level_db, dtype=np.float64).ravel()
    floor_db = float(to_db(0.0))
    v = np.sort(v[np.isfinite(v) & (v > floor_db)])
    if v.size < 2:
        return floor_db
    n = v.size
    csum = np.cumsum(v)
    k = np.arange(1, n)
    w0 = k / float(n)
    w1 = 1.0 - w0
    mu0 = csum[:-1] / k
    mu1 = (csum[-1] - csum[:-1]) / (n - k)
    between = w0 * w1 * (mu0 - mu1) ** 2
    best = int(np.argmax(between))
    return float(0.5 * (v[best] + v[best + 1]))


# ---------------------------------------------------------------------------------------------
# Dau et al. (1996) envelope + adaptation loops
# ---------------------------------------------------------------------------------------------
@numba.njit(cache=True)
def _adaptation_loops(env: np.ndarray, coefs: np.ndarray, floor: float) -> np.ndarray:  # pragma: no cover - numba
    n_ch, n_t = env.shape
    n_loop = coefs.size
    out = np.empty_like(env)
    for c in range(n_ch):
        state = np.empty(n_loop)
        lim = np.empty(n_loop)
        val = floor
        for k in range(n_loop):
            val = np.sqrt(val)
            lim[k] = val
            state[k] = val
        for t in range(n_t):
            y = env[c, t]
            y = max(y, floor)
            for k in range(n_loop):
                y = y / state[k]
                s = coefs[k] * state[k] + (1.0 - coefs[k]) * y
                state[k] = max(lim[k], s)
            out[c, t] = y
    return out


def adapted_envelopes(
    x: np.ndarray,
    sr: int,
    center_hz: np.ndarray,
    *,
    ref_level: float,
) -> tuple[np.ndarray, float]:
    """Per-band adapted envelopes [n_bands, n_t] and their sample rate.

    ERB-wide 2nd-order Butterworth band-pass (4th-order response) per centre frequency ->
    half-wave rectification -> hair-cell low-pass -> decimation -> divide by ``ref_level``
    (the signal's own nucleus envelope level, so processed and raw takes are compared at the
    same operating point) -> five adaptation loops.
    """
    xm = np.asarray(x, dtype=np.float64)
    dec = max(1, int(np.floor(sr / K.ADAPT_ENV_RATE_HZ)))
    fs_env = sr / float(dec)
    sos_lp = signal.butter(2, K.HAIRCELL_LPF_HZ, btype="low", fs=sr, output="sos")
    nyq_open = float(np.nextafter(0.5 * sr, 0.0))
    rows: list[np.ndarray] = []
    for fc in center_hz:
        bw = float(erb_bandwidth_hz(fc))
        lo = float(fc) - 0.5 * bw
        hi = min(float(fc) + 0.5 * bw, nyq_open)
        if hi <= lo or lo <= 0.0:
            rows.append(np.zeros(xm.size // dec + 1))
            continue
        sos = signal.butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
        env = signal.sosfilt(sos_lp, np.maximum(signal.sosfilt(sos, xm), 0.0))
        rows.append(env[::dec])
    n_t = min(r.size for r in rows)
    env_mat = np.stack([r[:n_t] for r in rows], axis=0) / max(float(ref_level), K.EPS_POWER)
    coefs = np.exp(-1.0 / (np.asarray(K.ADAPT_LOOP_TAUS_S, dtype=np.float64) * fs_env))
    floor = 10.0 ** (-K.ADAPT_DYNAMIC_RANGE_DB / 20.0)
    return _adaptation_loops(env_mat, coefs, floor), fs_env
