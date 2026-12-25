"""Bidirectional vocal/backing acoustic diagnosis, diffuse-field space analyzer, and distance meter."""

from __future__ import annotations

import contextlib

import numpy as np
from scipy import signal

from mix_automation.v8 import dsp as v8_dsp
from mix_automation.v11.models import (
    BackingDiagnosis,
    DistanceCueWeights,
    DistanceTelemetry,
    SongDiagnosis,
    VocalDiagnosis,
)
from mix_automation.v11_2.derive import hpf_cutoff_jnd
from mix_automation.v11_2.resonance import verify_fixed_resonances

# 6-band vocal physiological spectrum (relative to core_mid 750-2000 Hz = 0 dB).
# Grounded in singing/speech LTASS (Byrne et al. / Sundberg singing formant corridor)
# so dark/muffled mics show negative presence_db and bright/harsh mics show positive harsh_db.
VOCAL_BANDS: tuple[tuple[str, float, float], ...] = (
    ("sub_rumble", 35.0, 110.0),
    ("chest_prox", 110.0, 280.0),
    ("box_lowmid", 280.0, 750.0),
    ("core_mid", 750.0, 2000.0),
    ("presence", 2000.0, 4500.0),
    ("sibilance_harsh", 4500.0, 9000.0),
    ("air", 9000.0, 15000.0),
)

# Neutral vowel-frame singing LTASS reference relative to core_mid (dB).
# Empirically grounded in unprocessed dry singing vocal takes across voices/mics
# (zero YouTube 2mix / zero BS-RoFormer separation contamination).
VOCAL_LTASS_REF_DB: dict[str, float] = {
    "sub_rumble": -31.0,
    "chest_prox": -5.0,
    "box_lowmid": -1.2,
    "core_mid": 0.0,
    "presence": -10.8,
    "sibilance_harsh": -24.5,
    "air": -27.5,
}

# Backing ERB-like macro bands (relative to 750-2000 Hz = 0 dB)
BACKING_BANDS: tuple[tuple[str, float, float], ...] = (
    ("sub", 35.0, 110.0),
    ("low", 110.0, 280.0),
    ("low_mid", 280.0, 750.0),
    ("core_mid", 750.0, 2000.0),
    ("presence", 2000.0, 4500.0),
    ("brilliance", 4500.0, 9000.0),
    ("air", 9000.0, 15000.0),
)


def _to_mono(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        return arr
    if arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
        return np.mean(arr, axis=0)
    return np.mean(arr, axis=1)


def _to_stereo_2xn(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0)
    if arr.shape[0] == 2:
        return arr
    if arr.shape[1] == 2:
        return arr.T
    m = _to_mono(arr)
    return np.stack([m, m], axis=0)


def _noise_floor_gate_db(frame_db: np.ndarray, *, rel_drop_db: float = 22.0, floor_margin_db: float = 6.0) -> float:
    """Compute active-singing dB threshold that rejects stationary room hiss without cutting quiet verses."""
    if frame_db.size == 0:
        return -60.0
    p995 = float(np.percentile(frame_db, 99.5))
    lo_cut = float(np.percentile(frame_db, 20.0))
    lo_frames = frame_db[frame_db <= lo_cut]
    # Stationary room hiss / silence has very low variance in its bottom 20% AND sits below -46 dBFS;
    # a continuously sung quiet verse sits louder or carries syllable modulation.
    if lo_frames.size >= 4 and float(np.std(lo_frames)) < 2.0:
        floor_med = float(np.median(lo_frames))
        if floor_med < -46.0:
            return max(p995 - rel_drop_db, min(floor_med + floor_margin_db, p995 - 4.0))
    return p995 - rel_drop_db


def _frame_rms_db(mono: np.ndarray, sr: int, win_ms: float = 100.0, hop_ms: float = 25.0) -> np.ndarray:
    win = max(16, round(sr * win_ms / 1000.0))
    hop = max(8, round(sr * hop_ms / 1000.0))
    if mono.size < win:
        val = float(np.sqrt(np.mean(mono**2) + 1e-12))
        return np.asarray([20.0 * np.log10(val)], dtype=np.float64)
    sq = mono * mono
    csum = np.concatenate([[0.0], np.cumsum(sq)])
    starts = np.arange(0, mono.size - win + 1, hop)
    means = (csum[starts + win] - csum[starts]) / float(win)
    return 10.0 * np.log10(np.maximum(means, 1e-12))


def _stft_power_frames(
    mono: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    freqs, _times, zxx = signal.stft(
        mono,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        boundary=None,
        padded=False,
    )
    power = (np.abs(zxx) ** 2).astype(np.float64)
    return freqs, power


def _band_powers(freqs: np.ndarray, power_ft: np.ndarray, bands: tuple[tuple[str, float, float], ...]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name, f_lo, f_hi in bands:
        sel = (freqs >= f_lo) & (freqs < f_hi)
        if not np.any(sel):
            out[name] = np.full(power_ft.shape[1], 1e-12, dtype=np.float64)
        else:
            out[name] = np.maximum(np.sum(power_ft[sel, :], axis=0), 1e-12)
    return out


def _detect_narrowband_resonances(
    freqs: np.ndarray,
    mean_power_f: np.ndarray,
    *,
    f_min: float = 180.0,
    f_max: float = 4500.0,
    max_peaks: int = 4,
) -> tuple[float, tuple[tuple[float, float], ...]]:
    """Detect narrowband resonant peaks using 1/6-octave log-frequency prominence above local median."""
    sel = (freqs >= f_min) & (freqs <= f_max)
    if np.count_nonzero(sel) < 16:
        return 0.0, ()
    f_sub = freqs[sel]
    p_db = 10.0 * np.log10(np.maximum(mean_power_f[sel], 1e-12))
    # Resample onto uniform 1/12-octave log grid so median window has constant Q
    n_bins = round(np.log2(f_max / f_min) * 12.0) + 1
    log_f = np.geomspace(f_min, f_max, max(24, n_bins))
    interp_db = np.interp(log_f, f_sub, p_db)
    # 7-bin (~0.58 oct) rolling median baseline
    baseline = signal.medfilt(interp_db, kernel_size=7)
    excess = interp_db - baseline
    peaks, props = signal.find_peaks(excess, height=2.2, distance=3, prominence=1.8)
    if peaks.size == 0:
        return float(max(0.0, np.max(excess))), ()
    order = np.argsort(props["peak_heights"])[::-1][:max_peaks]
    found = tuple((round(float(log_f[peaks[i]]), 1), round(float(props["peak_heights"][i]), 2)) for i in order)
    return round(float(np.max(props["peak_heights"])), 2), found


def _vocal_active_frames(frame_db: np.ndarray) -> np.ndarray:
    """Active-singing STFT frame mask shared by diagnose_vocal and detect_vocal_onsets."""
    act_thr = _noise_floor_gate_db(frame_db, rel_drop_db=22.0, floor_margin_db=6.0)
    active = frame_db > act_thr
    if int(np.count_nonzero(active)) < 8:
        active = frame_db > (act_thr - 8.0)
    if int(np.count_nonzero(active)) < 4:
        active = np.ones_like(frame_db, dtype=bool)
    return active


def _onset_frames_from_bands(bp: dict[str, np.ndarray], active: np.ndarray, hop: int, sr: int) -> np.ndarray:
    """Syllable onset STFT frame indices: peaks of the positive log-difference of the 280-4500 Hz envelope."""
    env_mid = np.sqrt(bp["box_lowmid"] + bp["core_mid"] + bp["presence"])
    env_smooth = signal.medfilt(env_mid, kernel_size=3) if env_mid.size >= 3 else env_mid
    env_diff = np.maximum(np.diff(np.log1p(env_smooth * 1e4), prepend=0.0), 0.0)
    env_diff = env_diff * active.astype(np.float64)
    hop_s = hop / float(sr)
    min_dist = max(1, round(0.11 / hop_s))  # >= 110ms between syllables
    thr_on = float(np.percentile(env_diff[active], 72)) if np.any(active) else 0.0
    onsets, _ = signal.find_peaks(env_diff, height=max(thr_on, 1e-5), distance=min_dist)
    return onsets


def _onset_frame_times_s(onset_frames: np.ndarray, hop: int, n_fft: int, sr: int) -> np.ndarray:
    """Coarse onset time: midpoint between the centres of the differenced STFT frames (i-1, i)."""
    return (np.asarray(onset_frames, dtype=np.float64) * hop - 0.5 * hop + 0.5 * n_fft) / float(sr)


def _refine_onset_times(
    mono: np.ndarray,
    sr: int,
    coarse_s: np.ndarray,
    *,
    search_ms: float = 40.0,
    env_win_ms: float = 4.0,
    env_hop_ms: float = 1.0,
) -> np.ndarray:
    """Refine coarse STFT-frame onsets to ~1 ms using the steepest rise of a short log envelope.

    The log envelope is floored at -30 dB below the local search-window maximum so that
    pre-onset silence / hiss blips cannot win; the result is scale-invariant.
    """
    x = _to_mono(mono)
    coarse = np.asarray(coarse_s, dtype=np.float64).ravel()
    if coarse.size == 0 or x.size < 64:
        return coarse
    win = max(4, round(sr * env_win_ms / 1000.0))
    hop = max(1, round(sr * env_hop_ms / 1000.0))
    if x.size < win + hop:
        return coarse
    sq = x * x
    csum = np.concatenate([[0.0], np.cumsum(sq)])
    starts = np.arange(0, x.size - win + 1, hop)
    env = (csum[starts + win] - csum[starts]) / float(win)
    env_t = (starts + 0.5 * win) / float(sr)
    half = search_ms / 1000.0
    out = coarse.copy()
    for i, t0 in enumerate(coarse):
        lo = int(np.searchsorted(env_t, t0 - half))
        hi = int(np.searchsorted(env_t, t0 + half))
        if hi - lo < 4:
            continue
        seg = env[lo:hi]
        peak = float(np.max(seg))
        if peak <= 0.0:
            continue
        log_env = np.log10(seg + peak * 1e-3)
        rise = np.diff(log_env)
        k = int(np.argmax(rise))
        if rise[k] <= 0.0:
            continue
        # Rise between env frames k and k+1 = new samples entering at the trailing edge of frame k+1
        out[i] = float(starts[lo + k + 1] + win - 0.5 * hop) / float(sr)
    return out


def detect_vocal_onsets(mono: np.ndarray, sr: int, *, refine: bool = True) -> np.ndarray:
    """Return vocal syllable onset times (seconds) using the same detector as diagnose_vocal.

    The peak picking is identical to the one behind ``syllable_rate_hz``; ``refine`` only
    sharpens each detected time to ~1 ms (it never adds or drops onsets).
    """
    x = _to_mono(mono)
    n_fft = 2048
    hop = 512
    if x.size < 2 * n_fft:
        return np.zeros(0, dtype=np.float64)
    freqs, power = _stft_power_frames(x, sr, n_fft=n_fft, hop=hop)
    frame_db = 10.0 * np.log10(np.maximum(np.sum(power, axis=0), 1e-12))
    active = _vocal_active_frames(frame_db)
    bp = _band_powers(freqs, power, VOCAL_BANDS)
    onsets = _onset_frames_from_bands(bp, active, hop, sr)
    times = _onset_frame_times_s(onsets, hop, n_fft, sr)
    if refine:
        times = _refine_onset_times(x, sr, times)
    return times


def align_signal_lag(
    ref_mono: np.ndarray,
    target_mono: np.ndarray,
    sr: int,
    *,
    max_lag_ms: float = 45.0,
    seg_s: float = 12.0,
) -> int:
    """Samples by which ``target_mono`` lags ``ref_mono`` (positive = target is late).

    Deterministic FFT cross-correlation restricted to +/- ``max_lag_ms`` on the most energetic
    ``seg_s`` window of the reference (keeps full songs fast). Polarity-agnostic (|corr| peak).
    """
    r = _to_mono(ref_mono)
    g = _to_mono(target_mono)
    n = min(r.size, g.size)
    if n < 64:
        return 0
    max_lag = max(1, round(max_lag_ms * sr / 1000.0))
    seg_n = min(n, max(64, round(seg_s * sr)))
    start = 0
    if seg_n < n:
        csum = np.concatenate([[0.0], np.cumsum(r[:n] * r[:n])])
        step = max(1, sr // 2)
        starts = np.arange(0, n - seg_n + 1, step)
        start = int(starts[int(np.argmax(csum[starts + seg_n] - csum[starts]))])
    a = r[start : start + seg_n] - float(np.mean(r[start : start + seg_n]))
    b = g[start : start + seg_n] - float(np.mean(g[start : start + seg_n]))
    if float(np.dot(a, a)) <= 0.0 or float(np.dot(b, b)) <= 0.0:
        return 0
    corr = signal.correlate(b, a, mode="full", method="fft")
    lags = signal.correlation_lags(b.size, a.size, mode="full")
    sel = np.abs(lags) <= max_lag
    if not np.any(sel):
        return 0
    c_sel = np.abs(corr[sel])
    return int(lags[sel][int(np.argmax(c_sel))])


def shift_aligned(target: np.ndarray, lag: int) -> np.ndarray:
    """Advance ``target`` by ``lag`` samples along the last axis (positive lag removes a delay).

    Output keeps the input shape; vacated samples are zero-filled.
    """
    x = np.asarray(target)
    n = x.shape[-1]
    out = np.zeros_like(x)
    lag = int(lag)
    if lag == 0:
        out[...] = x
    elif abs(lag) >= n:
        return out
    elif lag > 0:
        out[..., : n - lag] = x[..., lag:]
    else:
        out[..., -lag:] = x[..., : n + lag]
    return out


_ONSET_ZERO: dict[str, float] = {
    "hf_med_db": 0.0,
    "hf_p80_db": 0.0,
    "bb_med_db": 0.0,
    "bb_p80_db": 0.0,
    "n_valid_hf": 0.0,
    "n_valid_bb": 0.0,
}


def _window_ratios_db(sig: np.ndarray, on_lo: np.ndarray, on_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray) -> np.ndarray:
    """Per-onset 10*log10(mean onset-window power / mean vowel-body power); silent bodies are dropped."""
    e_on = np.empty(on_lo.size, dtype=np.float64)
    e_b = np.empty(on_lo.size, dtype=np.float64)
    for i in range(on_lo.size):
        seg_on = sig[on_lo[i] : on_hi[i]]
        seg_b = sig[b_lo[i] : b_hi[i]]
        e_on[i] = float(np.dot(seg_on, seg_on)) / max(1, seg_on.size)
        e_b[i] = float(np.dot(seg_b, seg_b)) / max(1, seg_b.size)
    if e_b.size == 0:
        return e_b
    # Relative silence guard (scale-invariant): body must be within 90 dB of the loudest body
    ok = (e_b > float(np.max(e_b)) * 1e-9) & (e_on > 0.0)
    return 10.0 * np.log10(e_on[ok] / e_b[ok])


def measure_onset_ratios(mono: np.ndarray, sr: int, onset_times_s: np.ndarray) -> dict[str, float]:
    """Onset (consonant attack) vs vowel-body energy ratios at given onset times.

    Windows per onset t0: attack ``[t0-2ms, t0+20ms]`` and vowel body ``[t0+40ms, t0+160ms]``.
    Returns median / P80 of 10*log10(E_on/E_body) for the 2-8 kHz band (zero-phase 4th-order
    Butterworth) and the K-weighted broadband signal, plus valid onset counts. Fewer than two
    valid onsets in a band -> that band reports 0.0. Invariant to overall gain.
    """
    x = _to_mono(mono)
    t = np.asarray(onset_times_s, dtype=np.float64).ravel()
    out = dict(_ONSET_ZERO)
    if x.size == 0 or t.size < 2:
        return out
    t = t[np.isfinite(t)]
    on_lo = np.round((t - 0.002) * sr).astype(np.int64)
    on_hi = np.round((t + 0.020) * sr).astype(np.int64)
    b_lo = np.round((t + 0.040) * sr).astype(np.int64)
    b_hi = np.round((t + 0.160) * sr).astype(np.int64)
    ok = (on_lo >= 0) & (b_hi <= x.size) & (on_hi > on_lo) & (b_hi > b_lo)
    if int(np.count_nonzero(ok)) < 2:
        return out
    on_lo, on_hi, b_lo, b_hi = on_lo[ok], on_hi[ok], b_lo[ok], b_hi[ok]

    f_hi = min(8000.0, 0.45 * sr)
    if f_hi > 2000.0 * 1.1:
        sos = signal.butter(4, [2000.0, f_hi], btype="bandpass", fs=sr, output="sos")
        r_hf = _window_ratios_db(signal.sosfiltfilt(sos, x), on_lo, on_hi, b_lo, b_hi)
        if r_hf.size >= 2:
            out["hf_med_db"] = round(float(np.median(r_hf)), 2)
            out["hf_p80_db"] = round(float(np.percentile(r_hf, 80)), 2)
            out["n_valid_hf"] = float(r_hf.size)

    xb = v8_dsp.k_weight(np.stack([x, x], axis=0), sr)[0].astype(np.float64)
    r_bb = _window_ratios_db(xb, on_lo, on_hi, b_lo, b_hi)
    if r_bb.size >= 2:
        out["bb_med_db"] = round(float(np.median(r_bb)), 2)
        out["bb_p80_db"] = round(float(np.percentile(r_bb, 80)), 2)
        out["n_valid_bb"] = float(r_bb.size)
    return out


def estimate_vocal_f0_p5(
    mono: np.ndarray,
    sr: int,
    *,
    fmin_hz: float = 75.0,
    fmax_hz: float = 750.0,
    yin_threshold: float = 0.25,
    chunk_frames: int = 256,
) -> float:
    """Lower 5th-percentile F0 (Hz) over voiced vowel frames; 0.0 when < 4 voiced frames.

    YIN-lite (difference function + cumulative-mean normalisation, first dip below threshold,
    parabolic refinement) on 40 ms frames / 20 ms hop. Frames must pass the noise-floor gate,
    not be sibilant (4.5-9 kHz vs 110-2000 Hz > -6.5 dB) and have ac_peak = 1 - d' >= 0.45.
    """
    f0s = estimate_vocal_f0_track(
        mono, sr, fmin_hz=fmin_hz, fmax_hz=fmax_hz, yin_threshold=yin_threshold, chunk_frames=chunk_frames
    )
    if f0s.size < 4:
        return 0.0
    return round(float(np.percentile(f0s, 5)), 1)


def estimate_vocal_f0_track(
    mono: np.ndarray,
    sr: int,
    *,
    fmin_hz: float = 75.0,
    fmax_hz: float = 750.0,
    yin_threshold: float = 0.25,
    min_periodicity: float = 0.45,
    win_s: float = 0.040,
    hop_s: float = 0.020,
    chunk_frames: int = 256,
) -> np.ndarray:
    """All accepted voiced-frame F0 values (Hz) of the YIN-lite tracker behind ``estimate_vocal_f0_p5``."""
    x = _to_mono(mono)
    win = max(32, round(win_s * sr))
    hop = max(16, round(hop_s * sr))
    if x.size < win + hop:
        return np.zeros(0, dtype=np.float64)
    tau_min = max(2, int(np.floor(sr / fmax_hz)))
    tau_max = min(win - 3, int(np.ceil(sr / fmin_hz)))
    if tau_max <= tau_min + 2:
        return np.zeros(0, dtype=np.float64)

    n_fr = 1 + (x.size - win) // hop
    starts = np.arange(n_fr, dtype=np.int64) * hop
    csum = np.concatenate([[0.0], np.cumsum(x * x)])
    fr_db = 10.0 * np.log10(np.maximum((csum[starts + win] - csum[starts]) / float(win), 1e-12))
    cand = starts[fr_db > _noise_floor_gate_db(fr_db, rel_drop_db=22.0, floor_margin_db=6.0)]
    if cand.size < 4:
        return np.zeros(0, dtype=np.float64)

    nfft = 1 << int(np.ceil(np.log2(2 * win)))
    fq = np.fft.rfftfreq(nfft, 1.0 / sr)
    sib_sel = (fq >= 4500.0) & (fq < 9000.0)
    voi_sel = (fq >= 110.0) & (fq < 2000.0)
    taus = np.arange(tau_max + 2)
    lag_idx = np.arange(win)
    f0s: list[float] = []
    for c0 in range(0, cand.size, chunk_frames):
        st = cand[c0 : c0 + chunk_frames]
        fr = x[st[:, None] + lag_idx[None, :]]
        fr = fr - np.mean(fr, axis=1, keepdims=True)
        spec = np.abs(np.fft.rfft(fr, nfft, axis=1)) ** 2
        sib = np.sum(spec[:, sib_sel], axis=1) if np.any(sib_sel) else np.zeros(st.size)
        voi = np.maximum(np.sum(spec[:, voi_sel], axis=1), 1e-20)
        not_sib = 10.0 * np.log10(np.maximum(sib, 1e-20) / voi) <= -6.5
        r = np.fft.irfft(spec, nfft, axis=1)[:, : tau_max + 2]
        cs = np.concatenate([np.zeros((st.size, 1)), np.cumsum(fr * fr, axis=1)], axis=1)
        e0 = cs[:, win - taus]
        et = cs[:, win][:, None] - cs[:, taus]
        d = np.maximum(e0 + et - 2.0 * r, 0.0)
        d[:, 0] = 0.0
        cum = np.cumsum(d[:, 1:], axis=1)
        dn = np.ones_like(d)
        dn[:, 1:] = d[:, 1:] * taus[None, 1:] / np.maximum(cum, 1e-20)
        for j in range(st.size):
            if not not_sib[j]:
                continue
            seg = dn[j, tau_min : tau_max + 1]
            below = np.flatnonzero(seg < yin_threshold)
            if below.size == 0:
                continue
            k = int(below[0])
            while k + 1 < seg.size and seg[k + 1] < seg[k]:
                k += 1
            tau = k + tau_min
            if 1.0 - float(dn[j, tau]) < min_periodicity:
                continue
            y0, y1, y2 = float(dn[j, tau - 1]), float(dn[j, tau]), float(dn[j, tau + 1])
            den = y0 - 2.0 * y1 + y2
            shift = 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0
            tau_f = float(tau) + float(np.clip(shift, -0.5, 0.5))
            f0 = sr / tau_f
            if fmin_hz <= f0 <= fmax_hz:
                f0s.append(f0)
    return np.asarray(f0s, dtype=np.float64)


def diagnose_vocal(vocal_mono: np.ndarray, sr: int) -> VocalDiagnosis:
    """Diagnose raw vocal mic/room characteristics, vowel vs sibilant balance, and dynamics."""
    x = _to_mono(vocal_mono)
    n_fft = 2048
    hop = 512
    freqs, power = _stft_power_frames(x, sr, n_fft=n_fft, hop=hop)
    frame_e = np.sum(power, axis=0)
    frame_db = 10.0 * np.log10(np.maximum(frame_e, 1e-12))

    # Noise-floor-aware active threshold using p99.5 + stationary floor detection so partial-song
    # / chorus-only recordings reject room hiss while full songs preserve quiet verses!
    active = _vocal_active_frames(frame_db)
    active_ratio = float(np.mean(active))

    bp = _band_powers(freqs, power, VOCAL_BANDS)
    # Separate vowel-core frames from sibilant/fricative frames:
    # Sibilant frames have high 4.5-10kHz energy relative to 200-2000Hz voiced energy.
    voiced_e = bp["chest_prox"] + bp["box_lowmid"] + bp["core_mid"]
    sib_e = bp["sibilance_harsh"]
    sib_to_voiced_db = 10.0 * np.log10(np.maximum(sib_e, 1e-12) / np.maximum(voiced_e, 1e-12))
    sibilant_mask = active & (sib_to_voiced_db > -6.5)
    vowel_mask = active & (~sibilant_mask)
    if int(np.count_nonzero(vowel_mask)) < 4:
        vowel_mask = active

    vowel_ratio = float(np.count_nonzero(vowel_mask)) / max(1, int(np.count_nonzero(active)))
    sib_ratio = float(np.count_nonzero(sibilant_mask)) / max(1, int(np.count_nonzero(active)))

    # Vowel-frame relative band spectrum (core_mid = 0 dB)
    core_ref = float(np.mean(bp["core_mid"][vowel_mask]))
    band_rel_db: dict[str, float] = {}
    ltass_dev_db: dict[str, float] = {}
    for name, _lo, _hi in VOCAL_BANDS:
        val = float(10.0 * np.log10(np.mean(bp[name][vowel_mask]) / max(core_ref, 1e-12)))
        band_rel_db[name] = round(val, 2)
        ltass_dev_db[name] = round(val - VOCAL_LTASS_REF_DB[name], 2)

    # Sibilance excess: 90th percentile of 4.5-9kHz on sibilant frames (or active top-10%) vs vowel core
    sib_pool = bp["sibilance_harsh"][sibilant_mask] if int(np.count_nonzero(sibilant_mask)) >= 3 else bp["sibilance_harsh"][active]
    sib_p90 = float(np.percentile(sib_pool, 90))
    # Healthy vocal sibilant P90 relative to vowel core_mid is roughly -7.5 dB
    sibilance_excess_db = round(float(10.0 * np.log10(sib_p90 / max(core_ref, 1e-12)) - (-7.5)), 2)

    # Narrowband resonances on vowel frames
    mean_vowel_spec = np.mean(power[:, vowel_mask], axis=1)
    res_sev_db, res_peaks = _detect_narrowband_resonances(freqs, mean_vowel_spec)

    # Dynamics: 100ms micro dynamics, 1.0s macro swing, crest factor (strictly on noise-rejected singing!)
    rms100 = _frame_rms_db(x, sr, win_ms=100.0, hop_ms=25.0)
    thr100 = _noise_floor_gate_db(rms100, rel_drop_db=22.0, floor_margin_db=6.0)
    act100 = rms100[rms100 > thr100]
    if act100.size < 4:
        act100 = rms100
    micro_dyn = float(np.percentile(act100, 90) - np.percentile(act100, 10))

    # Derive 1.0s macro-swing active gate from 100ms stationary-floor detection so steady quiet verses
    # are never misclassified as stationary room hiss.
    rms1000 = _frame_rms_db(x, sr, win_ms=1000.0, hop_ms=200.0)
    p995_1000 = float(np.percentile(rms1000, 99.5))
    lo100_cut = float(np.percentile(rms100, 20.0))
    lo100 = rms100[rms100 <= lo100_cut]
    has_stat_floor = lo100.size >= 4 and float(np.std(lo100)) < 1.8 and float(np.median(lo100)) < -46.0
    if has_stat_floor:
        thr1000 = max(p995_1000 - 24.0, min(float(np.median(lo100)) + 5.5, p995_1000 - 4.0))
    else:
        thr1000 = p995_1000 - 24.0
    act1000 = rms1000[rms1000 > thr1000]
    if act1000.size < 3:
        act1000 = rms1000
    macro_swing = float(np.percentile(act1000, 95) - np.percentile(act1000, 15))

    # Crest on active samples (p99.5 threshold so long silent/noisy regions don't pollute crest)
    abs_x = np.abs(x)
    act_samp = abs_x[abs_x > float(np.percentile(abs_x, 99.5)) * 0.08]
    if act_samp.size < 64:
        act_samp = abs_x
    crest_db = float(
        20.0 * np.log10(max(float(np.percentile(act_samp, 99.5)), 1e-9))
        - 20.0 * np.log10(max(float(np.sqrt(np.mean(act_samp**2))), 1e-9))
    )

    # Active LUFS (K-weighted on active frames)
    k_sig = v8_dsp.k_weight(np.stack([x, x], axis=0), sr)
    k_rms100 = _frame_rms_db(k_sig[0], sr, win_ms=100.0, hop_ms=25.0)
    k_thr = _noise_floor_gate_db(k_rms100, rel_drop_db=22.0, floor_margin_db=6.0)
    k_act = k_rms100[k_rms100 > k_thr]
    active_lufs = float(10.0 * np.log10(np.mean(10.0 ** (k_act / 10.0))) - 0.691) if k_act.size else -40.0

    # Syllable / onset rate on active vocal frames (using 200-4000 Hz envelope peaks)
    onsets = _onset_frames_from_bands(bp, active, hop, sr)
    hop_s = hop / float(sr)
    active_dur_s = max(0.5, float(np.count_nonzero(active)) * hop_s)
    syllable_rate_hz = float(onsets.size / active_dur_s)

    # Stage 1 measurement extensions (diagnostic only; do not feed the planner yet)
    onset_times_s = _refine_onset_times(x, sr, _onset_frame_times_s(onsets, hop, n_fft, sr))
    onset_r = measure_onset_ratios(x, sr, onset_times_s)
    f0_track = estimate_vocal_f0_track(x, sr)
    f0_p5 = round(float(np.percentile(f0_track, 5)), 1) if f0_track.size >= 4 else 0.0
    f0_p10 = round(float(np.percentile(f0_track, 10)), 1) if f0_track.size >= 4 else 0.0
    hpf_jnd = round(hpf_cutoff_jnd(f0_track), 1) if f0_track.size >= 4 else 0.0
    fixed_peaks, _res_info = verify_fixed_resonances(x, sr, res_peaks)
    fixed_sev = round(max((p for _f, p in fixed_peaks), default=0.0), 2)
    bb_sel = (freqs >= 300.0) & (freqs < 3000.0)
    bb_ref = max(float(np.sum(mean_vowel_spec[bb_sel])), 1e-12) if np.any(bb_sel) else 1e-12
    bb_rel_db: dict[str, float] = {}
    for name, _lo, _hi in VOCAL_BANDS:
        bb_rel_db[name] = round(float(10.0 * np.log10(max(float(np.mean(bp[name][vowel_mask])), 1e-12) / bb_ref)), 2)

    # Harmonic richness (mid-to-presence spectral flatness/energy in 1-5kHz)
    sel_h = (freqs >= 1000.0) & (freqs <= 5000.0)
    p_h = np.maximum(mean_vowel_spec[sel_h], 1e-12)
    flatness = float(np.exp(np.mean(np.log(p_h))) / max(float(np.mean(p_h)), 1e-12))
    harmonic_density = float(np.clip((flatness - 0.05) / 0.35, 0.0, 1.0))

    # Classify mic/recording character transparently (bidirectional!)
    pres_dev = ltass_dev_db["presence"]
    harsh_dev = ltass_dev_db["sibilance_harsh"]
    box_dev = ltass_dev_db["box_lowmid"]
    if pres_dev <= -2.5 and harsh_dev <= -1.0:
        mic_char = "dark_muffled"
    elif harsh_dev >= 2.2 or (pres_dev >= 2.5 and harsh_dev >= 1.2):
        mic_char = "bright_harsh"
    elif box_dev >= 2.5 or res_sev_db >= 5.5:
        mic_char = "boxy_roomy"
    else:
        mic_char = "neutral"

    return VocalDiagnosis(
        active_ratio=round(active_ratio, 3),
        active_lufs=round(active_lufs, 2),
        crest_db=round(crest_db, 2),
        micro_dyn_p90_p10_db=round(micro_dyn, 2),
        macro_swing_p95_p15_db=round(macro_swing, 2),
        syllable_rate_hz=round(syllable_rate_hz, 2),
        vowel_frame_ratio=round(vowel_ratio, 3),
        sibilant_frame_ratio=round(sib_ratio, 3),
        band_rel_db=band_rel_db,
        ltass_dev_db=ltass_dev_db,
        sibilance_excess_db=sibilance_excess_db,
        resonance_severity_db=res_sev_db,
        resonance_peaks_hz=res_peaks,
        mic_character=mic_char,
        harmonic_density=round(harmonic_density, 3),
        f0_p5_hz=f0_p5,
        onset_ratio_hf_db=onset_r["hf_med_db"],
        onset_ratio_hf_p80_db=onset_r["hf_p80_db"],
        onset_ratio_bb_db=onset_r["bb_med_db"],
        onset_ratio_bb_p80_db=onset_r["bb_p80_db"],
        broadband_ref_band_rel_db=bb_rel_db,
        f0_p10_hz=f0_p10,
        hpf_jnd_hz=hpf_jnd,
        fixed_resonance_peaks_hz=fixed_peaks,
        fixed_resonance_severity_db=fixed_sev,
    )


def _estimate_diffuse_field(stereo_2xn: np.ndarray, sr: int) -> dict[str, float]:
    """Separate low-coherence diffuse ambience from coherent/panned dry instruments in stereo STFT.

    Uses time-smoothed inter-channel cross-spectral coherence (DirAC / Faller-style diffuseness):
      coh(f, t) = |E[L * conj(R)]| / sqrt(E[|L|^2] * E[|R|^2] + eps)
      diffuseness(f, t) = clamp(1 - coh(f, t), 0, 1)
    Also weights down sharp transient attacks so hard-panned dry percussion/guitars don't masquerade as reverb.
    """
    n_fft = 2048
    hop = 512
    freqs, _times, z_l = signal.stft(stereo_2xn[0], fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    _, _, z_r = signal.stft(stereo_2xn[1], fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)

    # Smooth cross-spectra over ~90ms (~8 hops) so stationary diffuse fields show low coherence
    win_t = 9
    kernel = np.ones((1, win_t), dtype=np.float64) / float(win_t)
    s_ll = signal.convolve(np.abs(z_l) ** 2, kernel, mode="same")
    s_rr = signal.convolve(np.abs(z_r) ** 2, kernel, mode="same")
    s_lr_re = signal.convolve(np.real(z_l * np.conj(z_r)), kernel, mode="same")
    s_lr_im = signal.convolve(np.imag(z_l * np.conj(z_r)), kernel, mode="same")
    s_lr_abs = np.hypot(s_lr_re, s_lr_im)

    coh = s_lr_abs / np.sqrt(np.maximum(s_ll * s_rr, 1e-18))
    coh = np.clip(coh, 0.0, 1.0)
    raw_diff = np.clip(1.0 - coh, 0.0, 1.0)

    # Suppress sharp transient spikes (hard-panned dry hits) via positive spectral flux gating
    tot_p = np.maximum(0.5 * (np.abs(z_l) ** 2 + np.abs(z_r) ** 2), 1e-18)
    log_p = np.log(tot_p)
    pos_flux = np.maximum(np.diff(log_p, axis=1, prepend=log_p[:, :1]), 0.0)
    steady_weight = np.exp(-0.6 * pos_flux)

    # Restrict spatial ambience estimation to 200 Hz - 12 kHz
    f_sel = (freqs >= 200.0) & (freqs <= 12000.0)
    f_sub = freqs[f_sel]
    diff_mask = raw_diff[f_sel, :] * steady_weight[f_sel, :]
    tot_sub = tot_p[f_sel, :]
    diff_p = tot_sub * diff_mask

    total_e = float(np.sum(tot_sub)) + 1e-12
    diff_e = float(np.sum(diff_p))
    diffuse_ratio = float(np.clip(diff_e / total_e, 0.0, 1.0))

    # Spectral centroid and 80% rolloff frequency of the diffuse field alone
    diff_spec = np.mean(diff_p, axis=1)
    spec_sum = float(np.sum(diff_spec)) + 1e-12
    diffuse_centroid = float(np.sum(f_sub * diff_spec) / spec_sum)
    cdf = np.cumsum(diff_spec) / spec_sum
    idx_80 = int(np.searchsorted(cdf, 0.80))
    diffuse_lpf_80 = float(f_sub[min(idx_80, f_sub.size - 1)])

    # Side/Mid ratio weighted by diffuseness
    z_m = 0.5 * (z_l[f_sel, :] + z_r[f_sel, :])
    z_s = 0.5 * (z_l[f_sel, :] - z_r[f_sel, :])
    m_e = float(np.sum((np.abs(z_m) ** 2) * diff_mask)) + 1e-12
    s_e = float(np.sum((np.abs(z_s) ** 2) * diff_mask)) + 1e-12
    diffuse_sm_db = float(10.0 * np.log10(s_e / m_e))

    return {
        "diffuse_energy_ratio": round(diffuse_ratio, 3),
        "diffuse_brightness_hz": round(diffuse_centroid, 1),
        "diffuse_lpf_80pct_hz": round(float(np.clip(diffuse_lpf_80, 1800.0, 11000.0)), 1),
        "diffuse_width_sm_db": round(diffuse_sm_db, 2),
    }


def _estimate_blind_rt60_safe(stereo_2xn: np.ndarray, sr: int) -> tuple[float, bool]:
    """Run installed Ratnam `blind_rt60` on downsampled mid-band diffuse/side signal safely."""
    try:
        import blind_rt60

        # Use band-limited (250-4000 Hz) side+mono mix at 8 kHz for fast, stable estimation
        side = 0.5 * (stereo_2xn[0] - stereo_2xn[1])
        mono = 0.5 * (stereo_2xn[0] + stereo_2xn[1])
        # Prefer side signal if it carries substantial energy (less dry kick/bass dominance)
        probe = side if float(np.sqrt(np.mean(side**2))) > 0.15 * float(np.sqrt(np.mean(mono**2))) else mono
        # Analyze up to 45 seconds from the middle for speed & representativeness
        max_n = int(min(probe.size, sr * 45))
        start = max(0, (probe.size - max_n) // 2)
        seg = probe[start : start + max_n]
        target_sr = 8000
        g = int(np.gcd(sr, target_sr))
        seg_8k = signal.resample_poly(seg, target_sr // g, sr // g)
        sos = signal.butter(4, [250.0, 3500.0], btype="bandpass", fs=target_sr, output="sos")
        seg_bp = signal.sosfiltfilt(sos, seg_8k)
        est = blind_rt60.BlindRT60(fs=target_sr, max_itr=300, verbose=False)
        with contextlib.suppress(Exception):
            rt60 = float(est.estimate(seg_bp, target_sr))
            if np.isfinite(rt60) and 0.12 <= rt60 <= 5.0:
                return round(rt60, 3), True
    except (ImportError, ValueError, RuntimeError):
        return 1.15, False
    return 1.15, False


def diagnose_backing(inst_stereo: np.ndarray, sr: int) -> BackingDiagnosis:
    """Diagnose backing track spectral tilt, density, grit, and diffuse-field spatial signature."""
    st = _to_stereo_2xn(inst_stereo)
    mono = 0.5 * (st[0] + st[1])

    # Integrated LUFS (K-weighted)
    k_st = v8_dsp.k_weight(st, sr)
    int_lufs = float(v8_dsp.lufs_ungated(float(np.sum(np.mean(k_st**2, axis=1)))))

    # Top-40% energetic frames for tightness & density (robust against quiet intros/outros)
    rms100 = _frame_rms_db(mono, sr, win_ms=100.0, hop_ms=25.0)
    p60 = float(np.percentile(rms100, 60))
    top40 = rms100[rms100 >= p60]
    if top40.size < 4:
        top40 = rms100
    tightness = float(np.percentile(top40, 90) - np.percentile(top40, 10))
    gap_ratio = float(np.mean(rms100 < (float(np.percentile(rms100, 90)) - 14.0)))

    # Active crest on energetic half
    abs_m = np.abs(mono)
    hi_m = abs_m[abs_m > float(np.percentile(abs_m, 65))]
    if hi_m.size < 64:
        hi_m = abs_m
    crest_db = float(
        20.0 * np.log10(max(float(np.percentile(hi_m, 99.5)), 1e-9))
        - 20.0 * np.log10(max(float(np.sqrt(np.mean(hi_m**2))), 1e-9))
    )

    # STFT spectrum on energetic frames
    freqs, power = _stft_power_frames(mono, sr, n_fft=2048, hop=512)
    fe = np.sum(power, axis=0)
    energetic = fe >= float(np.percentile(fe, 50))
    if int(np.count_nonzero(energetic)) < 4:
        energetic = np.ones_like(fe, dtype=bool)
    bp = _band_powers(freqs, power[:, energetic], BACKING_BANDS)
    core_ref = float(np.mean(bp["core_mid"]))
    band_rel_db = {
        name: round(float(10.0 * np.log10(np.mean(bp[name]) / max(core_ref, 1e-12))), 2)
        for name, _lo, _hi in BACKING_BANDS
    }

    # Spectral tilt (dB/oct across 150 Hz - 10 kHz) and ERB-ish centroid
    mean_spec = np.mean(power[:, energetic], axis=1)
    sel = (freqs >= 150.0) & (freqs <= 10000.0)
    f_sel = freqs[sel]
    p_sel = np.maximum(mean_spec[sel], 1e-12)
    log2_f = np.log2(f_sel)
    spec_db = 10.0 * np.log10(p_sel)
    slope = float(np.polyfit(log2_f, spec_db, 1)[0])
    centroid_hz = float(np.sum(f_sel * p_sel) / max(float(np.sum(p_sel)), 1e-12))

    # Mid occupancy (how much of energetic frames carry dense 400-3500 Hz energy)
    mid_sel = (freqs >= 400.0) & (freqs <= 3500.0)
    mid_p = np.sum(power[mid_sel, :][:, energetic], axis=0)
    tot_p = np.sum(power[:, energetic], axis=0) + 1e-12
    mid_share = float(np.mean(mid_p / tot_p))
    mid_occ = float(np.clip((mid_share - 0.12) / 0.45, 0.0, 1.0))
    # v11.2: the legacy share divides by power including the sub/bass region, so bass-heavy backings read
    # ~0 occupancy; v2 divides by the power above the bass region (same mapping to 0..1).
    above_bass = np.sum(power[freqs >= 110.0, :][:, energetic], axis=0) + 1e-12
    mid_occ_v2 = float(np.clip((float(np.mean(mid_p / above_bass)) - 0.12) / 0.45, 0.0, 1.0))

    # Packing density: combination of tight crest, tight 100ms spread, and few gaps
    dens_crest = float(np.clip((14.0 - crest_db) / 7.5, 0.0, 1.0))
    dens_tight = float(np.clip((10.0 - tightness) / 7.0, 0.0, 1.0))
    dens_nogap = float(np.clip(1.0 - gap_ratio * 2.0, 0.0, 1.0))
    packing_density = float(np.clip(0.45 * dens_crest + 0.35 * dens_tight + 0.20 * dens_nogap, 0.0, 1.0))

    # Harmonic grit (spectral flatness + presence/brilliance density in 1-8kHz)
    grit_sel = (freqs >= 1000.0) & (freqs <= 8000.0)
    p_grit = np.maximum(mean_spec[grit_sel], 1e-12)
    flat_grit = float(np.exp(np.mean(np.log(p_grit))) / max(float(np.mean(p_grit)), 1e-12))
    harmonic_grit = float(np.clip(0.55 * packing_density + 0.45 * np.clip((flat_grit - 0.08) / 0.42, 0.0, 1.0), 0.0, 1.0))

    # Diffuse-field spatial analysis + blind RT60 + confidence
    diff_info = _estimate_diffuse_field(st, sr)
    rt60_s, rt60_ok = _estimate_blind_rt60_safe(st, sr)

    # Space confidence is HIGH when the track has real decay openings (gaps) and measurable diffuse field,
    # and LOW when it's a hyper-compressed zero-gap wall-of-sound where sustained pads/guitars obscure decay.
    conf_gap = float(np.clip(gap_ratio / 0.30, 0.15, 1.0))
    conf_diff = float(np.clip(diff_info["diffuse_energy_ratio"] / 0.22, 0.2, 1.0))
    conf_wall_pen = float(np.clip(1.0 - 0.55 * packing_density, 0.35, 1.0))
    space_confidence = float(np.clip(conf_gap * 0.45 + conf_diff * 0.35 + (0.20 if rt60_ok else 0.0), 0.1, 0.95) * conf_wall_pen)

    # Archetype label for human-readable diagnosis report
    if packing_density < 0.38 and gap_ratio > 0.22:
        arch = "sparse_acoustic"
    elif slope > -4.6 and centroid_hz > 1950.0:
        arch = "bright_pop_electronic"
    elif packing_density >= 0.65:
        arch = "dense_rock_wall"
    else:
        arch = "warm_band"

    return BackingDiagnosis(
        integrated_lufs=round(int_lufs, 2),
        active_crest_db=round(crest_db, 2),
        micro_tightness_p90_p10_db=round(tightness, 2),
        packing_density=round(packing_density, 3),
        mid_occupancy=round(mid_occ, 3),
        spectral_tilt_db_per_oct=round(slope, 2),
        brightness_centroid_hz=round(centroid_hz, 1),
        backing_band_rel_db=band_rel_db,
        harmonic_grit=round(harmonic_grit, 3),
        diffuse_energy_ratio=diff_info["diffuse_energy_ratio"],
        diffuse_brightness_hz=diff_info["diffuse_brightness_hz"],
        diffuse_lpf_80pct_hz=diff_info["diffuse_lpf_80pct_hz"],
        diffuse_width_sm_db=diff_info["diffuse_width_sm_db"],
        blind_rt60_s=rt60_s,
        gap_ratio=round(gap_ratio, 3),
        space_confidence=round(space_confidence, 3),
        backing_archetype=arch,
        mid_occupancy_v2=round(mid_occ_v2, 3),
    )


def compute_bidirectional_tonal_targets(
    vocal: VocalDiagnosis,
    backing: BackingDiagnosis,
) -> dict[str, float]:
    """Derive bidirectional (both cuts AND boosts allowed) tonal correction targets in dB.

    Reconciles:
    1. Vocal mic deviation from neutral human vocal physiology (LTASS corridor) — fixes BOTH
       dark/muffled mics (legitimate 2-4kHz lift) and bright/harsh mics (cut).
    2. Backing spectral tilt — shifts target presence/highs warmer for warm backings and crisper
       for bright backings, without relying on separated YouTube 2mixes.
    """
    # Backing brightness index in [-1.0 (very warm/dark), +1.0 (very bright/crisp)]
    # Typical warm indie/rock tilt ~ -6.2 dB/oct; bright modern pop ~ -3.8 dB/oct
    bk_bright_idx = float(np.clip((backing.spectral_tilt_db_per_oct - (-5.1)) / 1.5, -1.0, 1.0))

    # Desired vocal deviation relative to neutral LTASS given this backing's brightness
    desired_dev = {
        "chest_prox": -0.5 * backing.mid_occupancy,        # slightly leaner on crowded low-mid backings
        "box_lowmid": -0.8 * backing.mid_occupancy,        # keep 300-750Hz clean when backing is busy
        "presence": +1.1 * bk_bright_idx,                  # warm backing -> softer presence; bright -> clearer
        "sibilance_harsh": +0.8 * bk_bright_idx - 0.5,     # never aggressively bright above 4.5kHz
        "air": +1.2 * bk_bright_idx,
    }

    # Partial correction (45%-65% strength) so natural singer timbre is preserved while mic bias is neutralized
    # NOTE on vocal register physics: high-key vocals naturally have less 110-750Hz energy than low-key
    # vocals, so box_lowmid (280-750Hz = mud/boxiness zone) must NEVER be blindly boosted on deficit,
    # and chest_prox boost is capped very conservatively.
    gains: dict[str, float] = {}
    limits = {
        "chest_prox": (-4.0, 0.6),        # Never artificially bloat high-register voices at 190Hz
        "box_lowmid": (-4.5, 0.0),        # Cut mud/boxiness when excessive; NEVER inject 460Hz mud!
        "presence": (-3.0, 3.2),          # Bidirectional! Allows legitimate boost for genuinely dark/muffled mics
        "sibilance_harsh": (-4.0, 1.8),   # Bidirectional! Cuts harsh mics; gentle lift only on ultra-dull mics
        "air": (-3.0, 2.0),
    }
    strength = {
        "chest_prox": 0.35,
        "box_lowmid": 0.55,
        "presence": 0.60,
        "sibilance_harsh": 0.55,
        "air": 0.45,
    }
    for band, des in desired_dev.items():
        actual = float(vocal.ltass_dev_db.get(band, 0.0))
        raw_delta = (des - actual) * strength[band]
        # Deadzone: ignore small deviations to preserve natural singer character & avoid EQ phasing
        dz = 1.2 if band == "chest_prox" else 0.7
        if abs(raw_delta) < dz:
            raw_delta = 0.0
        lo, hi = limits[band]
        gains[band] = round(float(np.clip(raw_delta, lo, hi)), 2)

    # Protect sibilant takes from accidental 4.5-9kHz boost even if vowel frames looked slightly dull
    if vocal.sibilance_excess_db > 2.0 and gains["sibilance_harsh"] > 0.0:
        gains["sibilance_harsh"] = 0.0

    return gains


def diagnose_song(
    vocal_mono: np.ndarray,
    inst_stereo: np.ndarray,
    sr: int,
    *,
    song_name: str = "song",
    tempo_bpm: float | None = None,
) -> SongDiagnosis:
    """Run full bidirectional vocal + backing + diffuse-space diagnosis."""
    from mix_automation.v8 import engine as v8_engine

    v_diag = diagnose_vocal(vocal_mono, sr)
    b_diag = diagnose_backing(inst_stereo, sr)
    tonal_deltas = compute_bidirectional_tonal_targets(v_diag, b_diag)
    if tempo_bpm is None:
        bpm_est, _n_beats = v8_engine.estimate_tempo_bpm(_to_stereo_2xn(inst_stereo), sr)
        tempo_bpm = float(bpm_est)
    dur_s = float(min(_to_mono(vocal_mono).size, _to_stereo_2xn(inst_stereo).shape[1]) / float(sr))

    notes: list[str] = [
        (
            f"ボーカル診断: mic={v_diag.mic_character}, micro={v_diag.micro_dyn_p90_p10_db:.1f}dB, "
            f"macro={v_diag.macro_swing_p95_p15_db:.1f}dB, crest={v_diag.crest_db:.1f}dB, "
            f"res={v_diag.resonance_severity_db:.1f}dB, sib_ex={v_diag.sibilance_excess_db:+.1f}dB, "
            f"syllable={v_diag.syllable_rate_hz:.2f}/s"
        ),
        (
            f"オケ診断: arch={b_diag.backing_archetype}, density={b_diag.packing_density:.2f}, "
            f"tilt={b_diag.spectral_tilt_db_per_oct:+.2f}dB/oct, grit={b_diag.harmonic_grit:.2f}, "
            f"diffuse_ratio={b_diag.diffuse_energy_ratio:.2f}, diff_lpf80={b_diag.diffuse_lpf_80pct_hz:.0f}Hz, "
            f"rt60={b_diag.blind_rt60_s:.2f}s (space_conf={b_diag.space_confidence:.2f})"
        ),
        "双方向トーン補正目標(dB): " + ", ".join(f"{k}={v:+.2f}" for k, v in tonal_deltas.items()),
        (
            f"計測拡張: F0_p5={v_diag.f0_p5_hz:.1f}Hz, "
            f"onset_hf={v_diag.onset_ratio_hf_db:+.1f}dB (p80 {v_diag.onset_ratio_hf_p80_db:+.1f}), "
            f"onset_bb={v_diag.onset_ratio_bb_db:+.1f}dB (p80 {v_diag.onset_ratio_bb_p80_db:+.1f})"
        ),
    ]
    # v11.3 measurements, read only by lowmid_snr_excess_eq and space_diffuse_match_v2 (imported here: they import this module)
    from mix_automation.v11_2.ride import syllable_voicing
    from mix_automation.v11_2.space import recorded_decay_db_per_s
    from mix_automation.v11_2.syllables import segment_syllables_local
    from mix_automation.v11_2.tonal import measure_lowmid_snr

    v_mono = _to_mono(vocal_mono)
    syllables = segment_syllables_local(v_mono, sr)
    voicing = syllable_voicing(v_mono, sr, syllables.syllables)
    lowmid_snr = measure_lowmid_snr(v_mono, _to_mono(inst_stereo), sr, v_diag.f0_p10_hz, syllables, voicing)
    return SongDiagnosis(
        song_name=song_name,
        sr=sr,
        duration_s=round(dur_s, 2),
        tempo_bpm=round(float(tempo_bpm), 2),
        vocal=v_diag,
        backing=b_diag,
        tonal_target_delta_db=tonal_deltas,
        notes=tuple(notes),
        lowmid_snr=lowmid_snr,
        recorded_decay_db_per_s=recorded_decay_db_per_s(syllables, voicing),
    )


def measure_perceived_distance(
    vocal_wet_stereo: np.ndarray,
    vocal_dry_mono: np.ndarray,
    inst_stereo: np.ndarray,
    sr: int,
    *,
    weights: DistanceCueWeights | None = None,
    target_mid_margin_db: float = 0.0,
    target_micro_dyn_db: float = 5.2,
    backing_diffuse_ratio: float = 0.25,
    automation_curve_db: np.ndarray | None = None,
    fx_wet_stereo: np.ndarray | None = None,
    raw_vocal_mono: np.ndarray | None = None,
    onset_times_s: np.ndarray | None = None,
    direct_dry_mono: np.ndarray | None = None,
    compute_extensions: bool = True,
) -> tuple[DistanceTelemetry, np.ndarray]:
    """Measure the 4-cue perceived auditory distance trajectory and summary telemetry.

    Stage 1 optional inputs (diagnostic fields only; existing cues are unaffected):
      fx_wet_stereo: wet-only FX return at the same gain staging as ``direct_dry_mono``
        (falls back to the Side-channel proxy of ``vocal_wet_stereo``).
      raw_vocal_mono: unprocessed vocal; enables latency-aligned ``chain_onset_gain_*``.
      onset_times_s: onset times (s, raw-vocal timebase); detected when omitted.
      direct_dry_mono: processed dry used for onset / direct wet measurement
        (defaults to ``vocal_dry_mono``, which alone drives the legacy ``spatial_dryness_db``).

    Returns:
      (telemetry, frame_forwardness_db): per-frame (50ms hop) composite forwardness deviation
      where +dB means the vocal feels too close / protruding and -dB means too far / buried.
    """
    w = (weights or DistanceCueWeights()).normalized()
    vw = _to_stereo_2xn(vocal_wet_stereo)
    vd = _to_mono(vocal_dry_mono)
    bk = _to_stereo_2xn(inst_stereo)
    n = min(vw.shape[1], vd.size, bk.shape[1])
    vw, vd, bk = vw[:, :n], vd[:n], bk[:, :n]

    hop = max(256, round(sr * 0.050))  # 50ms hop
    n_fft = 2048
    v_mono = 0.5 * (vw[0] + vw[1])
    b_mono = 0.5 * (bk[0] + bk[1])

    freqs, pv = _stft_power_frames(v_mono, sr, n_fft=n_fft, hop=hop)
    _, pb = _stft_power_frames(b_mono, sr, n_fft=n_fft, hop=hop)
    n_f = min(pv.shape[1], pb.shape[1])
    pv, pb = pv[:, :n_f], pb[:, :n_f]

    v_tot = np.sum(pv, axis=0)
    v_db = 10.0 * np.log10(np.maximum(v_tot, 1e-12))
    active = v_db > _noise_floor_gate_db(v_db, rel_drop_db=22.0, floor_margin_db=6.0)
    if int(np.count_nonzero(active)) < 4:
        active = np.ones(n_f, dtype=bool)

    # Cue 1: Mid-band vowel-core masking margin (300 - 3500 Hz)
    mid_sel = (freqs >= 300.0) & (freqs <= 3500.0)
    v_mid = np.sum(pv[mid_sel, :], axis=0)
    b_mid = np.sum(pb[mid_sel, :], axis=0)
    mid_margin_t = 10.0 * np.log10(np.maximum(v_mid, 1e-12) / np.maximum(b_mid, 1e-12))
    mid_margin_db = float(np.median(mid_margin_t[active]))

    # Cue 2: HF / Consonant transient forwardness (3500 - 9000 Hz)
    hf_sel = (freqs >= 3500.0) & (freqs <= 9000.0)
    v_hf = np.sum(pv[hf_sel, :], axis=0)
    b_hf = np.sum(pb[hf_sel, :], axis=0)
    hf_diff_t = 10.0 * np.log10(np.maximum(v_hf, 1e-12) / np.maximum(b_hf, 1e-12))
    # 85th percentile captures forward consonant pokes above the backing HF ceiling
    hf_forward_db = float(np.percentile(hf_diff_t[active], 85))

    # Cue 3: 100ms micro-dynamic instability (syllable-to-syllable depth wobble)
    rms100 = _frame_rms_db(v_mono, sr, win_ms=100.0, hop_ms=25.0)
    act100 = rms100[rms100 > float(np.percentile(rms100, 95)) - 22.0]
    if act100.size < 4:
        act100 = rms100
    micro_instability_db = float(np.percentile(act100, 90) - np.percentile(act100, 10))

    # Cue 4: Spatial dryness (wet diffuse component vs dry direct component)
    # Approximate wet-only return by subtracting level-matched dry mono from stereo vocal
    # Side energy + non-coherent wet energy vs total vocal energy
    v_side = 0.5 * (vw[0] - vw[1])
    side_e = float(np.mean(v_side**2)) + 1e-12
    dry_e = float(np.mean(vd**2)) + 1e-12
    wet_ratio = float(np.clip(2.0 * side_e / (dry_e + 2.0 * side_e), 0.001, 0.95))
    # Target wet ratio gently tracks backing diffuse ratio
    target_wet_ratio = float(np.clip(0.08 + 0.45 * backing_diffuse_ratio, 0.08, 0.30))
    # Positive = drier/closer than target, negative = wetter/farther than target
    spatial_dryness_db = float(10.0 * np.log10(target_wet_ratio / wet_ratio))

    # Per-frame composite forwardness error (+ = feels too close/forward, - = feels too far/buried)
    err_mid_t = mid_margin_t - target_mid_margin_db
    # Smooth HF transient forwardness relative to a clean ceiling (-1.0 dB vs backing HF)
    err_hf_t = np.maximum(hf_diff_t - (-1.0), -6.0)
    frame_forwardness_db = (
        w.mid_margin * err_mid_t
        + w.hf_forward * err_hf_t
        + w.spatial_dryness * (0.25 * spatial_dryness_db)
    ) / max(w.mid_margin + w.hf_forward, 0.1)

    # Phrase-to-phrase distance stability (std of smoothed active forwardness)
    k_sm = min(15, max(3, n_f // 10))
    smooth_fwd = np.convolve(frame_forwardness_db, np.ones(k_sm) / float(k_sm), mode="same")
    stability_std = float(np.std(smooth_fwd[active])) if int(np.count_nonzero(active)) > 4 else 0.0

    # Diagnostic K-LUFS V-I on active samples
    sm_act = np.repeat(active, hop)[:n]
    if sm_act.size < n:
        sm_act = np.pad(sm_act, (0, n - sm_act.size), mode="edge")
    kv = v8_dsp.k_weight(vw, sr)
    kb = v8_dsp.k_weight(bk, sr)
    if int(np.count_nonzero(sm_act)) >= sr // 8:
        k_vi = float(
            v8_dsp.lufs_ungated(float(np.sum(np.mean(kv[:, sm_act] ** 2, axis=1))))
            - v8_dsp.lufs_ungated(float(np.sum(np.mean(kb[:, sm_act] ** 2, axis=1))))
        )
    else:
        k_vi = 0.0

    # Composite distance score (lower is closer to ideal locked distance)
    comp_score = float(
        w.mid_margin * abs(mid_margin_db - target_mid_margin_db)
        + w.hf_forward * max(0.0, hf_forward_db - 0.5)
        + w.micro_instability * abs(micro_instability_db - target_micro_dyn_db)
        + w.spatial_dryness * abs(spatial_dryness_db) * 0.4
    )

    auto_min = float(np.min(automation_curve_db)) if automation_curve_db is not None and automation_curve_db.size else 0.0
    auto_max = float(np.max(automation_curve_db)) if automation_curve_db is not None and automation_curve_db.size else 0.0

    ext_fields = (
        _stage1_distance_extensions(
            vd=vd,
            v_side=v_side,
            sr=sr,
            target_wet_ratio=target_wet_ratio,
            fx_wet_stereo=fx_wet_stereo,
            raw_vocal_mono=raw_vocal_mono,
            onset_times_s=onset_times_s,
            direct_dry_mono=direct_dry_mono,
        )
        if compute_extensions
        else {}
    )
    tel = DistanceTelemetry(
        mid_margin_db=round(mid_margin_db, 2),
        hf_forward_db=round(hf_forward_db, 2),
        micro_instability_db=round(micro_instability_db, 2),
        spatial_dryness_db=round(spatial_dryness_db, 2),
        composite_distance_score=round(comp_score, 3),
        distance_stability_std_db=round(stability_std, 2),
        k_vi_lu=round(k_vi, 2),
        automation_min_db=round(auto_min, 2),
        automation_max_db=round(auto_max, 2),
        cue_weights=w,
        **ext_fields,
    )
    return tel, frame_forwardness_db


def _active_samples_from_dry(dry: np.ndarray, sr: int) -> np.ndarray:
    """Sample-level singing-active mask from the dry vocal (20 ms frames, 10 ms hop, noise-floor gate)."""
    win = max(16, round(sr * 0.020))
    hop = max(8, round(sr * 0.010))
    n = dry.size
    rms = _frame_rms_db(dry, sr, win_ms=20.0, hop_ms=10.0)
    act_f = rms > _noise_floor_gate_db(rms, rel_drop_db=22.0, floor_margin_db=6.0)
    lead = max(0, win // 2 - hop // 2)
    sm = np.concatenate([np.full(lead, act_f[0], dtype=bool), np.repeat(act_f, hop)])[:n]
    if sm.size < n:
        sm = np.pad(sm, (0, n - sm.size), mode="edge")
    return sm


def _ratio_db(num: float, den: float) -> float:
    return float(np.clip(10.0 * np.log10(max(num, 1e-30) / max(den, 1e-30)), -120.0, 60.0))


def _stage1_distance_extensions(
    *,
    vd: np.ndarray,
    v_side: np.ndarray,
    sr: int,
    target_wet_ratio: float,
    fx_wet_stereo: np.ndarray | None,
    raw_vocal_mono: np.ndarray | None,
    onset_times_s: np.ndarray | None,
    direct_dry_mono: np.ndarray | None,
) -> dict[str, float]:
    """Onset-transient and direct wet/dry telemetry (Stage 1, measurement only)."""
    dd = _to_mono(direct_dry_mono) if direct_dry_mono is not None else vd
    out: dict[str, float] = {}

    # --- Onset transient ratios (processed dry, latency-aligned to the raw vocal when given) ---
    rv = _to_mono(raw_vocal_mono) if raw_vocal_mono is not None else None
    if onset_times_s is None:
        onset_times_s = detect_vocal_onsets(rv if rv is not None else dd, sr)
    on_t = np.asarray(onset_times_s, dtype=np.float64).ravel()
    gain_hf = gain_bb = 0.0
    if rv is not None:
        m = min(rv.size, dd.size)
        lag = align_signal_lag(rv[:m], dd[:m], sr)
        proc = measure_onset_ratios(shift_aligned(dd[:m], lag), sr, on_t)
        raw_r = measure_onset_ratios(rv[:m], sr, on_t)
        if proc["n_valid_hf"] >= 2 and raw_r["n_valid_hf"] >= 2:
            gain_hf = proc["hf_med_db"] - raw_r["hf_med_db"]
        if proc["n_valid_bb"] >= 2 and raw_r["n_valid_bb"] >= 2:
            gain_bb = proc["bb_med_db"] - raw_r["bb_med_db"]
    else:
        proc = measure_onset_ratios(dd, sr, on_t)
    out["onset_ratio_hf_db"] = round(float(proc["hf_med_db"]), 2)
    out["onset_ratio_bb_db"] = round(float(proc["bb_med_db"]), 2)
    out["chain_onset_gain_hf_db"] = round(float(gain_hf), 2)
    out["chain_onset_gain_bb_db"] = round(float(gain_bb), 2)

    # --- Direct wet/dry ratio on singing-active vs gap samples ---
    if fx_wet_stereo is not None:
        wet = _to_stereo_2xn(fx_wet_stereo)
        m = min(wet.shape[1], dd.size)
        wet_p = 0.5 * (wet[0, :m] ** 2 + wet[1, :m] ** 2)
    else:
        m = min(v_side.size, dd.size)
        wet_p = 2.0 * v_side[:m] ** 2  # same Side-channel wet proxy as the legacy spatial cue
    dry = dd[:m]
    act = _active_samples_from_dry(dry, sr) if m >= sr // 10 else np.zeros(m, dtype=bool)
    n_act = int(np.count_nonzero(act))
    n_gap = m - n_act
    if n_act >= max(1, sr // 20):
        dry_p = dry * dry
        e_dry_act = float(np.mean(dry_p[act]))
        e_wet_act = float(np.mean(wet_p[act]))
        out["wet_ratio_active_db"] = round(_ratio_db(e_wet_act, e_dry_act), 2)
        if n_gap >= max(1, sr // 20):
            out["wet_ratio_gap_db"] = round(_ratio_db(float(np.mean(wet_p[~act])), e_dry_act), 2)
        frac = float(np.clip(e_wet_act / max(e_dry_act + e_wet_act, 1e-30), 0.001, 0.95))
        out["spatial_dryness_direct_db"] = round(float(10.0 * np.log10(target_wet_ratio / frac)), 2)
    return out
