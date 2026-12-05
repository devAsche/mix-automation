"""Reversible, non-invasive perceptual & physical mix-blend metrics for v9 evaluation.

Implements previously untested psychoacoustic and physical indicators to audit whether metrics
agree with human ear judgments BEFORE modifying any v9 DSP chain:
  1. Upward-masking ERB specific loudness (ISO 532-2 / Moore-Glasberg approximation) &
     Masked-to-Unmasked Ratio (MUR, Aichinger AES).
  2. Glimpse Ratio (Cooke 2006) in speech intelligibility & high-articulation bands.
  3. Per-band 10/50/90% spectral percentile distributions (Tonal Balance style) &
     instantaneous harmonic collision index.
  4. Band-wise crest factor delta, short-term loudness range ratio, syllable transient
     sharpness (粒立ち), and vocal-vs-backing temporal envelope coupling.
  5. Spatial integration: band-wise Interaural Cross-Correlation (IACC, +-1 ms lag) plus
     direct-to-reverberant ratio (DRR) and early-to-late clarity proxy (C50_proxy).
  6. Optional graceful hooks for pretrained OSS evaluators (Meta Audiobox Aesthetics,
     Cadenza/pyclarity HASPI/HAAQI) without adding mandatory heavy dependencies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage, signal

from mix_automation.v8 import dsp as v8_dsp
from mix_automation.v8.metrics._core import HOP, N_FFT

EPS = 1e-12

TONAL_BANDS_HZ: dict[str, tuple[float, float]] = {
    "low": (60.0, 200.0),
    "lowmid": (200.0, 650.0),
    "mid": (650.0, 1600.0),
    "uppermid": (1600.0, 5000.0),
    "air": (5000.0, 14000.0),
}

IACC_BANDS_HZ: dict[str, tuple[float, float]] = {
    "lowmid": (200.0, 650.0),
    "mid": (650.0, 2500.0),
    "high": (2500.0, 8000.0),
}


def _hz_to_erb(f_hz: np.ndarray | float) -> np.ndarray:
    return 21.4 * np.log10(0.00437 * np.asarray(f_hz, dtype=np.float64) + 1.0)


def _erb_to_hz(erb: np.ndarray | float) -> np.ndarray:
    return (10.0 ** (np.asarray(erb, dtype=np.float64) / 21.4) - 1.0) / 0.00437


def _middle_ear_weight_pow(freqs_hz: np.ndarray) -> np.ndarray:
    """Smooth outer/middle-ear sensitivity power curve (peaking 2-4 kHz, rolling off lows/air)."""
    f = np.maximum(freqs_hz, 20.0)
    # Approximate ISO 226 / ANSI S3.4 middle-ear transfer in dB
    low_roll = -14.0 * np.maximum(0.0, np.log2(220.0 / f))
    ear_canal = 5.5 * np.exp(-0.5 * ((np.log2(f / 3200.0)) / 0.72) ** 2)
    hi_roll = -10.0 * np.maximum(0.0, np.log2(f / 9500.0)) ** 1.4
    db = np.clip(low_roll + ear_canal + hi_roll, -40.0, 8.0)
    return 10.0 ** (db / 10.0)


def _build_erb_filterbank(
    freqs: np.ndarray,
    n_bands: int = 32,
    f_min: float = 80.0,
    f_max: float = 14000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (weights [B, F], center_hz [B], center_erb [B]) triangular ERB filterbank."""
    e_lo = float(_hz_to_erb(f_min))
    e_hi = float(_hz_to_erb(min(f_max, float(freqs[-1]) * 0.96)))
    edges_erb = np.linspace(e_lo, e_hi, n_bands + 2)
    edges_hz = _erb_to_hz(edges_erb)
    w = np.zeros((n_bands, len(freqs)), dtype=np.float64)
    for b in range(n_bands):
        f0, fc, f1 = edges_hz[b], edges_hz[b + 1], edges_hz[b + 2]
        up = np.clip((freqs - f0) / max(fc - f0, 1e-6), 0.0, 1.0)
        dn = np.clip((f1 - freqs) / max(f1 - fc, 1e-6), 0.0, 1.0)
        tri = np.minimum(up, dn)
        s = float(np.sum(tri))
        if s > 1e-12:
            w[b] = tri / s
    return w, edges_hz[1:-1], edges_erb[1:-1]


def _erb_spreading_matrix(center_erb: np.ndarray) -> np.ndarray:
    """Asymmetric ERB spreading matrix capturing upward spread of masking (low masks high)."""
    diff = center_erb[:, None] - center_erb[None, :]  # target - source
    # Lower slope (source > target): steep -27 dB/ERB
    # Upper slope (target > source): shallower -14 dB/ERB (upward spread of masking!)
    slope_db = np.where(diff >= 0.0, -14.0 * diff, 27.0 * diff)
    s_mat = 10.0 ** (np.clip(slope_db, -80.0, 0.0) / 10.0)
    s_mat /= np.maximum(np.sum(s_mat, axis=1, keepdims=True), EPS)
    return s_mat


def _stft_pow(x_mono: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    win = np.hanning(N_FFT).astype(np.float64)
    freqs, _, z = signal.stft(
        np.asarray(x_mono, dtype=np.float64),
        fs=sr,
        window=win,
        nperseg=N_FFT,
        noverlap=N_FFT - HOP,
        boundary="zeros",
        padded=True,
    )
    scale = 2.0 / max(float(np.sum(win**2)), EPS)
    return freqs, (np.abs(z) ** 2) * scale


def _safe_bandpass(x: np.ndarray, lo_hz: float, hi_hz: float, sr: int) -> np.ndarray:
    nyq = 0.5 * sr
    lo = max(20.0, min(lo_hz, nyq * 0.85))
    hi = max(lo + 40.0, min(hi_hz, nyq * 0.92))
    if x.shape[-1] < 64 or lo >= hi:
        return np.zeros_like(x, dtype=np.float64)
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return signal.sosfilt(sos, np.asarray(x, dtype=np.float64), axis=-1)


def _active_sample_mask_from_frames(frame_mask: np.ndarray, n: int) -> np.ndarray:
    sm = np.zeros(n, dtype=bool)
    for idx in np.flatnonzero(frame_mask):
        sm[int(idx) * HOP : min(n, int(idx) * HOP + N_FFT)] = True
    return sm


def compute_masking_and_glimpse(
    vocal_mono: np.ndarray,
    inst_mono: np.ndarray,
    sr: int,
    active_frame_mask: np.ndarray,
) -> dict[str, float]:
    """Compute upward-masking MUR (Aichinger), ERB margins, and Glimpse Ratios (Cooke 2006)."""
    freqs, pv = _stft_pow(vocal_mono, sr)
    _, pi = _stft_pow(inst_mono, sr)
    n_fr = min(pv.shape[1], pi.shape[1], len(active_frame_mask))
    m = np.asarray(active_frame_mask[:n_fr], dtype=bool)
    if int(np.count_nonzero(m)) < 4:
        return {
            "mur_full": 0.0,
            "mur_intelligibility": 0.0,
            "glimpse_ratio_3db_full": 0.0,
            "glimpse_ratio_0db_full": 0.0,
            "glimpse_ratio_3db_hi": 0.0,
            "erb_margin_lowmid_db": 0.0,
            "erb_margin_mid_db": 0.0,
            "erb_margin_uppermid_db": 0.0,
        }

    pv_a = pv[:, :n_fr][:, m]
    pi_a = pi[:, :n_fr][:, m]
    me_w = _middle_ear_weight_pow(freqs)[:, None]
    fb, fc_hz, fc_erb = _build_erb_filterbank(freqs, n_bands=32)
    spread = _erb_spreading_matrix(fc_erb)

    # ERB band power with outer/middle-ear weighting -> asymmetric spreading (upward masking!)
    ev_raw = fb @ (pv_a * me_w)
    ei_raw = fb @ (pi_a * me_w)
    ev_exc = spread @ ev_raw
    ei_exc = spread @ ei_raw

    # Specific loudness (ISO 532-2 compressive power law alpha = 0.23)
    alpha = 0.23
    n_unmasked = np.maximum(ev_exc, 0.0) ** alpha
    n_partial = np.maximum(0.0, (ev_exc + ei_exc) ** alpha - (ei_exc**alpha))

    mur_full = float(np.sum(n_partial) / max(float(np.sum(n_unmasked)), EPS))
    sel_int = (fc_hz >= 300.0) & (fc_hz <= 6000.0)
    sel_hi = (fc_hz >= 1600.0) & (fc_hz <= 6000.0)
    mur_int = float(
        np.sum(n_partial[sel_int]) / max(float(np.sum(n_unmasked[sel_int])), EPS)
    )

    # Local excited SNR (dB) per ERB time-frequency bin -> Cooke (2006) Glimpse Ratio
    snr_db = 10.0 * np.log10((ev_exc + EPS) / (ei_exc + EPS))
    glimpse_3_full = float(np.mean(snr_db[sel_int] >= 3.0))
    glimpse_0_full = float(np.mean(snr_db[sel_int] >= 0.0))
    glimpse_3_hi = float(np.mean(snr_db[sel_hi] >= 3.0))

    def _band_margin(lo: float, hi: float) -> float:
        sel = (fc_hz >= lo) & (fc_hz < hi)
        if not np.any(sel):
            return 0.0
        return float(np.median(snr_db[sel]))

    return {
        "mur_full": round(mur_full, 4),
        "mur_intelligibility": round(mur_int, 4),
        "glimpse_ratio_3db_full": round(glimpse_3_full, 4),
        "glimpse_ratio_0db_full": round(glimpse_0_full, 4),
        "glimpse_ratio_3db_hi": round(glimpse_3_hi, 4),
        "erb_margin_lowmid_db": round(_band_margin(200.0, 650.0), 2),
        "erb_margin_mid_db": round(_band_margin(650.0, 1600.0), 2),
        "erb_margin_uppermid_db": round(_band_margin(1600.0, 5000.0), 2),
    }


def compute_tonal_percentiles_and_collision(
    vocal_mono: np.ndarray,
    inst_mono: np.ndarray,
    sr: int,
    active_frame_mask: np.ndarray,
) -> dict[str, Any]:
    """Compute 10/50/90% vocal-vs-backing spectral distributions & harmonic collision index."""
    freqs, pv = _stft_pow(vocal_mono, sr)
    _, pi = _stft_pow(inst_mono, sr)
    n_fr = min(pv.shape[1], pi.shape[1], len(active_frame_mask))
    m = np.asarray(active_frame_mask[:n_fr], dtype=bool)
    if int(np.count_nonzero(m)) < 4:
        return {
            "bands_vi_percentiles": {},
            "lowmid_p50_excess_vs_uppermid_db": 0.0,
            "uppermid_p90_spike_db": 0.0,
            "harmonic_collision_index": 0.0,
        }

    pv_a = pv[:, :n_fr][:, m]
    pi_a = pi[:, :n_fr][:, m]
    bands_out: dict[str, dict[str, float]] = {}
    for name, (lo, hi) in TONAL_BANDS_HZ.items():
        sel = (freqs >= lo) & (freqs < hi)
        ev = np.sum(pv_a[sel], axis=0)
        ei = np.sum(pi_a[sel], axis=0)
        vi_db = 10.0 * np.log10((ev + EPS) / (ei + EPS))
        p10, p50, p90 = np.percentile(vi_db, [10, 50, 90])
        bands_out[name] = {
            "p10_db": round(float(p10), 2),
            "p50_db": round(float(p50), 2),
            "p90_db": round(float(p90), 2),
            "spread_db": round(float(p90 - p10), 2),
        }

    lm_excess = bands_out["lowmid"]["p50_db"] - bands_out["uppermid"]["p50_db"]

    # Momentary harshness spike in 2-5 kHz (p90 minus p50 of vocal relative to fullband vocal)
    sel_2_5k = (freqs >= 2000.0) & (freqs < 5000.0)
    sel_tot = (freqs >= 150.0) & (freqs < 12000.0)
    rel_2_5k = 10.0 * np.log10(
        (np.sum(pv_a[sel_2_5k], axis=0) + EPS) / (np.sum(pv_a[sel_tot], axis=0) + EPS)
    )
    um_spike = float(np.percentile(rel_2_5k, 90) - np.percentile(rel_2_5k, 50))

    # Instantaneous fine-bin harmonic collision in 250-4500 Hz (0 = disjoint, 1 = identical bins)
    sel_col = (freqs >= 250.0) & (freqs <= 4500.0)
    v_c = pv_a[sel_col]
    i_c = pi_a[sel_col]
    num = np.sum(np.sqrt(v_c * i_c), axis=0)
    den = np.sqrt(np.sum(v_c, axis=0) * np.sum(i_c, axis=0)) + EPS
    collision = float(np.median(num / den))

    return {
        "bands_vi_percentiles": bands_out,
        "lowmid_p50_excess_vs_uppermid_db": round(float(lm_excess), 2),
        "uppermid_p90_spike_db": round(um_spike, 2),
        "harmonic_collision_index": round(collision, 4),
    }


def compute_dynamics_and_articulation(
    vocal_mono: np.ndarray,
    inst_mono: np.ndarray,
    sr: int,
    active_frame_mask: np.ndarray,
) -> dict[str, float]:
    """Compute band-wise crest delta, LRA ratio, syllable granularity (粒立ち), & env coupling."""
    n = min(len(vocal_mono), len(inst_mono))
    v = np.asarray(vocal_mono[:n], dtype=np.float64)
    ins = np.asarray(inst_mono[:n], dtype=np.float64)
    sm = _active_sample_mask_from_frames(active_frame_mask, n)
    if int(np.count_nonzero(sm)) < sr // 4:
        return {
            "crest_delta_lowmid_db": 0.0,
            "crest_delta_mid_db": 0.0,
            "crest_delta_uppermid_db": 0.0,
            "lra_ratio_400ms": 1.0,
            "distance_iqr_1s_db": 0.0,
            "articulation_onset_slope_db": 0.0,
            "articulation_hi_crest_db": 0.0,
            "envelope_corr_500ms": 0.0,
        }

    def _band_crest(sig: np.ndarray, lo: float, hi: float) -> float:
        bp = _safe_bandpass(sig, lo, hi, sr)[sm]
        rms = float(np.sqrt(np.mean(bp**2) + EPS))
        pk = float(np.percentile(np.abs(bp), 99.5))
        return float(20.0 * np.log10((pk + EPS) / (rms + EPS)))

    cf_lm = _band_crest(v, 200.0, 650.0) - _band_crest(ins, 200.0, 650.0)
    cf_m = _band_crest(v, 650.0, 1600.0) - _band_crest(ins, 650.0, 1600.0)
    cf_um = _band_crest(v, 1600.0, 5000.0) - _band_crest(ins, 1600.0, 5000.0)

    # Articulation / 粒立ち: broadband transient crest + 15 ms active-sung onset-to-body ratio
    hop20 = max(128, round(0.02 * sr))
    nf20 = max(1, n // hop20)
    sm20 = np.mean(sm[: nf20 * hop20].reshape(nf20, hop20), axis=1) > 0.5
    v_hi = _safe_bandpass(v, 1500.0, 6000.0, sr)
    hi_rms = np.sqrt(np.mean(v_hi[: nf20 * hop20].reshape(nf20, hop20) ** 2, axis=1) + EPS)
    hi_db = 20.0 * np.log10(hi_rms)
    # Only evaluate active sung frames (within 24 dB of active peak) so silence jumps don't skew
    if np.any(sm20):
        sung20 = sm20 & (hi_db >= (float(np.percentile(hi_db[sm20], 95)) - 24.0))
    else:
        sung20 = sm20
    if int(np.count_nonzero(sung20)) >= 6:
        # Onset-to-body contrast (p95 - p50 of 20 ms 1.5-6 kHz energy) directly tracks 粒立ち!
        art_slope = float(np.percentile(hi_db[sung20], 95) - np.percentile(hi_db[sung20], 50))
    else:
        art_slope = 0.0
    # Direct waveform crest on active vocal samples (avoids IIR Gibbs overshoot on clipped peaks)
    v_act = v[sm]
    v_rms = float(np.sqrt(np.mean(v_act**2) + EPS))
    v_pk = float(np.percentile(np.abs(v_act), 99.5))
    art_crest = float(20.0 * np.log10((v_pk + EPS) / (v_rms + EPS)))

    # Short-term K-weighted loudness range (400 ms) & 1 s V-I distance IQR + 500 ms coupling
    kv = v8_dsp.k_weight(np.stack([v, v]), sr)[0]
    ki = v8_dsp.k_weight(np.stack([ins, ins]), sr)[0]
    ev20 = np.mean(kv[: nf20 * hop20].reshape(nf20, hop20) ** 2, axis=1)
    ei20 = np.mean(ki[: nf20 * hop20].reshape(nf20, hop20) ** 2, axis=1)

    ev400 = 10.0 * np.log10(ndimage.uniform_filter1d(ev20, size=20, mode="nearest") + EPS)
    ei400 = 10.0 * np.log10(ndimage.uniform_filter1d(ei20, size=20, mode="nearest") + EPS)
    if int(np.count_nonzero(sm20)) >= 10:
        lra_v = float(np.percentile(ev400[sm20], 90) - np.percentile(ev400[sm20], 10))
        lra_i = float(np.percentile(ei400[sm20], 90) - np.percentile(ei400[sm20], 10))
        lra_ratio = lra_v / max(lra_i, 0.5)
        ev1s = 10.0 * np.log10(ndimage.uniform_filter1d(ev20, size=50, mode="nearest") + EPS)
        ei1s = 10.0 * np.log10(ndimage.uniform_filter1d(ei20, size=50, mode="nearest") + EPS)
        vi_1s = (ev1s - ei1s)[sm20]
        dist_iqr = float(np.percentile(vi_1s, 90) - np.percentile(vi_1s, 10))

        ev500 = ndimage.uniform_filter1d(ev20, size=25, mode="nearest")[sm20]
        ei500 = ndimage.uniform_filter1d(ei20, size=25, mode="nearest")[sm20]
        lv = 10.0 * np.log10(ev500 + EPS)
        li = 10.0 * np.log10(ei500 + EPS)
        if np.std(lv) > 1e-4 and np.std(li) > 1e-4:
            env_corr = float(np.corrcoef(lv, li)[0, 1])
        else:
            env_corr = 0.0
    else:
        lra_ratio, dist_iqr, env_corr = 1.0, 0.0, 0.0

    return {
        "crest_delta_lowmid_db": round(cf_lm, 2),
        "crest_delta_mid_db": round(cf_m, 2),
        "crest_delta_uppermid_db": round(cf_um, 2),
        "lra_ratio_400ms": round(float(lra_ratio), 3),
        "distance_iqr_1s_db": round(float(dist_iqr), 2),
        "articulation_onset_slope_db": round(float(art_slope), 2),
        "articulation_hi_crest_db": round(float(art_crest), 2),
        "envelope_corr_500ms": round(float(env_corr), 3),
    }


def _band_iacc(stereo: np.ndarray, lo_hz: float, hi_hz: float, sr: int, sm: np.ndarray) -> float:
    """Interaural Cross-Correlation (max normalized correlation within +-1 ms interaural lag)."""
    if stereo.ndim == 1 or stereo.shape[0] < 2:
        return 1.0
    bp = _safe_bandpass(stereo, lo_hz, hi_hz, sr)
    l_s = bp[0, sm]
    r_s = bp[1, sm]
    if len(l_s) < 256:
        return 1.0
    l_s = l_s - np.mean(l_s)
    r_s = r_s - np.mean(r_s)
    denom = float(np.sqrt(np.sum(l_s**2) * np.sum(r_s**2)) + EPS)
    if denom <= 1e-10:
        return 1.0
    max_lag = max(1, round(0.001 * sr))
    best = -1.0
    for lag in range(-max_lag, max_lag + 1):
        if lag == 0:
            c = float(np.dot(l_s, r_s)) / denom
        elif lag > 0:
            c = float(np.dot(l_s[lag:], r_s[:-lag])) / denom
        else:
            k = -lag
            c = float(np.dot(l_s[:-k], r_s[k:])) / denom
        if c > best:
            best = c
    return float(np.clip(best, -1.0, 1.0))


def compute_spatial_integration(
    lead_dry_mono: np.ndarray,
    wet_stems: dict[str, np.ndarray],
    inst_stereo: np.ndarray,
    sr: int,
    active_frame_mask: np.ndarray,
    harmony_stereo: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute band-wise IACC (vocal bus vs backing) plus physical DRR and early-to-late C50."""
    n = min(len(lead_dry_mono), inst_stereo.shape[1])
    dry = np.asarray(lead_dry_mono[:n], dtype=np.float64)
    inst = np.asarray(inst_stereo[:, :n], dtype=np.float64)
    sm = _active_sample_mask_from_frames(active_frame_mask, n)
    if int(np.count_nonzero(sm)) < sr // 4:
        return {
            "drr_db": 40.0,
            "early_to_late_c50_db": 40.0,
            "iacc_voc_mid": 1.0,
            "iacc_inst_mid": 1.0,
            "iacc_gap_mid": 0.0,
            "iacc_gap_high": 0.0,
        }

    wet_sum = np.zeros((2, n), dtype=np.float64)
    early_wet = np.zeros((2, n), dtype=np.float64)
    late_wet = np.zeros((2, n), dtype=np.float64)
    for k, w in wet_stems.items():
        arr = np.asarray(w, dtype=np.float64)
        arr = np.stack([arr, arr]) if arr.ndim == 1 else arr
        arr = arr[:, :n] if arr.shape[1] >= n else np.pad(arr, ((0, 0), (0, n - arr.shape[1])))
        wet_sum += arr
        if k in ("room", "doubler"):
            early_wet += arr
        else:
            late_wet += arr

    vb = np.stack([dry, dry]) + wet_sum
    if harmony_stereo is not None:
        h = np.asarray(harmony_stereo, dtype=np.float64)
        h = h[:, :n] if h.shape[1] >= n else np.pad(h, ((0, 0), (0, n - h.shape[1])))
        vb = vb + h

    e_dry = float(np.mean(dry[sm] ** 2))
    e_wet = float(0.5 * np.mean(wet_sum[:, sm] ** 2))
    drr_db = float(10.0 * np.log10((e_dry + EPS) / (e_wet + EPS)))

    early_sig = np.stack([dry, dry]) + early_wet
    e_early = float(0.5 * np.mean(early_sig[:, sm] ** 2))
    e_late = float(0.5 * np.mean(late_wet[:, sm] ** 2))
    c50_proxy = float(10.0 * np.log10((e_early + EPS) / (e_late + EPS)))

    out: dict[str, float] = {
        "drr_db": round(float(np.clip(drr_db, -10.0, 45.0)), 2),
        "early_to_late_c50_db": round(float(np.clip(c50_proxy, -10.0, 45.0)), 2),
    }
    for bname, (lo, hi) in IACC_BANDS_HZ.items():
        iv = _band_iacc(vb, lo, hi, sr, sm)
        ii = _band_iacc(inst, lo, hi, sr, sm)
        out[f"iacc_voc_{bname}"] = round(iv, 3)
        out[f"iacc_inst_{bname}"] = round(ii, 3)
        out[f"iacc_gap_{bname}"] = round(iv - ii, 3)
    return out


_AUDIOBOX_PREDICTOR: Any = None


def _select_active_stereo_chunks(
    stereo: np.ndarray,
    sr: int,
    chunk_s: float = 15.0,
    max_chunks: int = 3,
) -> list[np.ndarray]:
    """Pick up to `max_chunks` non-overlapping highest-RMS stereo windows."""
    n = stereo.shape[1]
    win = round(chunk_s * sr)
    if n <= win:
        return [stereo]
    step = max(win // 2, sr)
    cands: list[tuple[float, int]] = []
    for s0 in range(0, n - win + 1, step):
        seg = stereo[:, s0 : s0 + win]
        rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2) + EPS))
        cands.append((rms, s0))
    cands.sort(key=lambda t: t[0], reverse=True)
    picked: list[int] = []
    for _rms, s0 in cands:
        if len(picked) >= max_chunks:
            break
        if all(abs(s0 - p) >= int(win * 0.75) for p in picked):
            picked.append(s0)
    picked.sort()
    return [stereo[:, s0 : s0 + win] for s0 in picked]


def _loudness_match_stereo(
    stereo: np.ndarray, sr: int, target_lufs: float = -14.0
) -> np.ndarray:
    """Normalize stereo audio to `target_lufs` (K-weighted) so neural scores ignore master LUFS."""
    x = np.asarray(stereo, dtype=np.float64)
    kw = v8_dsp.k_weight(x, sr)
    cur = v8_dsp.lufs_ungated(float(np.sum(np.mean(kw**2, axis=1))))
    if not np.isfinite(cur) or cur < -65.0:
        return stereo.astype(np.float32)
    y = x * (10.0 ** (float(np.clip(target_lufs - cur, -18.0, 18.0)) / 20.0))
    pk = float(np.max(np.abs(y)))
    if pk > 0.95:
        y = y * (0.95 / pk)
    return y.astype(np.float32)


def try_audiobox_aesthetics(
    master_wav: Path | None,
    *,
    loudness_match_lufs: float | None = -14.0,
) -> dict[str, Any]:
    """Optional hook for Meta Audiobox Aesthetics (-14 LUFS loudness-matched by default)."""
    global _AUDIOBOX_PREDICTOR  # noqa: PLW0603
    if master_wav is None or not Path(master_wav).exists():
        return {"available": False, "reason": "no_master_wav"}
    try:
        import soundfile as sf
        import torch
        from audiobox_aesthetics.infer import initialize_predictor  # type: ignore[import-not-found]
    except ImportError:
        return {"available": False, "reason": "not_installed (pip install audiobox_aesthetics)"}
    try:
        if _AUDIOBOX_PREDICTOR is None:
            _AUDIOBOX_PREDICTOR = initialize_predictor()
        data, sr = sf.read(str(master_wav), dtype="float32", always_2d=True)
        stereo = data.T
        if stereo.shape[0] == 1:
            stereo = np.vstack([stereo, stereo])
        elif stereo.shape[0] > 2:
            stereo = stereo[:2]
        chunks = _select_active_stereo_chunks(stereo, int(sr), chunk_s=15.0, max_chunks=3)
        if loudness_match_lufs is not None:
            chunks = [
                _loudness_match_stereo(c, int(sr), float(loudness_match_lufs)) for c in chunks
            ]
        # audiobox_aesthetics expects key "path" (accepting a Tensor + sample_rate);
        # if a build insists on str path + torchaudio.load, fall back to a soundfile shim.
        batch_t = [{"path": torch.from_numpy(ch.copy()), "sample_rate": int(sr)} for ch in chunks]
        try:
            outs = _AUDIOBOX_PREDICTOR.forward(batch_t)
        except Exception:  # noqa: BLE001
            import torchaudio

            orig_load = torchaudio.load

            def _sf_load(uri: Any, *_a: Any, **_kw: Any) -> tuple[Any, int]:
                d_arr, s_r = sf.read(str(uri), dtype="float32", always_2d=True)
                return torch.from_numpy(d_arr.T.copy()), int(s_r)

            torchaudio.load = _sf_load  # type: ignore[assignment]
            try:
                outs = _AUDIOBOX_PREDICTOR.forward([{"path": str(master_wav)}])
            finally:
                torchaudio.load = orig_load
        keys = sorted(outs[0].keys())
        avg = {k: round(float(np.mean([float(o[k]) for o in outs])), 4) for k in keys}
        return {"available": True, "chunks": len(chunks), **avg}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": f"runtime_error: {exc}"}


def evaluate_mix_perceptual_suite(
    lead_dry_mono: np.ndarray,
    inst_stereo: np.ndarray,
    sr: int,
    *,
    wet_stems: dict[str, np.ndarray] | None = None,
    harmony_stereo: np.ndarray | None = None,
    master_wav: Path | None = None,
    run_pretrained: bool = False,
) -> dict[str, Any]:
    """Run the full reversible perceptual & physical audit suite on one mix render."""
    n = min(len(lead_dry_mono), inst_stereo.shape[1])
    dry = np.asarray(lead_dry_mono[:n], dtype=np.float32)
    inst = np.asarray(inst_stereo[:, :n], dtype=np.float32)
    inst_m = np.mean(inst, axis=0, dtype=np.float32)
    wets = wet_stems or {}

    vb = np.stack([dry, dry]).astype(np.float64)
    for w in wets.values():
        arr = np.asarray(w, dtype=np.float64)
        arr = np.stack([arr, arr]) if arr.ndim == 1 else arr
        arr = arr[:, :n] if arr.shape[1] >= n else np.pad(arr, ((0, 0), (0, n - arr.shape[1])))
        vb += arr
    if harmony_stereo is not None:
        h = np.asarray(harmony_stereo, dtype=np.float64)
        h = h[:, :n] if h.shape[1] >= n else np.pad(h, ((0, 0), (0, n - h.shape[1])))
        vb += h
    vb_mono = np.mean(vb, axis=0).astype(np.float32)

    fmask = v8_dsp.active_mask(dry, sr)
    masking = compute_masking_and_glimpse(vb_mono, inst_m, sr, fmask)
    tonal = compute_tonal_percentiles_and_collision(dry, inst_m, sr, fmask)
    dyn = compute_dynamics_and_articulation(dry, inst_m, sr, fmask)
    spatial = compute_spatial_integration(dry, wets, inst, sr, fmask, harmony_stereo=harmony_stereo)

    kv = v8_dsp.k_weight(vb, sr)
    ki = v8_dsp.k_weight(inst, sr)
    sm = _active_sample_mask_from_frames(fmask, n)
    if np.any(sm):
        ev = float(np.sum(np.mean(kv[:, sm] ** 2, axis=1)))
        ei = float(np.sum(np.mean(ki[:, sm] ** 2, axis=1)))
        k_vi = v8_dsp.lufs_ungated(ev) - v8_dsp.lufs_ungated(ei)
    else:
        k_vi = 0.0

    result: dict[str, Any] = {
        "k_vi_lu": round(float(k_vi), 3),
        "masking_glimpse": masking,
        "tonal_collision": tonal,
        "dynamics_articulation": dyn,
        "spatial_integration": spatial,
    }
    if run_pretrained:
        result["audiobox_aesthetics"] = try_audiobox_aesthetics(master_wav)
    return result
