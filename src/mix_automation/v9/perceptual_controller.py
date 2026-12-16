"""v9.12.0 reversible closed-loop perceptual & physical mix-blend controllers.

Operates strictly inside hard engineering guardrails using the ear-validated metrics from
`perceptual_metrics.py` (`LM-UM(p50)`, `GlmpHi`, `MUR(int)`, `Coll`, `DistIQR`, `DRR`,
`IACC_gap(M)`). Toggleable via `V9Profile.perceptual_closed_loop` (`0.0` = exact v9.11.0).

Four closed-loop controllers:
  1. `solve_closed_loop_tonal_glimpse_eq`: post-chain closed-loop Persistent Q polish EQ
     balancing `LM-UM(p50)` into `[-0.8, +0.5] dB` and `GlmpHi` into `[0.42, 0.49]`.
  2. `harmonic_collision_mid_unmask`: instantaneous fine-bin harmonic collision Mid-only
     backing unmasking (`250-4800 Hz`, Side 100% untouched) mirroring sidechain soothe2.
  3. `closed_loop_distance_stabilizer`: 1-second rolling K-weighted distance controller
     reducing extreme `DistIQR` (e.g. quiet piano intros vs loud choruses) into `<= 4 dB`
     while keeping Studio One `.envelopex` breakpoints 1:1.
  4. `calibrate_spatial_drr_iacc`: closed-loop `DRR` & `IACC_gap(M)` wet-bus calibration
     seating the vocal inside the backing's acoustic room (never too dry, never washed out).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import ndimage, signal

from mix_automation.v8 import correction_eq as ceq
from mix_automation.v8 import dsp as v8_dsp
from mix_automation.v8.metrics._core import HOP, N_FFT
from mix_automation.v9 import perceptual_metrics as pm
from mix_automation.v9.config import density_blend_factor

EPS = 1e-12


def _rbj_peaking_sos(freq_hz: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    a = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * np.pi * min(float(freq_hz), 0.45 * sr) / float(sr)
    cw = float(np.cos(w0))
    alpha = float(np.sin(w0)) / (2.0 * max(float(q), 0.1))
    b = np.array([1.0 + alpha * a, -2.0 * cw, 1.0 - alpha * a], dtype=np.float64)
    den = np.array([1.0 + alpha / a, -2.0 * cw, 1.0 - alpha / a], dtype=np.float64)
    return (np.concatenate([b, den]) / den[0])[None, :]


def _apply_peaking_mono(
    x: np.ndarray, freq_hz: float, gain_db: float, q: float, sr: int
) -> np.ndarray:
    if abs(gain_db) < 0.05:
        return np.asarray(x, dtype=np.float32)
    sos = _rbj_peaking_sos(freq_hz, gain_db, q, sr)
    return signal.sosfilt(sos, np.asarray(x, dtype=np.float64)).astype(np.float32)


def _rbj_high_shelf_sos(freq_hz: float, gain_db: float, sr: int, q: float = 0.71) -> np.ndarray:
    """Audio EQ Cookbook high-shelf biquad as SOS matching Persistent Q HighShelf."""
    a = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * np.pi * float(np.clip(freq_hz, 40.0, 0.45 * sr)) / float(sr)
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * max(float(q), 0.1))
    sq = 2.0 * np.sqrt(a) * alpha
    b0 = a * ((a + 1.0) + (a - 1.0) * cw + sq)
    b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cw)
    b2 = a * ((a + 1.0) + (a - 1.0) * cw - sq)
    a0 = (a + 1.0) - (a - 1.0) * cw + sq
    a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cw)
    a2 = (a + 1.0) - (a - 1.0) * cw - sq
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _apply_high_shelf_mono(
    x: np.ndarray, freq_hz: float, gain_db: float, sr: int, q: float = 0.71
) -> np.ndarray:
    if abs(gain_db) < 0.05:
        return np.asarray(x, dtype=np.float32)
    sos = _rbj_high_shelf_sos(freq_hz, gain_db, sr, q=q)
    return signal.sosfilt(sos, np.asarray(x, dtype=np.float64)).astype(np.float32)


def _peak_excess_hz_in_band(
    vocal_mono: np.ndarray,
    inst_mono: np.ndarray,
    sr: int,
    fmask: np.ndarray,
    lo_hz: float,
    hi_hz: float,
    fallback_hz: float,
) -> float:
    """Find the frequency inside [lo_hz, hi_hz] where vocal exceeds backing most strongly."""
    freqs, pv = pm._stft_pow(vocal_mono, sr)
    _, pi = pm._stft_pow(inst_mono, sr)
    nf = min(pv.shape[1], pi.shape[1], len(fmask))
    m = np.asarray(fmask[:nf], dtype=bool)
    if int(np.count_nonzero(m)) < 4:
        return fallback_hz
    v_spec = np.mean(pv[:, :nf][:, m], axis=1)
    i_spec = np.mean(pi[:, :nf][:, m], axis=1)
    sel = (freqs >= lo_hz) & (freqs <= hi_hz)
    if not np.any(sel):
        return fallback_hz
    ratio = 10.0 * np.log10((v_spec[sel] + EPS) / (i_spec[sel] + EPS))
    ratio_sm = ndimage.uniform_filter1d(ratio, size=min(5, len(ratio)), mode="nearest")
    return float(freqs[sel][int(np.argmax(ratio_sm))])


def _band_10ms_peak_percentiles_dbfs(
    x_mono: np.ndarray,
    fc_hz: float,
    q: float,
    sr: int,
    fmask: np.ndarray,
) -> tuple[float, float, float]:
    """Measure active-region (p50, p75, p90) 10 ms peak dBFS inside a peaking band."""
    bw = float(fc_hz) / max(float(q), 0.25)
    lo = max(80.0, float(fc_hz) - 0.5 * bw)
    hi = min(0.45 * sr, float(fc_hz) + 0.5 * bw)
    bp = np.abs(pm._safe_bandpass(np.asarray(x_mono, dtype=np.float64), lo, hi, sr))
    n = len(bp)
    sm = pm._active_sample_mask_from_frames(fmask, n)
    hop = max(64, int(0.01 * sr))
    nf = n // hop
    if nf < 12:
        return -30.0, -24.0, -19.0
    sm10 = np.mean(sm[: nf * hop].reshape(nf, hop), axis=1) > 0.5
    pk_db = 20.0 * np.log10(np.max(bp[: nf * hop].reshape(nf, hop), axis=1) + EPS)
    if int(np.count_nonzero(sm10)) >= 8:
        act = pk_db[sm10]
    else:
        act = pk_db[pk_db > (float(np.max(pk_db)) - 35.0)]
    if len(act) < 6:
        return -30.0, -24.0, -19.0
    p50, p75, p90 = np.percentile(act, [50, 75, 90])
    return float(p50), float(p75), float(p90)


# ---- 1. Closed-Loop Post-Chain Tonal & Glimpse Polish EQ (live Persistent Q)


def solve_closed_loop_tonal_glimpse_eq(
    lead_post_chain: np.ndarray,
    inst_stereo: np.ndarray,
    sr: int,
    *,
    backing_density: float = 0.5,
    target_k_vi_lu: float | None = None,
    max_lowmid_cut_db: float = 3.5,
    max_lowmid_boost_db: float = 1.6,
    max_glimpse_boost_db: float = 1.8,
    max_glimpse_cut_db: float = 1.2,
    max_air_shelf_db: float = 0.0,
    adaptive_dyn_guard: bool = True,
    clean_subtractive: bool = False,
    n_iters: int = 3,
    voice: str = ceq.DEFAULT_VOICE,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Iteratively solve a bounded 2-3 band Persistent Q polish EQ on the post-chain vocal.

    Targets ear-validated `perceptual_metrics`:
      - `lowmid_p50_excess_vs_uppermid_db` (`LM-UM(p50)`) inside `[-0.8, +0.4] dB`
      - `glimpse_ratio_3db_hi` (`GlmpHi`) toward `[0.42, 0.49]` without excessive p90 spikes
      - Optional v9.16.0 backing-matched 7 kHz air blend shelf (`max_air_shelf_db > 0`) keeping
        `air` V-I p50 inside `[-2.2, +0.4] dB` (tucks bright sheen over warm dark backings,
        restores air on muffled/dark recordings).
    Returns `(preview_audio, persistent_q_cfg, diagnostics)`.
    """
    air_cap = float(max(0.0, max_air_shelf_db))
    if clean_subtractive:
        if air_cap > 0.05:
            # v9.16.0: single-authority closed-loop EQ needs real headroom (avoid 6/6 saturation!)
            max_lowmid_cut_db = max(float(max_lowmid_cut_db), 3.8)
            max_glimpse_boost_db = max(float(max_glimpse_boost_db), 2.8)
        else:
            # Exact v9.15.0 reversibility when cl_air_shelf_max_db == 0.0
            max_lowmid_cut_db = min(float(max_lowmid_cut_db), 2.4)
            max_glimpse_boost_db = min(float(max_glimpse_boost_db), 1.5)

    n = min(len(lead_post_chain), inst_stereo.shape[1])
    x0 = np.asarray(lead_post_chain[:n], dtype=np.float32)
    inst_m = np.mean(inst_stereo[:, :n], axis=0, dtype=np.float32)
    fmask = v8_dsp.active_mask(x0, sr)
    if int(np.count_nonzero(fmask)) < 8:
        flat_cfg = ceq.validate(
            {
                "format": ceq.FORMAT,
                "voice": voice,
                "plugin": ceq.PLUGIN,
                "source": {"auto": "v9.12.closed_loop_tonal_glimpse_eq", "skipped": True},
                "global": {},
                "bands": [],
            }
        )
        return x0, flat_cfg, {"enabled": False}

    # Place vocal at the true final target_k_vi_lu before measuring GlmpHi / MUR(int)
    # (otherwise unplaced +3..+5 LU vocal makes GlmpHi look artificially high!)
    x_eval0 = x0
    eval_gain_db = 0.0
    if target_k_vi_lu is not None:
        sm_eq = pm._active_sample_mask_from_frames(fmask, n)
        if np.any(sm_eq):
            kv_eq = v8_dsp.k_weight(np.stack([x0, x0]), sr)
            ki_eq = v8_dsp.k_weight(inst_stereo[:, :n], sr)
            cur_kvi = v8_dsp.lufs_ungated(
                float(np.sum(np.mean(kv_eq[:, sm_eq] ** 2, axis=1)))
            ) - v8_dsp.lufs_ungated(float(np.sum(np.mean(ki_eq[:, sm_eq] ** 2, axis=1))))
            eval_gain_db = float(np.clip(float(target_k_vi_lu) - cur_kvi, -12.0, 12.0))
            x_eval0 = (x0.astype(np.float64) * (10.0 ** (eval_gain_db / 20.0))).astype(np.float32)

    # Measure before state at true target placement level
    tc0 = pm.compute_tonal_percentiles_and_collision(x_eval0, inst_m, sr, fmask)
    mg0 = pm.compute_masking_and_glimpse(x_eval0, inst_m, sr, fmask)

    if float(tc0["lowmid_p50_excess_vs_uppermid_db"]) < -2.2 and max_lowmid_boost_db > 0.05:
        lm_hz = 310.0
    else:
        lm_hz = float(
            np.clip(
                _peak_excess_hz_in_band(x0, inst_m, sr, fmask, 240.0, 520.0, 340.0), 250.0, 500.0
            )
        )
    t_dens = density_blend_factor(backing_density)
    glmp_hz = round(2900.0 + 400.0 * t_dens, 1)  # 2.9 kHz ballad -> 3.3 kHz dense rock
    target_lm_um = -0.15
    target_glmp_hi = 0.43 + 0.04 * t_dens  # 0.43 ballad -> 0.47 dense rock

    lm_gain = 0.0
    um_gain = 0.0
    air_gain = 0.0
    air_hz = 7000.0
    y_eval = x_eval0.copy()

    for _ in range(max(1, n_iters)):
        tc = pm.compute_tonal_percentiles_and_collision(y_eval, inst_m, sr, fmask)
        mg = pm.compute_masking_and_glimpse(y_eval, inst_m, sr, fmask)
        lm_ex = float(tc["lowmid_p50_excess_vs_uppermid_db"])
        glmp_hi = float(mg["glimpse_ratio_3db_hi"])
        spike = float(tc["uppermid_p90_spike_db"])
        air_p50 = float((tc.get("bands_vi_percentiles") or {}).get("air", {}).get("p50_db", -1.0))

        # Step 1: Trim low-mid bloat (> +0.4 dB) or gently restore thin low-mid deficit (< -2.2 dB)
        d_lm = 0.0
        if lm_ex > 0.4:
            d_lm = -0.75 * (lm_ex - target_lm_um)
        elif lm_ex < -2.2 and max_lowmid_boost_db > 0.05:
            d_lm = 0.55 * (-1.2 - lm_ex)
        elif lm_ex < -1.8 and lm_gain < -0.3:
            d_lm = 0.50 * (-1.2 - lm_ex)
        lm_gain = float(np.clip(lm_gain + d_lm, -max_lowmid_cut_db, max_lowmid_boost_db))

        # Step 2: Gently lift/tame upper-mid glimpse clarity (guarding against extreme spikes)
        d_um = 0.0
        if glmp_hi < target_glmp_hi - 0.025 and spike < 11.5:
            d_um = 14.0 * (target_glmp_hi - glmp_hi)
        elif glmp_hi > target_glmp_hi + 0.08:
            d_um = -10.0 * (glmp_hi - (target_glmp_hi + 0.06))
        um_gain = float(np.clip(um_gain + d_um, -max_glimpse_cut_db, max_glimpse_boost_db))

        # Step 3 (v9.16.0): Backing-matched 7 kHz air shelf (tucks sheen over dark backings,
        # restores missing air on dull recordings into Pro Consensus [-2.2, +0.4] dB corridor)
        if air_cap > 0.05:
            d_air = 0.0
            if air_p50 > 0.5:
                d_air = -0.55 * (air_p50 - 0.1)
                air_hz = 6800.0
            elif air_p50 < -2.8 and spike < 11.5:
                d_air = 0.50 * (-2.2 - air_p50)
                air_hz = 7200.0
            air_gain = float(np.clip(air_gain + d_air, -air_cap, air_cap))

        y_eval = _apply_peaking_mono(x_eval0, lm_hz, lm_gain, 1.15, sr)
        y_eval = _apply_peaking_mono(y_eval, glmp_hz, um_gain, 0.95, sr)
        if air_cap > 0.05 and abs(air_gain) >= 0.05:
            y_eval = _apply_high_shelf_mono(y_eval, air_hz, air_gain, sr, q=0.71)

    tc1 = pm.compute_tonal_percentiles_and_collision(y_eval, inst_m, sr, fmask)
    mg1 = pm.compute_masking_and_glimpse(y_eval, inst_m, sr, fmask)
    y = _apply_peaking_mono(x0, lm_hz, lm_gain, 1.15, sr)
    y = _apply_peaking_mono(y, glmp_hz, um_gain, 0.95, sr)
    if air_cap > 0.05 and abs(air_gain) >= 0.35:
        y = _apply_high_shelf_mono(y, air_hz, air_gain, sr, q=0.71)

    bands: list[dict[str, Any]] = []
    idx = 1
    if abs(lm_gain) >= 0.35:
        bands.append(
            {
                "band": idx,
                "enabled": True,
                "type": "Peaking",
                "frequency_hz": round(lm_hz, 1),
                "gain_db": round(lm_gain, 2),
                "q": 1.15,
                "slope_db_oct": None,
                "placement": "Stereo",
                "extra": {},
            }
        )
        idx += 1
    if abs(um_gain) >= 0.35:
        bands.append(
            {
                "band": idx,
                "enabled": True,
                "type": "Peaking",
                "frequency_hz": round(glmp_hz, 1),
                "gain_db": round(um_gain, 2),
                "q": 0.95,
                "slope_db_oct": None,
                "placement": "Stereo",
                "extra": {},
            }
        )
        idx += 1
    if air_cap > 0.05 and abs(air_gain) >= 0.35:
        bands.append(
            {
                "band": idx,
                "enabled": True,
                "type": "HighShelf",
                "frequency_hz": round(air_hz, 1),
                "gain_db": round(air_gain, 2),
                "q": 0.71,
                "slope_db_oct": None,
                "placement": "Stereo",
                "extra": {},
            }
        )
        idx += 1

    # Dynamic high/upper-mid guards tame loud belted climaxes without dulling quiet verses.
    # Measure 10 ms band peaks on `y` (actual work-level signal entering Persistent Q in Python & S1).
    p50_3k, p75_3k, p90_3k = _band_10ms_peak_percentiles_dbfs(y, 3250.0, 2.2, sr, fmask)
    p50_5k, p75_5k, p90_5k = _band_10ms_peak_percentiles_dbfs(y, 5400.0, 1.35, sr, fmask)
    dyn_harsh_thr = round(float(np.clip(p75_3k - 1.5, -28.0, -14.0)), 1) if adaptive_dyn_guard else -21.0
    dyn_high_thr = round(float(np.clip(p75_5k - 2.0, -30.0, -15.0)), 1) if adaptive_dyn_guard else -22.5
    surge_3k = p90_3k - p50_3k
    surge_5k = p90_5k - p50_5k

    dyn_guard_db = 0.0
    if float(tc1["uppermid_p90_spike_db"]) > 4.8 or (adaptive_dyn_guard and surge_3k > 8.5):
        base_r = max((float(tc1["uppermid_p90_spike_db"]) - 4.5) * 0.55, (surge_3k - 7.0) * 0.45 if adaptive_dyn_guard else 0.0)
        dyn_guard_db = round(float(np.clip(base_r, 0.8, 3.2 if adaptive_dyn_guard else 2.2)), 2)
        bands.append(
            {
                "band": idx,
                "enabled": True,
                "type": "Peaking",
                "frequency_hz": 3250.0,
                "gain_db": 0.0,
                "q": 2.2,
                "slope_db_oct": None,
                "placement": "Stereo",
                "extra": {
                    "dynamic": True,
                    "threshold": dyn_harsh_thr,
                    "dynamic_range": dyn_guard_db,
                    "ratio": 3.0 if adaptive_dyn_guard else 2.5,
                    "attack": 6.0,
                    "release": 65.0,
                },
            }
        )
        idx += 1

    # Dynamic 5.4 kHz air-belt guard prevents late-chorus bright vocal detachment
    air_spread = float((tc1.get("bands_vi_percentiles") or {}).get("air", {}).get("spread_db", 0.0))
    dyn_high_belt_db = 0.0
    if (
        air_spread > 18.0
        or float(tc1["uppermid_p90_spike_db"]) > 5.5
        or (adaptive_dyn_guard and surge_5k > 8.5)
    ):
        base_hi = max(
            (air_spread - 15.0) * 0.12,
            (surge_5k - 6.5) * 0.50 if adaptive_dyn_guard else 0.0,
        )
        dyn_high_belt_db = round(float(np.clip(base_hi, 1.2, 3.5 if adaptive_dyn_guard else 2.4)), 2)
        bands.append(
            {
                "band": idx,
                "enabled": True,
                "type": "Peaking",
                "frequency_hz": 5400.0,
                "gain_db": 0.0,
                "q": 1.35,
                "slope_db_oct": None,
                "placement": "Stereo",
                "extra": {
                    "dynamic": True,
                    "threshold": dyn_high_thr,
                    "dynamic_range": dyn_high_belt_db,
                    "ratio": 3.0 if adaptive_dyn_guard else 2.4,
                    "attack": 5.0,
                    "release": 70.0,
                },
            }
        )

    diag: dict[str, Any] = {
        "enabled": bool(bands),
        "lowmid_hz": round(lm_hz, 1),
        "lowmid_gain_db": round(lm_gain, 2),
        "glimpse_hz": round(glmp_hz, 1),
        "glimpse_gain_db": round(um_gain, 2),
        "air_shelf_hz": round(air_hz, 1),
        "air_shelf_gain_db": round(air_gain, 2) if air_cap > 0.05 else 0.0,
        "dyn_harsh_guard_db": dyn_guard_db,
        "dyn_harsh_thr_dbfs": dyn_harsh_thr,
        "dyn_high_belt_guard_db": dyn_high_belt_db,
        "dyn_high_belt_thr_dbfs": dyn_high_thr,
        "adaptive_dyn_guard": bool(adaptive_dyn_guard),
        "before_lm_um_p50_db": tc0["lowmid_p50_excess_vs_uppermid_db"],
        "after_lm_um_p50_db": tc1["lowmid_p50_excess_vs_uppermid_db"],
        "before_glmp_hi": mg0["glimpse_ratio_3db_hi"],
        "after_glmp_hi": mg1["glimpse_ratio_3db_hi"],
        "before_mur_int": mg0["mur_intelligibility"],
        "after_mur_int": mg1["mur_intelligibility"],
    }
    cfg = ceq.validate(
        {
            "format": ceq.FORMAT,
            "voice": voice,
            "plugin": ceq.PLUGIN,
            "source": {"auto": "v9.12.closed_loop_tonal_glimpse_eq", **diag},
            "global": {},
            "bands": bands,
        }
    )
    return y, cfg, diag


# ---- 2. Instantaneous Fine-Bin Harmonic Collision Mid Unmasking (Sidechain Soothe2 equivalent)


def harmonic_collision_mid_unmask(
    inst_stereo: np.ndarray,
    vocal_mono: np.ndarray,
    sr: int,
    *,
    max_db: float = 1.9,
    lo_hz: float = 260.0,
    hi_hz: float = 4800.0,
    chorus_env: np.ndarray | None = None,
    verse_scale: float = 0.50,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Carve ONLY instantaneous fine-bin harmonic collisions in backing Mid (Side 100% untouched).

    Directly targets the `harmonic_collision_index` (`sqrt(Pv * Pi)`) so backing harmonics that
    physically clash with vocal harmonics yield smoothly while non-colliding bins stay full.
    """
    inst = np.asarray(inst_stereo, dtype=np.float64)
    if inst.ndim == 1:
        inst = np.stack([inst, inst])
    n = inst.shape[1]
    cap_db = float(np.clip(max_db, 0.0, 2.5))
    if cap_db <= 0.02 or n < N_FFT:
        return inst.astype(np.float32), {"mode": "harmonic_collision_mid", "max_db": 0.0}

    key = np.zeros(n, dtype=np.float64)
    v = np.asarray(vocal_mono, dtype=np.float64)[:n]
    key[: len(v)] = v

    mid = 0.5 * (inst[0] + inst[1])
    side = 0.5 * (inst[0] - inst[1])

    win = np.sqrt(signal.get_window("hann", N_FFT, fftbins=True))
    kw = {
        "fs": sr,
        "window": win,
        "nperseg": N_FFT,
        "noverlap": N_FFT - HOP,
        "boundary": "zeros",
        "padded": True,
    }
    freqs, times, z_m = signal.stft(mid, **kw)
    _, _, z_k = signal.stft(key, **kw)
    p_m = np.abs(z_m) ** 2
    p_k = np.abs(z_k) ** 2

    # Smooth gently across 3 frequency bins (~65 Hz) for transparent harmonic tracking
    p_k_sm = ndimage.uniform_filter1d(p_k, size=3, axis=0, mode="nearest")
    p_m_sm = ndimage.uniform_filter1d(p_m, size=3, axis=0, mode="nearest")

    # Band weight: gentle in 260-850 Hz (0.65x), full in 900-4800 Hz (1.0x)
    lf = np.log2(np.maximum(freqs, 1.0))
    up_lo = 0.5 - 0.5 * np.cos(np.pi * np.clip((lf - (np.log2(lo_hz) - 0.3)) / 0.3, 0.0, 1.0))
    dn_hi = 0.5 + 0.5 * np.cos(np.pi * np.clip((lf - np.log2(hi_hz)) / 0.3, 0.0, 1.0))
    hi_focus = 0.65 + 0.35 * np.clip((lf - np.log2(700.0)) / 0.5, 0.0, 1.0)
    band_w = up_lo * dn_hi * hi_focus

    if chorus_env is not None:
        c = np.asarray(chorus_env, dtype=np.float64)
        c = c[:n] if len(c) >= n else np.pad(c, (0, n - len(c)))
        c_idx = np.clip(np.round(times * sr).astype(int), 0, n - 1)
        sec_mult = verse_scale + (1.0 - verse_scale) * np.clip(c[c_idx], 0.0, 1.0)
    else:
        sec_mult = np.ones(len(times), dtype=np.float64)

    key_tot_db = 10.0 * np.log10(np.sum(p_k, axis=0) + EPS)
    key_on = key_tot_db > (float(np.max(key_tot_db)) - 42.0)

    # Level-normalized per-frame harmonic collision similarity (invariant to pre-balance gain!)
    p_k_pos = np.maximum(p_k_sm, 0.0)
    p_m_pos = np.maximum(p_m_sm, 0.0)
    sel_norm = (freqs >= lo_hz) & (freqs <= hi_hz)
    k_scale = np.mean(p_k_pos[sel_norm], axis=0, keepdims=True) + EPS
    m_scale = np.mean(p_m_pos[sel_norm], axis=0, keepdims=True) + EPS
    pk_n = p_k_pos / k_scale
    pm_n = p_m_pos / m_scale
    geo = np.sqrt(pk_n * pm_n)
    arith = 0.5 * (pk_n + pm_n) + EPS
    coll_bin = np.clip(geo / arith, 0.0, 1.0)
    # Prominent vocal harmonic bins (above -6 dB relative to vocal's own in-band mean)
    v_prom = np.clip((10.0 * np.log10(pk_n + EPS) + 6.0) / 10.0, 0.0, 1.0)

    raw_gr = np.where(
        key_on[None, :],
        (coll_bin**0.7) * v_prom * band_w[:, None] * cap_db * sec_mult[None, :],
        0.0,
    )
    gr_sm = np.minimum(ndimage.uniform_filter1d(raw_gr, size=5, axis=1, mode="nearest"), cap_db)

    g = 10.0 ** (-gr_sm / 20.0)
    ikw = {k: val for k, val in kw.items() if k not in ("boundary", "padded")}
    _, mid_out = signal.istft(z_m * g, **ikw, boundary=True)
    mid_out = mid_out[:n]
    out = np.stack([mid_out + side, mid_out - side]).astype(np.float32)

    on_m = key_on if np.any(key_on) else np.ones_like(key_on, dtype=bool)
    sel_hi = (freqs >= 900.0) & (freqs <= 4400.0)
    mean_gr_hi = float(np.mean(gr_sm[sel_hi][:, on_m])) if np.any(sel_hi) else 0.0
    stats = {
        "mode": "harmonic_collision_mid_unmask",
        "max_db": round(cap_db, 2),
        "verse_scale": round(float(verse_scale), 2),
        "mean_gr_900_4400_db": round(mean_gr_hi, 3),
        "max_gr_db": round(float(np.max(gr_sm)), 3),
    }
    return out, stats


# ---- 3. Calm Two-Tier Distance Controller (Zero Pause-Snap, Strict <= 2 dB/s Slew Cap)


def _slew_limit_1d(curve_db: np.ndarray, dt_s: float, max_rate_db_per_s: float = 2.0) -> np.ndarray:
    """Enforce strict human-fader speed limit (forward + backward zero-phase symmetric pass)."""
    x = np.asarray(curve_db, dtype=np.float64)
    if len(x) <= 1 or max_rate_db_per_s <= 0.0:
        return x.copy()
    step = float(max_rate_db_per_s) * float(dt_s)
    fwd = np.empty_like(x)
    fwd[0] = x[0]
    for i in range(1, len(x)):
        d = x[i] - fwd[i - 1]
        fwd[i] = fwd[i - 1] + np.clip(d, -step, step)
    bwd = np.empty_like(x)
    bwd[-1] = x[-1]
    for i in range(len(x) - 2, -1, -1):
        d = x[i] - bwd[i + 1]
        bwd[i] = bwd[i + 1] + np.clip(d, -step, step)
    return 0.5 * (fwd + bwd)


def calm_two_tier_distance_control(
    lead_mono: np.ndarray,
    inst_stereo: np.ndarray,
    role_rows: Sequence[dict[str, Any]],
    role_faders_db: dict[str, float],
    sr: int,
    tempo_bpm: float = 120.0,
    *,
    section_follow: float = 0.85,
    max_section_cut_db: float = 7.5,
    max_section_boost_db: float = 3.0,
    phrase_strength: float = 0.45,
    max_phrase_cut_db: float = 2.0,
    max_phrase_boost_db: float = 2.0,
    deadband_db: float = 1.0,
    max_slew_db_per_s: float = 2.0,
    quiet_bias_lu: float = -0.85,
    verse_bias_lu: float = -0.55,
    prechorus_bias_lu: float = -0.25,
    chorus_bias_lu: float = 0.35,
    max_total_swing_db: float | None = None,
) -> tuple[np.ndarray, dict[str, list[tuple[float, float]]], dict[str, Any]]:
    """Stabilize song distance smoothly without fader chattering or pause-reset pumping.

    Tier 1 (Per-Section Static Offset): aligns each section (e.g. quiet piano intro vs verse
      vs chorus) once with silky 1.0-1.8 s boundary crossfades; rock-solid inside each section.
    Tier 2 (Ultra-Gentle Macro Phrase Ride): slow 2.5 s backing ref + 1.2 s vocal ref,
      +-1.0 dB deadband, bounded [-2.0, +2.0] dB, interpolated cleanly across ALL pauses
      (never snaps to 0 dB between words), and strictly slew-limited to <= 2.0 dB/s!
    """
    from mix_automation.v8.sections import ramped_steps
    from mix_automation.v9 import s1_automation as sa

    x0 = np.asarray(lead_mono, dtype=np.float64)
    n = len(x0)
    inst = np.asarray(inst_stereo, dtype=np.float64)
    if inst.ndim == 1:
        inst = np.stack([inst, inst])
    inst = inst[:, :n] if inst.shape[1] >= n else np.pad(inst, ((0, 0), (0, n - inst.shape[1])))

    empty_pts = {r: [(0.0, round(float(f), 3))] for r, f in role_faders_db.items()}
    if n < sr or not role_rows:
        return x0.astype(np.float32), empty_pts, {"enabled": False}

    fmask = v8_dsp.active_mask(x0, sr)
    sm = pm._active_sample_mask_from_frames(fmask, n)
    hop20 = max(128, round(0.02 * sr))
    nf20 = max(1, n // hop20)
    dt = hop20 / float(sr)
    sm20 = np.mean(sm[: nf20 * hop20].reshape(nf20, hop20), axis=1) > 0.5
    if int(np.count_nonzero(sm20)) < 12:
        return x0.astype(np.float32), empty_pts, {"enabled": False}

    kv0 = v8_dsp.k_weight(np.stack([x0, x0]), sr)
    ki = v8_dsp.k_weight(inst, sr)
    ev20_0 = np.mean(kv0[0, : nf20 * hop20].reshape(nf20, hop20) ** 2, axis=1)
    ki_sq = 0.5 * (ki[0, : nf20 * hop20] ** 2 + ki[1, : nf20 * hop20] ** 2)
    ei20 = np.mean(ki_sq.reshape(nf20, hop20), axis=1)

    ev1s_0 = 10.0 * np.log10(ndimage.uniform_filter1d(ev20_0, size=50, mode="nearest") + EPS)
    ei1s = 10.0 * np.log10(ndimage.uniform_filter1d(ei20, size=50, mode="nearest") + EPS)
    before_iqr = float(
        np.percentile((ev1s_0 - ei1s)[sm20], 90) - np.percentile((ev1s_0 - ei1s)[sm20], 10)
    )

    # --- Tier 1: Rock-solid per-section static offset ---
    sec_vi: list[float | None] = []
    sec_wt: list[float] = []
    for row in role_rows:
        rn = row.get("mix_role")
        s0 = max(0, round(float(row["t0"]) * sr))
        s1 = min(n, round(float(row["t1"]) * sr))
        m_s = sm[s0:s1]
        if not rn or int(np.count_nonzero(m_s)) < round(0.8 * sr):
            sec_vi.append(None)
            sec_wt.append(0.0)
            continue
        ev_s = float(np.sum(np.mean(kv0[:, s0:s1][:, m_s] ** 2, axis=1)))
        ei_s = float(np.sum(np.mean(ki[:, s0:s1][:, m_s] ** 2, axis=1)))
        sec_vi.append(v8_dsp.lufs_ungated(ev_s) - v8_dsp.lufs_ungated(ei_s))
        sec_wt.append(float(np.count_nonzero(m_s)) / sr)

    # Anchor baseline to chorus & prechorus sections when available
    anchor_pairs = [
        (vi, w)
        for row, vi, w in zip(role_rows, sec_vi, sec_wt, strict=True)
        if vi is not None and w > 0 and row.get("mix_role") in ("chorus", "prechorus")
    ]
    if not anchor_pairs:
        anchor_pairs = [(vi, w) for vi, w in zip(sec_vi, sec_wt, strict=True) if vi is not None]
    if not anchor_pairs:
        return x0.astype(np.float32), empty_pts, {"enabled": False}

    eff_sec_cut = float(max_section_cut_db)
    eff_sec_boost = float(max_section_boost_db)
    eff_phr_cut = float(max_phrase_cut_db)
    eff_phr_boost = float(max_phrase_boost_db)
    if max_total_swing_db is not None:
        sw = max(0.5, float(max_total_swing_db))
        eff_sec_cut = min(eff_sec_cut, 0.70 * sw)
        eff_sec_boost = min(eff_sec_boost, 0.70 * sw)
        eff_phr_cut = min(eff_phr_cut, 0.50 * sw)
        eff_phr_boost = min(eff_phr_boost, 0.50 * sw)

    ref_vi = sum(v * w for v, w in anchor_pairs) / max(sum(w for _, w in anchor_pairs), 1e-6)
    sec_offsets: list[float] = []
    sec_summary: list[dict[str, Any]] = []
    for row, vi in zip(role_rows, sec_vi, strict=True):
        if vi is None:
            off = 0.0
        else:
            ot = str(row.get("orig_type") or row.get("mix_role") or "verse")
            rn = str(row.get("mix_role") or "verse")
            if ot == "quiet":
                bias = float(quiet_bias_lu)
            elif rn == "verse":
                bias = float(verse_bias_lu)
            elif rn == "prechorus":
                bias = float(prechorus_bias_lu)
            elif rn == "chorus":
                bias = float(chorus_bias_lu)
            else:
                bias = 0.0
            off = float(
                np.clip(
                    section_follow * ((ref_vi + bias) - vi),
                    -eff_sec_cut,
                    eff_sec_boost,
                )
            )
        sec_offsets.append(off)
        if vi is not None:
            sec_summary.append(
                {
                    "label": str(row.get("label", "")),
                    "role": str(row.get("mix_role", "")),
                    "before_vi_lu": round(vi, 2),
                    "offset_db": round(off, 2),
                }
            )

    # Carry nearest active offset into instrumental gaps so section ramps stay silky
    filled_off = list(sec_offsets)
    last_o = next((o for o, vi in zip(sec_offsets, sec_vi, strict=True) if vi is not None), 0.0)
    for i, vi in enumerate(sec_vi):
        if vi is not None:
            last_o = sec_offsets[i]
        filled_off[i] = last_o

    bounds = [float(r["t1"]) for r in role_rows[:-1]]
    ramp_s = float(np.clip(2.0 * 60.0 / max(float(tempo_bpm), 40.0), 0.9, 1.8))
    tier1_samp_db = ramped_steps(filled_off, bounds, n, sr, ramp_s)
    frame_t = (np.arange(nf20) + 0.5) * dt
    tier1_fr_db = np.interp(frame_t, np.arange(n, dtype=np.float64) / float(sr), tier1_samp_db)

    # --- Tier 2: Ultra-gentle slow macro phrase ride (hold across pauses, <= 2 dB/s slew) ---
    x1 = x0 * (10.0 ** (tier1_samp_db / 20.0))
    kv1 = v8_dsp.k_weight(np.stack([x1, x1]), sr)[0]
    ev20_1 = np.mean(kv1[: nf20 * hop20].reshape(nf20, hop20) ** 2, axis=1)
    # Slow 1.2 s vocal window vs 2.5 s backing window -> ignores individual piano note decays!
    ev_slow = 10.0 * np.log10(ndimage.uniform_filter1d(ev20_1, size=60, mode="nearest") + EPS)
    ei_slow = 10.0 * np.log10(ndimage.uniform_filter1d(ei20, size=125, mode="nearest") + EPS)
    vi_slow = ev_slow - ei_slow
    med_slow = float(np.median(vi_slow[sm20]))

    err = med_slow - vi_slow
    err_dead = np.where(np.abs(err) <= deadband_db, 0.0, err - np.sign(err) * deadband_db)
    raw_t2 = np.clip(phrase_strength * err_dead, -eff_phr_cut, eff_phr_boost)

    # Hold/interpolate smoothly across ALL pauses & breaths (NEVER snaps back to 0 dB!)
    act_idx = np.flatnonzero(sm20)
    t2_held = np.interp(
        np.arange(nf20, dtype=np.float64), act_idx.astype(np.float64), raw_t2[act_idx]
    )
    t2_sm = ndimage.uniform_filter1d(t2_held, size=max(5, round(0.9 / dt)), mode="nearest")
    t2_slew = _slew_limit_1d(t2_sm, dt_s=dt, max_rate_db_per_s=max_slew_db_per_s)
    t2_slew = np.clip(t2_slew, -eff_phr_cut, eff_phr_boost)

    total_fr_db = tier1_fr_db + t2_slew
    if max_total_swing_db is not None:
        sw = max(0.5, float(max_total_swing_db))
        total_fr_db = np.clip(total_fr_db, -sw, sw)

    # Build sparse, graceful Studio One .envelopex breakpoints per role & apply exact 1:1 curve!
    dur_s = n / float(sr)
    sample_t = np.arange(n, dtype=np.float64) / float(sr)
    role_spans: dict[str, list[tuple[float, float]]] = {}
    for row in role_rows:
        rn = row.get("mix_role")
        if rn:
            role_spans.setdefault(rn, []).append((float(row["t0"]), float(row["t1"])))

    applied_db = np.zeros(n, dtype=np.float64)
    role_pts: dict[str, list[tuple[float, float]]] = {}
    total_pts = 0
    for rn, base_fdr in role_faders_db.items():
        spans = role_spans.get(rn) or []
        if not spans:
            role_pts[rn] = [(0.0, round(float(base_fdr), 3))]
            continue
        in_r = np.zeros(nf20, dtype=bool)
        for t0, t1 in spans:
            in_r |= (frame_t >= t0) & (frame_t < t1)
        if not np.any(in_r):
            role_pts[rn] = [(0.0, round(float(base_fdr), 3))]
            continue
        # Hold role's own values smoothly across inactive gaps so clip entries are always calm
        r_idx = np.flatnonzero(in_r)
        d_role = np.interp(
            np.arange(nf20, dtype=np.float64), r_idx.astype(np.float64), total_fr_db[r_idx]
        )
        # Enforce strict combined (base_fader + automation) ceiling so Python & Studio One stay 1:1
        if max_total_swing_db is not None:
            sw = max(0.5, float(max_total_swing_db))
            abs_clamped = np.clip(float(base_fdr) + d_role, -sw, sw)
            d_role = abs_clamped - float(base_fdr)
        t_aug = np.concatenate(([0.0], frame_t, [dur_s]))
        d_aug = np.concatenate(([d_role[0]], d_role, [d_role[-1]]))
        pts_d = sa.simplify_automation_points(
            t_aug, d_aug, tol_db=0.20, min_dt_s=0.35, max_points=220
        )
        lo_bp = -max(0.5, float(max_total_swing_db)) if max_total_swing_db is not None else -24.0
        hi_bp = max(0.5, float(max_total_swing_db)) if max_total_swing_db is not None else 9.5
        role_pts[rn] = [
            (t_p, round(float(np.clip(float(base_fdr) + d_p, lo_bp, hi_bp)), 3))
            for t_p, d_p in pts_d
        ]
        total_pts += len(role_pts[rn])
        ev_d = sa.eval_piecewise_linear_db(sample_t, pts_d, default_db=0.0)
        for t0, t1 in spans:
            s0 = max(0, round(t0 * sr))
            s1 = min(n, round(t1 * sr))
            applied_db[s0:s1] = ev_d[s0:s1]

    out = (x0 * (10.0 ** (applied_db / 20.0))).astype(np.float32)
    kv_out = v8_dsp.k_weight(np.stack([out.astype(np.float64), out.astype(np.float64)]), sr)[0]
    ev20_out = np.mean(kv_out[: nf20 * hop20].reshape(nf20, hop20) ** 2, axis=1)
    ev1s_out = 10.0 * np.log10(ndimage.uniform_filter1d(ev20_out, size=50, mode="nearest") + EPS)
    after_iqr = float(
        np.percentile((ev1s_out - ei1s)[sm20], 90) - np.percentile((ev1s_out - ei1s)[sm20], 10)
    )
    max_slew_meas = float(np.max(np.abs(np.diff(t2_slew))) / dt) if len(t2_slew) > 1 else 0.0

    return out, role_pts, {
        "enabled": True,
        "before_dist_iqr_db": round(before_iqr, 2),
        "after_dist_iqr_db": round(after_iqr, 2),
        "tier1_section_offsets": sec_summary,
        "tier2_max_cut_db": round(float(-np.min(t2_slew)), 2),
        "tier2_max_boost_db": round(float(np.max(t2_slew)), 2),
        "tier2_max_slew_db_s": round(max_slew_meas, 2),
        "max_total_swing_db": round(float(max_total_swing_db), 2) if max_total_swing_db is not None else None,
        "total_breakpoints": total_pts,
    }


def closed_loop_distance_stabilizer(
    lead_mono: np.ndarray,
    inst_stereo: np.ndarray,
    role_rows: Sequence[dict[str, Any]],
    role_faders_db: dict[str, float],
    sr: int,
    *,
    tempo_bpm: float = 120.0,
    max_cut_db: float = 7.5,
    max_boost_db: float = 3.0,
    **_legacy_kw: object,
) -> tuple[np.ndarray, dict[str, list[tuple[float, float]]], dict[str, Any]]:
    """Backward-compatible wrapper around `calm_two_tier_distance_control`."""
    return calm_two_tier_distance_control(
        lead_mono,
        inst_stereo,
        role_rows,
        role_faders_db,
        sr,
        tempo_bpm=tempo_bpm,
        max_section_cut_db=max_cut_db,
        max_section_boost_db=max_boost_db,
    )


# ---- 4. Closed-Loop Spatial DRR & IACC Integration Calibration


def calibrate_spatial_drr_iacc(
    lead_dry_mono: np.ndarray,
    sends: dict[str, np.ndarray],
    inst_stereo: np.ndarray,
    sr: int,
    *,
    backing_density: float = 0.5,
    harmony_stereo: np.ndarray | None = None,
    max_trim_db: float = 4.0,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Trim spatial return bus in closed loop so physical DRR & mid-IACC sit inside the backing."""
    if not sends:
        return sends, {"enabled": False}
    fmask = v8_dsp.active_mask(lead_dry_mono, sr)
    sp0 = pm.compute_spatial_integration(
        lead_dry_mono, sends, inst_stereo, sr, fmask, harmony_stereo=harmony_stereo
    )
    t_dens = density_blend_factor(backing_density)
    # Target DRR: 12.8 dB ballad -> 14.8 dB dense rock (between dry 19 dB and too-wet 10 dB!)
    target_drr = 12.8 + 2.0 * t_dens
    drr0 = float(sp0["drr_db"])
    iacc_gap0 = float(sp0["iacc_gap_mid"])

    # Positive wet_trim boosts wet returns (lowering DRR); negative pulls back over-wet tails
    raw_trim = float(np.clip(0.85 * (drr0 - target_drr), -max_trim_db, max_trim_db))
    # Extra early-room presence when vocal Mid is still much more mono than the backing
    room_extra_db = float(np.clip((iacc_gap0 - 0.65) * 4.5, 0.0, 2.0)) if raw_trim >= -0.5 else 0.0

    adjusted: dict[str, np.ndarray] = {}
    per_send_trim_db: dict[str, float] = {}
    for k, w in sends.items():
        if k == "room":
            g_db = float(np.clip(raw_trim + room_extra_db, -max_trim_db, max_trim_db + 1.0))
        elif k == "plate":
            g_db = raw_trim
        elif k == "doubler":
            g_db = float(np.clip(0.55 * raw_trim + 0.5 * room_extra_db, -2.5, 2.5))
        else:
            g_db = float(np.clip(0.50 * raw_trim, -2.5, 2.5))
        per_send_trim_db[k] = round(g_db, 2)
        adjusted[k] = (np.asarray(w, dtype=np.float64) * (10.0 ** (g_db / 20.0))).astype(np.float32)

    sp1 = pm.compute_spatial_integration(
        lead_dry_mono, adjusted, inst_stereo, sr, fmask, harmony_stereo=harmony_stereo
    )
    return adjusted, {
        "enabled": True,
        "target_drr_db": round(target_drr, 2),
        "applied_wet_trim_db": round(raw_trim, 2),
        "room_iacc_extra_db": round(room_extra_db, 2),
        "per_send_trim_db": per_send_trim_db,
        "before_drr_db": sp0["drr_db"],
        "after_drr_db": sp1["drr_db"],
        "before_iacc_gap_mid": sp0["iacc_gap_mid"],
        "after_iacc_gap_mid": sp1["iacc_gap_mid"],
    }

# ---- 5. Physical Backing Dynamic Tightness (Band Crest + Short-Term LRA)


def measure_backing_dynamic_tightness(
    inst_stereo: np.ndarray,
    sr: int,
) -> dict[str, float]:
    """Measure backing physical compression tightness from competing-band crest & 400 ms LRA.

    Decouples vocal compressor adaptation from tempo alone: a slow wall-of-sound rock ballad
    scores high tightness, while a fast sparse acoustic track scores low tightness.
    """
    inst = np.asarray(inst_stereo, dtype=np.float64)
    inst_m = np.mean(inst, axis=0) if inst.ndim == 2 else inst
    n = len(inst_m)
    if n < sr:
        return {
            "inst_comp_crest_db": 11.5,
            "inst_lra_400ms_db": 6.5,
            "tightness_01": 0.5,
        }

    # Evaluate energetic backing sections (top 40% active frames = chorus/groove)
    # so quiet breaks / piano intros never trick tightness into misreading dense choruses!
    bp = pm._safe_bandpass(inst_m, 300.0, 4000.0, sr)
    hop20 = max(128, round(0.02 * sr))
    nf20 = max(1, n // hop20)
    e20 = np.mean(bp[: nf20 * hop20].reshape(nf20, hop20) ** 2, axis=1)
    db20 = 10.0 * np.log10(e20 + EPS)
    peak_db = float(np.percentile(db20, 96))
    act20 = db20 >= (peak_db - 24.0)
    if int(np.count_nonzero(act20)) < 10:
        act20 = np.ones(nf20, dtype=bool)
    hi_thr = float(np.percentile(db20[act20], 60))
    groove20 = act20 & (db20 >= hi_thr)
    if int(np.count_nonzero(groove20)) < 10:
        groove20 = act20

    act_samp = np.repeat(groove20, hop20)[:n]
    bp_act = bp[: len(act_samp)][act_samp]
    rms = float(np.sqrt(np.mean(bp_act**2) + EPS))
    pk995 = float(np.percentile(np.abs(bp_act), 99.5))
    crest_db = float(20.0 * np.log10((pk995 + EPS) / (rms + EPS)))

    # Local 250 ms fluctuation relative to 2.5 s slow macro envelope (ignores verse/chorus drops!)
    ki = v8_dsp.k_weight(np.stack([inst_m, inst_m]), sr)[0]
    ki20 = np.mean(ki[: nf20 * hop20].reshape(nf20, hop20) ** 2, axis=1)
    k_fast = 10.0 * np.log10(ndimage.uniform_filter1d(ki20, size=13, mode="nearest") + EPS)
    k_macro = 10.0 * np.log10(ndimage.uniform_filter1d(ki20, size=125, mode="nearest") + EPS)
    local_swing = (k_fast - k_macro)[groove20]
    lra_db = float(np.percentile(local_swing, 90) - np.percentile(local_swing, 10))

    # Map crest [14.0 -> 8.5 dB] & local groove swing [6.5 -> 1.5 dB] to tightness [0.0 -> 1.0]
    c_score = float(np.clip((14.0 - crest_db) / 5.5, 0.0, 1.0))
    l_score = float(np.clip((6.5 - lra_db) / 5.0, 0.0, 1.0))
    tightness = float(np.clip(0.55 * c_score + 0.45 * l_score, 0.0, 1.0))
    return {
        "inst_comp_crest_db": round(crest_db, 2),
        "inst_lra_400ms_db": round(lra_db, 2),
        "tightness_01": round(tightness, 3),
    }
