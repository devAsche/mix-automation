"""v10 Layer 0: Label-Independent, Take-Count-Independent Input Normalization.

Eliminates the three upstream failure modes identified in v9.14.2:
1. Section-label dependency (`Instrumental` skips -> +-6 dB cliffs) & narrow +-6 dB cap:
   Replaced by voiced-activity driven continuous phrase/take clip gain (+-24 dB with
   noise-floor safety clamp) + gentle backing-dropout (break) guard.
2. Uncontrolled loud dry breaths popping in front of the mix:
   Replaced by smooth raised-cosine breath attenuation (-6 to -10 dB) before compression.
3. Same-role >= 2 bypass in `stem_tonal_match`:
   Replaced by unconditional standalone per-take ERB/multi-band cleaning (f0-aware <150Hz
   proximity cleanup + 650-2kHz boxy/nasal taming) that runs identically for 1 or N takes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import signal

from mix_automation.v10.veto_gate import (
    EPS,
    _band_power_db,
    _to_mono,
    compute_voiced_frame_mask,
    detect_breath_events,
    k_weight_filter,
    windowed_k_lufs,
)


def _biquad_peaking_sos(fc: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    if abs(gain_db) < 0.05 or fc <= 20.0 or fc >= sr * 0.48:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sr
    alpha = math.sin(w0) / (2.0 * max(q, 0.1))
    cos_w0 = math.cos(w0)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / A
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def _biquad_low_shelf_sos(fc: float, gain_db: float, slope: float, sr: int) -> np.ndarray:
    if abs(gain_db) < 0.05 or fc <= 20.0 or fc >= sr * 0.45:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / 2.0 * math.sqrt((A + 1.0 / A) * (1.0 / max(slope, 0.2) - 1.0) + 2.0)
    sq = 2.0 * math.sqrt(A) * alpha
    b0 = A * ((A + 1.0) - (A - 1.0) * cos_w0 + sq)
    b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cos_w0)
    b2 = A * ((A + 1.0) - (A - 1.0) * cos_w0 - sq)
    a0 = (A + 1.0) + (A - 1.0) * cos_w0 + sq
    a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cos_w0)
    a2 = (A + 1.0) + (A - 1.0) * cos_w0 - sq
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def _biquad_high_shelf_sos(fc: float, gain_db: float, slope: float, sr: int) -> np.ndarray:
    if abs(gain_db) < 0.05 or fc <= 20.0 or fc >= sr * 0.45:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / 2.0 * math.sqrt((A + 1.0 / A) * (1.0 / max(slope, 0.2) - 1.0) + 2.0)
    sq = 2.0 * math.sqrt(A) * alpha
    b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + sq)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
    b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - sq)
    a0 = (A + 1.0) - (A - 1.0) * cos_w0 + sq
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
    a2 = (A + 1.0) - (A - 1.0) * cos_w0 - sq
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def _windowed_band_db(mono: np.ndarray, sr: int, lo_hz: float, hi_hz: float, win_s: float, hop_s: float) -> np.ndarray:
    """Short-window RMS power (dB) restricted to a vocal-competing frequency band."""
    hi_c = min(hi_hz, sr * 0.48)
    sos = signal.butter(3, [lo_hz, hi_c], btype="bandpass", fs=sr, output="sos")
    y = signal.sosfilt(sos, np.asarray(mono, dtype=np.float64))
    w = max(1, round(win_s * sr))
    h = max(1, round(hop_s * sr))
    if len(y) < w:
        return np.array([10.0 * math.log10(max(float(np.mean(y ** 2)), EPS))])
    cs = np.concatenate([[0.0], np.cumsum(y ** 2)])
    starts = np.arange(0, len(y) - w + 1, h)
    means = (cs[starts + w] - cs[starts]) / float(w)
    return 10.0 * np.log10(np.maximum(means, EPS))


def _estimate_median_f0_hz(mono: np.ndarray, sr: int, voiced_mask_50ms: np.ndarray) -> float:
    """Fast autocorrelation median f0 estimator over voiced 50ms frames."""
    w = max(1, round(0.05 * sr))
    nf = min(len(voiced_mask_50ms), len(mono) // w)
    idxs = np.flatnonzero(voiced_mask_50ms[:nf])
    if len(idxs) == 0:
        return 220.0
    if len(idxs) > 60:
        idxs = idxs[np.linspace(0, len(idxs) - 1, 60).astype(int)]
    min_lag = max(1, int(sr / 850.0))
    max_lag = min(w - 2, int(sr / 80.0))
    f0s: list[float] = []
    for i in idxs:
        seg = mono[i * w : (i + 1) * w]
        seg = seg - np.mean(seg)
        denom = float(np.dot(seg, seg)) + EPS
        ac = np.correlate(seg, seg, mode="full")[w - 1 :]
        if max_lag > min_lag:
            k = int(np.argmax(ac[min_lag : max_lag + 1])) + min_lag
            if ac[k] / denom > 0.45:
                f0s.append(sr / float(k))
    return float(np.median(f0s)) if f0s else 220.0


@dataclass
class Layer0Config:
    target_active_rms_dbfs: float = -20.0
    max_take_gain_db: float = 24.0
    max_noise_floor_dbfs: float = -54.0
    phrase_rider_strength: float = 0.80
    phrase_rider_max_db: float = 7.0
    break_guard_max_cut_db: float = 4.0
    breath_attenuation_db: float = -12.0
    breath_target_vs_voc_db: float = -23.0
    breath_max_attenuation_db: float = -20.5
    breath_fade_ms: float = 25.0
    breath_pad_ms: float = 25.0
    max_proximity_cut_db: float = -6.0
    max_low_mud_cut_db: float = -2.8
    max_boxy_cut_db: float = -2.8
    max_local_air_cut_db: float = -4.5
    max_local_pres_cut_db: float = -2.4


def attenuate_breaths(
    mono: np.ndarray,
    sr: int,
    *,
    attenuation_db: float = -12.0,
    target_vs_voc_db: float = -23.0,
    max_attenuation_db: float = -20.5,
    fade_ms: float = 25.0,
    pad_ms: float = 25.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Detect unvoiced breath bursts and smoothly attenuate them with raised-cosine fades.

    Uses target-aware attenuation (pulling loud breaths down to `target_vs_voc_db` below
    `voc_p75`, bounded by `max_attenuation_db`) with edge padding so breath onsets/tails
    stay controlled even after downstream compression and EQ without turning robotic.
    """
    x = np.asarray(mono, dtype=np.float64).copy()
    events = detect_breath_events(x, sr)
    if not events or attenuation_db >= -0.2:
        return x, {"count": 0, "events": []}

    gain_env = np.ones(len(x), dtype=np.float64)
    fade_n = max(4, round(sr * fade_ms / 1000.0))
    pad_n = max(0, round(sr * pad_ms / 1000.0))
    cuts_applied: list[float] = []

    for ev in events:
        s0 = max(0, round(ev["start_s"] * sr) - pad_n)
        s1 = min(len(x), round(ev["end_s"] * sr) + pad_n)
        seg_len = s1 - s0
        if seg_len < 16:
            continue
        # Target-aware cut: loud breaths near voc_p75 get deeper cut (up to max_attenuation_db),
        # while already-quiet breaths get gentle attenuation.
        vs_p75 = float(ev.get("vs_voc_p75_db", -10.0))
        needed_db = target_vs_voc_db - vs_p75
        cut_db = float(np.clip(min(attenuation_db, needed_db), max_attenuation_db, -4.0))
        cuts_applied.append(cut_db)
        target_lin = 10.0 ** (cut_db / 20.0)
        fn = min(fade_n, seg_len // 3)
        local = np.full(seg_len, target_lin, dtype=np.float64)
        if fn > 1:
            ramp_down = 1.0 - (1.0 - target_lin) * (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fn)))
            local[:fn] = ramp_down
            local[-fn:] = ramp_down[::-1]
        gain_env[s0:s1] = np.minimum(gain_env[s0:s1], local)

    avg_cut = round(float(np.mean(cuts_applied)), 2) if cuts_applied else attenuation_db
    return x * gain_env, {"count": len(events), "attenuation_db": avg_cut, "events": events}


def level_vocal_take_continuous(
    mono: np.ndarray,
    sr: int,
    *,
    inst_stereo: np.ndarray | None = None,
    cfg: Layer0Config | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Label-independent take + phrase continuous clip gain with noise-floor safety clamp."""
    c = cfg or Layer0Config()
    x = np.asarray(mono, dtype=np.float64)
    n = len(x)
    v_fm, a_fm, rms_50, _ = compute_voiced_frame_mask(x, sr, frame_ms=50.0)
    ref_mask = v_fm if np.count_nonzero(v_fm) >= 5 else a_fm
    if not np.any(ref_mask):
        return x.copy(), {"coarse_gain_db": 0.0, "noise_floor_clamped": False}

    active_med_db = float(np.median(rms_50[ref_mask]))
    # Estimate noise floor ONLY from continuous non-zero, non-voiced background frames (>= 0.75s)
    bg_frames = (rms_50 > -110.0) & (~v_fm) & (rms_50 < (active_med_db - 10.0))
    noise_floor_db = float(np.percentile(rms_50[bg_frames], 20)) if np.count_nonzero(bg_frames) >= 15 else -96.0

    raw_coarse_db = float(np.clip(c.target_active_rms_dbfs - active_med_db, -c.max_take_gain_db, c.max_take_gain_db))
    max_safe_boost = max(0.0, c.max_noise_floor_dbfs - noise_floor_db)
    noise_clamped = False
    if raw_coarse_db > max_safe_boost and noise_floor_db > -80.0:
        coarse_db = max(raw_coarse_db * 0.5, max_safe_boost)
        noise_clamped = True
    else:
        coarse_db = raw_coarse_db

    y = x * (10.0 ** (coarse_db / 20.0))

    # Step 2: Smooth phrase-level rider (250ms sliding RMS, 50ms hop)
    hop = max(1, round(0.05 * sr))
    win = max(hop, round(0.25 * sr))
    nf = max(1, (n - win) // hop + 1)
    cs = np.concatenate([[0.0], np.cumsum(y ** 2)])
    starts = np.arange(nf) * hop
    ends = np.minimum(n, starts + win)
    frame_rms_db = 10.0 * np.log10(np.maximum((cs[ends] - cs[starts]) / np.maximum(ends - starts, 1), EPS))

    active_hop = frame_rms_db > (c.target_active_rms_dbfs - 18.0)
    desired_db = np.zeros(nf, dtype=np.float64)
    if np.any(active_hop):
        med_y = float(np.median(frame_rms_db[active_hop]))
        err = med_y - frame_rms_db
        corr = np.clip(c.phrase_rider_strength * err, -c.phrase_rider_max_db, c.phrase_rider_max_db)
        last = 0.0
        for i in range(nf):
            if active_hop[i]:
                desired_db[i] = corr[i]
                last = corr[i]
            else:
                last *= 0.85
                desired_db[i] = last

    # Step 3: Backing-dropout (break & sub-only verse) guard using vocal-band (250-8kHz) + wideband
    break_cut_max = 0.0
    if inst_stereo is not None:
        ki = k_weight_filter(inst_stereo, sr)[:n]
        li_wide = windowed_k_lufs(ki, sr, 0.40, 0.05)
        inst_mono = _to_mono(inst_stereo)[:n]
        li_mid = _windowed_band_db(inst_mono, sr, 250.0, 8000.0, 0.40, 0.05)
        m_i = min(len(li_wide), len(li_mid), nf)
        act_i = li_wide[:m_i] > -50.0
        if np.any(act_i):
            # Align mid-band backing level to wideband on the dense/loud upper half of the track
            hi_cut = float(np.percentile(li_mid[:m_i][act_i], 55))
            dense_i = act_i & (li_mid[:m_i] >= hi_cut)
            ref_i = dense_i if np.count_nonzero(dense_i) >= 10 else act_i
            mid_offset = float(np.median(li_wide[:m_i][ref_i] - li_mid[:m_i][ref_i]))
            li_eff = 0.35 * li_wide[:m_i] + 0.65 * np.minimum(li_wide[:m_i], li_mid[:m_i] + mid_offset)
            inst_med = float(np.median(li_eff[ref_i]))
            drop = np.maximum(0.0, (inst_med - 5.5) - li_eff)
            break_cut = -np.minimum(c.break_guard_max_cut_db, 0.38 * drop)
            desired_db[:m_i] += break_cut
            break_cut_max = float(np.min(break_cut))

    k_smooth = min(len(desired_db), 7)
    if k_smooth >= 3:
        kernel = np.hanning(k_smooth + 2)[1:-1]
        kernel /= np.sum(kernel)
        desired_db = np.convolve(desired_db, kernel, mode="same")

    t_frames = starts + 0.5 * (ends - starts)
    gain_db_samples = np.interp(np.arange(n, dtype=np.float64), t_frames, desired_db)
    y_out = y * (10.0 ** (gain_db_samples / 20.0))

    return y_out, {
        "input_active_med_db": round(active_med_db, 2),
        "noise_floor_db": round(noise_floor_db, 2),
        "coarse_gain_db": round(coarse_db, 2),
        "noise_floor_clamped": noise_clamped,
        "rider_min_db": round(float(np.min(desired_db)), 2),
        "rider_max_db": round(float(np.max(desired_db)), 2),
        "break_guard_max_cut_db": round(break_cut_max, 2),
    }


def clean_vocal_take_tonal(
    mono: np.ndarray,
    sr: int,
    *,
    inst_stereo: np.ndarray | None = None,
    cfg: Layer0Config | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Standalone per-take ERB/multi-band tonal cleaning + local-backing upper alignment."""
    c = cfg or Layer0Config()
    x = np.asarray(mono, dtype=np.float64)
    v_fm, a_fm, _, _ = compute_voiced_frame_mask(x, sr, frame_ms=50.0)
    ref_fm = v_fm if np.count_nonzero(v_fm) >= 5 else a_fm
    if not np.any(ref_fm):
        return x.copy(), {"applied": False}

    w50 = max(1, round(0.05 * sr))
    sm = np.repeat(ref_fm, w50)
    if len(sm) < len(x):
        sm = np.concatenate([sm, np.zeros(len(x) - len(sm), dtype=bool)])
    sm = sm[: len(x)]

    f0_med = _estimate_median_f0_hz(x, sr, ref_fm)
    # F0-proportional 4th-order HPF prevents post-compression <150Hz sub bloat while preserving chest
    hpf_hz = float(np.clip(0.62 * f0_med, 82.0, 125.0))
    sos_hpf = signal.butter(4, hpf_hz, btype="highpass", fs=sr, output="sos")
    y = signal.sosfilt(sos_hpf, x)

    _, rel = _band_power_db(y, sr, sm)
    filters_applied: list[dict[str, float | str]] = [{"type": "hpf", "freq_hz": round(hpf_hz, 1), "order": 4}]

    prox_cut_db = 0.0
    if rel["sub_low"] > -19.2:
        excess = rel["sub_low"] - (-19.2)
        prox_cut_db = float(np.clip(-0.75 * excess, c.max_proximity_cut_db, 0.0))
    if prox_cut_db <= -0.4:
        shelf_hz = 165.0
        sos_ls = _biquad_low_shelf_sos(shelf_hz, prox_cut_db, 0.85, sr)
        y = signal.sosfilt(sos_ls, y)
        filters_applied.append({"type": "low_shelf", "freq_hz": shelf_hz, "gain_db": round(prox_cut_db, 2)})

    _, rel_m = _band_power_db(y, sr, sm)
    if rel_m["low_mud"] > -5.8:
        mud_excess = rel_m["low_mud"] - (-5.8)
        mud_cut_db = float(np.clip(-0.60 * mud_excess, c.max_low_mud_cut_db, 0.0))
        if mud_cut_db <= -0.4:
            sos_mud = _biquad_peaking_sos(235.0, mud_cut_db, 1.0, sr)
            y = signal.sosfilt(sos_mud, y)
            filters_applied.append({"type": "peaking", "freq_hz": 235.0, "gain_db": round(mud_cut_db, 2), "q": 1.0})

    _, rel2 = _band_power_db(y, sr, sm)
    # Gentle upstream boxy cleanup capped at -2.8 dB so Layer 0 tames extreme nasal takes
    # without hollowing core vocal midrange before Stage 2.
    boxy_excess = (rel2["boxy_nasal"] - rel2["presence"]) - 4.5
    boxy_cut_db = 0.0
    boxy_fc = 1150.0
    if boxy_excess > 0.5:
        f_w, P_w = signal.welch(y[sm], fs=sr, nperseg=min(4096, int(np.count_nonzero(sm))), scaling="spectrum")
        sel = (f_w >= 750.0) & (f_w <= 1850.0)
        if np.any(sel):
            boxy_fc = float(f_w[sel][int(np.argmax(P_w[sel]))])
        boxy_cut_db = float(np.clip(-0.90 * boxy_excess, c.max_boxy_cut_db, 0.0))
        if boxy_cut_db <= -0.4:
            sos_pk = _biquad_peaking_sos(boxy_fc, boxy_cut_db, 1.10, sr)
            y = signal.sosfilt(sos_pk, y)
            filters_applied.append({"type": "peaking", "freq_hz": round(boxy_fc, 1), "gain_db": round(boxy_cut_db, 2), "q": 1.10})

    # Per-take local-backing upper-band alignment: if THIS take sings over a dark/low-passed section
    # (e.g., sub-heavy verse where 2-12k backing drops 10-16 dB vs chorus), smoothly warm THIS take's
    # top end so whispery/bright verse takes sit in the exact same frequency world as the local backing.
    local_backing_diag: dict[str, float] = {}
    if inst_stereo is not None and np.count_nonzero(sm) >= 2048:
        ins_m = _to_mono(inst_stereo)
        m_len = min(len(y), len(ins_m))
        sm_c = sm[:m_len]
        if np.count_nonzero(sm_c) >= 2048:
            va_loc, _ = _band_power_db(y[:m_len], sr, sm_c)
            ia_loc, _ = _band_power_db(ins_m[:m_len], sr, sm_c)
            # Align take to local backing strictly in the vocal core (350-2000 Hz) so sub-bass never skews SNR
            v_core = 10.0 * math.log10((10.0 ** (va_loc["low_mid"] / 10.0)) + (10.0 ** (va_loc["boxy_nasal"] / 10.0)) + EPS)
            i_core = 10.0 * math.log10((10.0 ** (ia_loc["low_mid"] / 10.0)) + (10.0 ** (ia_loc["boxy_nasal"] / 10.0)) + EPS)
            core_off = v_core - i_core
            loc_pres_snr = (va_loc["presence"] - core_off) - ia_loc["presence"]
            loc_bril_snr = (va_loc["brilliance"] - core_off) - ia_loc["brilliance"]
            local_backing_diag = {
                "local_pres_snr_core_db": round(loc_pres_snr, 2),
                "local_bril_snr_core_db": round(loc_bril_snr, 2),
            }
            if loc_bril_snr > -2.5:
                air_cut = float(np.clip(-0.58 * (loc_bril_snr - (-2.5)), c.max_local_air_cut_db, 0.0))
                if air_cut <= -0.4:
                    sos_hs = _biquad_high_shelf_sos(4500.0, air_cut, 0.75, sr)
                    y = signal.sosfilt(sos_hs, y)
                    filters_applied.append({"type": "high_shelf", "freq_hz": 4500.0, "gain_db": round(air_cut, 2)})
            if loc_pres_snr > 2.2:
                pres_cut = float(np.clip(-0.48 * (loc_pres_snr - 2.2), c.max_local_pres_cut_db, 0.0))
                if pres_cut <= -0.4:
                    sos_pr = _biquad_peaking_sos(3000.0, pres_cut, 0.85, sr)
                    y = signal.sosfilt(sos_pr, y)
                    filters_applied.append({"type": "peaking", "freq_hz": 3000.0, "gain_db": round(pres_cut, 2), "q": 0.85})

    _, rel_after = _band_power_db(y, sr, sm)
    return y, {
        "applied": True,
        "f0_median_hz": round(f0_med, 1),
        "filters": filters_applied,
        "local_backing_diag": local_backing_diag,
        "before_rel_bands_db": rel,
        "after_rel_bands_db": rel_after,
    }


def preprocess_lead_takes_layer0(
    takes: Sequence[tuple[str, np.ndarray]],
    inst_stereo: np.ndarray | None,
    sr: int,
    *,
    cfg: Layer0Config | None = None,
) -> tuple[list[np.ndarray], np.ndarray, dict[str, Any]]:
    """Run complete v10 Layer 0 normalization on 1..N lead takes and sum to canonical dry lead."""
    c = cfg or Layer0Config()
    processed: list[np.ndarray] = []
    take_reports: list[dict[str, Any]] = []
    max_len = max((len(_to_mono(a)) for _, a in takes), default=0)
    combined = np.zeros(max_len, dtype=np.float64)

    for name, audio in takes:
        mono = _to_mono(audio)
        # Physically sound order:
        # 1. Tonal clean (HPF + proximity + boxy + local-backing upper match) so breath HF/F0 contrast is accurate
        # 2. Leveling (coarse gain + phrase rider + vocal-band break guard) so quiet takes reach -20 dBFS
        # 3. Target-aware breath attenuation AFTER leveling so breaths are never boosted back up
        #    by the phrase rider AND stay below -8.5 dB even after downstream compression/air EQ.
        y1, t_rep = clean_vocal_take_tonal(mono, sr, inst_stereo=inst_stereo, cfg=c)
        y2, l_rep = level_vocal_take_continuous(y1, sr, inst_stereo=inst_stereo, cfg=c)
        y3, b_rep = attenuate_breaths(
            y2,
            sr,
            attenuation_db=c.breath_attenuation_db,
            target_vs_voc_db=c.breath_target_vs_voc_db,
            max_attenuation_db=c.breath_max_attenuation_db,
            fade_ms=c.breath_fade_ms,
            pad_ms=c.breath_pad_ms,
        )
        processed.append(y3)
        combined[: len(y3)] += y3
        take_reports.append({"name": name, "breaths": b_rep, "tonal_clean": t_rep, "leveling": l_rep})

    return processed, combined, {"takes": take_reports}
