"""v9.11.0 deterministic, guardrail-bounded vocal & backing DSP (pure numpy/scipy).

v9.11.0 upgrades (tucked vocal blend + crisp syllable articulation / 粒立ち):
  - Stronger PAZ-style backing-relative low-mid bloat clearing (`200-650 Hz` vs `1.6-5.0 kHz`
    excess > +1.2 dB -> Q=1.25 cut up to -4.2 dB) while preserving `2-6 kHz` articulation.
  - Intelligibility-band formant Mid pocket (`900 Hz - 4.2 kHz`, keeping backing low-mids
    intact so vocal and backing stay glued together while syllables cut through at lower level).
  - Deeper vocal K-LUFS offset (`-0.30 LU` ballad, `~0.0 LU` mid-pop, `+0.81 LU` dense rock)
    paired with shorter early-room / plate pre-delays and gentler ducking for true depth.
  - Song-coherent phrase distance rider with stronger quiet-section range (up to `-8.0 dB`
    on quiet solo-piano sections) so intros/outros sit cleanly without dragging normal verses.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import ndimage, signal

from mix_automation.v8 import dsp as v8_dsp
from mix_automation.v8.metrics._core import (
    HOP,
    N_FFT,
    band_power,
    p56_activity,
    stft_power,
)
from mix_automation.v9.config import V9Profile, density_blend_factor

if TYPE_CHECKING:
    from mix_automation.v8.sections import SectionMap

EPS = 1e-12


def _safe_bandpass(x: np.ndarray, lo_hz: float, hi_hz: float, sr: int) -> np.ndarray:
    nyq = 0.5 * sr
    lo = max(20.0, min(lo_hz, nyq * 0.85))
    hi = max(lo + 40.0, min(hi_hz, nyq * 0.92))
    if len(x) < 32 or hi >= nyq * 0.98 or lo >= hi:
        return np.zeros_like(x, dtype=np.float32)
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
    padlen = min(len(x) - 1, 3 * (2 * sos.shape[0] + 1))
    return signal.sosfiltfilt(sos, x.astype(np.float64), padlen=padlen).astype(np.float32)


def compute_vowel_consonant_masks_safe(
    vocal_mono: np.ndarray,
    sr: int,
    hop_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Call `dsp.lyrics_aligner.compute_vowel_consonant_masks` if available, else equivalent."""
    try:
        from mix_automation.dsp.lyrics_aligner import compute_vowel_consonant_masks

        return compute_vowel_consonant_masks(vocal_mono, sr=sr, hop_samples=hop_samples)
    except ImportError:
        pass

    hop = hop_samples or max(128, round(sr * 0.01))
    n = len(vocal_mono)
    n_frames = max(1, int(np.ceil(n / hop)))
    if n < 64 or float(np.max(np.abs(vocal_mono))) < 1e-6:
        return np.zeros(n_frames, dtype=bool), np.zeros(n_frames, dtype=bool), hop

    v_vowel = _safe_bandpass(vocal_mono, 180.0, 3600.0, sr)
    v_fric = _safe_bandpass(vocal_mono, 4800.0, 11000.0, sr)
    v_plos = _safe_bandpass(vocal_mono, 1800.0, 5500.0, sr)

    pad_len = n_frames * hop - n
    tot_f = np.pad(vocal_mono.astype(np.float32), (0, pad_len)).reshape(n_frames, hop)
    vow_f = np.pad(v_vowel, (0, pad_len)).reshape(n_frames, hop)
    frc_f = np.pad(v_fric, (0, pad_len)).reshape(n_frames, hop)
    pls_f = np.pad(v_plos, (0, pad_len)).reshape(n_frames, hop)

    tot_db = 20.0 * np.log10(np.sqrt(np.mean(tot_f**2, axis=1) + 1e-12))
    vow_db = 20.0 * np.log10(np.sqrt(np.mean(vow_f**2, axis=1) + 1e-12))
    frc_db = 20.0 * np.log10(np.sqrt(np.mean(frc_f**2, axis=1) + 1e-12))
    pls_db = 20.0 * np.log10(np.sqrt(np.mean(pls_f**2, axis=1) + 1e-12))
    zcr = np.mean(np.abs(np.diff(np.signbit(tot_f), axis=1)), axis=1)

    tot_peak = float(np.percentile(tot_db, 96))
    vow_peak = float(np.percentile(vow_db, 96))
    active = tot_db >= (tot_peak - 34.0)

    hf_dominates = (frc_db - vow_db) > -6.5
    hf_burst = (
        (frc_db >= float(np.percentile(frc_db, 92)) - 10.0)
        & ((frc_db - vow_db) > -11.0)
        & (zcr > 0.16)
    )
    fric_mask = active & (hf_dominates | hf_burst)

    pls_flux = np.maximum(np.diff(pls_db, prepend=pls_db[0]), 0.0)
    vow_local = ndimage.uniform_filter1d(vow_db, size=max(5, round(0.08 * sr / hop)))
    pls_spike = (pls_flux >= 5.5) & (pls_db >= float(np.percentile(pls_db, 85)) - 14.0)
    pls_burst = (pls_db - vow_local > -3.5) & (pls_flux >= 3.0) & (zcr > 0.11)
    raw_plos = active & (pls_spike | pls_burst)
    plos_dilate = max(2, round(0.025 * sr / hop))
    plos_mask = ndimage.binary_dilation(raw_plos, structure=np.ones(plos_dilate, dtype=bool))

    raw_vowel = active & (vow_db >= (vow_peak - 26.0)) & ((vow_db - frc_db) > 3.0)
    open_len = max(2, round(0.025 * sr / hop))
    raw_vowel = ndimage.binary_opening(raw_vowel, structure=np.ones(open_len, dtype=bool))
    dil_len = max(3, round(0.06 * sr / hop))
    near_vowel = ndimage.binary_dilation(raw_vowel, structure=np.ones(dil_len, dtype=bool))
    breath_edge = active & near_vowel & (~raw_vowel) & (vow_db < (vow_peak - 14.0))

    consonant_protect = (fric_mask | plos_mask | breath_edge) & active
    vowel_core = raw_vowel & (~consonant_protect)
    if np.any(vowel_core):
        vowel_core = ndimage.binary_closing(
            vowel_core, structure=np.ones(2, dtype=bool)
        ) & (~consonant_protect)
    return vowel_core.astype(bool), consonant_protect.astype(bool), hop


# ---- 2. Section-local pre-compressor syllable / vowel-core micro-levelling


def _asym_smooth_1d(x: np.ndarray, dt: float, rise_ms: float, fall_ms: float) -> np.ndarray:
    """Causal one-pole smoother with separate rise/fall time constants."""
    c_up = float(np.exp(-dt / max(rise_ms * 1e-3, 1e-6)))
    c_dn = float(np.exp(-dt / max(fall_ms * 1e-3, 1e-6)))
    out = np.empty_like(x, dtype=np.float64)
    s = float(x[0]) if len(x) else 0.0
    for i, v in enumerate(x.tolist()):
        c = c_up if v > s else c_dn
        s = c * s + (1.0 - c) * v
        out[i] = s
    return out


def syllable_micro_level(
    vocal_mono: np.ndarray,
    sr: int,
    strength: float = 0.58,
    max_cut_db: float = 4.5,
    max_boost_db: float = 4.0,
    window_ms: float = 65.0,
    rise_ms: float = 26.0,
    fall_ms: float = 75.0,
    section_spans: Sequence[tuple[float, float]] | None = None,
    inst_stereo: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Even out syllable-scale vowel dynamics BEFORE compression while protecting consonants."""
    x = np.asarray(vocal_mono, dtype=np.float64)
    n = len(x)
    empty_stats: dict[str, Any] = {
        "strength": float(strength),
        "mode": "section_local" if section_spans else "global",
        "vowel_frames": 0,
        "ref_vowel_db": None,
        "before_p90_p10_db": 0.0,
        "after_p90_p10_db": 0.0,
        "max_boost_db": 0.0,
        "max_cut_db": 0.0,
    }
    if n < 256 or strength <= 0.0 or float(np.max(np.abs(x))) < 1e-6:
        return x.astype(np.float32), empty_stats

    hop = max(128, round(sr * 0.01))
    vowel_mask, cons_mask, hop = compute_vowel_consonant_masks_safe(
        x.astype(np.float32), sr=sr, hop_samples=hop
    )
    n_frames = len(vowel_mask)
    dt = hop / float(sr)

    v_band = _safe_bandpass(x.astype(np.float32), 180.0, 3600.0, sr).astype(np.float64)
    pad_len = n_frames * hop - n
    v_f = np.pad(v_band, (0, pad_len)).reshape(n_frames, hop)
    e_f = np.mean(v_f**2, axis=1)

    win_frames = max(3, round((window_ms * 1e-3) / dt))
    e_smooth = ndimage.uniform_filter1d(e_f, size=win_frames, mode="nearest")
    v_db = 10.0 * np.log10(np.maximum(e_smooth, EPS))

    if int(np.count_nonzero(vowel_mask)) < 8:
        empty_stats["vowel_frames"] = int(np.count_nonzero(vowel_mask))
        return x.astype(np.float32), empty_stats

    v_levels = v_db[vowel_mask]
    global_ref = float(np.median(v_levels))
    before_iqr = float(np.percentile(v_levels, 90) - np.percentile(v_levels, 10))

    ref_curve = np.full(n_frames, global_ref, dtype=np.float64)
    if section_spans:
        frame_times = (np.arange(n_frames) + 0.5) * dt
        for t0, t1 in section_spans:
            in_sec = (frame_times >= float(t0)) & (frame_times < float(t1))
            sec_v = in_sec & vowel_mask
            if int(np.count_nonzero(sec_v)) >= 8:
                ref_curve[in_sec] = float(np.median(v_db[sec_v]))
        ref_curve = ndimage.uniform_filter1d(
            ref_curve, size=max(3, round(0.4 / dt)), mode="nearest"
        )

    # v9.16.0: preserve natural quiet-solo intimacy when backing drops > 7 dB below song p75
    frame_boost_cap = np.full(n_frames, float(max_boost_db), dtype=np.float64)
    if inst_stereo is not None and max_boost_db > 1.0:
        inst_arr = np.asarray(inst_stereo, dtype=np.float64)
        inst_m = inst_arr.mean(axis=0) if inst_arr.ndim == 2 else inst_arr
        if len(inst_m) >= n:
            inst_m = inst_m[:n]
        else:
            inst_m = np.pad(inst_m, (0, n - len(inst_m)))
        i_f = np.pad(inst_m, (0, pad_len)).reshape(n_frames, hop)
        i_db = 10.0 * np.log10(np.maximum(np.mean(i_f**2, axis=1), EPS))
        i_sm = ndimage.uniform_filter1d(i_db, size=max(5, round(0.8 / dt)), mode="nearest")
        ref_i = float(np.percentile(i_sm[vowel_mask], 75))
        drop_db = np.maximum(0.0, (ref_i - i_sm) - 7.0)
        # At >= 13 dB backing dropout (e.g. solo piano intro), cap upward boost to 1.0 dB
        scale_b = np.clip(1.0 - (drop_db / 6.0) * 0.75, 0.25, 1.0)
        frame_boost_cap = np.maximum(1.0, float(max_boost_db) * scale_b)

    target_gain = np.zeros(n_frames, dtype=np.float64)
    raw_corr = np.clip(-strength * (v_db - ref_curve), -max_cut_db, frame_boost_cap)
    target_gain[vowel_mask] = raw_corr[vowel_mask]

    bridge_len = max(1, round(0.06 / dt))
    near_active = ndimage.binary_closing(vowel_mask, structure=np.ones(bridge_len, dtype=bool))
    gap_fill = near_active & (~vowel_mask) & (~cons_mask)
    if np.any(gap_fill):
        v_idx = np.flatnonzero(vowel_mask)
        g_idx = np.flatnonzero(gap_fill)
        target_gain[g_idx] = np.interp(g_idx, v_idx, target_gain[v_idx])

    target_gain[cons_mask] = np.minimum(target_gain[cons_mask], 0.0)
    target_gain[~(vowel_mask | gap_fill | cons_mask)] = 0.0

    smooth_gain = -_asym_smooth_1d(-target_gain, dt=dt, rise_ms=rise_ms, fall_ms=fall_ms)
    smooth_gain[cons_mask] = np.minimum(smooth_gain[cons_mask], 0.0)
    smooth_gain = ndimage.uniform_filter1d(
        smooth_gain, size=max(1, round(0.015 / dt)), mode="nearest"
    )
    smooth_gain = np.clip(smooth_gain, -max_cut_db, max_boost_db)

    t_frames = (np.arange(n_frames) + 0.5) * hop
    gain_sample = np.interp(np.arange(n), t_frames, smooth_gain)
    out = x * (10.0 ** (gain_sample / 20.0))

    out_band = _safe_bandpass(out.astype(np.float32), 180.0, 3600.0, sr).astype(np.float64)
    out_f = np.pad(out_band, (0, pad_len)).reshape(n_frames, hop)
    out_e = ndimage.uniform_filter1d(np.mean(out_f**2, axis=1), size=win_frames, mode="nearest")
    out_db = 10.0 * np.log10(np.maximum(out_e, EPS))
    after_iqr = float(
        np.percentile(out_db[vowel_mask], 90) - np.percentile(out_db[vowel_mask], 10)
    )

    stats = {
        "strength": round(float(strength), 3),
        "mode": "section_local" if section_spans else "global",
        "vowel_frames": int(np.count_nonzero(vowel_mask)),
        "consonant_frames": int(np.count_nonzero(cons_mask)),
        "ref_vowel_db": round(global_ref, 2),
        "before_p90_p10_db": round(before_iqr, 2),
        "after_p90_p10_db": round(after_iqr, 2),
        "max_boost_db": round(float(np.max(smooth_gain)), 2),
        "max_cut_db": round(float(-np.min(smooth_gain)), 2),
    }
    return out.astype(np.float32), stats


# ---- 3. Clean section compressor-drive & backing-coupled section balance


def section_drive_envelope(
    lead_mono: np.ndarray,
    inst_stereo: np.ndarray,
    smap: SectionMap,
    sr: int,
    tempo_bpm: float,
    drive_scale: float = 0.65,
    drive_max_db: float = 2.5,
    restore_max_db: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Compute (pre_comp_drive_db, post_comp_restore_db, section_table)."""
    from mix_automation.v8.sections import RAMP_BEATS, ramped_steps

    n = len(lead_mono)
    inst = np.asarray(inst_stereo, dtype=np.float64)
    inst_mono = inst.mean(axis=0) if inst.ndim == 2 else inst
    if len(inst_mono) >= n:
        inst_mono = inst_mono[:n]
    else:
        inst_mono = np.pad(inst_mono, (0, n - len(inst_mono)))
    inst_comp = _safe_bandpass(inst_mono.astype(np.float32), 300.0, 4000.0, sr).astype(np.float64)

    sec_inst_db: list[float | None] = []
    weights: list[float] = []
    for s in smap.sections:
        s0 = max(0, round(s["t0"] * sr))
        s1 = min(n, round(s["t1"] * sr))
        if s["type"] is None or s["active_s"] < 2.0 or s1 - s0 < 64:
            sec_inst_db.append(None)
            weights.append(0.0)
            continue
        rms_db = float(10.0 * np.log10(np.mean(inst_comp[s0:s1] ** 2) + EPS))
        sec_inst_db.append(rms_db)
        weights.append(float(s["active_s"]))

    valid = [
        (lv, w) for lv, w in zip(sec_inst_db, weights, strict=True) if lv is not None and w > 0
    ]
    if not valid:
        zeros = np.zeros(n, dtype=np.float32)
        return zeros, zeros, []

    w_sum = sum(w for _, w in valid)
    inst_ref = sum(lv * w for lv, w in valid) / w_sum

    pre_vals: list[float] = []
    post_vals: list[float] = []
    rows: list[dict[str, Any]] = []
    for s, lv in zip(smap.sections, sec_inst_db, strict=True):
        if lv is None:
            drive = 0.0
            post = 0.0
        else:
            delta_inst = lv - inst_ref
            drive = float(np.clip(drive_scale * delta_inst, -1.5, drive_max_db))
            post = float(np.clip(-0.35 * drive, -restore_max_db, restore_max_db))
        pre_vals.append(drive)
        post_vals.append(post)
        rows.append(
            {
                "label": s["label"],
                "type": s["type"],
                "t0": s["t0"],
                "t1": s["t1"],
                "inst_comp_db": None if lv is None else round(lv, 2),
                "drive_db": round(drive, 2),
                "pre_trim_db": round(drive, 2),
                "post_restore_db": round(post, 2),
            }
        )

    bounds = [float(s["t1"]) for s in smap.sections[:-1]]
    ramp_s = RAMP_BEATS * 60.0 / max(tempo_bpm, 40.0)
    pre_env = ramped_steps(pre_vals, bounds, n, sr, ramp_s).astype(np.float32)
    post_env = ramped_steps(post_vals, bounds, n, sr, ramp_s).astype(np.float32)
    return pre_env, post_env, rows


def classify_section_roles(
    lead_mono: np.ndarray,
    inst_stereo: np.ndarray,
    smap: SectionMap,
    sr: int,
    tempo_bpm: float,
    work_level_db: float = -18.0,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Classify sections into 3 live mixing roles (`verse`, `prechorus`, `chorus`) + smooth weights."""
    from mix_automation.v8.sections import RAMP_BEATS, ramped_steps

    x = np.asarray(lead_mono, dtype=np.float64)
    n = len(x)
    inst = np.asarray(inst_stereo, dtype=np.float64)
    inst_mono = inst.mean(axis=0) if inst.ndim == 2 else inst
    inst_mono = inst_mono[:n] if len(inst_mono) >= n else np.pad(inst_mono, (0, n - len(inst_mono)))
    inst_mid = _safe_bandpass(inst_mono.astype(np.float32), 300.0, 4000.0, sr).astype(np.float64)

    secs = smap.sections
    if not secs:
        ones = np.ones(n, dtype=np.float32)
        zeros = np.zeros(n, dtype=np.float32)
        return [], {"verse": ones, "prechorus": zeros, "chorus": zeros}

    inst_dbs: list[float | None] = []
    lead_dbs: list[float | None] = []
    for s in secs:
        s0 = max(0, round(float(s["t0"]) * sr))
        s1 = min(n, round(float(s["t1"]) * sr))
        a_s = float(s.get("active_s") or 0.0)
        if s.get("type") is None or a_s < 0.8 or (s1 - s0) < 256:
            inst_dbs.append(None)
            lead_dbs.append(None)
            continue
        inst_dbs.append(float(10.0 * np.log10(np.mean(inst_mid[s0:s1] ** 2) + EPS)))
        act_lv, _ = v8_dsp.p56_threshold_db(x[s0:s1].astype(np.float32), sr)
        lead_dbs.append(float(act_lv) if np.isfinite(act_lv) else None)

    valid_inst = [lv for lv in inst_dbs if lv is not None]
    inst_groove_ref = float(np.percentile(valid_inst, 75)) if valid_inst else -26.5

    verse_inst_vals = [
        lv for s, lv in zip(secs, inst_dbs, strict=True) if s.get("type") == "verse" and lv is not None
    ]
    verse_inst_med = float(np.median(verse_inst_vals)) if verse_inst_vals else -28.0

    roles: list[str | None] = []
    seen_vocal_before = False
    for i, s in enumerate(secs):
        orig_t = s.get("type")
        a_s = float(s.get("active_s") or 0.0)
        if orig_t is None or a_s < 0.8:
            roles.append(None)
            continue
        if orig_t == "chorus":
            roles.append("chorus")
        elif orig_t == "quiet":
            roles.append("verse")
        else:
            next_is_chorus = False
            for nxt in secs[i + 1 :]:
                if nxt.get("type") is not None and float(nxt.get("active_s") or 0.0) >= 0.8:
                    next_is_chorus = nxt.get("type") == "chorus"
                    break
            i_db = inst_dbs[i]
            is_build = next_is_chorus and (
                seen_vocal_before or (i_db is not None and i_db >= verse_inst_med - 0.1)
            )
            roles.append("prechorus" if is_build else "verse")
        seen_vocal_before = True

    filled_roles: list[str] = []
    last_r = next((r for r in roles if r is not None), "verse")
    for r in roles:
        if r is not None:
            last_r = r
        filled_roles.append(last_r)

    bounds = [float(s["t1"]) for s in secs[:-1]]
    ramp_s = min(0.35, RAMP_BEATS * 60.0 / max(tempo_bpm, 40.0))
    envs: dict[str, np.ndarray] = {}
    for rname in ("verse", "prechorus", "chorus"):
        vals = [1.0 if fr == rname else 0.0 for fr in filled_roles]
        envs[rname] = ramped_steps(vals, bounds, n, sr, ramp_s).astype(np.float32)

    wsum = np.maximum(envs["verse"] + envs["prechorus"] + envs["chorus"], 1e-6)
    envs = {rname: (arr / wsum).astype(np.float32) for rname, arr in envs.items()}

    rows: list[dict[str, Any]] = []
    for s, role, lv_lead, lv_inst in zip(secs, roles, lead_dbs, inst_dbs, strict=True):
        if role is not None and lv_lead is not None:
            backing_dip = max(0.0, inst_groove_ref - lv_inst) if lv_inst is not None else 0.0
            sec_target = work_level_db - min(6.5, 0.50 * backing_dip)
            pre_trim = float(np.clip(sec_target - lv_lead, -6.0, 6.0))
        else:
            pre_trim = 0.0
        rows.append(
            {
                "label": str(s["label"]),
                "orig_type": s.get("type"),
                "mix_role": role,
                "t0": float(s["t0"]),
                "t1": float(s["t1"]),
                "active_s": float(s.get("active_s") or 0.0),
                "lead_active_db": None if lv_lead is None else round(lv_lead, 2),
                "inst_comp_db": None if lv_inst is None else round(lv_inst, 2),
                "pre_trim_db": round(pre_trim, 2),
            }
        )
    return rows, envs


def balance_sections_to_backing(
    lead_mono: np.ndarray,
    inst_stereo: np.ndarray,
    smap: SectionMap,
    sr: int,
    tempo_bpm: float,
    follow: float = 0.85,
    chorus_lift_lu: float = 0.5,
    quiet_tuck_lu: float = -0.6,
    max_adjust_db: float = 2.8,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Smoothly align post-compressor section vocal-to-backing distance within +-max_adjust_db."""
    from mix_automation.v8.sections import RAMP_BEATS, ramped_steps

    x = np.asarray(lead_mono, dtype=np.float64)
    n = len(x)
    inst = np.asarray(inst_stereo, dtype=np.float64)
    if inst.ndim == 1:
        inst = np.stack([inst, inst])
    if inst.shape[1] >= n:
        inst = inst[:, :n]
    else:
        inst = np.pad(inst, ((0, 0), (0, n - inst.shape[1])))

    if follow <= 0.0 or max_adjust_db <= 0.0 or not smap.sections:
        return x.astype(np.float32), []

    kl = v8_dsp.k_weight(np.stack([x, x]), sr)
    ki = v8_dsp.k_weight(inst, sr)
    fmask = v8_dsp.active_mask(x, sr)
    sm = np.zeros(n, dtype=bool)
    for idx in np.flatnonzero(fmask):
        sm[idx * HOP : min(n, idx * HOP + N_FFT)] = True

    sec_vi: list[float | None] = []
    weights: list[float] = []
    for s in smap.sections:
        s0 = max(0, round(s["t0"] * sr))
        s1 = min(n, round(s["t1"] * sr))
        m = sm[s0:s1]
        if s["type"] is None or int(np.count_nonzero(m)) < round(0.8 * sr):
            sec_vi.append(None)
            weights.append(0.0)
            continue
        el = float(np.sum(np.mean(kl[:, s0:s1][:, m] ** 2, axis=1)))
        ei = float(np.sum(np.mean(ki[:, s0:s1][:, m] ** 2, axis=1)))
        sec_vi.append(v8_dsp.lufs_ungated(el) - v8_dsp.lufs_ungated(ei))
        weights.append(float(np.count_nonzero(m)) / sr)

    valid = [(v, w) for v, w in zip(sec_vi, weights, strict=True) if v is not None and w > 0]
    if not valid:
        return x.astype(np.float32), []

    w_sum = sum(w for _, w in valid)
    base_vi = sum(v * w for v, w in valid) / w_sum

    role_bias = {"verse": 0.0, "chorus": float(chorus_lift_lu), "quiet": float(quiet_tuck_lu)}
    bias_mean = sum(
        role_bias.get(s["type"], 0.0) * w
        for s, w in zip(smap.sections, weights, strict=True)
        if w > 0
    ) / max(w_sum, 1e-6)

    gains: list[float] = []
    rows: list[dict[str, Any]] = []
    for s, vi in zip(smap.sections, sec_vi, strict=True):
        if vi is None:
            g = 0.0
            target_vi = None
        else:
            target_vi = base_vi + (role_bias.get(s["type"], 0.0) - bias_mean)
            g = float(np.clip(follow * (target_vi - vi), -max_adjust_db, max_adjust_db))
        gains.append(g)
        rows.append(
            {
                "label": s["label"],
                "type": s["type"],
                "before_vi_lu": None if vi is None else round(vi, 2),
                "target_vi_lu": None if target_vi is None else round(target_vi, 2),
                "adjust_db": round(g, 2),
            }
        )

    bounds = [float(s["t1"]) for s in smap.sections[:-1]]
    ramp_s = RAMP_BEATS * 60.0 / max(tempo_bpm, 40.0)
    env_db = ramped_steps(gains, bounds, n, sr, ramp_s)
    out = x * (10.0 ** (env_db / 20.0))
    return out.astype(np.float32), rows


# ---- 4. Backing-guided deterministic EQ (Persistent Q v8_correction_eq/1 format)


def estimate_vocal_f0_hz(vocal_mono: np.ndarray, sr: int) -> float:
    """Lightweight autocorrelation median F0 over voiced frames (85-550 Hz); fallback 200 Hz."""
    x = np.asarray(vocal_mono, dtype=np.float64)
    if len(x) < 2048 or float(np.max(np.abs(x))) < 1e-5:
        return 200.0
    bp = _safe_bandpass(x.astype(np.float32), 80.0, 900.0, sr).astype(np.float64)
    win = 2048
    hop = 1024
    lag_min = max(1, int(sr / 550.0))
    lag_max = min(win // 2 - 1, int(sr / 85.0))
    if lag_max <= lag_min:
        return 200.0

    n_fr = 1 + (len(bp) - win) // hop
    if n_fr <= 0:
        return 200.0
    energies = np.array([np.mean(bp[i * hop : i * hop + win] ** 2) for i in range(n_fr)])
    thr = float(np.percentile(energies, 85)) * 0.15
    f0s: list[float] = []
    step = max(1, n_fr // 120)
    for i in range(0, n_fr, step):
        if energies[i] < thr or energies[i] < 1e-10:
            continue
        seg = bp[i * hop : i * hop + win]
        seg = seg - np.mean(seg)
        ac = signal.correlate(seg, seg, mode="full")[win - 1 :]
        r0 = float(ac[0])
        if r0 <= 1e-12:
            continue
        roi = ac[lag_min:lag_max] / r0
        k = int(np.argmax(roi))
        if roi[k] >= 0.45:
            f0s.append(sr / float(lag_min + k))
    return float(np.median(f0s)) if len(f0s) >= 3 else 200.0


def _ltas_power_sr(
    x: np.ndarray, sr: int, n_fft: int = 8192, hop: int = 2048
) -> tuple[np.ndarray, np.ndarray]:
    """Return (frame_powers [T, F], freqs [F]) at arbitrary sample rate."""
    from numpy.lib.stride_tricks import sliding_window_view

    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 2:
        a = a.mean(axis=0)
    if len(a) < n_fft:
        a = np.pad(a, (0, n_fft - len(a)))
    fr = sliding_window_view(a, n_fft)[::hop]
    win = np.hanning(n_fft).astype(np.float32)
    out = np.empty((fr.shape[0], n_fft // 2 + 1), dtype=np.float32)
    for i in range(0, fr.shape[0], 256):
        out[i : i + 256] = np.abs(np.fft.rfft(fr[i : i + 256] * win, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    return out, freqs


def _smooth_ltas_db(
    power: np.ndarray, freqs: np.ndarray, grid: np.ndarray, width_oct: float
) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(power, dtype=np.float64)])
    lo = np.searchsorted(freqs, grid * 2.0 ** (-width_oct / 2.0))
    hi = np.maximum(np.searchsorted(freqs, grid * 2.0 ** (width_oct / 2.0)), lo + 1)
    hi = np.minimum(hi, len(power))
    lo = np.minimum(lo, hi - 1)
    return 10.0 * np.log10((cs[hi] - cs[lo]) / np.maximum(hi - lo, 1) + 1e-20)


def backing_guided_eq_profile(
    lead_mono: np.ndarray,
    inst_stereo: np.ndarray,
    sr: int,
    profile: V9Profile | None = None,
    voice: str = "ryo",
    sample_mask_override: np.ndarray | None = None,
    section_tag: str = "full",
    backing_density: float | None = None,
) -> dict[str, Any]:
    """Build a deterministic, backing-relative Persistent Q config (v8_correction_eq/1).

    v9.11.0 upgrades:
      - Stronger PAZ-style low-mid bloat clearing (`excess > 1.2 dB` -> broad `Q=1.25` cut
        of `0.85 * (excess - 0.8)` up to `-4.2 dB`) so chesty vocals lose proximity bloat and
        blend cleanly into brighter backings without muffling consonants.
      - Preserves `2.45 kHz` / `4.5 kHz` syllable articulation across ballads & mid-pop
        (`dens_push_scale = 0.82..1.0`) so tucked vocals remain crisp and intelligible.
    """
    from mix_automation.v8 import correction_eq as ceq

    prof = profile or V9Profile()
    lead_arr = np.asarray(lead_mono, dtype=np.float32)
    if sample_mask_override is not None and len(sample_mask_override) >= len(lead_arr):
        m_sub = np.asarray(sample_mask_override[: len(lead_arr)], dtype=bool)
        if int(np.count_nonzero(m_sub)) >= sr:
            lead_for_eq = lead_arr[m_sub]
            inst_arr = np.asarray(inst_stereo, dtype=np.float32)
            inst_m = inst_arr.mean(axis=0) if inst_arr.ndim == 2 else inst_arr
            inst_for_eq = inst_m[: len(lead_arr)][m_sub] if len(inst_m) >= len(lead_arr) else inst_m
        else:
            lead_for_eq = lead_arr
            inst_for_eq = inst_stereo
    else:
        lead_for_eq = lead_arr
        inst_for_eq = inst_stereo

    pv, freqs = _ltas_power_sr(lead_for_eq, sr)
    lev = 10.0 * np.log10(pv.sum(axis=1) + 1e-20)
    voiced = lev >= (float(np.percentile(lev, 95)) - 30.0)
    if not np.any(voiced):
        voiced = np.ones(len(lev), dtype=bool)
    v_ltas = pv[voiced].mean(axis=0)

    pi, _ = _ltas_power_sr(inst_for_eq, sr)
    i_ltas = pi.mean(axis=0)

    f0_hz = estimate_vocal_f0_hz(lead_for_eq, sr)
    mic_debias = float(np.clip(getattr(prof, "mic_debias_strength", 0.0), 0.0, 1.0))
    eff_hpf_min = float(prof.hpf_min_hz)
    if mic_debias > 0.05 and (backing_density is None or backing_density >= 0.35):
        # Pop/rock arrangements benefit from a clean 95 Hz floor so proximity rumble doesn't pump comps
        eff_hpf_min = max(eff_hpf_min, 80.0 + 16.0 * mic_debias)
    hpf_hz = float(np.clip((0.48 if mic_debias > 0.05 else 0.45) * f0_hz, eff_hpf_min, prof.hpf_max_hz))

    grid96 = 80.0 * 2.0 ** (np.arange(int(np.log2(16000.0 / 80.0) * 96) + 1) / 96.0)
    grid24 = 80.0 * 2.0 ** (np.arange(int(np.log2(16000.0 / 80.0) * 24) + 1) / 24.0)

    v24 = _smooth_ltas_db(v_ltas, freqs, grid24, 1.0 / 3.0)
    i24 = _smooth_ltas_db(i_ltas, freqs, grid24, 1.0 / 3.0)
    norm_m = (grid24 >= 200.0) & (grid24 <= 10000.0)
    v24_n = v24 - float(np.mean(v24[norm_m]))
    i24_n = i24 - float(np.mean(i24[norm_m]))
    excess_over_inst = v24_n - i24_n

    def _band_e(spec: np.ndarray, lo: float, hi: float) -> float:
        sel = (freqs >= lo) & (freqs < hi)
        return float(np.sum(spec[sel]) + 1e-20)

    ref_core = _band_e(v_ltas, 700.0, 3000.0)
    low_chest_rel_db = float(10.0 * np.log10(_band_e(v_ltas, 115.0, 290.0) / ref_core))
    body_rel_db = float(10.0 * np.log10(_band_e(v_ltas, 180.0, 700.0) / ref_core))
    box_mic_rel_db = float(
        10.0
        * np.log10(
            _band_e(v_ltas, 500.0, 900.0)
            / np.sqrt(_band_e(v_ltas, 240.0, 450.0) * _band_e(v_ltas, 1500.0, 3200.0) + 1e-30)
        )
    )
    nasal_vs_fwd_db = float(
        10.0 * np.log10(_band_e(v_ltas, 700.0, 1450.0) / _band_e(v_ltas, 1500.0, 3500.0))
    )
    push_rel_db = float(10.0 * np.log10(_band_e(v_ltas, 1600.0, 3400.0) / ref_core))
    edge_rel_db = float(10.0 * np.log10(_band_e(v_ltas, 3000.0, 6000.0) / ref_core))
    air_rel_db = float(10.0 * np.log10(_band_e(v_ltas, 8000.0, 14000.0) / ref_core))
    hi_mic_rel_db = float(10.0 * np.log10(_band_e(v_ltas, 4000.0, 12000.0) / ref_core))

    v_lm = _band_e(v_ltas, 200.0, 650.0)
    i_lm = _band_e(i_ltas, 200.0, 650.0)
    v_um = _band_e(v_ltas, 1600.0, 5000.0)
    i_um = _band_e(i_ltas, 1600.0, 5000.0)
    lowmid_vs_um_vi_excess_db = float(10.0 * np.log10((v_lm / i_lm) / (v_um / i_um)))

    t_dens = 1.0 if backing_density is None else density_blend_factor(backing_density)
    dens_push_scale = 0.82 + 0.18 * t_dens
    # When post-chain closed-loop EQ is active, keep pre-chain static presence/clarity modest
    # so open-loop EQ + SlickEQ + closed-loop EQ never triple-stack upper highs!
    use_cl_eq = float(getattr(prof, "perceptual_closed_loop", 0.0)) >= 0.5
    use_clean_sub = float(getattr(prof, "clean_subtractive_eq", 0.0)) >= 0.5
    cl_push_scale = (0.0 if use_clean_sub else 0.48) if use_cl_eq else 1.0
    sec_push_scale = (
        (0.78 if section_tag == "verse" else (0.92 if section_tag == "prechorus" else 1.0))
        * dens_push_scale
        * cl_push_scale
    )

    bands: list[dict[str, Any]] = [
        {
            "band": 1,
            "enabled": True,
            "type": "Highpass",
            "frequency_hz": round(hpf_hz, 1),
            "gain_db": 0.0,
            "q": 0.7,
            "slope_db_oct": 18.0,
            "placement": "Stereo",
            "extra": {},
        }
    ]
    next_band = 2
    diag_peaks: list[dict[str, Any]] = []

    def _add_band(
        freq: float,
        gain: float,
        q: float,
        extra: dict[str, Any] | None = None,
        tag: str = "",
        band_type: str = "Peaking",
    ) -> None:
        nonlocal next_band
        bands.append(
            {
                "band": next_band,
                "enabled": True,
                "type": band_type,
                "frequency_hz": round(float(freq), 1),
                "gain_db": round(float(gain), 2),
                "q": round(float(q), 2),
                "slope_db_oct": None,
                "placement": "Stereo",
                "extra": dict(extra or {}),
            }
        )
        diag_peaks.append(
            {
                "band": next_band,
                "tag": tag,
                "type": band_type,
                "hz": round(float(freq), 1),
                "gain_db": round(float(gain), 2),
            }
        )
        next_band += 1

    def _pick_peaks(
        lo: float, hi: float, n_max: int, fine_oct: float, env_oct: float, thr_db: float
    ) -> list[tuple[float, float]]:
        prom = _smooth_ltas_db(v_ltas, freqs, grid96, fine_oct) - _smooth_ltas_db(
            v_ltas, freqs, grid96, env_oct
        )
        pk, _ = signal.find_peaks(prom)
        cands = sorted(
            (int(k) for k in pk if lo <= grid96[k] <= hi and prom[k] >= thr_db),
            key=lambda k: -prom[k],
        )
        chosen: list[int] = []
        for k in cands:
            if len(chosen) >= n_max:
                break
            if all(abs(np.log2(grid96[k] / grid96[c])) >= (1.0 / 4.0) for c in chosen):
                chosen.append(k)
        return [(float(grid96[k]), float(prom[k])) for k in chosen]

    # 0. Stage-A Mic & Room De-Biasing (v9.16.0, source-only normalization BEFORE compression)
    # Brings any client mic/proximity/booth coloration into a clean commercial vocal corridor
    # regardless of how warm/dark the backing track is.
    mic_low_shelf_db = 0.0
    mic_box_cut_db = 0.0
    mic_hi_shelf_db = 0.0
    if mic_debias > 0.05:
        # 0a. Proximity & low-chest guard (115-290 Hz vs 700-3000 Hz core, anticipating ~6 dB comp lift)
        prox_over = max((low_chest_rel_db - (-9.5)) * 0.50, (body_rel_db - (-1.5)) * 0.68)
        if prox_over > 0.45:
            mic_low_shelf_db = -float(np.clip(prox_over * mic_debias, 0.5, 4.2))
            _add_band(
                220.0,
                mic_low_shelf_db,
                0.71,
                tag="mic_proximity_low_shelf",
                band_type="LowShelf",
            )
        # 0b. Untreated booth / closet boxiness resonance (500-900 Hz anomaly > +7.2 dB)
        if box_mic_rel_db > 7.2:
            box_sel_m = (freqs >= 520.0) & (freqs <= 880.0)
            box_m_hz = (
                float(np.sum(freqs[box_sel_m] * v_ltas[box_sel_m]) / (np.sum(v_ltas[box_sel_m]) + 1e-20))
                if np.any(box_sel_m)
                else 700.0
            )
            mic_box_cut_db = -float(np.clip((box_mic_rel_db - 7.2) * 0.65 * mic_debias, 0.5, 3.5))
            _add_band(float(np.clip(box_m_hz, 540.0, 860.0)), mic_box_cut_db, 1.6, tag="mic_booth_box_debias")
        # 0c. Mic high-end tilt neutralization (dark dynamic mic < -18.8 dB vs bright condenser > -14.2 dB)
        if hi_mic_rel_db < -18.8:
            raw_hi_lift = (-18.8 - hi_mic_rel_db) * 0.60 * mic_debias
            if raw_hi_lift >= 0.45:
                mic_hi_shelf_db = float(np.clip(raw_hi_lift, 0.45, 3.0))
                _add_band(5000.0, mic_hi_shelf_db, 0.71, tag="mic_dark_hi_debias", band_type="HighShelf")
        elif hi_mic_rel_db > -14.2:
            raw_hi_cut = (hi_mic_rel_db - (-14.2)) * 0.60 * mic_debias
            if raw_hi_cut >= 0.45:
                mic_hi_shelf_db = -float(np.clip(raw_hi_cut, 0.45, 3.0))
                _add_band(5500.0, mic_hi_shelf_db, 0.71, tag="mic_bright_hi_debias", band_type="HighShelf")

    # 1a. PAZ-style backing-relative low-mid bloat clearing (broad Q=1.25 -> clean transparency!)
    # Subtract attenuation already handled by Stage-A mic_proximity_low_shelf to prevent double-cutting!
    lowmid_tilt_cut_db = 0.0
    lowmid_tilt_hz = 0.0
    rem_lm_excess_db = lowmid_vs_um_vi_excess_db + 0.65 * mic_low_shelf_db
    if rem_lm_excess_db > 1.2 and prof.eq_lowmid_tilt_max_cut_db > 0.2:
        lm_m24 = (grid24 >= 220.0) & (grid24 <= 560.0)
        sub_ex = excess_over_inst[lm_m24]
        sub_f = grid24[lm_m24]
        k_pk = int(np.argmax(sub_ex))
        lowmid_tilt_hz = float(np.clip(sub_f[k_pk], 240.0, 520.0))
        raw_tilt = (rem_lm_excess_db - 0.8) * 0.85
        lowmid_tilt_cut_db = -float(np.clip(raw_tilt, 0.8, prof.eq_lowmid_tilt_max_cut_db))
        _add_band(lowmid_tilt_hz, lowmid_tilt_cut_db, 1.25, tag="paz_lowmid_tilt_clear")

    # 1b. Surgical low-mid resonance control
    has_box_cut = 340.0 <= lowmid_tilt_hz <= 490.0
    if body_rel_db > -3.5 and prof.eq_lowmid_max_cut_db > 0.2:
        lm_peaks = _pick_peaks(260.0, 680.0, 1, 1.0 / 12.0, 1.0, 1.5)
        for hz, prom_db in lm_peaks:
            if lowmid_tilt_hz > 0.0 and abs(np.log2(hz / lowmid_tilt_hz)) < 0.22:
                continue
            idx24 = int(np.argmin(np.abs(grid24 - hz)))
            backing_push = max(0.0, float(excess_over_inst[idx24])) * 0.16
            raw_cut = 1.0 + 0.45 * (prom_db - 1.5) + backing_push
            cut = -float(np.clip(raw_cut, 0.9, prof.eq_lowmid_max_cut_db))
            _add_band(hz, cut, 3.2, tag="lowmid_resonance")
            if 340.0 <= hz <= 490.0:
                has_box_cut = True

    # 1c. Broad boxiness clarity pocket (360-460 Hz)
    if not has_box_cut and body_rel_db > -2.8 and prof.eq_box_pocket_max_db > 0.1:
        box_e = _band_e(v_ltas, 355.0, 475.0)
        chest_e = _band_e(v_ltas, 185.0, 295.0)
        pres_e = _band_e(v_ltas, 1750.0, 3500.0)
        box_vs_ref_db = float(10.0 * np.log10(box_e / np.sqrt(chest_e * pres_e + 1e-30)))
        if box_vs_ref_db > 1.2:
            box_sel = (freqs >= 360.0) & (freqs <= 465.0)
            box_hz = (
                float(np.sum(freqs[box_sel] * v_ltas[box_sel]) / (np.sum(v_ltas[box_sel]) + 1e-20))
                if np.any(box_sel)
                else 410.0
            )
            box_cut = -float(
                np.clip((box_vs_ref_db - 1.2) * 0.55, 0.65, prof.eq_box_pocket_max_db)
            )
            _add_band(float(np.clip(box_hz, 375.0, 450.0)), box_cut, 2.0, tag="boxiness_pocket")

    # 2. Body warmth restore ONLY when genuinely lean AND not low-mid heavy vs backing
    body_restore_db = 0.0
    if (
        body_rel_db < -2.4
        and lowmid_vs_um_vi_excess_db < 1.2
        and prof.eq_body_restore_max_db > 0.05
    ):
        body_restore_db = float(
            np.clip((-2.4 - body_rel_db) * 0.55, 0.4, prof.eq_body_restore_max_db)
        )
        _add_band(245.0, body_restore_db, 0.85, tag="core_body_restore")

    # 2b. Clear muffled / nasal honk buildup (700-1450 Hz) + dynamic nasal stabilizer
    nasal_cut_db = 0.0
    eff_nasal_max = float(prof.eq_nasal_max_cut_db) + (1.6 * mic_debias if mic_debias > 0.05 else 0.0)
    if nasal_vs_fwd_db > 2.2 and eff_nasal_max > 0.05:
        nasal_sel = (freqs >= 750.0) & (freqs <= 1380.0)
        if np.any(nasal_sel):
            nasal_centroid = float(
                np.sum(freqs[nasal_sel] * v_ltas[nasal_sel]) / (np.sum(v_ltas[nasal_sel]) + 1e-20)
            )
            nasal_hz = float(np.clip(nasal_centroid, 780.0, 1320.0))
        else:
            nasal_hz = 1000.0
        nasal_cut_db = -float(
            np.clip((nasal_vs_fwd_db - 2.2) * 0.42, 0.5, eff_nasal_max)
        )
        _add_band(nasal_hz, nasal_cut_db, 1.55, tag="nasal_muffle_clear")

    if prof.eq_dyn_nasal_range_db > 0.2 and nasal_vs_fwd_db > 1.8:
        best_nasal: tuple[float, float] | None = None
        for fc in (860.0, 1060.0, 1260.0):
            sel = (freqs >= fc / 1.18) & (freqs <= fc * 1.18)
            if not np.any(sel):
                continue
            b_db = 10.0 * np.log10(pv[voiced][:, sel].sum(axis=1) + 1e-20)
            swing = float(np.percentile(b_db, 92) - np.percentile(b_db, 50))
            if best_nasal is None or swing > best_nasal[0]:
                best_nasal = (swing, fc)
        if best_nasal is not None:
            _sw, dyn_nasal_hz = best_nasal
            _add_band(
                dyn_nasal_hz,
                0.0,
                2.2,
                extra={
                    "dynamic": True,
                    "threshold": -20.0,
                    "dynamic_range": round(prof.eq_dyn_nasal_range_db, 2),
                    "ratio": 2.4,
                    "attack": 10.0,
                    "release": 75.0,
                },
                tag="dynamic_nasal_stabilizer",
            )

    # 3. Strict narrow ringing notch in 2-5 kHz (Q=5.0)
    for hz, _prom_db in _pick_peaks(2000.0, 5000.0, 1, 1.0 / 16.0, 1.0, 2.0):
        _add_band(hz, -prof.eq_notch_cut_db, 5.0, tag="uppermid_narrow_ring")

    # 3b. Articulation-preserving forward core push (1.6-3.4 kHz)
    forward_push_db = 0.0
    max_fwd_db = prof.eq_forward_push_max_db * cl_push_scale
    if push_rel_db < -4.5 and max_fwd_db > 0.05:
        raw_push = (-4.5 - push_rel_db) * 0.78 * sec_push_scale
        forward_push_db = float(np.clip(raw_push, min(0.45, max_fwd_db), max_fwd_db))
        push_hz = 2300.0 if section_tag == "verse" else 2500.0
        _add_band(push_hz, forward_push_db, 0.95, tag="forward_core_push")

    # 4. Crisp syllable contour clarity restoration (3-6 kHz)
    clarity_restore_db = 0.0
    max_clar_db = prof.eq_clarity_restore_max_db * cl_push_scale
    if edge_rel_db < -9.8 and max_clar_db > 0.05:
        raw_clar = (-9.8 - edge_rel_db) * 0.65 * sec_push_scale
        clarity_restore_db = float(np.clip(raw_clar, min(0.45, max_clar_db), max_clar_db))
        _add_band(4400.0, clarity_restore_db, 0.95, tag="contour_clarity_restore")

    # 5. Narrow HF metallic ring control (8-14 kHz, surgical Q=5.0)
    for hz, _prom_db in _pick_peaks(8000.0, 14000.0, 1, 1.0 / 48.0, 1.0 / 3.0, 0.8):
        _add_band(hz, -prof.eq_notch_cut_db, 5.0, tag="hf_narrow_ring")

    # 6. Dynamic low-mid mud guard ONLY when low-mid isn't already deficient
    if prof.eq_dyn_lowmid_range_db > 0.2 and body_rel_db >= -2.2:
        cand_hz = (220.0, 340.0, 500.0)
        best_dyn: tuple[float, float] | None = None
        for fc in cand_hz:
            sel = (freqs >= fc / 1.25) & (freqs <= fc * 1.25)
            if not np.any(sel):
                continue
            b_db = 10.0 * np.log10(pv[voiced][:, sel].sum(axis=1) + 1e-20)
            swing = float(np.percentile(b_db, 90) - np.percentile(b_db, 50))
            if best_dyn is None or swing > best_dyn[0]:
                best_dyn = (swing, fc)
        if best_dyn is not None:
            _swing, dyn_hz = best_dyn
            _add_band(
                dyn_hz,
                0.0,
                2.4,
                extra={
                    "dynamic": True,
                    "threshold": -22.0,
                    "dynamic_range": round(prof.eq_dyn_lowmid_range_db, 2),
                    "ratio": 2.3,
                    "attack": 10.0,
                    "release": 80.0,
                },
                tag="dynamic_lowmid",
            )

    hi_mask = (grid24 >= 6000.0) & (grid24 < 16000.0)
    high_gap_db = float(np.mean(i24_n[hi_mask] - v24_n[hi_mask]))
    high_tame_db = 0.0
    if high_gap_db < 3.5 and air_rel_db > -15.0 and prof.eq_high_tame_max_cut_db > 0.0:
        high_tame_db = -float(
            np.clip((3.5 - high_gap_db) * 0.40, 0.0, prof.eq_high_tame_max_cut_db)
        )
        if high_tame_db <= -0.35:
            _add_band(8500.0, high_tame_db, 0.7, tag="dark_backing_high_tame")

    if prof.eq_punch_db > 0.05:
        _add_band(prof.eq_punch_hz, prof.eq_punch_db, prof.eq_punch_q, tag="optional_mid_punch")

    cfg = {
        "format": ceq.FORMAT,
        "voice": voice,
        "plugin": ceq.PLUGIN,
        "source": {
            "auto": "v9.dsp.backing_guided_eq_profile",
            "section": section_tag,
            "f0_median_hz": round(f0_hz, 1),
            "hpf_hz": round(hpf_hz, 1),
            "low_chest_115_290_rel_db": round(low_chest_rel_db, 2),
            "body_180_700_rel_db": round(body_rel_db, 2),
            "box_500_900_rel_db": round(box_mic_rel_db, 2),
            "hi_mic_4k_12k_rel_db": round(hi_mic_rel_db, 2),
            "mic_low_shelf_db": round(mic_low_shelf_db, 2),
            "mic_box_cut_db": round(mic_box_cut_db, 2),
            "mic_hi_shelf_db": round(mic_hi_shelf_db, 2),
            "lowmid_vs_um_vi_excess_db": round(lowmid_vs_um_vi_excess_db, 2),
            "lowmid_tilt_cut_db": round(lowmid_tilt_cut_db, 2),
            "nasal_vs_fwd_db": round(nasal_vs_fwd_db, 2),
            "push_1k6_3k4_rel_db": round(push_rel_db, 2),
            "edge_3k_6k_rel_db": round(edge_rel_db, 2),
            "air_8k_14k_rel_db": round(air_rel_db, 2),
            "body_restore_db": round(body_restore_db, 2),
            "nasal_cut_db": round(nasal_cut_db, 2),
            "forward_push_db": round(forward_push_db, 2),
            "clarity_restore_db": round(clarity_restore_db, 2),
            "backing_minus_vocal_high_gap_db": round(high_gap_db, 2),
            "high_tame_db": round(high_tame_db, 2),
            "eq_punch_db": round(prof.eq_punch_db, 2),
            "peaks": diag_peaks,
        },
        "global": {},
        "bands": bands,
    }
    return ceq.validate(cfg)


def apply_punch_peaking_eq(
    audio: np.ndarray,
    sr: int,
    gain_db: float = 1.2,
    freq_hz: float = 1800.0,
    q: float = 1.0,
) -> np.ndarray:
    """Reversible RBJ peaking filter for safe A/B comparison of subtle vocal midrange punch."""
    if abs(gain_db) < 1e-3:
        return np.asarray(audio, dtype=np.float32)
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * min(freq_hz, 0.45 * sr) / sr
    cw = np.cos(w0)
    alpha = np.sin(w0) / (2.0 * q)
    b = np.array([1.0 + alpha * a, -2.0 * cw, 1.0 - alpha * a])
    den = np.array([1.0 + alpha / a, -2.0 * cw, 1.0 - alpha / a])
    sos = (np.concatenate([b, den]) / den[0])[None, :]
    return signal.sosfilt(sos, np.asarray(audio, dtype=np.float64), axis=-1).astype(np.float32)


# ---- 5. Mid-only adaptive unmasking & intelligibility-band formant pocket

UNMASK_BANDS_HZ: tuple[tuple[float, float], ...] = ((350.0, 900.0), (1000.0, 4200.0))
UNMASK_WEIGHTS: tuple[float, float] = (0.42, 1.0)
UNMASK_HARD_CAP_DB = 2.5
_UNMASK_NFFT = 2048
_UNMASK_HOP = 512


def _unmask_band_weights(freqs: np.ndarray) -> np.ndarray:
    """Smooth log-frequency raised-cosine masks for UNMASK_BANDS_HZ."""
    lf = np.log2(np.maximum(freqs, 1.0))
    taper = 0.25
    w = np.zeros((len(UNMASK_BANDS_HZ), len(freqs)), dtype=np.float64)
    for i, (lo_hz, hi_hz) in enumerate(UNMASK_BANDS_HZ):
        l0, l1 = np.log2(lo_hz), np.log2(hi_hz)
        up = 0.5 - 0.5 * np.cos(np.pi * np.clip((lf - (l0 - taper)) / taper, 0.0, 1.0))
        dn = 0.5 + 0.5 * np.cos(np.pi * np.clip((lf - l1) / taper, 0.0, 1.0))
        w[i] = up * dn
    return w


def adaptive_mid_unmask(
    inst_stereo: np.ndarray,
    vocal_mono: np.ndarray,
    sr: int,
    max_db: float = 0.75,
    attack_ms: float = 12.0,
    release_ms: float = 110.0,
    chorus_env: np.ndarray | None = None,
    verse_scale: float = 0.45,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Carve a subtle vocal pocket strictly in the backing Mid channel (Side 100% untouched)."""
    inst = np.asarray(inst_stereo, dtype=np.float64)
    if inst.ndim == 1:
        inst = np.stack([inst, inst])
    n = inst.shape[1]
    cap_db = float(np.clip(max_db, 0.0, UNMASK_HARD_CAP_DB))
    v_scale = float(np.clip(verse_scale, 0.0, 1.0))
    stats: dict[str, Any] = {
        "max_db": round(cap_db, 3),
        "verse_scale": round(v_scale, 3) if chorus_env is not None else 1.0,
        "channel_mode": "mid_only",
        "bands_hz": [list(b) for b in UNMASK_BANDS_HZ],
        "weights": list(UNMASK_WEIGHTS),
    }
    if cap_db <= 0.0 or n < _UNMASK_NFFT:
        stats["bands"] = [{"mean_gr_db": 0.0, "max_gr_db": 0.0} for _ in UNMASK_BANDS_HZ]
        return inst.astype(np.float32), stats

    key = np.zeros(n, dtype=np.float64)
    v = np.asarray(vocal_mono, dtype=np.float64)[:n]
    key[: len(v)] = v

    mid = 0.5 * (inst[0] + inst[1])
    side = 0.5 * (inst[0] - inst[1])

    win = np.sqrt(signal.get_window("hann", _UNMASK_NFFT, fftbins=True))
    kw = {
        "fs": sr,
        "window": win,
        "nperseg": _UNMASK_NFFT,
        "noverlap": _UNMASK_NFFT - _UNMASK_HOP,
        "boundary": "zeros",
        "padded": True,
    }
    freqs, times, z_m = signal.stft(mid, **kw)
    _, _, z_k = signal.stft(key, **kw)
    p_m = np.abs(z_m) ** 2
    p_k = np.abs(z_k) ** 2
    frame_dt = _UNMASK_HOP / float(sr)

    if chorus_env is not None:
        c = np.asarray(chorus_env, dtype=np.float64)
        c = c[:n] if len(c) >= n else np.pad(c, (0, n - len(c)))
        c_idx = np.clip(np.round(times * sr).astype(int), 0, n - 1)
        sec_mult = v_scale + (1.0 - v_scale) * np.clip(c[c_idx], 0.0, 1.0)
    else:
        sec_mult = np.ones(len(times), dtype=np.float64)

    key_db = 10.0 * np.log10(np.sum(p_k, axis=0) + EPS)
    key_on = key_db > (float(np.max(key_db)) - 45.0)

    w_f = _unmask_band_weights(freqs)
    gain_db_bins = np.zeros_like(p_m)
    band_stats: list[dict[str, float]] = []
    for b, (lo_hz, hi_hz) in enumerate(UNMASK_BANDS_HZ):
        sel = (freqs >= lo_hz) & (freqs < hi_hz)
        e_k = p_k[sel].sum(axis=0)
        e_m = p_m[sel].sum(axis=0)
        ratio_db = 10.0 * np.log10((e_k + EPS) / (e_m + EPS))
        t = np.clip((ratio_db - (-10.0)) / 12.0, 0.0, 1.0)
        raw_gr = np.where(
            key_on & (e_k > EPS * 10), t * UNMASK_WEIGHTS[b] * cap_db * sec_mult, 0.0
        )
        gr = _asym_smooth_1d(raw_gr, dt=frame_dt, rise_ms=attack_ms, fall_ms=release_ms)
        gr = np.minimum(gr, cap_db)
        gain_db_bins -= np.outer(w_f[b], gr)
        on = key_on if np.any(key_on) else np.ones_like(key_on, dtype=bool)
        band_stats.append(
            {
                "mean_gr_db": round(float(np.mean(gr[on])), 3),
                "max_gr_db": round(float(np.max(gr)), 3),
            }
        )

    g = 10.0 ** (gain_db_bins / 20.0)
    ikw = {k: val for k, val in kw.items() if k not in ("boundary", "padded")}
    _, mid_out = signal.istft(z_m * g, **ikw, boundary=True)
    mid_out = mid_out[:n]
    out = np.stack([mid_out + side, mid_out - side])
    stats["bands"] = band_stats
    return out.astype(np.float32), stats


def formant_mid_intelligibility_pocket(
    inst_stereo: np.ndarray,
    vocal_mono: np.ndarray,
    sr: int,
    *,
    max_db: float = 1.85,
    lo_hz: float = 900.0,
    hi_hz: float = 4400.0,
    chorus_env: np.ndarray | None = None,
    verse_scale: float = 0.45,
) -> np.ndarray:
    """Fine STFT formant-tracking Mid pocket strictly in the intelligibility band (900-4400 Hz).

    Leaves backing low-mids (`< 900 Hz`) and Side (`100%`) untouched so the backing stays solid
    and glued around the vocal while tucked syllable transients remain razor-clear.
    """
    inst = np.asarray(inst_stereo, dtype=np.float64)
    if inst.ndim == 1:
        inst = np.stack([inst, inst])
    n = inst.shape[1]
    cap_db = float(np.clip(max_db, 0.0, 2.5))
    if cap_db <= 0.02 or n < _UNMASK_NFFT:
        return inst.astype(np.float32)

    key = np.zeros(n, dtype=np.float64)
    v = np.asarray(vocal_mono, dtype=np.float64)[:n]
    key[: len(v)] = v

    mid = 0.5 * (inst[0] + inst[1])
    side = 0.5 * (inst[0] - inst[1])

    win = np.sqrt(signal.get_window("hann", _UNMASK_NFFT, fftbins=True))
    kw = {
        "fs": sr,
        "window": win,
        "nperseg": _UNMASK_NFFT,
        "noverlap": _UNMASK_NFFT - _UNMASK_HOP,
        "boundary": "zeros",
        "padded": True,
    }
    freqs, times, z_m = signal.stft(mid, **kw)
    _, _, z_k = signal.stft(key, **kw)
    p_m = np.abs(z_m) ** 2
    p_k = np.abs(z_k) ** 2

    p_k_sm = ndimage.uniform_filter1d(p_k, size=3, axis=0, mode="nearest")
    p_m_sm = ndimage.uniform_filter1d(p_m, size=3, axis=0, mode="nearest")

    lf = np.log2(np.maximum(freqs, 1.0))
    up = 0.5 - 0.5 * np.cos(np.pi * np.clip((lf - (np.log2(lo_hz) - 0.30)) / 0.30, 0.0, 1.0))
    dn = 0.5 + 0.5 * np.cos(np.pi * np.clip((lf - np.log2(hi_hz)) / 0.30, 0.0, 1.0))
    band_w = up * dn

    if chorus_env is not None:
        c = np.asarray(chorus_env, dtype=np.float64)
        c = c[:n] if len(c) >= n else np.pad(c, (0, n - len(c)))
        c_idx = np.clip(np.round(times * sr).astype(int), 0, n - 1)
        sec_mult = verse_scale + (1.0 - verse_scale) * np.clip(c[c_idx], 0.0, 1.0)
    else:
        sec_mult = np.ones(len(times), dtype=np.float64)

    key_tot_db = 10.0 * np.log10(np.sum(p_k, axis=0) + EPS)
    key_on = key_tot_db > (float(np.max(key_tot_db)) - 42.0)

    ratio_db = 10.0 * np.log10((p_k_sm + EPS) / (p_m_sm + EPS))
    t = np.clip((ratio_db - (-12.0)) / 14.0, 0.0, 1.0)
    raw_gr = np.where(key_on[None, :], t * band_w[:, None] * cap_db * sec_mult[None, :], 0.0)
    gr_sm = np.minimum(ndimage.uniform_filter1d(raw_gr, size=5, axis=1, mode="nearest"), cap_db)

    g = 10.0 ** (-gr_sm / 20.0)
    ikw = {k: val for k, val in kw.items() if k not in ("boundary", "padded")}
    _, mid_out = signal.istft(z_m * g, **ikw, boundary=True)
    mid_out = mid_out[:n]
    return np.stack([mid_out + side, mid_out - side]).astype(np.float32)


# ---- 6. Backing-driven spatial plan (shorter pre-delay + deeper blend)


@dataclass(frozen=True)
class SpacePlan:
    """Safe spatial & delay settings derived deterministically from the backing track."""

    archetype: str               # "dry_tight" | "standard_pop" | "lush_ballad"
    density_01: float            # 0 = sparse ballad, 1 = dense fast Vocaloid/rock
    tempo_bpm: float
    onset_density_hz: float
    inst_side_mid_db: float
    inst_brightness_db: float
    doubler_send_db: float
    doubler_chorus_extra_db: float
    room_send_db: float
    room_decay_s: float
    plate_send_db: float
    plate_decay_s: float
    plate_predelay_ms: float
    delay_send_db: float
    delay_type: int              # 0 = 1/16 single tap, 1 = 1/8 repeat
    fx_duck_db: float
    vocal_target_offset_lu: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _lerp(a: float, b: float, t: float) -> float:
    return float(a + (b - a) * np.clip(t, 0.0, 1.0))


def analyze_backing_space(
    inst_stereo: np.ndarray,
    sr: int,
    tempo_bpm: float,
    profile: V9Profile | None = None,
    *,
    backing_tightness_01: float | None = None,
) -> SpacePlan:
    """Derive a safe, backing-matched spatial plan purely from the backing track."""
    prof = profile or V9Profile()
    inst = np.asarray(inst_stereo, dtype=np.float64)
    if inst.ndim == 1:
        inst = np.stack([inst, inst])

    mid = 0.5 * (inst[0] + inst[1])
    side = 0.5 * (inst[0] - inst[1])

    e_m = float(np.mean(mid**2) + EPS)
    e_s = float(np.mean(side**2) + EPS)
    sm_db = float(10.0 * np.log10(e_s / e_m))

    hop = max(256, round(sr * 0.02))
    n_fr = max(1, len(mid) // hop)
    rms = np.sqrt(np.mean(mid[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1) + EPS)
    rms_db = 20.0 * np.log10(rms)
    flux = np.maximum(np.diff(rms_db, prepend=rms_db[0]), 0.0)
    min_dist = max(2, round(0.08 / (hop / sr)))
    peaks, _ = signal.find_peaks(flux, height=2.2, distance=min_dist)
    dur_s = max(len(mid) / float(sr), 1e-3)
    onset_hz = float(len(peaks) / dur_s)

    freqs, _, p = stft_power(mid, sr)
    tot_fr = np.sum(p, axis=0) + EPS
    top50 = tot_fr >= float(np.percentile(tot_fr, 50))
    if not np.any(top50):
        top50 = np.ones(len(tot_fr), dtype=bool)
    e_hi = float(np.mean(band_power(p, freqs, 3000.0, 10000.0)[top50]) + EPS)
    e_lo = float(np.mean(band_power(p, freqs, 200.0, 2000.0)[top50]) + EPS)
    bright_db = float(10.0 * np.log10(e_hi / e_lo))

    tempo_eff = tempo_bpm / 2.0 if tempo_bpm > 175.0 else tempo_bpm
    t_score = float(np.clip((tempo_eff - 75.0) / 85.0, 0.0, 1.0))
    o_score = float(np.clip((onset_hz - 1.0) / 4.5, 0.0, 1.0))
    w_score = float(np.clip((sm_db - (-12.0)) / 9.0, 0.0, 1.0))

    use_acoustic = float(getattr(prof, "acoustic_density_mode", 0.0)) >= 0.5
    if use_acoustic:
        # v9.16.0: Measure true competing-midrange spectral occupancy & flatness on top-50% frames
        # instead of conflating fast/wide synth-pop (snow mile) with distorted rock walls.
        e_mid = float(np.mean(band_power(p, freqs, 400.0, 4500.0)[top50]) + EPS)
        e_all = float(np.mean(band_power(p, freqs, 60.0, 16000.0)[top50]) + EPS)
        mid_share_db = float(10.0 * np.log10(e_mid / e_all))
        sel_flat = (freqs >= 500.0) & (freqs <= 4500.0)
        p_sel = np.maximum(p[sel_flat][:, top50], EPS)
        spec_flat = float(np.median(np.exp(np.mean(np.log(p_sel), axis=0)) / np.mean(p_sel, axis=0)))
        if backing_tightness_01 is None:
            from mix_automation.v9 import perceptual_controller as _v9_pc_sp

            tight_01 = float(_v9_pc_sp.measure_backing_dynamic_tightness(inst, sr)["tightness_01"])
        else:
            tight_01 = float(backing_tightness_01)

        m_score = float(np.clip((mid_share_db - (-9.5)) / 5.5, 0.0, 1.0))
        f_score = float(np.clip((spec_flat - 0.16) / 0.16, 0.0, 1.0))
        tight_score = float(np.clip((tight_01 - 0.55) / 0.35, 0.0, 1.0))
        density = float(np.clip(0.35 * m_score + 0.25 * f_score + 0.25 * tight_score + 0.15 * o_score, 0.0, 1.0))

        # Macro ballad detector: slow onset rate + wide instrumental dynamic range (e.g. solo piano -> rock)
        active_rms_db = rms_db[rms_db > (float(np.max(rms_db)) - 35.0)]
        inst_dr_db = (
            float(np.percentile(active_rms_db, 90) - np.percentile(active_rms_db, 10))
            if len(active_rms_db) >= 20
            else 0.0
        )
        if density < 0.35 or (onset_hz < 3.1 and inst_dr_db >= 11.0):
            archetype = "lush_ballad"
        elif density < 0.72:
            archetype = "standard_pop"
        else:
            archetype = "dry_tight"
    else:
        density = float(np.clip(0.40 * t_score + 0.40 * o_score + 0.20 * w_score, 0.0, 1.0))
        if density < 0.35:
            archetype = "lush_ballad"
        elif density < 0.70:
            archetype = "standard_pop"
        else:
            archetype = "dry_tight"

    spb = 60.0 / max(tempo_eff, 50.0)
    wet_trim = float(prof.space_wet_trim_db)
    # Match stereo width & early room to wide airy backings (prevents dry mono dot on wide synth-pop)
    width_boost_db = (
        float(np.clip((sm_db - (-8.5)) * 0.42, 0.0, 2.0)) * (1.0 - 0.5 * density)
        if use_acoustic
        else 0.0
    )
    doubler_send = min(
        _lerp(-18.5, -16.5, density) + wet_trim + width_boost_db,
        prof.doubler_max_send_db - 1.2,
    )
    doubler_extra = float(
        np.clip(_lerp(1.0, 1.8, density), 0.0, prof.doubler_max_send_db - doubler_send)
    )
    # Richer early-reflection room + shorter pre-delay pulls the vocal a natural step into the mix
    room_send = _lerp(-12.4, -13.4, density) + wet_trim + 0.55 * width_boost_db
    room_decay = _lerp(0.55, 0.40, density)
    plate_send = _lerp(-13.8, -15.0, density) + wet_trim + 0.35 * width_boost_db
    plate_decay = (
        float(np.clip(2.0 * spb, 1.20, 1.65))
        if archetype == "lush_ballad"
        else float(np.clip(2.0 * spb, 0.78, 1.45))
    )
    plate_predelay = _lerp(20.0, 28.0, density)
    delay_type = 1 if density < 0.55 else 0
    delay_send = (
        _lerp(-21.2, -20.5, density) if delay_type == 1 else _lerp(-19.5, -20.2, density)
    ) + wet_trim
    fx_duck = _lerp(prof.fx_duck_min_db, prof.fx_duck_max_db, density)

    # Deeper placement: ballad ~ -0.30 LU, mid-pop ~ +0.03 LU, dense rock (Eva) ~ +0.81 LU
    t_dist = float(np.clip((density - 0.28) / 0.50, 0.0, 1.0))
    voc_offset = float(
        np.clip(prof.vocal_target_offset_lu + _lerp(-1.25, +0.0, t_dist), -1.8, 2.8)
    )

    return SpacePlan(
        archetype=archetype,
        density_01=round(density, 3),
        tempo_bpm=round(float(tempo_bpm), 2),
        onset_density_hz=round(onset_hz, 2),
        inst_side_mid_db=round(sm_db, 2),
        inst_brightness_db=round(bright_db, 2),
        doubler_send_db=round(doubler_send, 2),
        doubler_chorus_extra_db=round(doubler_extra, 2),
        room_send_db=round(room_send, 2),
        room_decay_s=round(room_decay, 2),
        plate_send_db=round(plate_send, 2),
        plate_decay_s=round(plate_decay, 2),
        plate_predelay_ms=round(plate_predelay, 1),
        delay_send_db=round(delay_send, 2),
        delay_type=delay_type,
        fx_duck_db=round(fx_duck, 2),
        vocal_target_offset_lu=round(voc_offset, 2),
    )


def apply_section_space_automation(
    wet_stereo: np.ndarray,
    chorus_env: np.ndarray | None,
    verse_attenuation_db: float = 1.2,
) -> np.ndarray:
    """Gently pull down plate in verses and open up smoothly in choruses."""
    wet = np.asarray(wet_stereo, dtype=np.float64)
    if chorus_env is None or verse_attenuation_db <= 0.0:
        return wet.astype(np.float32)
    n = wet.shape[-1]
    c = np.asarray(chorus_env, dtype=np.float64)
    c = c[:n] if len(c) >= n else np.pad(c, (0, n - len(c)))
    gain_db = -float(verse_attenuation_db) * (1.0 - np.clip(c, 0.0, 1.0))
    return (wet * (10.0 ** (gain_db / 20.0))).astype(np.float32)


# ---- 7. Mid-band saturation helper & master-integrated balance measurement


def midrange_bandpass(
    x: np.ndarray, sr: int, lo_hz: float = 240.0, hi_hz: float = 4000.0
) -> np.ndarray:
    """240 Hz-4.0 kHz bandpass for harmonic thickening without any HF sizzle."""
    a = np.asarray(x, dtype=np.float64)
    sos = signal.butter(3, (lo_hz, min(hi_hz, 0.45 * sr)), btype="bandpass", fs=sr, output="sos")
    return signal.sosfilt(sos, a, axis=-1).astype(np.float32)


def main_arrangement_frame_mask(
    active_frame_mask: np.ndarray,
    inst_stereo: np.ndarray,
    sr: int,
    dropout_below_p75_db: float = 8.0,
) -> np.ndarray:
    """Exclude sparse solo-dropout frames (> 8 dB below p75 backing energy) from global balance anchor.

    On normal arrangements (1.7-4.5 LU dynamic range) 100% of active vocal frames are retained.
    On piano-to-rock ballads (10-16 LU dynamic range), solo-piano intro/outro frames are excluded
    so global placement anchors cleanly on the full-band arrangement instead of burying choruses.
    """
    m = np.asarray(active_frame_mask, dtype=bool)
    n_act = int(np.count_nonzero(m))
    if n_act < 12:
        return m
    inst = np.asarray(inst_stereo, dtype=np.float64)
    inst = np.stack([inst, inst]) if inst.ndim == 1 else inst
    ki = v8_dsp.k_weight(inst, sr)
    n = ki.shape[1]
    n_fr = min(len(m), max(1, (n - N_FFT) // HOP + 1))
    m_sub = m[:n_fr].copy()
    inst_fr_db = np.full(n_fr, -120.0, dtype=np.float64)
    for idx in np.flatnonzero(m_sub):
        s0 = idx * HOP
        s1 = min(n, s0 + N_FFT)
        e_i = float(np.sum(np.mean(ki[:, s0:s1] ** 2, axis=1)))
        inst_fr_db[idx] = v8_dsp.lufs_ungated(e_i)
    ref_p75 = float(np.percentile(inst_fr_db[m_sub], 75))
    kept = m_sub & (inst_fr_db >= (ref_p75 - float(dropout_below_p75_db)))
    if int(np.count_nonzero(kept)) < max(8, int(0.25 * n_act)):
        return m
    out = np.zeros_like(m, dtype=bool)
    out[:n_fr] = kept
    return out


def compute_competing_balance_db(
    vocal_bus: np.ndarray,
    inst_stereo: np.ndarray,
    sr: int,
    active_frame_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Measure active K-weighted loudness and 300 Hz-4 kHz competing-band balance."""
    vb = np.asarray(vocal_bus, dtype=np.float64)
    vb = np.stack([vb, vb]) if vb.ndim == 1 else vb
    inst = np.asarray(inst_stereo, dtype=np.float64)
    inst = np.stack([inst, inst]) if inst.ndim == 1 else inst
    n = min(vb.shape[1], inst.shape[1])
    vb, inst = vb[:, :n], inst[:, :n]

    if active_frame_mask is None:
        active_frame_mask, _, _ = p56_activity(vb.mean(axis=0).astype(np.float32), sr)

    kv = v8_dsp.k_weight(vb, sr)
    ki = v8_dsp.k_weight(inst, sr)
    n_fr = min(len(active_frame_mask), max(1, (n - N_FFT) // HOP + 1))
    m = np.asarray(active_frame_mask[:n_fr], dtype=bool)
    if not np.any(m):
        return {"k_vi_lu": 0.0, "comp_band_vi_db": 0.0, "vocal_side_mid_db": -60.0}

    s_mask = np.zeros(n, dtype=bool)
    for idx in np.flatnonzero(m):
        s0 = idx * HOP
        s1 = min(n, s0 + N_FFT)
        s_mask[s0:s1] = True

    ev = float(np.sum(np.mean(kv[:, s_mask] ** 2, axis=1)))
    ei = float(np.sum(np.mean(ki[:, s_mask] ** 2, axis=1)))
    k_vi = v8_dsp.lufs_ungated(ev) - v8_dsp.lufs_ungated(ei)

    freqs, _, pv = stft_power(vb.mean(axis=0), sr)
    _, _, pi = stft_power(inst.mean(axis=0), sr)
    mm = m[: pv.shape[1]]
    cv = float(np.mean(band_power(pv, freqs, 300.0, 4000.0)[mm]) + EPS)
    ci = float(np.mean(band_power(pi, freqs, 300.0, 4000.0)[mm]) + EPS)
    comp_vi = float(10.0 * np.log10(cv / ci))

    mid = 0.5 * (vb[0, s_mask] + vb[1, s_mask])
    side = 0.5 * (vb[0, s_mask] - vb[1, s_mask])
    sm_db = float(10.0 * np.log10((np.mean(side**2) + EPS) / (np.mean(mid**2) + EPS)))
    return {
        "k_vi_lu": round(float(k_vi), 3),
        "comp_band_vi_db": round(comp_vi, 3),
        "vocal_side_mid_db": round(sm_db, 3),
    }


def normalize_lufs_for_listening(
    audio_stereo: np.ndarray,
    sr: int,
    target_lufs: float = -14.0,
    peak_ceiling_dbfs: float = -1.0,
) -> np.ndarray:
    """Loudness-match a stereo clip to -14 LUFS for fair blind A/B ablation listening."""
    x = np.asarray(audio_stereo, dtype=np.float64)
    x = np.stack([x, x]) if x.ndim == 1 else x
    try:
        cur = v8_dsp.integrated_lufs(x, sr)
    except (ImportError, ValueError):
        k = v8_dsp.k_weight(x, sr)
        cur = v8_dsp.lufs_ungated(float(np.sum(np.mean(k**2, axis=1))))
    if not np.isfinite(cur):
        return x.astype(np.float32)
    gain_db = target_lufs - cur
    y = x * (10.0 ** (gain_db / 20.0))
    peak = float(np.max(np.abs(y)))
    ceil = 10.0 ** (peak_ceiling_dbfs / 20.0)
    if peak > ceil:
        y = y * (ceil / peak)
    return y.astype(np.float32)


# ---- 8. Song-coherent phrase / word-level distance rider (1:1 live Studio One .envelopex)


def compute_phrase_distance_automation(
    lead_mono: np.ndarray,
    inst_stereo: np.ndarray,
    role_rows: Sequence[dict[str, Any]],
    role_faders_db: dict[str, float],
    sr: int,
    *,
    strength: float = 0.74,
    max_boost_db: float = 3.0,
    max_cut_db: float = 8.0,
    window_ms: float = 320.0,
    hop_ms: float = 20.0,
    rise_ms: float = 110.0,
    fall_ms: float = 180.0,
    tol_db: float = 0.14,
) -> tuple[np.ndarray, dict[str, list[tuple[float, float]]], dict[str, Any]]:
    """Stabilize phrase/word-scale vocal distance against backing & quiet-section swings."""
    from mix_automation.v9 import s1_automation as sa

    x = np.asarray(lead_mono, dtype=np.float64)
    n = len(x)
    empty_pts = {r: [(0.0, round(float(f), 3))] for r, f in role_faders_db.items()}
    if n < sr // 2 or strength <= 0.0 or (max_boost_db <= 0.0 and max_cut_db <= 0.0):
        return x.astype(np.float32), empty_pts, {"enabled": False}

    inst = np.asarray(inst_stereo, dtype=np.float64)
    if inst.ndim == 1:
        inst = np.stack([inst, inst])
    inst = inst[:, :n] if inst.shape[1] >= n else np.pad(inst, ((0, 0), (0, n - inst.shape[1])))
    inst_mono = 0.5 * (inst[0] + inst[1])

    hop = max(128, round(sr * (hop_ms * 1e-3)))
    n_frames = max(1, int(np.ceil(n / hop)))
    dt = hop / float(sr)
    pad_len = n_frames * hop - n

    vowel_mask, cons_mask, _ = compute_vowel_consonant_masks_safe(
        x.astype(np.float32), sr=sr, hop_samples=hop
    )
    if len(vowel_mask) != n_frames:
        vowel_mask = np.resize(vowel_mask, n_frames)
        cons_mask = np.resize(cons_mask, n_frames)

    kv = v8_dsp.k_weight(np.stack([x, x]), sr)[0]
    ki_st = v8_dsp.k_weight(inst, sr)
    ki_e_samp = 0.5 * (ki_st[0] ** 2 + ki_st[1] ** 2)

    fv = _safe_bandpass(x.astype(np.float32), 1200.0, 4500.0, sr).astype(np.float64)
    fi = _safe_bandpass(inst_mono.astype(np.float32), 1200.0, 4500.0, sr).astype(np.float64)

    def _frame_pow(sig_sq: np.ndarray) -> np.ndarray:
        return np.mean(np.pad(sig_sq, (0, pad_len)).reshape(n_frames, hop), axis=1)

    win_fr = max(3, round((window_ms * 1e-3) / dt))
    ev_k = ndimage.uniform_filter1d(_frame_pow(kv**2), size=win_fr, mode="nearest")
    ei_k = ndimage.uniform_filter1d(_frame_pow(ki_e_samp), size=win_fr, mode="nearest")
    ev_f = ndimage.uniform_filter1d(_frame_pow(fv**2), size=win_fr, mode="nearest")
    ei_f = ndimage.uniform_filter1d(_frame_pow(fi**2), size=win_fr, mode="nearest")

    v_db_k = 10.0 * np.log10(ev_k + EPS)
    k_vi = v_db_k - 10.0 * np.log10(ei_k + EPS)
    fwd_vi = 10.0 * np.log10(ev_f + EPS) - 10.0 * np.log10(ei_f + EPS)
    eff_vi = 0.55 * k_vi + 0.45 * fwd_vi

    v_peak = float(np.percentile(v_db_k, 96))
    active = (v_db_k >= (v_peak - 24.0)) & (vowel_mask | (~cons_mask))
    if int(np.count_nonzero(active)) < 10:
        return x.astype(np.float32), empty_pts, {"enabled": False, "reason": "too_few_active_frames"}

    frame_t = (np.arange(n_frames) + 0.5) * dt
    frame_role: list[str | None] = [None] * n_frames
    frame_orig: list[str | None] = [None] * n_frames
    role_spans: dict[str, list[tuple[float, float]]] = {}
    for row in role_rows:
        rn = row.get("mix_role")
        if not rn:
            continue
        t0, t1 = float(row["t0"]), float(row["t1"])
        role_spans.setdefault(rn, []).append((t0, t1))
        orig_t = str(row.get("orig_type") or rn)
        m_span = (frame_t >= t0) & (frame_t < t1)
        for idx in np.flatnonzero(m_span):
            frame_role[int(idx)] = rn
            frame_orig[int(idx)] = orig_t

    global_ref = float(np.median(eff_vi[active]))
    anchor_mask = active & np.array(
        [fr in ("chorus", "prechorus") for fr in frame_role], dtype=bool
    )
    present_roles = {fr for fr in frame_role if fr is not None}
    if len(present_roles) >= 2 and int(np.count_nonzero(anchor_mask)) >= 10:
        song_base = float(np.median(eff_vi[anchor_mask]))
        ref_curve = np.full(n_frames, song_base, dtype=np.float64)
        for idx in range(n_frames):
            rn = frame_role[idx]
            ot = frame_orig[idx]
            if ot == "quiet":
                ref_curve[idx] = song_base - 0.4
            elif rn == "verse":
                ref_curve[idx] = song_base - 0.25
            elif rn == "prechorus":
                ref_curve[idx] = song_base
            elif rn == "chorus":
                ref_curve[idx] = song_base + 0.35
        ref_curve = ndimage.uniform_filter1d(
            ref_curve, size=max(3, round(0.4 / dt)), mode="nearest"
        )
        role_refs = {
            "song_base": round(song_base, 2),
            "verse": round(song_base - 0.25, 2),
            "prechorus": round(song_base, 2),
            "chorus": round(song_base + 0.35, 2),
        }
    else:
        ref_curve = np.full(n_frames, global_ref, dtype=np.float64)
        role_refs = {r: round(global_ref, 2) for r in role_faders_db}

    # Apply slightly firmer follow (up to 0.85) strictly on quiet-section overshoot
    is_quiet_fr = np.array([ot == "quiet" for ot in frame_orig], dtype=bool)
    eff_strength = np.where(is_quiet_fr & (eff_vi > ref_curve + 1.5), min(0.86, strength + 0.12), strength)
    raw_corr = np.zeros(n_frames, dtype=np.float64)
    corr_val = np.clip(eff_strength * (ref_curve - eff_vi), -max_cut_db, max_boost_db)
    raw_corr[active] = corr_val[active]

    bridge = max(1, round(0.14 / dt))
    near_sung = ndimage.binary_closing(active, structure=np.ones(bridge, dtype=bool))
    gap = near_sung & (~active) & (~cons_mask)
    if np.any(gap):
        a_idx = np.flatnonzero(active)
        g_idx = np.flatnonzero(gap)
        raw_corr[g_idx] = np.interp(g_idx, a_idx, raw_corr[a_idx])

    raw_corr[cons_mask] = np.minimum(raw_corr[cons_mask], 0.4)
    raw_corr[~(active | gap | cons_mask)] = 0.0

    sm = _asym_smooth_1d(raw_corr, dt=dt, rise_ms=rise_ms, fall_ms=fall_ms)
    sm = ndimage.uniform_filter1d(sm, size=max(3, round(0.16 / dt)), mode="nearest")
    sm[cons_mask] = np.minimum(sm[cons_mask], 0.5)
    sm = np.clip(sm, -max_cut_db, max_boost_db)

    dur_s = n / float(sr)
    sample_t = np.arange(n, dtype=np.float64) / float(sr)
    applied_delta_db = np.zeros(n, dtype=np.float64)
    role_breakpoints: dict[str, list[tuple[float, float]]] = {}
    total_pts = 0

    for rn, base_fdr in role_faders_db.items():
        spans = role_spans.get(rn) or []
        if not spans:
            role_breakpoints[rn] = [(0.0, round(float(base_fdr), 3))]
            continue
        in_role = np.zeros(n_frames, dtype=bool)
        for t0, t1 in spans:
            in_role |= (frame_t >= t0) & (frame_t < t1)
        delta_role = np.where(in_role, sm, 0.0)
        t_aug = np.concatenate(([0.0], frame_t, [dur_s]))
        d_aug = np.concatenate(([0.0], delta_role, [0.0]))
        pts_delta = sa.simplify_automation_points(
            t_aug, d_aug, tol_db=tol_db, min_dt_s=0.10, max_points=650
        )
        pts_total = [
            (t_p, round(float(np.clip(float(base_fdr) + d_p, -24.0, 9.5)), 3))
            for t_p, d_p in pts_delta
        ]
        role_breakpoints[rn] = pts_total
        total_pts += len(pts_total)

        eval_d = sa.eval_piecewise_linear_db(sample_t, pts_delta, default_db=0.0)
        for t0, t1 in spans:
            s0 = max(0, round(t0 * sr))
            s1 = min(n, round(t1 * sr))
            applied_delta_db[s0:s1] = eval_d[s0:s1]

    out = (x * (10.0 ** (applied_delta_db / 20.0))).astype(np.float32)

    d_fr = np.interp(frame_t, sample_t[:: max(1, hop // 4)], applied_delta_db[:: max(1, hop // 4)])
    eff_after = eff_vi + d_fr
    before_iqr = float(np.percentile(eff_vi[active], 90) - np.percentile(eff_vi[active], 10))
    after_iqr = float(np.percentile(eff_after[active], 90) - np.percentile(eff_after[active], 10))
    before_p10 = float(np.percentile(eff_vi[active], 10))
    after_p10 = float(np.percentile(eff_after[active], 10))

    stats = {
        "enabled": True,
        "strength": round(float(strength), 3),
        "window_ms": round(float(window_ms), 1),
        "before_eff_vi_p90_p10_db": round(before_iqr, 2),
        "after_eff_vi_p90_p10_db": round(after_iqr, 2),
        "before_eff_vi_p10_db": round(before_p10, 2),
        "after_eff_vi_p10_db": round(after_p10, 2),
        "max_boost_db": round(float(np.max(applied_delta_db)), 2),
        "max_cut_db": round(float(-np.min(applied_delta_db)), 2),
        "total_breakpoints": total_pts,
        "breakpoints_per_role": {r: len(p) for r, p in role_breakpoints.items()},
        "role_eff_vi_refs": role_refs,
    }
    return out, role_breakpoints, stats
