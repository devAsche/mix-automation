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
    act_thr = _noise_floor_gate_db(frame_db, rel_drop_db=22.0, floor_margin_db=6.0)
    active = frame_db > act_thr
    if int(np.count_nonzero(active)) < 8:
        active = frame_db > (act_thr - 8.0)
    if int(np.count_nonzero(active)) < 4:
        active = np.ones_like(frame_db, dtype=bool)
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
    env_mid = np.sqrt(bp["box_lowmid"] + bp["core_mid"] + bp["presence"])
    env_smooth = signal.medfilt(env_mid, kernel_size=3) if env_mid.size >= 3 else env_mid
    env_diff = np.maximum(np.diff(np.log1p(env_smooth * 1e4), prepend=0.0), 0.0)
    env_diff = env_diff * active.astype(np.float64)
    hop_s = hop / float(sr)
    min_dist = max(1, round(0.11 / hop_s))  # >= 110ms between syllables
    thr_on = float(np.percentile(env_diff[active], 72)) if np.any(active) else 0.0
    onsets, _ = signal.find_peaks(env_diff, height=max(thr_on, 1e-5), distance=min_dist)
    active_dur_s = max(0.5, float(np.count_nonzero(active)) * hop_s)
    syllable_rate_hz = float(onsets.size / active_dur_s)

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
    ]
    return SongDiagnosis(
        song_name=song_name,
        sr=sr,
        duration_s=round(dur_s, 2),
        tempo_bpm=round(float(tempo_bpm), 2),
        vocal=v_diag,
        backing=b_diag,
        tonal_target_delta_db=tonal_deltas,
        notes=tuple(notes),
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
) -> tuple[DistanceTelemetry, np.ndarray]:
    """Measure the 4-cue perceived auditory distance trajectory and summary telemetry.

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
    )
    return tel, frame_forwardness_db
