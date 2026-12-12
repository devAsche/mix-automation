"""v10 Independent 5-Axis Hard Veto Gate & Sub-Independent Acoustic Metrics.

Design principles (anti-Goodhart, anti-overfitting):
1. Single canonical V-I definition (ITU-R BS.1770 K-weighted active windows) shared across
   control and audit so control-vs-audit drift (>0.25 LU) is caught immediately.
2. No global-mean / p50-only pass criteria: evaluates short-window (200ms/400ms) tails
   (p10, p90, p95 adjacent jumps, boundary steps, worst-case section spikes).
3. Two-layer tonal check across 6 full-coverage bands (<150, 150-350, 350-650, 650-2k,
   2k-5k, 5k-12k): checks BOTH absolute vocal envelope (prevents dark-inst co-failure)
   AND relative-to-inst band SNR (prevents 650-2k boxiness / 5-12k burial).
4. Sub-independent instrumental brightness: measures 4k-16k vs 1k-4k tilt so heavy modern
   sub-bass (<150Hz) never misclassifies a bright piano-rock track as "dark".
5. Explicit breath protrusion detection (catches loud dry pre-phrase inhales that average
   out in global statistics).
6. Fail-Fast hard Veto: any axis violation returns passed=False with exact timestamps and
   root-cause diagnostics.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from scipy import signal

EPS = 1e-12

# Full-coverage 6-band spectral map (no blindspots between 650Hz and 2kHz or <150Hz)
TONAL_BANDS: tuple[tuple[str, float, float], ...] = (
    ("sub_low", 20.0, 150.0),
    ("low_mud", 150.0, 350.0),
    ("low_mid", 350.0, 650.0),
    ("boxy_nasal", 650.0, 2000.0),
    ("presence", 2000.0, 5000.0),
    ("brilliance", 5000.0, 12000.0),
)


def _to_stereo(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        return np.column_stack([arr, arr])
    if arr.shape[0] == 2 and arr.shape[1] != 2:
        # Handle (2, N) channel-first convention used in v8/v9 modules
        return arr.T
    if arr.shape[1] == 1:
        return np.column_stack([arr[:, 0], arr[:, 0]])
    return arr[:, :2]


def _to_mono(x: np.ndarray) -> np.ndarray:
    st = _to_stereo(x)
    return 0.5 * (st[:, 0] + st[:, 1])


def k_weight_filter(stereo: np.ndarray, sr: int) -> np.ndarray:
    """ITU-R BS.1770-4 K-weighting filter (bilinear design valid for any sr >= 32kHz)."""
    st = _to_stereo(stereo)
    if sr == 48000:
        b1 = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285])
        a1 = np.array([1.0, -1.69065929318241, 0.73248077421585])
        b2 = np.array([1.0, -2.0, 1.0])
        a2 = np.array([1.0, -1.99004745483398, 0.99007225036621])
    else:
        f0 = 1681.974450955533
        g_db = 3.999843853973347
        q = 0.7071752369554196
        k = math.tan(math.pi * f0 / sr)
        vh = 10.0 ** (g_db / 20.0)
        vb = vh ** 0.4996667741545416
        a0 = 1.0 + k / q + k * k
        b1 = np.array([(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0])
        a1 = np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0])

        f_hp = 38.13547087602444
        q_hp = 0.5003270373238773
        k_hp = math.tan(math.pi * f_hp / sr)
        a0_hp = 1.0 + k_hp / q_hp + k_hp * k_hp
        b2 = np.array([1.0, -2.0, 1.0]) / a0_hp
        a2 = np.array([1.0, 2.0 * (k_hp * k_hp - 1.0) / a0_hp, (1.0 - k_hp / q_hp + k_hp * k_hp) / a0_hp])

    y = signal.lfilter(b1, a1, st, axis=0)
    return signal.lfilter(b2, a2, y, axis=0)


def windowed_k_lufs(kw_stereo: np.ndarray, sr: int, win_s: float, hop_s: float) -> np.ndarray:
    """Short-window K-weighted LUFS curve (BS.1770 channel-sum power)."""
    pwr = np.sum(kw_stereo ** 2, axis=1)
    w = max(1, round(win_s * sr))
    h = max(1, round(hop_s * sr))
    if len(pwr) < w:
        return np.array([-0.691 + 10.0 * math.log10(max(float(np.mean(pwr)), EPS))])
    cs = np.concatenate([[0.0], np.cumsum(pwr)])
    starts = np.arange(0, len(pwr) - w + 1, h)
    means = (cs[starts + w] - cs[starts]) / float(w)
    return -0.691 + 10.0 * np.log10(np.maximum(means, EPS))


def compute_voiced_frame_mask(
    mono: np.ndarray,
    sr: int,
    frame_ms: float = 50.0,
    abs_floor_db: float = -42.0,
    rel_p90_db: float = 24.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Separate voiced vocal frames from silence and unvoiced breath/sibilant frames."""
    w = max(1, round(sr * frame_ms / 1000.0))
    nf = len(mono) // w
    if nf == 0:
        z = np.zeros(1, dtype=bool)
        return z, z, np.array([-120.0]), np.array([0.0])
    frames = mono[: nf * w].reshape(nf, w)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + EPS)
    rms_db = 20.0 * np.log10(np.maximum(rms, EPS))

    zcr_hz = np.mean(np.diff(np.signbit(frames), axis=1), axis=1) * (sr / 2.0)

    spec = np.abs(np.fft.rfft(frames * np.hanning(w)[None, :], axis=1)) ** 2
    freqs = np.fft.rfftfreq(w, d=1.0 / sr)
    e_voice = np.sum(spec[:, (freqs >= 120.0) & (freqs < 2500.0)], axis=1) + EPS
    e_noise = np.sum(spec[:, (freqs >= 3500.0) & (freqs < min(12000.0, sr / 2.0))], axis=1) + EPS
    voice_ratio_db = 10.0 * np.log10(e_voice / e_noise)

    spec_pos = np.maximum(spec[:, (freqs >= 150.0) & (freqs < 8000.0)], EPS)
    flatness = np.exp(np.mean(np.log(spec_pos), axis=1)) / np.mean(spec_pos, axis=1)

    above_floor = rms_db > abs_floor_db
    if np.any(above_floor):
        p90 = float(np.percentile(rms_db[above_floor], 90))
        dyn_thresh = max(abs_floor_db, p90 - rel_p90_db)
    else:
        dyn_thresh = abs_floor_db

    active_mask = rms_db > dyn_thresh
    voiced_mask = active_mask & (zcr_hz < 3200.0) & (voice_ratio_db > -2.0) & (flatness < 0.35)
    return voiced_mask, active_mask, rms_db, zcr_hz


def detect_breath_events(
    mono: np.ndarray,
    sr: int,
    frame_ms: float = 25.0,
) -> list[dict[str, float]]:
    """Detect unvoiced pre-phrase / inter-phrase breath bursts on a vocal track."""
    w = max(1, round(sr * frame_ms / 1000.0))
    nf = len(mono) // w
    if nf < 10:
        return []
    frames = mono[: nf * w].reshape(nf, w)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + EPS)
    rms_db = 20.0 * np.log10(np.maximum(rms, EPS))

    max_rms = float(np.max(rms_db))
    above = rms_db > max(-48.0, max_rms - 24.0)
    if not np.any(above):
        above = rms_db > -64.0
    if not np.any(above):
        return []
    voc_p75 = float(np.percentile(rms_db[above], 75))

    win = np.hanning(w)[None, :]
    spec = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2
    freqs = np.fft.rfftfreq(w, d=1.0 / sr)
    e_f0 = np.sum(spec[:, (freqs >= 100.0) & (freqs < 550.0)], axis=1) + EPS
    e_mid = np.sum(spec[:, (freqs >= 550.0) & (freqs < 1800.0)], axis=1) + EPS
    e_air = np.sum(spec[:, (freqs >= 1800.0) & (freqs < min(10000.0, sr / 2.0))], axis=1) + EPS
    zcr_hz = np.mean(np.diff(np.signbit(frames), axis=1), axis=1) * (sr / 2.0)

    spec_band = np.maximum(spec[:, (freqs >= 300.0) & (freqs < 8000.0)], EPS)
    flatness = np.exp(np.mean(np.log(spec_band), axis=1)) / np.mean(spec_band, axis=1)

    min_lag = max(1, int(sr / 900.0))
    max_lag = min(w - 2, int(sr / 75.0))
    harm = np.zeros(nf, dtype=np.float64)
    for i in range(nf):
        if rms_db[i] < voc_p75 - 32.0:
            continue
        f0_seg = frames[i] - np.mean(frames[i])
        denom = float(np.dot(f0_seg, f0_seg)) + EPS
        if max_lag > min_lag:
            ac = np.correlate(f0_seg, f0_seg, mode="full")[w - 1 :]
            harm[i] = float(np.max(ac[min_lag : max_lag + 1]) / denom)

    voiced = (rms_db > voc_p75 - 24.0) & (harm >= 0.42) & (flatness < 0.25)

    air_to_f0_db = 10.0 * np.log10((e_air + 0.5 * e_mid) / e_f0)
    is_breath_frame = (
        (rms_db > max(-62.0, voc_p75 - 26.0))
        & (~voiced)
        & (harm < 0.36)
        & ((flatness > 0.14) | (zcr_hz > 1400.0))
        & (air_to_f0_db > 1.5)
    )

    padded = np.concatenate([[False], is_breath_frame, [False]])
    diff = np.diff(padded.astype(int))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    hop_s = w / float(sr)
    prox_frames = round(0.65 / hop_s)
    events: list[dict[str, float]] = []
    for s, e in zip(starts, ends):
        dur_s = (e - s) * hop_s
        if dur_s < 0.10 or dur_s > 0.70:
            continue
        v_after = np.any(voiced[e : min(nf, e + prox_frames)])
        if not v_after:
            continue
        tight_sandwiched = np.any(voiced[max(0, s - 2) : s]) and np.any(voiced[e : min(nf, e + 2)])
        if tight_sandwiched and dur_s < 0.16:
            continue
        peak_rms_db = float(np.max(rms_db[s:e]))
        mean_rms_db = float(np.mean(rms_db[s:e]))
        median_rms_db = float(np.median(rms_db[s:e]))
        events.append(
            {
                "start_s": round(float(s * hop_s), 3),
                "end_s": round(float(e * hop_s), 3),
                "dur_s": round(float(dur_s), 3),
                "peak_rms_db": round(peak_rms_db, 2),
                "mean_rms_db": round(mean_rms_db, 2),
                "median_rms_db": round(median_rms_db, 2),
                "vs_voc_p75_db": round(peak_rms_db - voc_p75, 2),
                "body_vs_voc_p75_db": round(median_rms_db - voc_p75, 2),
            }
        )
    return events


def compute_inst_mid_high_brightness(inst: np.ndarray, sr: int) -> dict[str, float]:
    """Sub-independent instrumental brightness metric (4k-16kHz vs 1k-4kHz tilt)."""
    mono = _to_mono(inst)
    f, P = signal.welch(mono, fs=sr, nperseg=min(8192, len(mono)), scaling="spectrum")
    e_sub = float(np.sum(P[(f >= 20.0) & (f < 150.0)])) + EPS
    e_mid = float(np.sum(P[(f >= 1000.0) & (f < 4000.0)])) + EPS
    e_hi = float(np.sum(P[(f >= 4000.0) & (f < min(16000.0, sr / 2.0))])) + EPS
    e_tot = float(np.sum(P[(f >= 20.0) & (f < min(20000.0, sr / 2.0))])) + EPS
    return {
        "mid_high_tilt_db": round(float(10.0 * np.log10(e_hi / e_mid)), 2),
        "legacy_hi_vs_total_db": round(float(10.0 * np.log10(e_hi / e_tot)), 2),
        "sub_share_db": round(float(10.0 * np.log10(e_sub / e_tot)), 2),
    }


def _band_power_db(mono: np.ndarray, sr: int, mask: np.ndarray | None = None) -> tuple[dict[str, float], dict[str, float]]:
    sig = mono[mask] if (mask is not None and np.count_nonzero(mask) >= 1024) else mono
    if len(sig) < 256:
        z = {name: -120.0 for name, _, _ in TONAL_BANDS}
        return z, z
    nperseg = min(4096, len(sig))
    f, P = signal.welch(sig, fs=sr, nperseg=nperseg, scaling="spectrum")
    tot = float(np.sum(P[(f >= 20.0) & (f < min(20000.0, sr / 2.0))])) + EPS
    abs_db: dict[str, float] = {}
    rel_db: dict[str, float] = {}
    for name, lo, hi in TONAL_BANDS:
        hi_c = min(hi, sr / 2.0)
        e = float(np.sum(P[(f >= lo) & (f < hi_c)])) + EPS
        abs_db[name] = round(float(10.0 * np.log10(e)), 2)
        rel_db[name] = round(float(10.0 * np.log10(e / tot)), 2)
    return abs_db, rel_db


def _band_iacc(stereo: np.ndarray, sr: int, lo: float, hi: float, mask: np.ndarray | None = None) -> float:
    from scipy.fft import irfft, next_fast_len, rfft

    st = _to_stereo(stereo)
    sos = signal.butter(4, [lo, min(hi, sr / 2.0 - 100.0)], btype="bandpass", fs=sr, output="sos")
    L = signal.sosfiltfilt(sos, st[:, 0])
    R = signal.sosfiltfilt(sos, st[:, 1])
    if mask is not None and np.count_nonzero(mask) > int(0.1 * sr):
        L, R = L[mask], R[mask]
    denom = math.sqrt(float(np.sum(L ** 2) * np.sum(R ** 2))) + EPS
    if denom <= 1e-11:
        return 1.0
    max_lag = max(1, round(0.001 * sr))
    m = next_fast_len(len(L) + max_lag + 1)
    cc = irfft(rfft(L, n=m) * np.conj(rfft(R, n=m)), n=m)
    lags_pos = cc[: max_lag + 1]
    lags_neg = cc[-max_lag:]
    vals = np.concatenate([lags_neg, lags_pos]) / denom
    best = float(vals[int(np.argmax(np.abs(vals)))])
    return round(float(np.clip(best, -1.0, 1.0)), 4)


@dataclass
class VetoThresholds:
    """Physically grounded, genre-agnostic Veto thresholds calibrated against 12 real pro mixes."""

    # V1: Word/phrase distance stability
    max_vi_p90_p10_200ms_lu: float = 8.8
    max_adj_jump_p95_200ms_lu: float = 6.3
    max_boundary_jump_lu: float = 5.5
    max_local_p90_lu: float = 8.8
    min_local_p10_lu: float = -7.5

    # V2: Two-layer tonal clarity (absolute vocal envelope + relative-to-inst SNR)
    max_voc_sub_low_rel_db: float = -15.5
    max_voc_sub_rumble_rel_db: float = -19.0
    max_voc_low_mud_rel_db: float = -4.4
    max_voc_boxy_minus_pres_db: float = 8.8
    max_voc_boxy_minus_bril_db: float = 20.5
    min_brilliance_snr_db: float = -8.5
    max_boxy_over_pres_snr_db: float = 4.5

    # V3: Floating / spatial detachment / both-sided wetness / dynamics glue
    max_iacc_gap_mid: float = 0.72
    max_voc_side_mid_db: float = -9.2
    min_vocal_drr_db: float = 9.5
    min_env_corr_500ms: float = -0.15
    max_lra_ratio_400ms: float = 2.00
    max_overall_vi_lu: float = 0.65
    min_overall_vi_lu: float = -3.80
    max_comp_band_vi_db: float = 8.20

    # V4: Breath protrusion & control/audit sanity
    max_loud_breath_count: int = 3
    loud_breath_thresh_vs_voc_db: float = -9.5
    max_control_audit_vi_drift_lu: float = 0.25
    max_true_peak_dbfs: float = -0.1


@dataclass
class VetoViolation:
    axis: str
    code: str
    measured: float
    limit: float
    detail: str
    timestamps_s: list[float] = field(default_factory=list)


@dataclass
class VetoGateReport:
    passed: bool
    violations: list[VetoViolation]
    metrics: dict[str, Any]
    input_ood_warnings: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "verdict": "PASS" if self.passed else "VETO",
            "violation_count": len(self.violations),
            "violations": [asdict(v) for v in self.violations],
            "metrics": self.metrics,
            "input_ood_warnings": self.input_ood_warnings,
        }


VetoReport = VetoGateReport


def evaluate_v10_veto_gate(
    vocal_in_mix: np.ndarray,
    inst_in_mix: np.ndarray,
    sr: int,
    *,
    master_audio: np.ndarray | None = None,
    lead_dry_audio: np.ndarray | None = None,
    wet_fx_audio: np.ndarray | None = None,
    clip_spans: Sequence[tuple[float, float]] | None = None,
    control_reported_vi_lu: float | None = None,
    broadband_polish_gain_db: float = 0.0,
    thresholds: VetoThresholds | None = None,
) -> VetoGateReport:
    """Evaluate 5-axis Hard Veto Gate on in-mix scaled VocalBus and Inst."""
    th = thresholds or VetoThresholds()
    vb = _to_stereo(vocal_in_mix)
    ins = _to_stereo(inst_in_mix)
    n = min(len(vb), len(ins))
    vb, ins = vb[:n], ins[:n]
    vmono = _to_mono(vb)
    imono = _to_mono(ins)

    violations: list[VetoViolation] = []

    kv = k_weight_filter(vb, sr)
    ki = k_weight_filter(ins, sr)

    lv200 = windowed_k_lufs(kv, sr, 0.20, 0.10)
    li200 = windowed_k_lufs(ki, sr, 0.20, 0.10)
    v200_above = lv200 > -42.0
    v200_floor = max(-38.0, float(np.percentile(lv200[v200_above], 75)) - 12.0) if np.any(v200_above) else -38.0
    act200 = (lv200 > v200_floor) & (li200 > -58.0)

    lv400 = windowed_k_lufs(kv, sr, 0.40, 0.10)
    li400 = windowed_k_lufs(ki, sr, 0.40, 0.10)
    v400_above = lv400 > -42.0
    v400_floor = max(-38.0, float(np.percentile(lv400[v400_above], 75)) - 12.0) if np.any(v400_above) else -38.0
    act400 = (lv400 > v400_floor) & (li400 > -58.0)

    lv500 = windowed_k_lufs(kv, sr, 0.50, 0.25)
    li500 = windowed_k_lufs(ki, sr, 0.50, 0.25)
    v500_above = lv500 > -42.0
    v500_floor = max(-38.0, float(np.percentile(lv500[v500_above], 75)) - 14.0) if np.any(v500_above) else -38.0
    act500 = (lv500 > v500_floor) & (li500 > -58.0)

    v_fmask, a_fmask, _, _ = compute_voiced_frame_mask(vmono, sr, frame_ms=50.0)
    w50 = max(1, round(0.05 * sr))
    v_smask = np.repeat(v_fmask, w50)
    a_smask = np.repeat(a_fmask, w50)
    if len(v_smask) < n:
        v_smask = np.concatenate([v_smask, np.zeros(n - len(v_smask), dtype=bool)])
        a_smask = np.concatenate([a_smask, np.zeros(n - len(a_smask), dtype=bool)])
    v_smask, a_smask = v_smask[:n], a_smask[:n]

    # === V1: Word/Phrase Distance Stability ===
    act200_int = act200.copy()
    if len(act200_int) >= 3:
        act200_int[0] = False
        act200_int[-1] = False
        act200_int[1:-1] = act200[:-2] & act200[1:-1] & act200[2:]
    v1_mask = act200_int if np.count_nonzero(act200_int) >= 5 else act200

    if np.count_nonzero(v1_mask) >= 5:
        d200 = lv200[v1_mask] - li200[v1_mask]
        vi_p10, vi_p25, vi_p50, vi_p75, vi_p90 = [float(x) for x in np.percentile(d200, [10, 25, 50, 75, 90])]
        vi_p90_p10 = vi_p90 - vi_p10
        vi_iqr_200 = vi_p75 - vi_p25
        idx = np.flatnonzero(v1_mask)
        adj_jumps = []
        for k in range(len(idx) - 1):
            if idx[k + 1] == idx[k] + 1:
                jmp = abs(float((lv200[idx[k + 1]] - li200[idx[k + 1]]) - (lv200[idx[k]] - li200[idx[k]])))
                adj_jumps.append(jmp)
        adj_p95 = float(np.percentile(adj_jumps, 95)) if adj_jumps else 0.0
        spike_times = [round(float(i * 0.10), 2) for i in idx if (lv200[i] - li200[i]) > th.max_local_p90_lu][:8]
    else:
        vi_p10 = vi_p50 = vi_p90 = vi_p90_p10 = vi_iqr_200 = adj_p95 = 0.0
        spike_times = []

    max_boundary_jump = 0.0
    boundary_ts: list[float] = []
    worst_block_p90 = vi_p90
    worst_block_ts: list[float] = []
    if clip_spans and len(clip_spans) >= 2:
        span_meds: list[tuple[float, float, float]] = []
        for t0, t1 in clip_spans:
            i0 = max(0, round(t0 / 0.10))
            i1 = min(len(lv400), round(t1 / 0.10))
            if i1 - i0 < 3:
                continue
            m = act400[i0:i1]
            if np.count_nonzero(m) >= 2:
                seg_d = lv400[i0:i1][m] - li400[i0:i1][m]
                span_meds.append((t0, t1, float(np.median(seg_d))))
                bp90 = float(np.percentile(seg_d, 90))
                if bp90 > worst_block_p90:
                    worst_block_p90 = bp90
                    worst_block_ts = [round(t0, 2)]
        for k in range(len(span_meds) - 1):
            gap = span_meds[k + 1][0] - span_meds[k][1]
            if gap <= 8.0:
                jmp = abs(span_meds[k + 1][2] - span_meds[k][2])
                max_boundary_jump = max(max_boundary_jump, jmp)
                if jmp > th.max_boundary_jump_lu:
                    boundary_ts.append(round(span_meds[k + 1][0], 2))
    else:
        chunk_hop = 50
        prev_med: float | None = None
        prev_inst_med: float | None = None
        prev_last_t: float | None = None
        for i0 in range(0, len(lv400), chunk_hop):
            i1 = min(len(lv400), i0 + chunk_hop)
            m = act400[i0:i1]
            if np.count_nonzero(m) >= 5:
                seg_d = lv400[i0:i1][m] - li400[i0:i1][m]
                bp90 = float(np.percentile(seg_d, 90))
                if bp90 > worst_block_p90:
                    worst_block_p90 = bp90
                    worst_block_ts = [round(i0 * 0.10, 2)]
                # Boundary cliff check requires sustained singing (>= 1.0s), contiguous blocks (gap <= 4.0s),
                # and stable backing energy (<= 2.5 LU shift) so natural verse->chorus transitions do not false-fire.
                if np.count_nonzero(m) >= 10:
                    act_idxs = np.flatnonzero(m) + i0
                    first_t = float(act_idxs[0] * 0.10)
                    last_t = float(act_idxs[-1] * 0.10)
                    med = float(np.median(seg_d))
                    inst_med_blk = float(np.median(li400[i0:i1][m]))
                    if (
                        prev_med is not None
                        and prev_inst_med is not None
                        and prev_last_t is not None
                        and (first_t - prev_last_t) <= 4.0
                        and abs(inst_med_blk - prev_inst_med) <= 2.5
                    ):
                        jmp = abs(med - prev_med)
                        max_boundary_jump = max(max_boundary_jump, jmp)
                        if jmp > th.max_boundary_jump_lu:
                            boundary_ts.append(round(i0 * 0.10, 2))
                    prev_med = med
                    prev_inst_med = inst_med_blk
                    prev_last_t = last_t

    if vi_p90_p10 > th.max_vi_p90_p10_200ms_lu:
        violations.append(VetoViolation("V1_distance", "vi_200ms_p90_p10_excess", round(vi_p90_p10, 2), th.max_vi_p90_p10_200ms_lu, "200ms V-I spread too wide (inconsistent word distance)", spike_times))
    if adj_p95 > th.max_adj_jump_p95_200ms_lu:
        violations.append(VetoViolation("V1_distance", "adj_jump_p95_excess", round(adj_p95, 2), th.max_adj_jump_p95_200ms_lu, "Adjacent 200ms syllable jumps exceed limit"))
    if max_boundary_jump > th.max_boundary_jump_lu:
        violations.append(VetoViolation("V1_distance", "boundary_step_excess", round(max_boundary_jump, 2), th.max_boundary_jump_lu, "Abrupt V-I cliff across adjacent phrases/clips", boundary_ts[:8]))
    if worst_block_p90 > th.max_local_p90_lu:
        violations.append(VetoViolation("V1_distance", "local_break_spike", round(worst_block_p90, 2), th.max_local_p90_lu, "Local vocal protrusion spike (e.g. backing break)", worst_block_ts or spike_times[:5]))

    # === V2: Two-Layer Full-Band Tonal Clarity ===
    tonal_mask = v_smask if np.any(v_smask) else a_smask
    v_abs, v_rel = _band_power_db(vmono, sr, tonal_mask)
    i_abs, i_rel = _band_power_db(imono, sr, tonal_mask)
    band_snr = {nm: round(v_abs[nm] - i_abs[nm], 2) for nm, _, _ in TONAL_BANDS}

    # Separate true <115Hz sub-rumble/proximity boom from low male fundamentals (115-150Hz)
    v_sig_t = vmono[tonal_mask] if (tonal_mask is not None and np.count_nonzero(tonal_mask) >= 1024) else vmono
    if len(v_sig_t) >= 256:
        f_r, P_r = signal.welch(v_sig_t, fs=sr, nperseg=min(4096, len(v_sig_t)), scaling="spectrum")
        tot_r = float(np.sum(P_r[(f_r >= 20.0) & (f_r < min(20000.0, sr / 2.0))])) + EPS
        sub_rumble_rel_db = round(float(10.0 * np.log10((float(np.sum(P_r[(f_r >= 20.0) & (f_r < 115.0)])) + EPS) / tot_r)), 2)
    else:
        sub_rumble_rel_db = -120.0

    boxy_minus_pres = round(v_rel["boxy_nasal"] - v_rel["presence"], 2)
    boxy_minus_bril = round(v_rel["boxy_nasal"] - v_rel["brilliance"], 2)
    boxy_over_pres_snr = round(band_snr["boxy_nasal"] - band_snr["presence"], 2)
    inst_bright = compute_inst_mid_high_brightness(ins, sr)

    if (
        (sub_rumble_rel_db > th.max_voc_sub_rumble_rel_db)
        or (v_rel["sub_low"] > -13.0)
        or (v_rel["sub_low"] > th.max_voc_sub_low_rel_db and sub_rumble_rel_db > -21.0)
    ):
        violations.append(
            VetoViolation(
                "V2_tonal",
                "vocal_sub_low_boom",
                sub_rumble_rel_db if sub_rumble_rel_db > th.max_voc_sub_rumble_rel_db else v_rel["sub_low"],
                th.max_voc_sub_rumble_rel_db if sub_rumble_rel_db > th.max_voc_sub_rumble_rel_db else th.max_voc_sub_low_rel_db,
                "Excess <115Hz rumble or severe <150Hz proximity boom remaining on VocalBus",
            )
        )
    if v_rel["low_mud"] > th.max_voc_low_mud_rel_db:
        violations.append(VetoViolation("V2_tonal", "vocal_low_mud_boom", v_rel["low_mud"], th.max_voc_low_mud_rel_db, "Excess 150-350Hz low-mud proximity weight remaining on VocalBus"))
    if boxy_minus_pres > th.max_voc_boxy_minus_pres_db:
        violations.append(VetoViolation("V2_tonal", "vocal_boxy_vs_presence", boxy_minus_pres, th.max_voc_boxy_minus_pres_db, "650-2kHz boxy/nasal energy dominates 2k-5kHz presence"))
    if boxy_minus_bril > th.max_voc_boxy_minus_bril_db:
        violations.append(VetoViolation("V2_tonal", "vocal_boxy_vs_brilliance_veil", boxy_minus_bril, th.max_voc_boxy_minus_bril_db, "Severe high-end veil (650-2kHz minus 5k-12kHz too large)"))
    if band_snr["brilliance"] < th.min_brilliance_snr_db or (band_snr["brilliance"] < -6.0 and boxy_minus_bril > 19.5):
        violations.append(VetoViolation("V2_tonal", "brilliance_5k_12k_buried", band_snr["brilliance"], th.min_brilliance_snr_db, "Vocal 5k-12kHz brilliance buried below instrumental"))
    if boxy_over_pres_snr > th.max_boxy_over_pres_snr_db:
        violations.append(VetoViolation("V2_tonal", "boxy_snr_protrusion", boxy_over_pres_snr, th.max_boxy_over_pres_snr_db, "650-2kHz SNR protrudes heavily over 2k-5kHz (honky/floating)"))

    # === V3: Floating / Spatial Detachment / Dynamics Glue ===
    iacc_voc_mid = _band_iacc(vb, sr, 500.0, 2500.0, a_smask if np.any(a_smask) else None)
    iacc_inst_mid = _band_iacc(ins, sr, 500.0, 2500.0, a_smask if np.any(a_smask) else None)
    iacc_gap_mid = round(iacc_voc_mid - iacc_inst_mid, 4)

    if np.any(a_smask):
        v_m = 0.5 * (vb[a_smask, 0] + vb[a_smask, 1])
        v_s = 0.5 * (vb[a_smask, 0] - vb[a_smask, 1])
        i_m = 0.5 * (ins[a_smask, 0] + ins[a_smask, 1])
        i_s = 0.5 * (ins[a_smask, 0] - ins[a_smask, 1])
    else:
        v_m, v_s = 0.5 * (vb[:, 0] + vb[:, 1]), 0.5 * (vb[:, 0] - vb[:, 1])
        i_m, i_s = 0.5 * (ins[:, 0] + ins[:, 1]), 0.5 * (ins[:, 0] - ins[:, 1])
    voc_sm_db = round(float(10.0 * np.log10((np.mean(v_s ** 2) + EPS) / (np.mean(v_m ** 2) + EPS))), 2)
    inst_sm_db = round(float(10.0 * np.log10((np.mean(i_s ** 2) + EPS) / (np.mean(i_m ** 2) + EPS))), 2)

    if np.count_nonzero(act500) >= 6:
        lv5 = lv500[act500]
        li5 = li500[act500]
        if np.std(lv5) > 0.1 and np.std(li5) > 0.1:
            env_corr_500 = round(float(np.corrcoef(lv5, li5)[0, 1]), 4)
        else:
            env_corr_500 = 1.0 if np.std(li5) <= 0.1 else 0.0
    else:
        env_corr_500 = 1.0

    if np.count_nonzero(act400) >= 6:
        v_lra = float(np.percentile(lv400[act400], 90) - np.percentile(lv400[act400], 10))
        i_lra = float(np.percentile(li400[act400], 90) - np.percentile(li400[act400], 10))
        lra_ratio_400 = round(v_lra / max(i_lra, 2.0), 3)
    else:
        lra_ratio_400 = 1.0

    if np.count_nonzero(act400) >= 3:
        canonical_vi_lu = round(float(np.median(lv400[act400] - li400[act400])), 3)
    else:
        canonical_vi_lu = 0.0

    f_v, Pv = signal.welch(vmono[a_smask] if np.any(a_smask) else vmono, fs=sr, nperseg=min(4096, n), scaling="spectrum")
    _, Pi = signal.welch(imono[a_smask] if np.any(a_smask) else imono, fs=sr, nperseg=min(4096, n), scaling="spectrum")
    sel_cb = (f_v >= 500.0) & (f_v <= 4000.0)
    comp_band_vi_db = round(float(10.0 * np.log10((np.sum(Pv[sel_cb]) + EPS) / (np.sum(Pi[sel_cb]) + EPS))), 2)

    vocal_drr_db: float | None = None
    if lead_dry_audio is not None and wet_fx_audio is not None:
        ld = _to_stereo(lead_dry_audio)[:n]
        wf = _to_stereo(wet_fx_audio)[:n]
        m_len = min(len(ld), len(wf), n)
        d_mask = a_smask[:m_len] if np.any(a_smask[:m_len]) else np.ones(m_len, dtype=bool)
        dry_pwr = float(np.mean(ld[:m_len][d_mask] ** 2))
        wet_pwr = float(np.mean(wf[:m_len][d_mask] ** 2))
        vocal_drr_db = round(float(10.0 * math.log10((dry_pwr + EPS) / (wet_pwr + EPS))), 2)

    if (iacc_gap_mid > th.max_iacc_gap_mid and (iacc_voc_mid > 0.92 or voc_sm_db < -16.5)) or (
        iacc_voc_mid > 0.965 and voc_sm_db < -19.5
    ):
        violations.append(VetoViolation("V3_space_glue", "spatial_iacc_detachment", iacc_gap_mid, th.max_iacc_gap_mid, "Vocal too mono/dry relative to stereo backing (floating)"))
    if voc_sm_db > th.max_voc_side_mid_db:
        violations.append(VetoViolation("V3_space_glue", "excessive_spatial_wetness", voc_sm_db, th.max_voc_side_mid_db, "Excessive spatial side energy washing out lead vocal"))
    if vocal_drr_db is not None and vocal_drr_db < th.min_vocal_drr_db:
        violations.append(VetoViolation("V3_space_glue", "excessive_wet_drr", vocal_drr_db, th.min_vocal_drr_db, "Combined FX wetness too loud relative to dry vocal (low DRR)"))
    if env_corr_500 < th.min_env_corr_500ms:
        violations.append(VetoViolation("V3_space_glue", "envelope_desync", env_corr_500, th.min_env_corr_500ms, "Vocal macro dynamics desynchronized from backing"))
    if lra_ratio_400 > th.max_lra_ratio_400ms:
        violations.append(VetoViolation("V3_space_glue", "vocal_lra_volatility", lra_ratio_400, th.max_lra_ratio_400ms, "Vocal dynamic spread exceeds backing stability"))
    if canonical_vi_lu > th.max_overall_vi_lu:
        violations.append(VetoViolation("V3_space_glue", "vocal_too_loud_floating", canonical_vi_lu, th.max_overall_vi_lu, "Overall canonical V-I too loud (floating)"))
    if canonical_vi_lu < th.min_overall_vi_lu:
        violations.append(VetoViolation("V3_space_glue", "vocal_too_quiet_buried", canonical_vi_lu, th.min_overall_vi_lu, "Overall canonical V-I too quiet (buried)"))
    if comp_band_vi_db > th.max_comp_band_vi_db:
        violations.append(VetoViolation("V3_space_glue", "competing_band_protrusion", comp_band_vi_db, th.max_comp_band_vi_db, "500Hz-4kHz competing-band V-I protrudes excessively"))

    # === V4: Breath Protrusion & Control/Audit Sanity ===
    # Detect breaths on dry lead when provided so reverb tails never dilute voc_p75 or false-trigger
    breath_sig = _to_mono(lead_dry_audio)[:n] if lead_dry_audio is not None else vmono
    breaths = detect_breath_events(breath_sig, sr)
    loud_breaths = [b for b in breaths if b.get("body_vs_voc_p75_db", b["vs_voc_p75_db"]) > th.loud_breath_thresh_vs_voc_db]
    if len(loud_breaths) > th.max_loud_breath_count:
        violations.append(
            VetoViolation(
                "V4_breath_sanity",
                "uncontrolled_loud_breaths",
                float(len(loud_breaths)),
                float(th.max_loud_breath_count),
                "Multiple loud, unattenuated breaths protrude in front of mix",
                [b["start_s"] for b in loud_breaths[:8]],
            )
        )

    if control_reported_vi_lu is not None:
        drift = abs(float(control_reported_vi_lu) - canonical_vi_lu)
        if drift > th.max_control_audit_vi_drift_lu:
            violations.append(VetoViolation("V4_breath_sanity", "control_audit_vi_drift", round(drift, 3), th.max_control_audit_vi_drift_lu, "Control and audit V-I definitions disagree"))

    if broadband_polish_gain_db > 0.25 and (band_snr["brilliance"] < 0.0 or v_rel["sub_low"] > th.max_voc_sub_low_rel_db):
        violations.append(VetoViolation("V4_breath_sanity", "goodhart_gain_compensation", round(broadband_polish_gain_db, 2), 0.25, "Broadband gain pushed up while tonal mud/burial remained"))

    if master_audio is not None:
        mst = _to_stereo(master_audio)
        if not np.all(np.isfinite(mst)):
            violations.append(VetoViolation("V4_breath_sanity", "non_finite_samples", 1.0, 0.0, "NaN or Inf detected in Master"))
        else:
            pk_db = round(float(20.0 * np.log10(max(float(np.max(np.abs(mst))), EPS))), 2)
            if pk_db > th.max_true_peak_dbfs:
                violations.append(VetoViolation("V4_breath_sanity", "master_peak_clip", pk_db, th.max_true_peak_dbfs, "Master peak exceeds ceiling"))

    metrics = {
        "canonical_vi_lu": canonical_vi_lu,
        "vi_200ms_p10_lu": round(vi_p10, 2),
        "vi_200ms_p50_lu": round(vi_p50, 2),
        "vi_200ms_p90_lu": round(vi_p90, 2),
        "vi_200ms_p90_p10_lu": round(vi_p90_p10, 2),
        "vi_200ms_iqr_lu": round(vi_iqr_200, 2),
        "adj_jump_200ms_p95_lu": round(adj_p95, 2),
        "max_boundary_jump_lu": round(max_boundary_jump, 2),
        "worst_block_p90_lu": round(worst_block_p90, 2),
        "vocal_rel_bands_db": v_rel,
        "vocal_sub_rumble_rel_db": sub_rumble_rel_db,
        "inst_rel_bands_db": i_rel,
        "band_snr_db": band_snr,
        "boxy_minus_presence_db": boxy_minus_pres,
        "boxy_minus_brilliance_db": boxy_minus_bril,
        "boxy_over_presence_snr_db": boxy_over_pres_snr,
        "inst_brightness": inst_bright,
        "iacc_voc_mid": iacc_voc_mid,
        "iacc_inst_mid": iacc_inst_mid,
        "iacc_gap_mid": iacc_gap_mid,
        "voc_side_mid_db": voc_sm_db,
        "inst_side_mid_db": inst_sm_db,
        "vocal_drr_db": vocal_drr_db,
        "env_corr_500ms": env_corr_500,
        "lra_ratio_400ms": lra_ratio_400,
        "comp_band_vi_db": comp_band_vi_db,
        "breath_event_count": len(breaths),
        "loud_breath_count": len(loud_breaths),
    }

    return VetoGateReport(passed=(len(violations) == 0), violations=violations, metrics=metrics)


def diagnose_raw_inputs_ood(
    raw_lead_takes: Sequence[tuple[str, np.ndarray]],
    raw_inst: np.ndarray,
    sr: int,
) -> list[dict[str, Any]]:
    """V5 Pre-Mix Input OOD Diagnostic (non-blocking warnings with exact diagnostics)."""
    warnings: list[dict[str, Any]] = []
    take_levels: list[tuple[str, float]] = []
    for name, audio in raw_lead_takes:
        mono = _to_mono(audio)
        v_fm, a_fm, rms_db, _ = compute_voiced_frame_mask(mono, sr, frame_ms=50.0)
        if not np.any(a_fm):
            continue
        lvl = float(np.median(rms_db[a_fm]))
        take_levels.append((name, lvl))
        w50 = max(1, round(0.05 * sr))
        sm = np.repeat(v_fm if np.any(v_fm) else a_fm, w50)
        if len(sm) < len(mono):
            sm = np.concatenate([sm, np.zeros(len(mono) - len(sm), dtype=bool)])
        _, rel = _band_power_db(mono, sr, sm[: len(mono)])
        if rel["sub_low"] > -16.0:
            warnings.append({"code": "raw_proximity_boom", "take": name, "sub_low_rel_db": rel["sub_low"]})
        if rel["boxy_nasal"] - rel["brilliance"] > 20.0:
            warnings.append(
                {
                    "code": "raw_boxy_high_rolloff",
                    "take": name,
                    "boxy_minus_brilliance_db": round(rel["boxy_nasal"] - rel["brilliance"], 2),
                }
            )
    if len(take_levels) >= 2:
        lvls = [x[1] for x in take_levels]
        span = max(lvls) - min(lvls)
        if span > 6.0:
            warnings.append({"code": "raw_take_level_spread", "spread_db": round(span, 2), "takes": {k: round(v, 2) for k, v in take_levels}})
    ib = compute_inst_mid_high_brightness(raw_inst, sr)
    if ib["legacy_hi_vs_total_db"] < -10.0 and ib["mid_high_tilt_db"] > -7.0:
        warnings.append({"code": "heavy_sub_bright_inst", "detail": "Sub-heavy backing would fool legacy hi/total brightness", **ib})
    return warnings
