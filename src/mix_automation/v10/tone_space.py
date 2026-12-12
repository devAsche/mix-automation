"""v10 Orthogonal Tone & Continuous 3-Layer Spatial Controllers.

Design guarantees (anti-Goodhart, zero single-song overfitting):
1. Single Full-Band Orthogonal Vocal PEQ Solver (`solve_orthogonal_vocal_eq`):
   - Measures post-comp vocal & backing across ALL 6 bands (<150, 150-350, 350-650,
     650-2k, 2k-5k, 5k-12k) on voiced active frames.
   - Optimizes BOTH absolute vocal clarity AND relative-to-inst SNR in ONE unified
     Persistent Q curve (HPF + mud/boxy subtractive cuts + SNR-gated presence/air lift).
   - Zero dual dynamic high-cut guards, zero broadband gain compensation!
2. Gentle Mid-Only Backing Pocket (`apply_inst_mid_pocket`):
   - Smooth vocal-envelope sidechained Mid-channel dip (-1.0 to -2.0 dB around 1.0-3.4kHz)
     creating a clean pocket inside dense arrangements without harming stereo width or L/R guitars.
3. Continuous 3-Layer Spatial Controller (`design_continuous_space_plan`):
   - Completely removes discrete `density_01 -> dry_tight` archetype switching.
   - Directly driven by continuous physical backing metrics (`iacc_inst_mid`,
     sub-independent `mid_high_tilt_db`, and `tempo_bpm`).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import signal

from mix_automation.v10.veto_gate import (
    EPS,
    _band_iacc,
    _band_power_db,
    _to_mono,
    _to_stereo,
    compute_inst_mid_high_brightness,
    compute_voiced_frame_mask,
    k_weight_filter,
    windowed_k_lufs,
)


@dataclass(frozen=True)
class OrthogonalEQPlan:
    """Single full-band Persistent Q curve (1:1 mappable to Studio One Persistent Q)."""

    hpf_hz: float
    low_mud_hz: float
    low_mud_db: float
    low_mud_q: float
    boxy_hz: float
    boxy_db: float
    boxy_q: float
    presence_hz: float
    presence_db: float
    presence_q: float
    air_hz: float
    air_db: float
    need_harmonic_air_sat: bool
    harmonic_sat_amount: float
    diagnostics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_persistent_q_bands(self) -> list[dict[str, Any]]:
        """Convert to validated Persistent Q (`correction_eq`) band list."""
        sub_before = float(self.diagnostics.get("vocal_rel_before_db", {}).get("sub_low", -24.0))
        hpf_slope = 24.0 if sub_before > -20.0 else 18.0
        bands: list[dict[str, Any]] = [
            {
                "band": 1,
                "enabled": True,
                "type": "Highpass",
                "frequency_hz": round(float(self.hpf_hz), 1),
                "gain_db": 0.0,
                "q": 0.7,
                "slope_db_oct": hpf_slope,
                "placement": "Stereo",
                "extra": {},
            }
        ]
        idx = 2
        if abs(self.low_mud_db) >= 0.25:
            bands.append(
                {
                    "band": idx,
                    "enabled": True,
                    "type": "Peaking",
                    "frequency_hz": round(float(self.low_mud_hz), 1),
                    "gain_db": round(float(self.low_mud_db), 2),
                    "q": round(float(self.low_mud_q), 2),
                    "slope_db_oct": None,
                    "placement": "Stereo",
                    "extra": {},
                }
            )
            idx += 1
        if abs(self.boxy_db) >= 0.25:
            bands.append(
                {
                    "band": idx,
                    "enabled": True,
                    "type": "Peaking",
                    "frequency_hz": round(float(self.boxy_hz), 1),
                    "gain_db": round(float(self.boxy_db), 2),
                    "q": round(float(self.boxy_q), 2),
                    "slope_db_oct": None,
                    "placement": "Stereo",
                    "extra": {},
                }
            )
            idx += 1
        if abs(self.presence_db) >= 0.25:
            bands.append(
                {
                    "band": idx,
                    "enabled": True,
                    "type": "Peaking",
                    "frequency_hz": round(float(self.presence_hz), 1),
                    "gain_db": round(float(self.presence_db), 2),
                    "q": round(float(self.presence_q), 2),
                    "slope_db_oct": None,
                    "placement": "Stereo",
                    "extra": {},
                }
            )
            idx += 1
        if abs(self.air_db) >= 0.25:
            bands.append(
                {
                    "band": idx,
                    "enabled": True,
                    "type": "HighShelf",
                    "frequency_hz": round(float(self.air_hz), 1),
                    "gain_db": round(float(self.air_db), 2),
                    "q": 0.65,
                    "slope_db_oct": None,
                    "placement": "Stereo",
                    "extra": {},
                }
            )
        return bands


def solve_orthogonal_vocal_eq(
    lead_mono: np.ndarray,
    inst_stereo: np.ndarray,
    sr: int,
    *,
    f0_median_hz: float = 220.0,
) -> OrthogonalEQPlan:
    """Solve ONE full-band tonal sculpt curve optimizing both vocal clarity and inst SNR."""
    v = _to_mono(lead_mono)
    ins = _to_mono(inst_stereo)
    n = min(len(v), len(ins))
    v, ins = v[:n], ins[:n]

    v_fm, a_fm, rms_50, _ = compute_voiced_frame_mask(v, sr, frame_ms=50.0)
    ref_fm = v_fm if np.count_nonzero(v_fm) >= 5 else a_fm
    w50 = max(1, round(0.05 * sr))
    sm = np.repeat(ref_fm, w50)
    if len(sm) < n:
        sm = np.concatenate([sm, np.zeros(n - len(sm), dtype=bool)])
    sm = sm[:n]

    kv = k_weight_filter(v, sr)
    ki = k_weight_filter(ins, sr)
    lv = windowed_k_lufs(kv, sr, 0.40, 0.10)
    li = windowed_k_lufs(ki, sr, 0.40, 0.10)
    act = (lv > -38.0) & (li > -58.0)
    vi_offset_db = float(np.median(lv[act] - li[act])) if np.count_nonzero(act) >= 3 else 0.0
    v_norm = v * (10.0 ** (-vi_offset_db / 20.0))

    v_abs, v_rel = _band_power_db(v_norm, sr, sm)
    i_abs, i_rel = _band_power_db(ins, sr, sm)
    band_snr = {k: round(v_abs[k] - i_abs[k], 2) for k in v_abs}
    inst_bright = compute_inst_mid_high_brightness(inst_stereo, sr)
    tilt = float(inst_bright["mid_high_tilt_db"])

    active_med = float(np.median(rms_50[ref_fm])) if np.any(ref_fm) else -20.0
    bg = (rms_50 > -110.0) & (~v_fm) & (rms_50 < (active_med - 10.0))
    noise_db = float(np.percentile(rms_50[bg], 20)) if np.count_nonzero(bg) >= 15 else -96.0
    voc_snr_db = active_med - noise_db
    max_hf_boost = float(np.clip(1.6 + 0.04 * max(0.0, voc_snr_db - 25.0), 1.6, 2.4))

    # Measure true <115Hz sub-rumble separately so baritone 115-150Hz fundamentals stay intact
    v_sig_r = v_norm[sm] if np.count_nonzero(sm) >= 1024 else v_norm
    if len(v_sig_r) >= 256:
        f_r, P_r = signal.welch(v_sig_r, fs=sr, nperseg=min(4096, len(v_sig_r)), scaling="spectrum")
        tot_r = float(np.sum(P_r[(f_r >= 20.0) & (f_r < min(20000.0, sr / 2.0))])) + EPS
        sub_rumble_rel = float(10.0 * np.log10((float(np.sum(P_r[(f_r >= 20.0) & (f_r < 115.0)])) + EPS) / tot_r))
    else:
        sub_rumble_rel = -120.0

    hpf_hz = float(np.clip(0.56 * f0_median_hz, 75.0, 132.0))
    if sub_rumble_rel > -21.5:
        hpf_hz = float(np.clip(hpf_hz + 10.0, 82.0, 136.0))

    mud_excess = max(0.0, v_rel["low_mud"] - (-7.2))
    low_mud_db = float(np.clip(-0.75 * mud_excess, -4.2, 0.0))
    low_mud_hz = 235.0 if v_rel["sub_low"] > -18.5 else 275.0

    boxy_vs_pres = v_rel["boxy_nasal"] - v_rel["presence"]
    boxy_snr_gap = band_snr["boxy_nasal"] - band_snr["presence"]
    boxy_drive = max(0.0, boxy_vs_pres - 4.0) * 0.60 + max(0.0, boxy_snr_gap - 2.2) * 0.40
    boxy_db = float(np.clip(-boxy_drive, -4.5, 0.0))
    boxy_hz = 1150.0
    if boxy_db <= -0.35 and np.count_nonzero(sm) >= 1024:
        f_w, P_w = signal.welch(v_norm[sm], fs=sr, nperseg=min(4096, int(np.count_nonzero(sm))), scaling="spectrum")
        sel = (f_w >= 780.0) & (f_w <= 1850.0)
        if np.any(sel):
            boxy_hz = float(f_w[sel][int(np.argmax(P_w[sel]))])

    # Calibrated to 12 real pro mixes (p50 snr_presence=+1.12 dB, boxy-pres=7.88 dB):
    # keep intelligibility crisp without pushing 2-4kHz forward/stiff.
    pres_need_abs = max(0.0, (boxy_vs_pres + boxy_db * 0.7) - 5.4)
    pres_need_snr = max(0.0, 0.8 - band_snr["presence"])
    presence_db = float(np.clip(0.45 * pres_need_abs + 0.45 * pres_need_snr, 0.0, min(2.4, max_hf_boost)))
    presence_hz = 3150.0 if f0_median_hz >= 210.0 else 2850.0

    # Calibrated to 12 real pro mixes (p50 snr_brilliance=-5.65 dB, p25=-7.99 dB):
    # Brighter backings (hats/cymbals/bright synths) naturally have LOWER vocal-to-inst 5-12k SNR,
    # while requiring clearer absolute vocal top-end (lower boxy-bril gap).
    bright_01 = float(np.clip((tilt - (-11.0)) / 7.0, 0.0, 1.0))
    target_bril_snr = -4.5 - 2.5 * bright_01
    target_boxy_bril = 17.5 - 2.0 * bright_01
    bril_need_snr = max(0.0, target_bril_snr - band_snr["brilliance"])
    bril_need_abs = max(0.0, (v_rel["boxy_nasal"] - v_rel["brilliance"] + boxy_db * 0.6) - target_boxy_bril)
    raw_air_need = 0.45 * bril_need_snr + 0.55 * bril_need_abs
    air_db = float(np.clip(raw_air_need, 0.0, min(2.0, max_hf_boost)))
    air_hz = 7500.0 if bright_01 >= 0.5 else 8500.0

    residual_air_deficit = raw_air_need - air_db
    need_sat = residual_air_deficit > 1.5 or (v_rel["boxy_nasal"] - v_rel["brilliance"] > 20.5)
    if need_sat:
        air_db = min(air_db, 1.5)
    sat_amount = float(np.clip(0.22 + 0.12 * max(0.0, residual_air_deficit), 0.22, 0.38)) if need_sat else 0.0

    return OrthogonalEQPlan(
        hpf_hz=round(hpf_hz, 1),
        low_mud_hz=round(low_mud_hz, 1),
        low_mud_db=round(low_mud_db, 2),
        low_mud_q=1.1,
        boxy_hz=round(boxy_hz, 1),
        boxy_db=round(boxy_db, 2),
        boxy_q=1.15,
        presence_hz=round(presence_hz, 1),
        presence_db=round(presence_db, 2),
        presence_q=1.05,
        air_hz=round(air_hz, 1),
        air_db=round(air_db, 2),
        need_harmonic_air_sat=need_sat,
        harmonic_sat_amount=round(sat_amount, 2),
        diagnostics={
            "vocal_rel_before_db": v_rel,
            "inst_rel_db": i_rel,
            "band_snr_before_db": band_snr,
            "inst_mid_high_tilt_db": tilt,
            "inst_bright_01": round(bright_01, 3),
            "vocal_snr_est_db": round(voc_snr_db, 1),
            "max_hf_boost_db": round(max_hf_boost, 2),
        },
    )


def apply_inst_mid_pocket(
    inst_stereo: np.ndarray,
    lead_mono: np.ndarray,
    sr: int,
    *,
    max_dip_db: float = 1.6,
    lo_hz: float = 1000.0,
    hi_hz: float = 3400.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Vocal-triggered Mid-only dynamic pocket on backing (preserves stereo width & loudness)."""
    ch_first = inst_stereo.ndim == 2 and inst_stereo.shape[0] == 2 and inst_stereo.shape[1] != 2
    ins = _to_stereo(inst_stereo)
    v = _to_mono(lead_mono)
    n = min(len(ins), len(v))
    ins, v = ins[:n], v[:n]

    mid = 0.5 * (ins[:, 0] + ins[:, 1])
    side = 0.5 * (ins[:, 0] - ins[:, 1])

    sos = signal.butter(2, [lo_hz, hi_hz], btype="bandpass", fs=sr, output="sos")
    mid_band = signal.sosfilt(sos, mid)
    mid_rest = mid - mid_band

    hop = max(1, round(0.01 * sr))
    nf = max(1, n // hop)
    v_abs = np.abs(v[: nf * hop].reshape(nf, hop)).mean(axis=1)
    v_db = 20.0 * np.log10(np.maximum(v_abs, EPS))
    above = v_db > -45.0
    if not np.any(above):
        out = ins.T if ch_first else ins
        return out.astype(inst_stereo.dtype), {"applied": False, "mean_dip_db": 0.0}

    p75 = float(np.percentile(v_db[above], 75))
    thr = p75 - 12.0
    raw_dip = np.clip((v_db - thr) / 14.0, 0.0, 1.0) * abs(max_dip_db)

    env_dip = np.zeros(nf, dtype=np.float64)
    a_atk = math.exp(-0.01 / 0.020)
    a_rel = math.exp(-0.01 / 0.140)
    cur = 0.0
    for i in range(nf):
        target = float(raw_dip[i])
        cur = target + (a_atk if target > cur else a_rel) * (cur - target)
        env_dip[i] = cur

    t_hop = (np.arange(nf) + 0.5) * hop
    dip_samples = np.interp(np.arange(n, dtype=np.float64), t_hop, env_dip)
    gain_band = 10.0 ** (-dip_samples / 20.0)
    mid_new = mid_rest + mid_band * gain_band

    out_st = np.column_stack([mid_new + side, mid_new - side])
    out = out_st.T if ch_first else out_st
    return out.astype(inst_stereo.dtype), {
        "applied": True,
        "band_hz": [lo_hz, hi_hz],
        "max_dip_db": round(abs(max_dip_db), 2),
        "mean_active_dip_db": round(float(np.mean(env_dip[v_db > thr])) if np.any(v_db > thr) else 0.0, 2),
    }


@dataclass(frozen=True)
class ContinuousSpacePlan:
    """Continuous 3-layer spatial parameters (zero discrete archetype cliff!)."""

    iacc_inst_mid: float
    inst_side_mid_db: float
    inst_mid_high_tilt_db: float
    inst_bright_01: float
    tempo_bpm: float
    target_iacc_gap_mid: float

    er_size_m: float
    er_time_s: float
    er_predelay_ms: float
    er_hpf_hz: float
    er_lpf_hz: float
    er_initial_send_db: float
    er_duck_db: float
    use_subtle_doubler: bool
    doubler_send_db: float

    plate_time_s: float
    plate_predelay_ms: float
    plate_hpf_hz: float
    plate_lpf_hz: float
    plate_send_db: float
    plate_duck_db: float
    break_plate_swell_db: float

    delay_ms: float
    delay_feedback_pct: float
    delay_hpf_hz: float
    delay_lpf_hz: float
    delay_send_db: float
    delay_duck_db: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def design_continuous_space_plan(
    inst_stereo: np.ndarray,
    sr: int,
    tempo_bpm: float,
    *,
    active_mask: np.ndarray | None = None,
) -> ContinuousSpacePlan:
    """Derive continuous Direct / ER / Late spatial parameters from backing physics."""
    ins = _to_stereo(inst_stereo)
    iacc_inst_mid = _band_iacc(ins, sr, 500.0, 2500.0, active_mask)
    m = 0.5 * (ins[:, 0] + ins[:, 1])
    s = 0.5 * (ins[:, 0] - ins[:, 1])
    inst_sm_db = float(10.0 * np.log10((np.mean(s ** 2) + EPS) / (np.mean(m ** 2) + EPS)))

    bright = compute_inst_mid_high_brightness(ins, sr)
    tilt = float(bright["mid_high_tilt_db"])
    bright_01 = float(np.clip((tilt - (-11.0)) / 7.0, 0.0, 1.0))

    wide_01 = float(np.clip((0.55 - iacc_inst_mid) / 0.40, 0.0, 1.0))
    # Calibrated to 12 real pro mixes (iacc_voc_mid p50=0.86, voc_side_mid p50=-11.54 dB,
    # DRR ~ +11.5..+15 dB): seat vocal in a realistic shared room without reverb wash.
    target_voc_iacc = float(np.clip(0.86 - 0.06 * wide_01, 0.78, 0.88))
    target_iacc_gap = round(max(0.35, target_voc_iacc - iacc_inst_mid), 3)

    er_size_m = round(10.0 + 6.0 * wide_01, 1)
    er_time_s = round(0.40 + 0.16 * wide_01, 2)
    er_predelay_ms = round(10.0 + 5.0 * (1.0 - wide_01), 1)
    er_hpf_hz = 280.0
    er_lpf_hz = round(5200.0 + 3000.0 * bright_01, 0)
    er_initial_send_db = round(-17.2 + 3.4 * wide_01, 2)
    er_duck_db = 0.0

    use_doubler = iacc_inst_mid < 0.25
    doubler_send_db = round(-20.5 + 2.5 * wide_01, 2) if use_doubler else -60.0

    beat_s = 60.0 / max(tempo_bpm, 60.0)
    plate_time_s = float(np.clip(2.2 * beat_s, 1.10, 2.10))
    plate_predelay_ms = float(np.clip(24.0 + 14.0 * (1.0 - wide_01), 20.0, 40.0))
    plate_hpf_hz = 340.0
    plate_lpf_hz = round(4200.0 + 3000.0 * bright_01, 0)
    # 1:1 Studio One parity: no unexported numpy ducking/swell on Plate/Delay;
    # Plate send calibrated -2 dB cleaner to keep active vocal DRR in [+11.5, +14] dB.
    plate_send_db = round(-21.2 + 2.4 * wide_01 + 1.0 * bright_01, 2)
    plate_duck_db = 0.0
    break_plate_swell_db = 0.0

    delay_ms = beat_s * 1000.0 * (0.75 if tempo_bpm >= 115.0 else 0.50)
    delay_ms = float(np.clip(delay_ms, 180.0, 480.0))
    delay_feedback_pct = 18.0
    delay_hpf_hz = 450.0
    delay_lpf_hz = round(3600.0 + 2000.0 * bright_01, 0)
    delay_send_db = round(-22.5 + 2.5 * wide_01, 2)
    delay_duck_db = 0.0

    return ContinuousSpacePlan(
        iacc_inst_mid=round(iacc_inst_mid, 4),
        inst_side_mid_db=round(inst_sm_db, 2),
        inst_mid_high_tilt_db=round(tilt, 2),
        inst_bright_01=round(bright_01, 3),
        tempo_bpm=round(float(tempo_bpm), 2),
        target_iacc_gap_mid=target_iacc_gap,
        er_size_m=er_size_m,
        er_time_s=er_time_s,
        er_predelay_ms=er_predelay_ms,
        er_hpf_hz=er_hpf_hz,
        er_lpf_hz=er_lpf_hz,
        er_initial_send_db=er_initial_send_db,
        er_duck_db=er_duck_db,
        use_subtle_doubler=use_doubler,
        doubler_send_db=doubler_send_db,
        plate_time_s=round(plate_time_s, 2),
        plate_predelay_ms=round(plate_predelay_ms, 1),
        plate_hpf_hz=plate_hpf_hz,
        plate_lpf_hz=plate_lpf_hz,
        plate_send_db=plate_send_db,
        plate_duck_db=plate_duck_db,
        break_plate_swell_db=break_plate_swell_db,
        delay_ms=round(delay_ms, 1),
        delay_feedback_pct=delay_feedback_pct,
        delay_hpf_hz=delay_hpf_hz,
        delay_lpf_hz=delay_lpf_hz,
        delay_send_db=delay_send_db,
        delay_duck_db=delay_duck_db,
    )
