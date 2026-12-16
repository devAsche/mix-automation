"""v10 Orthogonal Sparse VST3 Mixing Chain (10-14 real VST3 plugins, zero Goodhart loops).

Stages implemented:
- Stage 2 (Dynamics & Tonal Clarity on Lead):
    1. `persistent_q`: Single unified full-band orthogonal EQ (HPF + low-mud + boxy + presence + air,
       ZERO dual dynamic high-cut guards).
    2. `waves_rcomp` (or `vca_compressor` in fast mode): Fast peak control (~3.8 dB GR), unity compensated.
    3. `uad_la2a` (or `vca_compressor` in fast mode): Smooth body leveling (~2.8 dB GR), K-LUFS unity.
    4. `rx10_deess`: Sibilance-only spectral de-essing (5.8-11 kHz, zero broadband high cut).
    5. Optional `saturation_knob` (`keep_high`, subtle) ONLY when vocal brilliance is genuinely scarce.
    6. `khs_limiter`: Gentle safety peak catch (~1.2 dB peak GR).
- Stage 3 (Continuous 3-Layer Space + Closed-Loop `iacc_gap_mid` Seating + Harmonies):
    - `FX ER` (`phoenix_verb` + `persistent_q` brightness-matched LPF)
    - Optional `FX Doubler` (`vocal_doubler` zero-mid + `persistent_q`) only when `iacc_inst_mid < 0.30`
    - `FX Plate` (`exponential_r2` + `persistent_q` brightness-matched LPF, tempo-adaptive decay,
      ducked during syllables + gentle swell during sparse backing breaks)
    - `FX Delay` (`khs_dual_delay` + `persistent_q` bandpass, tempo-synced, ducked)
    - Closed-loop ER gain calibration driving `iacc_gap_mid` cleanly into `[0.34, 0.45]`
    - `Vocal Bus` (`vca_compressor` 1.2 dB glue + smooth 500ms macro-dynamics sync rider +
      canonical K-LUFS V-I placement sharing the exact `veto_gate` K-weighted definition!)
- Stage 4 (Master Bus):
    - `vca_compressor` (light parallel glue, ~1.2 dB GR, 35% mix)
    - `wave_breaker` (-1.0 dBTP ceiling, calibrated to target LUFS)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from mix_automation.config.plugin_registry import get_plugin_map
from mix_automation.dsp.vst3_adapter import (
    configure_clean_plate_r2,
    configure_early_room_phoenix,
    configure_khs_dual_delay_spot,
    configure_softube_saturation,
    configure_softube_vca,
    configure_uad_la2a,
    set_vst3_param_strict,
)
from mix_automation.v8 import chain as v8_chain
from mix_automation.v8 import correction_eq as ceq
from mix_automation.v8 import dsp as v8_dsp
from mix_automation.v9 import s1_automation as v9_auto
from mix_automation.v9.chain import (
    CH_FX_DELAY,
    CH_FX_DOUBLER,
    CH_FX_PLATE,
    CH_FX_ROOM,
    CH_LEAD,
    CH_MASTER,
    CH_VOCAL_BUS,
    MASTER_GLUE_KW,
    MASTER_LIMITER_THRESHOLD_DB,
    MIX_WORK_LUFS,
    _build_fx_filter_eq_cfg,
    _run_plug,
)
from mix_automation.v9.plugin_slots import (
    PresetCollector,
    is_mono_only_plugin,
    lead_mono_plugin_key,
)
from mix_automation.v10.preprocess import _windowed_band_db
from mix_automation.v10.tone_space import (
    ContinuousSpacePlan,
    OrthogonalEQPlan,
    solve_post_comp_match_eq,
)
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


@dataclass
class V10ChainConfig:
    fast_comp: bool = False
    calib_excerpt_s: float = 35.0
    target_canonical_vi_lu: float = -1.95
    max_mid_band_vi_db: float = 1.25
    max_comp_band_vi_db: float = 4.40
    lead_comp1_gr_db: float = 7.0
    lead_comp2_gr_db: float = 5.5
    deess_cutoff_hz: float = 4600.0
    deess_target_db: float = 2.6
    deess_target_sib95_db: float = -9.8
    lead_limiter_gr_db: float = 5.0
    vocal_bus_glue_gr_db: float = 2.6
    macro_sync_max_db: float = 2.6
    macro_sync_max_cut_db: float = 5.8
    master_glue_gr_db: float = 1.2
    master_glue_wet_pct: float = 35.0
    master_target_lufs: float = -14.0


def _measure_sib_50ms(x: np.ndarray, sr: int) -> tuple[float, float]:
    """Measure 50ms sibilance-to-body ratio (4.5-12 kHz minus 250-1.8 kHz) p50 & p95 on active frames."""
    from scipy import signal as _sp_sig

    m = _to_mono(x).astype(np.float64)
    nyq = sr / 2.0
    sos_hi = _sp_sig.butter(4, [4500.0 / nyq, min(12000.0, sr * 0.45) / nyq], btype="bandpass", output="sos")
    sos_bo = _sp_sig.butter(4, [250.0 / nyq, 1800.0 / nyq], btype="bandpass", output="sos")
    hi = _sp_sig.sosfiltfilt(sos_hi, m)
    bo = _sp_sig.sosfiltfilt(sos_bo, m)
    win = max(1, round(0.05 * sr))
    hop = max(1, round(0.025 * sr))
    nf = (len(m) - win) // hop
    if nf < 5:
        return -18.0, -9.0
    rms_all = np.array([math.sqrt(float(np.mean(m[i * hop : i * hop + win] ** 2)) + EPS) for i in range(nf)])
    thr = max(float(np.percentile(rms_all, 75)) * 0.25, 1e-4)
    act = rms_all > thr
    if np.count_nonzero(act) < 5:
        return -18.0, -9.0
    s_rms = np.array([math.sqrt(float(np.mean(hi[i * hop : i * hop + win] ** 2)) + EPS) for i in range(nf)])[act]
    b_rms = np.array([math.sqrt(float(np.mean(bo[i * hop : i * hop + win] ** 2)) + EPS) for i in range(nf)])[act]
    sib = 20.0 * np.log10(s_rms / b_rms)
    return float(np.median(sib)), float(np.percentile(sib, 95))


def _active_k_lufs_mono(x: np.ndarray, sr: int) -> float:
    kv = k_weight_filter(x, sr)
    lv = windowed_k_lufs(kv, sr, 0.40, 0.10)
    act = lv > -42.0
    if not np.any(act):
        return float(np.median(lv))
    return float(np.median(lv[act]))


def _unity_match_k_lufs(ref: np.ndarray, y: np.ndarray, sr: int, max_db: float = 12.0) -> tuple[np.ndarray, float]:
    l_ref = _active_k_lufs_mono(ref, sr)
    l_y = _active_k_lufs_mono(y, sr)
    g_db = float(np.clip(l_ref - l_y, -max_db, max_db))
    return (y * (10.0 ** (g_db / 20.0))).astype(np.float32), round(g_db, 3)


def _canonical_vi_lu(vocal: np.ndarray, inst: np.ndarray, sr: int) -> float:
    """EXACT same canonical V-I definition used by `evaluate_v10_veto_gate` (zero drift)."""
    vb = _to_stereo(vocal)
    ins = _to_stereo(inst)
    n = min(len(vb), len(ins))
    kv = k_weight_filter(vb[:n], sr)
    ki = k_weight_filter(ins[:n], sr)
    lv = windowed_k_lufs(kv, sr, 0.40, 0.10)
    li = windowed_k_lufs(ki, sr, 0.40, 0.10)
    v_above = lv > -42.0
    v_floor = max(-38.0, float(np.percentile(lv[v_above], 75)) - 12.0) if np.any(v_above) else -38.0
    act = (lv > v_floor) & (li > -58.0)
    if np.count_nonzero(act) < 3:
        return 0.0
    return float(np.median(lv[act] - li[act]))


def _competing_band_vi_db(vocal: np.ndarray, inst: np.ndarray, sr: int, active_mask: np.ndarray) -> float:
    from scipy import signal

    vm = _to_mono(vocal)
    im = _to_mono(inst)
    n = min(len(vm), len(im))
    vm, im = vm[:n], im[:n]
    m = active_mask[:n] if len(active_mask) >= n else np.ones(n, dtype=bool)
    vsig = vm[m] if np.count_nonzero(m) >= 1024 else vm
    isig = im[m] if np.count_nonzero(m) >= 1024 else im
    fv, Pv = signal.welch(vsig, fs=sr, nperseg=min(4096, len(vsig)), scaling="spectrum")
    _, Pi = signal.welch(isig, fs=sr, nperseg=min(4096, len(isig)), scaling="spectrum")
    sel = (fv >= 500.0) & (fv <= 4000.0)
    return float(10.0 * np.log10((np.sum(Pv[sel]) + EPS) / (np.sum(Pi[sel]) + EPS)))


def _vocal_envelope_duck_lin(lead_mono: np.ndarray, sr: int, max_duck_db: float) -> np.ndarray:
    """Smooth vocal-triggered ducking envelope for late reverb/delay (15ms atk / 180ms rel)."""
    n = len(lead_mono)
    if max_duck_db <= 0.05 or n < 64:
        return np.ones(n, dtype=np.float32)
    hop = max(1, round(0.01 * sr))
    nf = max(1, n // hop)
    env = np.abs(lead_mono[: nf * hop].reshape(nf, hop)).mean(axis=1)
    env_db = 20.0 * np.log10(np.maximum(env, EPS))
    above = env_db > -45.0
    if not np.any(above):
        return np.ones(n, dtype=np.float32)
    p75 = float(np.percentile(env_db[above], 75))
    thr = p75 - 14.0
    raw_duck = np.clip((env_db - thr) / 14.0, 0.0, 1.0) * abs(max_duck_db)
    sm = np.zeros(nf, dtype=np.float64)
    a_atk = math.exp(-0.01 / 0.020)
    a_rel = math.exp(-0.01 / 0.180)
    cur = 0.0
    for i in range(nf):
        t = float(raw_duck[i])
        cur = t + (a_atk if t > cur else a_rel) * (cur - t)
        sm[i] = cur
    t_hop = (np.arange(nf) + 0.5) * hop
    duck_db = np.interp(np.arange(n, dtype=np.float64), t_hop, sm)
    return (10.0 ** (-duck_db / 20.0)).astype(np.float32)


def _backing_break_swell_lin(inst_stereo: np.ndarray, sr: int, max_swell_db: float) -> np.ndarray:
    """Gently swell late space (+2 dB max) when backing drops out (e.g. solo piano break)."""
    ins = _to_stereo(inst_stereo)
    n = len(ins)
    if max_swell_db <= 0.05 or n < sr:
        return np.ones(n, dtype=np.float32)
    ki = k_weight_filter(ins, sr)
    li = windowed_k_lufs(ki, sr, 0.50, 0.10)
    act = li > -52.0
    if not np.any(act):
        return np.ones(n, dtype=np.float32)
    med = float(np.median(li[act]))
    drop = np.maximum(0.0, (med - 6.0) - li)
    swell_db = np.minimum(abs(max_swell_db), 0.30 * drop)
    k = min(len(swell_db), 9)
    if k >= 3:
        kern = np.hanning(k + 2)[1:-1]
        kern /= np.sum(kern)
        swell_db = np.convolve(swell_db, kern, mode="same")
    t_f = np.arange(len(swell_db), dtype=np.float64) * round(0.10 * sr) + round(0.25 * sr)
    swell_s = np.interp(np.arange(n, dtype=np.float64), t_f, swell_db)
    return (10.0 ** (swell_s / 20.0)).astype(np.float32)


def _extract_active_calib_excerpt(
    x: np.ndarray,
    sr: int,
    *,
    target_s: float = 35.0,
    seg_s: float = 5.0,
    fade_ms: float = 20.0,
) -> np.ndarray:
    """Build a representative ~35 s active excerpt (peak chunk + stratified active chunks)
    with smooth raised-cosine crossfades so iterative VST3 calibration converges fast before
    a single full-length render with exact Studio One 1:1 parity.
    """
    arr = np.asarray(x, dtype=np.float32)
    if target_s <= 0.0:
        return arr
    is_stereo = arr.ndim == 2
    n = arr.shape[-1]
    target_n = round(target_s * sr)
    if n <= target_n + round(2.0 * sr):
        return arr

    mono = arr.mean(axis=0) if is_stereo else arr
    seg_n = max(1, round(seg_s * sr))
    n_segs = n // seg_n
    if n_segs <= 1:
        return arr

    chunks_m = mono[: n_segs * seg_n].reshape(n_segs, seg_n)
    rms = np.sqrt(np.mean(chunks_m.astype(np.float64) ** 2, axis=1) + EPS)
    rms_db = 20.0 * np.log10(np.maximum(rms, EPS))

    max_rms_db = float(np.max(rms_db))
    active_idx = np.flatnonzero(rms_db > max_rms_db - 22.0)
    if len(active_idx) == 0:
        active_idx = np.arange(n_segs)

    k_target = max(1, round(target_s / seg_s))
    peak_sample = int(np.argmax(np.abs(mono)))
    peak_seg = min(n_segs - 1, peak_sample // seg_n)

    if len(active_idx) <= k_target:
        chosen_set = {int(i) for i in active_idx}
        chosen_set.add(peak_seg)
        chosen = sorted(chosen_set)
    else:
        chosen_set = {peak_seg}
        pool = [int(i) for i in active_idx if int(i) != peak_seg]
        need = k_target - 1
        if need > 0 and pool:
            picks = np.linspace(0, len(pool) - 1, min(need, len(pool))).round().astype(int)
            for p in picks:
                chosen_set.add(pool[int(p)])
        chosen = sorted(chosen_set)

    fade_n = min(max(4, round(fade_ms * 1e-3 * sr)), seg_n // 8)
    ramp_in = (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade_n))).astype(np.float64)
    ramp_out = ramp_in[::-1]

    segs: list[np.ndarray] = []
    for idx in chosen:
        s0 = idx * seg_n
        s1 = s0 + seg_n
        segs.append(arr[:, s0:s1].astype(np.float64) if is_stereo else arr[s0:s1].astype(np.float64))

    total_len = seg_n * len(segs) - fade_n * (len(segs) - 1)
    out = np.zeros((arr.shape[0], total_len), dtype=np.float64) if is_stereo else np.zeros(total_len, dtype=np.float64)
    pos = 0
    for j, seg in enumerate(segs):
        if j == 0:
            if is_stereo:
                out[:, :seg_n] = seg
            else:
                out[:seg_n] = seg
            pos = seg_n
        else:
            ov0 = pos - fade_n
            if is_stereo:
                out[:, ov0:pos] = out[:, ov0:pos] * ramp_out[None, :] + seg[:, :fade_n] * ramp_in[None, :]
                out[:, pos : pos + seg_n - fade_n] = seg[:, fade_n:]
            else:
                out[ov0:pos] = out[ov0:pos] * ramp_out + seg[:fade_n] * ramp_in
                out[pos : pos + seg_n - fade_n] = seg[fade_n:]
            pos += seg_n - fade_n
    return out.astype(np.float32)


def run_v10_lead_chain(
    lead_l0_mono: np.ndarray,
    eq_plan: OrthogonalEQPlan,
    sr: int,
    cfg: V10ChainConfig,
    log: v8_chain.StageLog,
    collector: PresetCollector | None = None,
    *,
    inst_pocket_cf: np.ndarray | None = None,
    f0_median_hz: float = 220.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Stage 2: Sparse orthogonal VST3 Lead chain (strict K-LUFS unity per stage)."""
    pmap = get_plugin_map()
    x = np.asarray(lead_l0_mono, dtype=np.float32)
    n = len(x)
    stats: dict[str, Any] = {}

    # 1. Single Unified Full-Band Orthogonal Sculpt EQ (Persistent Q, ZERO dynamic HF cuts!)
    eq_cfg = ceq.validate(
        {
            "format": ceq.FORMAT,
            "voice": "v10_orthogonal",
            "plugin": ceq.PLUGIN,
            "source": {"kind": "v10_orthogonal"},
            "global": {"output_gain": 0.0},
            "bands": eq_plan.to_persistent_q_bands(),
        }
    )
    pq_plug, pq_rec = v8_chain.load_stage_plugin(pmap["persistent_q"])
    ceq.write_to_plugin(pq_plug, eq_cfg)
    y_eq = v8_chain.run_plugin(pq_plug, x, sr)
    _, eq_makeup = _unity_match_k_lufs(x, y_eq, sr, max_db=6.0)
    if abs(eq_makeup) >= 0.1:
        eq_cfg_mk = ceq.validate(
            {
                "format": ceq.FORMAT,
                "voice": "v10_orthogonal",
                "plugin": ceq.PLUGIN,
                "source": {"kind": "v10_orthogonal"},
                "global": {"output_gain": float(eq_makeup)},
                "bands": eq_plan.to_persistent_q_bands(),
            }
        )
        ceq.write_to_plugin(pq_plug, eq_cfg_mk)
        y_eq = v8_chain.run_plugin(pq_plug, x, sr)
    pq_rec["measured"] = {"eq_makeup_db": eq_makeup, "bands": eq_plan.to_persistent_q_bands()}
    log.add({"stage": "v10_lead_orthogonal_eq", **pq_rec})
    if collector is not None:
        collector.capture_plugin(CH_LEAD, "sculpt_eq", "persistent_q", pq_plug, meta=pq_rec["measured"])
    x = y_eq
    stats["sculpt_eq"] = eq_plan.to_dict()

    # 2. Stage 2a: Fast Peak Compressor (calibrate on ~35s active excerpt -> 1x full-track render)
    comp1_key = "vca_compressor" if cfg.fast_comp else lead_mono_plugin_key("waves_rcomp")
    c1_mono_only = is_mono_only_plugin(comp1_key)
    c1_plug, c1_rec = v8_chain.load_stage_plugin(pmap[comp1_key])
    x_ex1 = _extract_active_calib_excerpt(x, sr, target_s=cfg.calib_excerpt_s)
    mask_ex1 = v8_dsp.active_mask(x_ex1, sr)
    if comp1_key == "vca_compressor":
        before = v8_chain._snapshot(c1_plug)
        configure_softube_vca(
            c1_plug, threshold_db=10.0, ratio=4.5, attack_norm=0.25, release_norm=0.35,
            sc_hpf_hz=90.0, output_db=0.0, dry_wet=100.0, output_drive=0.0,
        )
        neutral_ex1 = _run_plug(c1_plug, x_ex1, sr)

        def _vca1(thr: float) -> np.ndarray:
            set_vst3_param_strict(c1_plug, "compression_db", float(thr))
            return _run_plug(c1_plug, x_ex1, sr)

        cal1 = v8_dsp.calibrate(_vca1, lambda y_: v8_dsp.gr_db(neutral_ex1, y_, mask_ex1, sr), cfg.lead_comp1_gr_db, 10.0, -40.0, iters=6)
        set_vst3_param_strict(c1_plug, "compression_db", float(cal1.value))
        _, mk1 = _unity_match_k_lufs(x_ex1, cal1.audio, sr, max_db=12.0)
        set_vst3_param_strict(c1_plug, "output_db", float(np.clip(mk1, -12.0, 12.0)))
        y1 = _run_plug(c1_plug, x, sr)
        c1_rec["params"] = v8_chain._changed(before, c1_plug)
        c1_rec["measured"] = {"gr_db": round(cal1.measured, 3), "unity_makeup_db": mk1, "calib_excerpt_s": round(len(x_ex1) / sr, 1)}
    else:
        # Fast Electro peak pinning (0.5 ms attack, 45 ms Electro release, 6.5:1) locks syllable
        # transients cleanly onto a steady plane without Opto's sluggish release drag.
        for key, val in (
            ("bypass", False),
            ("mix", 100.0),
            ("ratio", 6.5),
            ("attack", 0.5),
            ("release", 45.0),
            ("electro_opto", "Electro "),
            ("warm_smooth", "Warm "),
            ("gain", 0.0),
            ("threshold", v8_chain.RCOMP_NEUTRAL_THR_DB),
        ):
            set_vst3_param_strict(c1_plug, key, val)
        neutral_ex1 = _run_plug(c1_plug, x_ex1, sr, mono_only=c1_mono_only)
        act_in, _ = v8_dsp.p56_threshold_db(x_ex1, sr)
        lo1 = float(np.clip(act_in - 26.0, *v8_chain.RCOMP_THR_RANGE_DB))
        hi1 = float(np.clip(act_in + 6.0, *v8_chain.RCOMP_THR_RANGE_DB))

        def _rcomp1(thr: float) -> np.ndarray:
            set_vst3_param_strict(c1_plug, "threshold", float(thr))
            return _run_plug(c1_plug, x_ex1, sr, mono_only=c1_mono_only)

        cal1 = v8_dsp.calibrate(
            _rcomp1,
            lambda y_: v8_chain._static_gain_comp_gr(x_ex1, y_, neutral_ex1, mask_ex1, sr),
            float(cfg.lead_comp1_gr_db),
            lo1,
            hi1,
            iters=5,
            tol=0.2,
        )
        set_vst3_param_strict(c1_plug, "threshold", float(cal1.value))
        _, mk1_raw = _unity_match_k_lufs(x_ex1, cal1.audio, sr, max_db=14.0)
        makeup_db = round(float(np.clip(mk1_raw, 0.0, 14.0)), 2) if cal1.measured > 0.05 else 0.0
        set_vst3_param_strict(c1_plug, "gain", makeup_db)
        y1 = _run_plug(c1_plug, x, sr, mono_only=c1_mono_only)
        c1_rec["params"] = {
            key: str(getattr(c1_plug, key))
            for key in ("threshold", "ratio", "attack", "release", "gain", "mix")
        }
        c1_rec["calibration"] = cal1.summary()
        c1_rec["measured"] = {
            "gr_db": round(cal1.measured, 3),
            "target_gr_db": round(float(cfg.lead_comp1_gr_db), 3),
            "makeup_db": makeup_db,
            "input_active_db": round(act_in, 2),
            "calib_excerpt_s": round(len(x_ex1) / sr, 1),
        }
    log.add({"stage": "v10_lead_comp1_peak", **c1_rec})
    if collector is not None:
        collector.capture_plugin(CH_LEAD, "level_comp1", comp1_key, c1_plug, meta=c1_rec["measured"])
    x = y1
    stats["comp1"] = {"plugin": comp1_key, **c1_rec["measured"]}

    # 3. Stage 2b: Smooth Optical/Body Compressor (calibrate on ~35s active excerpt -> 1x full-track render)
    comp2_key = "vca_compressor" if cfg.fast_comp else ("uad_la2a" if "uad_la2a" in pmap else "vca_compressor")
    c2_plug, c2_rec = v8_chain.load_stage_plugin(pmap[comp2_key])
    before2 = v8_chain._snapshot(c2_plug)
    x_ex2 = _extract_active_calib_excerpt(x, sr, target_s=cfg.calib_excerpt_s)
    mask_ex2 = v8_dsp.active_mask(x_ex2, sr)
    if comp2_key == "uad_la2a":
        configure_uad_la2a(c2_plug, peak_reduct=0.0, gain=35.0, mode="Limit")
        neutral2_ex = _run_plug(c2_plug, x_ex2, sr)

        def _la2a(pr: float) -> np.ndarray:
            set_vst3_param_strict(c2_plug, "peak_reduct", round(np.clip(pr, 0.0, 100.0)))
            return _run_plug(c2_plug, x_ex2, sr)

        cal2 = v8_dsp.calibrate(_la2a, lambda y_: v8_dsp.gr_db(neutral2_ex, y_, mask_ex2, sr), cfg.lead_comp2_gr_db, 0.0, 85.0, iters=6)
        pr_final = round(np.clip(cal2.value, 0.0, 100.0))
        set_vst3_param_strict(c2_plug, "peak_reduct", pr_final)
        l_target_ex = _active_k_lufs_mono(x_ex2, sr)

        def _la2a_gain(g_val: float) -> np.ndarray:
            set_vst3_param_strict(c2_plug, "gain", round(np.clip(g_val, 0.0, 100.0)))
            return _run_plug(c2_plug, x_ex2, sr)

        cal_g = v8_dsp.calibrate(_la2a_gain, lambda y_: _active_k_lufs_mono(y_, sr), l_target_ex, 15.0, 75.0, iters=5, tol=0.20)
        g_final = round(np.clip(cal_g.value, 0.0, 100.0))
        set_vst3_param_strict(c2_plug, "gain", g_final)
        y2 = _run_plug(c2_plug, x, sr)
        c2_rec["params"] = v8_chain._changed(before2, c2_plug)
        c2_rec["measured"] = {
            "gr_db": round(cal2.measured, 3),
            "peak_reduct": pr_final,
            "gain": g_final,
            "calib_excerpt_s": round(len(x_ex2) / sr, 1),
        }
    else:
        configure_softube_vca(
            c2_plug, threshold_db=10.0, ratio=2.2, attack_norm=0.45, release_norm=0.65,
            sc_hpf_hz=110.0, output_db=0.0, dry_wet=100.0, output_drive=0.0,
        )
        neutral2_ex = _run_plug(c2_plug, x_ex2, sr)

        def _vca2(thr: float) -> np.ndarray:
            set_vst3_param_strict(c2_plug, "compression_db", float(thr))
            return _run_plug(c2_plug, x_ex2, sr)

        cal2 = v8_dsp.calibrate(_vca2, lambda y_: v8_dsp.gr_db(neutral2_ex, y_, mask_ex2, sr), cfg.lead_comp2_gr_db, 10.0, -35.0, iters=6)
        set_vst3_param_strict(c2_plug, "compression_db", float(cal2.value))
        _, mk2 = _unity_match_k_lufs(x_ex2, cal2.audio, sr, max_db=9.0)
        set_vst3_param_strict(c2_plug, "output_db", float(np.clip(mk2, -12.0, 12.0)))
        y2 = _run_plug(c2_plug, x, sr)
        c2_rec["params"] = v8_chain._changed(before2, c2_plug)
        c2_rec["measured"] = {"gr_db": round(cal2.measured, 3), "unity_makeup_db": mk2, "calib_excerpt_s": round(len(x_ex2) / sr, 1)}
    log.add({"stage": "v10_lead_comp2_body", **c2_rec})
    if collector is not None:
        collector.capture_plugin(CH_LEAD, "body_comp", comp2_key, c2_plug, meta=c2_rec["measured"])
    x = y2
    stats["comp2"] = {"plugin": comp2_key, **c2_rec["measured"]}

    # 4. Optional Gentle Upper-Harmonic Saturation (ONLY if air/brilliance is genuinely scarce)
    #    Runs before Limiter & De-esser so downstream dynamics catch any harmonic peaks/sibilants.
    if eq_plan.need_harmonic_air_sat and eq_plan.harmonic_sat_amount > 0.1 and "saturation_knob" in pmap:
        sat_plug, sat_rec = v8_chain.load_stage_plugin(pmap["saturation_knob"])
        before_s = v8_chain._snapshot(sat_plug)
        configure_softube_saturation(sat_plug, amount=float(eq_plan.harmonic_sat_amount), sat_type="KEEP HIGH")
        y_sat = v8_chain.run_plugin(sat_plug, x, sr)
        sat_delta = round(_active_k_lufs_mono(y_sat, sr) - _active_k_lufs_mono(x, sr), 3)
        sat_rec["params"] = v8_chain._changed(before_s, sat_plug)
        sat_rec["measured"] = {"amount": eq_plan.harmonic_sat_amount, "level_delta_db": sat_delta}
        log.add({"stage": "v10_lead_harmonic_air_sat", **sat_rec})
        if collector is not None:
            collector.capture_plugin(CH_LEAD, "mid_saturator", "saturation_knob", sat_plug, meta=sat_rec["measured"])
        x = y_sat
        stats["harmonic_air_sat"] = sat_rec["measured"]

    # 5. Lead Peak Pinning Limiter (Waves L1 Mono AutoRel for true pro vocal crest 8.6-9.2 dB;
    #    unity K-LUFS aligned via native VST3 `ceiling` for 100% 1:1 Studio One parity!)
    if cfg.lead_limiter_gr_db > 0.1:
        l1_key = lead_mono_plugin_key("waves_l1")
        use_l1 = (not cfg.fast_comp) and (l1_key in pmap)
        x_ex_l = _extract_active_calib_excerpt(x, sr, target_s=cfg.calib_excerpt_s)
        if use_l1:
            l1_mono_only = is_mono_only_plugin(l1_key)
            lim_plug, lim_rec = v8_chain.load_stage_plugin(pmap[l1_key])
            before_l = v8_chain._snapshot(lim_plug)
            set_vst3_param_strict(lim_plug, "bypass", False)
            set_vst3_param_strict(lim_plug, "auto_release", "On ")
            abs_ex = np.abs(x_ex_l)
            p_max_db = float(20.0 * np.log10(np.max(abs_ex) + 1e-12))
            p999_db = float(20.0 * np.log10(np.percentile(abs_ex, 99.95) + 1e-12))
            ref_pk_db = min(p_max_db, p999_db + 1.2)
            thr_db = round(float(np.clip(ref_pk_db - cfg.lead_limiter_gr_db, -28.0, -0.5)), 1)
            ceil_init = round(float(np.clip(ref_pk_db, -28.0, -0.5)), 1)
            set_vst3_param_strict(lim_plug, "threshold", thr_db)
            set_vst3_param_strict(lim_plug, "ceiling", ceil_init)
            y_ex_l = _run_plug(lim_plug, x_ex_l, sr, mono_only=l1_mono_only)
            delta_lufs = _active_k_lufs_mono(y_ex_l, sr) - _active_k_lufs_mono(x_ex_l, sr)
            ceil_final = round(float(np.clip(ceil_init - delta_lufs, -28.0, -0.5)), 1)
            set_vst3_param_strict(lim_plug, "ceiling", ceil_final)
            y_l = _run_plug(lim_plug, x, sr, mono_only=l1_mono_only)
            lim_rec["params"] = v8_chain._changed(before_l, lim_plug)
            lim_rec["measured"] = {
                "plugin": l1_key,
                "target_peak_gr_db": round(float(cfg.lead_limiter_gr_db), 2),
                "ref_peak_db": round(ref_pk_db, 2),
                "threshold_db": thr_db,
                "ceiling_db": ceil_final,
                "calib_excerpt_s": round(len(x_ex_l) / sr, 1),
            }
            log.add({"stage": "v10_lead_limiter", **lim_rec})
            if collector is not None:
                collector.capture_plugin(CH_LEAD, "lead_limiter", l1_key, lim_plug, meta=lim_rec["measured"])
        else:
            lim_spec = pmap.get("khs_limiter", v8_chain.KHS_LIMITER)
            lim_plug, lim_rec = v8_chain.load_stage_plugin(lim_spec)
            before_l = v8_chain._snapshot(lim_plug)
            set_vst3_param_strict(lim_plug, "bypass", False)
            set_vst3_param_strict(lim_plug, "release", 25.0)
            peak_db = float(20.0 * np.log10(np.max(np.abs(x_ex_l)) + 1e-12))
            lo = float(np.clip(peak_db - 11.0, -20.0, 6.0))
            hi = float(np.clip(peak_db - 0.5, -20.0, 6.0))
            holder: dict[str, float] = {}

            def _lim(thr: float) -> np.ndarray:
                holder["thr"] = thr
                v8_chain.set_khs_db(lim_plug, "threshold", float(thr), -20.0, 6.0)
                return v8_chain.run_plugin(lim_plug, x_ex_l, sr)

            cal_l = v8_dsp.calibrate(_lim, lambda y_: v8_chain.limiter_peak_gr_db(x_ex_l, y_, sr, holder["thr"]), min(cfg.lead_limiter_gr_db, 4.0), hi, lo, iters=6)
            v8_chain.set_khs_db(lim_plug, "threshold", float(cal_l.value), -20.0, 6.0)
            y_l = cal_l.audio if len(x_ex_l) == len(x) else v8_chain.run_plugin(lim_plug, x, sr)
            lim_rec["params"] = v8_chain._changed(before_l, lim_plug)
            lim_rec["measured"] = {
                "plugin": "khs_limiter",
                "peak_gr_db": round(cal_l.measured, 3),
                "threshold_db": round(cal_l.value, 2),
                "calib_excerpt_s": round(len(x_ex_l) / sr, 1),
            }
            log.add({"stage": "v10_lead_limiter", **lim_rec})
            if collector is not None:
                collector.capture_plugin(CH_LEAD, "lead_limiter", "khs_limiter", lim_plug, meta=lim_rec["measured"])
        x = y_l
        stats["lead_limiter"] = lim_rec["measured"]

    # 6. Post-Limiter Closed-Loop Spectral De-Esser (runs AFTER L1 so compression never re-spikes
    #    sibilants; calibrates directly to 50ms `sib95` target with strict vowel-clarity guard!)
    if "rx10_deess" in pmap and cfg.deess_target_db > 0.1:
        de_plug, de_rec = v8_chain.load_stage_plugin(pmap["rx10_deess"])
        before_de = v8_chain._snapshot(de_plug)
        set_vst3_param_strict(de_plug, "global_bypass", False)
        set_vst3_param_strict(de_plug, "output_ess_only", False)
        set_vst3_param_strict(de_plug, "algorithm", "Spectral De-ess")
        set_vst3_param_strict(de_plug, "absolute_mode", False)
        set_vst3_param_strict(de_plug, "cutoff_freq", float(cfg.deess_cutoff_hz))
        set_vst3_param_strict(de_plug, "spectral_shaping", 65.0)
        set_vst3_param_strict(de_plug, "speed", "Fast")

        x_ex_de = _extract_active_calib_excerpt(x, sr, target_s=cfg.calib_excerpt_s)
        mask_ex_de = v8_dsp.active_mask(x_ex_de, sr)
        sib_ex = v8_chain.sibilant_mask(x_ex_de, sr, mask_ex_de)
        de_band = (float(cfg.deess_cutoff_hz), min(13000.0, float(cfg.deess_cutoff_hz) + 6500.0))

        # Measure both full-excerpt and loudest-half (chorus/strong phrase) 50ms sib95 so soft
        # verses never hide harsh chorus sibilance.
        def _loud_sib95(arr: np.ndarray) -> tuple[float, float]:
            s50, s95_all = _measure_sib_50ms(arr, sr)
            m = _to_mono(arr)
            win_s = max(1, round(2.0 * sr))
            nc = len(m) // win_s
            if nc >= 4:
                c_rms = np.array([float(np.mean(m[i * win_s : (i + 1) * win_s] ** 2)) for i in range(nc)])
                top_idx = np.argsort(c_rms)[nc // 2 :]
                loud_cat = np.concatenate([m[i * win_s : (i + 1) * win_s] for i in sorted(top_idx)])
                _, s95_loud = _measure_sib_50ms(loud_cat, sr)
                return s50, max(s95_all, s95_loud)
            return s50, s95_all

        sib50_pre, sib95_pre = _loud_sib95(x_ex_de)
        if sib95_pre <= cfg.deess_target_sib95_db:
            # Already smooth/dark: light safety pass only (preserves crisp vocal sheen)
            def _de_light(thr: float) -> np.ndarray:
                set_vst3_param_strict(de_plug, "threshold", float(thr))
                return v8_chain.run_plugin(de_plug, x_ex_de, sr)

            cal_de = v8_dsp.calibrate(
                _de_light, lambda y_: v8_chain.band_attenuation_db(x_ex_de, y_, sr, sib_ex, de_band),
                1.2, -16.0, -2.0, iters=5,
            )
            chosen_thr = float(cal_de.value)
            y_ex_de = cal_de.audio
        else:
            # Closed-loop calibration directly on post-de-ess 50ms sib95 with vowel-clarity guard
            def _de_sib(thr: float) -> np.ndarray:
                set_vst3_param_strict(de_plug, "threshold", float(thr))
                return v8_chain.run_plugin(de_plug, x_ex_de, sr)

            cal_de = v8_dsp.calibrate(
                _de_sib, lambda y_: -_loud_sib95(y_)[1],
                -float(cfg.deess_target_sib95_db), -28.0, -4.0, iters=6, tol=0.35,
            )
            chosen_thr = float(np.clip(cal_de.value, -28.0, -4.0))
            y_ex_de = cal_de.audio
            # Guard against vowel dulling/lisping: never drop median vowel sib50 by > 2.2 dB
            s50_post, _ = _loud_sib95(y_ex_de)
            if (sib50_pre - s50_post) > 2.2:
                chosen_thr = min(-4.0, chosen_thr + 4.0)
                set_vst3_param_strict(de_plug, "threshold", chosen_thr)
                y_ex_de = v8_chain.run_plugin(de_plug, x_ex_de, sr)

        set_vst3_param_strict(de_plug, "threshold", chosen_thr)
        y_de = y_ex_de if len(x_ex_de) == len(x) else v8_chain.run_plugin(de_plug, x, sr)
        sib50_post, sib95_post = _loud_sib95(y_ex_de)
        sib_atten_meas = v8_chain.band_attenuation_db(x_ex_de, y_ex_de, sr, sib_ex, de_band)
        de_rec["params"] = v8_chain._changed(before_de, de_plug)
        de_rec["measured"] = {
            "sibilant_atten_db": round(float(sib_atten_meas), 3),
            "pre_sib95_db": round(sib95_pre, 2),
            "post_sib95_db": round(sib95_post, 2),
            "target_sib95_db": round(float(cfg.deess_target_sib95_db), 2),
            "vowel_sib50_delta_db": round(sib50_post - sib50_pre, 2),
            "threshold_db": round(chosen_thr, 2),
            "cutoff_hz": cfg.deess_cutoff_hz,
            "calib_excerpt_s": round(len(x_ex_de) / sr, 1),
        }
        log.add({"stage": "v10_lead_deess", **de_rec})
        if collector is not None:
            collector.capture_plugin(CH_LEAD, "deesser", "rx10_deess", de_plug, meta=de_rec["measured"])
        x = y_de
        stats["deesser"] = de_rec["measured"]

    # 7. Post-Compression Backing-Match Tone EQ (Persistent Q #2, 100% 1:1 S1 parity):
    #    Eliminates post-compression <350Hz mud swell and 2-12kHz brilliance overshoot so every
    #    song sits in ONE unified, backing-matched tonal balance regardless of raw vocal brightness.
    if inst_pocket_cf is not None and "persistent_q" in pmap:
        match_plan = solve_post_comp_match_eq(x, inst_pocket_cf, sr, f0_median_hz=f0_median_hz)
        match_bands = match_plan.to_persistent_q_bands()
        if len(match_bands) >= 2:
            pq2_cfg = ceq.validate(
                {
                    "format": ceq.FORMAT,
                    "voice": "v10_post_comp_match",
                    "plugin": ceq.PLUGIN,
                    "source": {"kind": "v10_post_comp_match"},
                    "global": {"output_gain": 0.0},
                    "bands": match_bands,
                }
            )
            pq2_plug, pq2_rec = v8_chain.load_stage_plugin(pmap["persistent_q"])
            ceq.write_to_plugin(pq2_plug, pq2_cfg)
            y_m = v8_chain.run_plugin(pq2_plug, x, sr)
            _, m_makeup = _unity_match_k_lufs(x, y_m, sr, max_db=6.0)
            if abs(m_makeup) >= 0.1:
                pq2_cfg_mk = ceq.validate(
                    {
                        "format": ceq.FORMAT,
                        "voice": "v10_post_comp_match",
                        "plugin": ceq.PLUGIN,
                        "source": {"kind": "v10_post_comp_match"},
                        "global": {"output_gain": float(m_makeup)},
                        "bands": match_bands,
                    }
                )
                ceq.write_to_plugin(pq2_plug, pq2_cfg_mk)
                y_m = v8_chain.run_plugin(pq2_plug, x, sr)
            pq2_rec["measured"] = {"eq_makeup_db": m_makeup, "bands": match_bands}
            log.add({"stage": "v10_lead_post_comp_match_eq", **pq2_rec})
            if collector is not None:
                collector.capture_plugin(CH_LEAD, "tone_match_eq", "persistent_q", pq2_plug, meta=pq2_rec["measured"])
            x = y_m
            stats["post_comp_match_eq"] = match_plan.to_dict()

    return v8_chain.fit_len(x, n).astype(np.float32), stats


def run_v10_space_and_vocal_bus(
    lead_dry_mono: np.ndarray,
    inst_pocket_cf: np.ndarray,
    space_plan: ContinuousSpacePlan,
    sr: int,
    cfg: V10ChainConfig,
    log: v8_chain.StageLog,
    collector: PresetCollector | None = None,
    *,
    harmony_bus_cf: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Stage 3: Continuous 3-layer spatial bus + closed-loop `iacc_gap_mid` seating + Vocal Bus glue."""
    pmap = get_plugin_map()
    lead = np.asarray(lead_dry_mono, dtype=np.float32)
    n = len(lead)
    inst_st = inst_pocket_cf[:, :n]
    harm_in = harmony_bus_cf[:, :n].astype(np.float32) if harmony_bus_cf is not None else None

    # 0. Pre-Send / Post-Insert Dual-Timescale Vocal-Band-Aware Macro Rider & Break Guard
    #    (EXACT 1:1 with Studio One Vocal Lead & Harmony Bus volume automation; post-fader FX sends ride!)
    #    Combines wideband K-LUFS with 250-8000 Hz vocal-band backing loudness so heavy <150 Hz
    #    sub-bass in low-passed verses never tricks the rider into keeping verse vocals at chorus volume.
    kv_r = k_weight_filter(np.stack([lead, lead], axis=0), sr)
    ki_r = k_weight_filter(inst_st, sr)
    inst_mono_r = _to_mono(inst_st)
    lv5 = windowed_k_lufs(kv_r, sr, 0.50, 0.20)
    li5_wide = windowed_k_lufs(ki_r, sr, 0.50, 0.20)
    li5_mid = _windowed_band_db(inst_mono_r, sr, 250.0, 8000.0, 0.50, 0.20)
    m5 = min(len(lv5), len(li5_wide), len(li5_mid))
    v5_above = lv5[:m5] > -42.0
    v5_floor = max(-38.0, float(np.percentile(lv5[:m5][v5_above], 75)) - 14.0) if np.any(v5_above) else -38.0
    act5 = (lv5[:m5] > v5_floor) & (li5_wide[:m5] > -56.0)
    rider_pts: list[list[float]] = []
    if np.count_nonzero(act5) >= 6:
        # Align 250-8kHz backing loudness to wideband on the dense upper half (chorus/full band)
        hi5 = float(np.percentile(li5_mid[:m5][act5], 55))
        dense5 = act5 & (li5_mid[:m5] >= hi5)
        ref5 = dense5 if np.count_nonzero(dense5) >= 4 else act5
        off5 = float(np.median(li5_wide[:m5][ref5] - li5_mid[:m5][ref5]))
        li5_eff = 0.30 * li5_wide[:m5] + 0.70 * np.minimum(li5_wide[:m5], li5_mid[:m5] + off5)

        med_diff = float(np.median(lv5[:m5][ref5] - li5_eff[ref5]))
        med_diff_wide = float(np.median(lv5[:m5][ref5] - li5_wide[:m5][ref5]))
        desired_sync = np.zeros(m5, dtype=np.float64)
        for i in range(m5):
            if act5[i]:
                err = med_diff - float(lv5[i] - li5_eff[i])
                desired_sync[i] = float(np.clip(0.72 * err, -cfg.macro_sync_max_cut_db, cfg.macro_sync_max_db))
            elif i > 0:
                desired_sync[i] = desired_sync[i - 1] * 0.85
        ks = min(m5, 7)
        if ks >= 3:
            kern = np.hanning(ks + 2)[1:-1]
            kern /= np.sum(kern)
            desired_sync = np.convolve(desired_sync, kern, mode="same")
        t_5 = np.arange(m5, dtype=np.float64) * 0.20 + 0.25

        lv_b = windowed_k_lufs(kv_r, sr, 0.35, 0.10)
        li_b_wide = windowed_k_lufs(ki_r, sr, 0.35, 0.10)
        li_b_mid = _windowed_band_db(inst_mono_r, sr, 250.0, 8000.0, 0.35, 0.10)
        mb = min(len(lv_b), len(li_b_wide), len(li_b_mid))
        t_b = np.arange(mb, dtype=np.float64) * 0.10 + 0.175
        macro_on_b = np.interp(t_b, t_5, desired_sync)
        act_ib = li_b_wide[:mb] > -50.0
        if np.any(act_ib):
            hi_b = float(np.percentile(li_b_mid[:mb][act_ib], 55))
            dense_b = act_ib & (li_b_mid[:mb] >= hi_b)
            ref_b = dense_b if np.count_nonzero(dense_b) >= 6 else act_ib
            off_b = float(np.median(li_b_wide[:mb][ref_b] - li_b_mid[:mb][ref_b]))
            li_b_eff = 0.30 * li_b_wide[:mb] + 0.70 * np.minimum(li_b_wide[:mb], li_b_mid[:mb] + off_b)
            inst_med_b = float(np.median(li_b_eff[ref_b]))
            inst_med_wide = float(np.median(li_b_wide[:mb][ref_b]))
        else:
            li_b_eff = li_b_wide[:mb]
            inst_med_b = -20.0
            inst_med_wide = -20.0
        break_cut = np.zeros(mb, dtype=np.float64)
        for i in range(mb):
            if li_b_wide[i] <= -58.0:
                continue
            in_break = (li_b_eff[i] < (inst_med_b - 3.5)) or (li_b_wide[i] < (inst_med_wide - 4.5))
            if not in_break:
                continue
            if lv_b[i] > v5_floor:
                excess_eff = float(lv_b[i] + macro_on_b[i] - li_b_eff[i]) - (med_diff + 2.2)
                excess_wide = float(lv_b[i] + macro_on_b[i] - li_b_wide[i]) - (med_diff_wide + 2.2)
                excess = max(excess_eff, excess_wide)
                if excess > 0.0:
                    break_cut[i] = -min(9.0, 0.85 * excess)
            else:
                # Pre-position fader during silent gaps inside a backing break so the first syllable never spikes.
                drop_db = max(inst_med_b - 3.5 - float(li_b_eff[i]), inst_med_wide - 4.5 - float(li_b_wide[i]))
                break_cut[i] = -min(8.5, 0.70 * max(0.0, drop_db))
        kb = min(mb, 3)
        if kb >= 3:
            kern_b = np.hanning(kb + 2)[1:-1]
            kern_b /= np.sum(kern_b)
            break_cut = np.convolve(break_cut, kern_b, mode="same")

        total_rider_b = np.clip(macro_on_b + break_cut, -10.5, cfg.macro_sync_max_db)
        # Simplify BEFORE applying so Python and Studio One play the EXACT same piecewise-linear curve!
        simp = v9_auto.simplify_automation_points(t_b, total_rider_b, tol_db=0.22, min_dt_s=0.25, max_points=260)
        t_simp = np.array([p[0] for p in simp], dtype=np.float64)
        db_simp = np.array([p[1] for p in simp], dtype=np.float64)
        rider_gain = (10.0 ** (np.interp(np.arange(n, dtype=np.float64) / float(sr), t_simp, db_simp) / 20.0)).astype(np.float32)
        lead = (lead * rider_gain).astype(np.float32)
        if harm_in is not None:
            harm_in = (harm_in * rider_gain[None, :]).astype(np.float32)
        rider_pts = [[round(float(t_s), 3), round(float(db_v), 3)] for t_s, db_v in simp]

    lead_st = np.stack([lead, lead], axis=0)

    _, a_fm, _, _ = compute_voiced_frame_mask(lead.astype(np.float64), sr, frame_ms=50.0)
    w50 = max(1, round(0.05 * sr))
    a_smask = np.repeat(a_fm, w50)
    if len(a_smask) < n:
        a_smask = np.concatenate([a_smask, np.zeros(n - len(a_smask), dtype=bool)])
    a_smask = a_smask[:n]

    sends: dict[str, np.ndarray] = {}
    send_meta: dict[str, Any] = {}

    # 1. Layer 2a: Stereo Early Room (PhoenixVerb + exact Persistent Q post-EQ -> 1:1 S1 parity)
    er_plug, er_rec = v8_chain.load_stage_plugin(pmap["phoenix_verb"])
    before_er = v8_chain._snapshot(er_plug)
    set_vst3_param_strict(er_plug, "bypass", False)
    configure_early_room_phoenix(
        er_plug, size_m=space_plan.er_size_m, rvb_time=space_plan.er_time_s, predelay_ms=space_plan.er_predelay_ms,
    )
    er_raw = v8_chain.run_plugin(er_plug, lead_st, sr)
    er_pq_cfg = _build_fx_filter_eq_cfg(
        hpf_hz=space_plan.er_hpf_hz, lpf_hz=space_plan.er_lpf_hz, mid_cut_db=-3.5,
        note="v10 Closed-Loop Stereo ER EQ",
    )
    er_pq_plug, _ = v8_chain.load_stage_plugin(pmap["persistent_q"])
    ceq.write_to_plugin(er_pq_plug, er_pq_cfg)
    er_raw = v8_chain.run_plugin(er_pq_plug, er_raw, sr).astype(np.float32)

    lead_rms = math.sqrt(float(np.mean(lead[a_smask].astype(np.float64) ** 2)) + EPS) if np.any(a_smask) else 0.1
    er_rms = math.sqrt(float(np.mean(er_raw[:, a_smask].astype(np.float64) ** 2)) + EPS) if np.any(a_smask) else 0.01
    er_unit = (er_raw * (lead_rms / max(er_rms, 1e-6))).astype(np.float32)

    # 2. Layer 2b: Optional Subtle Zero-Mid Doubler on Ultra-Wide Backing (iacc_inst_mid < 0.25)
    dbl_unit: np.ndarray | None = None
    d_rms = 0.01
    d_plug = None
    d_pq_plug = None
    d_rec: dict[str, Any] = {}
    if space_plan.use_subtle_doubler and "vocal_doubler" in pmap:
        d_plug, d_rec = v8_chain.load_stage_plugin(pmap["vocal_doubler"])
        before_d = v8_chain._snapshot(d_plug)
        set_vst3_param_strict(d_plug, "bypass", False)
        set_vst3_param_strict(d_plug, "effect_only", True)
        set_vst3_param_strict(d_plug, "amount", 100.0)
        set_vst3_param_strict(d_plug, "separation", 100.0)
        d_raw = v8_chain.run_plugin(d_plug, lead_st, sr)
        d_lpf_hz = min(4200.0, space_plan.er_lpf_hz)
        d_pq_cfg = _build_fx_filter_eq_cfg(
            hpf_hz=280.0, lpf_hz=d_lpf_hz, mid_cut_db=-18.0,
            note="v10 Ultra-Wide Zero-Mid ER Doubler EQ",
        )
        d_pq_plug, _ = v8_chain.load_stage_plugin(pmap["persistent_q"])
        ceq.write_to_plugin(d_pq_plug, d_pq_cfg)
        d_raw = v8_chain.run_plugin(d_pq_plug, d_raw, sr).astype(np.float32)
        d_rms = math.sqrt(float(np.mean(d_raw[:, a_smask].astype(np.float64) ** 2)) + EPS) if np.any(a_smask) else 0.01
        dbl_unit = (d_raw * (lead_rms / max(d_rms, 1e-6))).astype(np.float32)
        d_rec["params"] = v8_chain._changed(before_d, d_plug)

    # 3. Layer 3a: Late Plate (Exponential R2 + exact Persistent Q post-EQ -> 1:1 S1 parity)
    pl_plug, pl_rec = v8_chain.load_stage_plugin(pmap["exponential_r2"])
    before_pl = v8_chain._snapshot(pl_plug)
    set_vst3_param_strict(pl_plug, "bypass", False)
    configure_clean_plate_r2(
        pl_plug, rvb_time=space_plan.plate_time_s, predelay_ms=space_plan.plate_predelay_ms, lpf_hz=space_plan.plate_lpf_hz,
    )
    pl_raw = v8_chain.run_plugin(pl_plug, lead_st, sr)
    pl_pq_cfg = _build_fx_filter_eq_cfg(
        hpf_hz=space_plan.plate_hpf_hz, lpf_hz=space_plan.plate_lpf_hz, mid_cut_db=-2.5,
        note="v10 Brightness-matched Plate EQ",
    )
    pl_pq_plug, _ = v8_chain.load_stage_plugin(pmap["persistent_q"])
    ceq.write_to_plugin(pl_pq_plug, pl_pq_cfg)
    pl_raw = v8_chain.run_plugin(pl_pq_plug, pl_raw, sr).astype(np.float32)
    pl_rms = math.sqrt(float(np.mean(pl_raw[:, a_smask].astype(np.float64) ** 2)) + EPS) if np.any(a_smask) else 0.01
    pl_base_g = (lead_rms / max(pl_rms, 1e-6)) * (10.0 ** (space_plan.plate_send_db / 20.0))
    plate_wet = (pl_raw * pl_base_g).astype(np.float32)
    sends["plate"] = plate_wet
    pl_rec["params"] = v8_chain._changed(before_pl, pl_plug)
    pl_rec["post"] = {
        "hpf_hz": space_plan.plate_hpf_hz,
        "lpf_hz": space_plan.plate_lpf_hz,
        "target_wet_db": space_plan.plate_send_db,
        "fx_fader_db": round(float(20.0 * np.log10(max(pl_base_g, 1e-6))), 2),
    }
    log.add({"stage": "v10_send_plate", **pl_rec})
    if collector is not None:
        collector.capture_plugin(CH_FX_PLATE, "main_reverb", "exponential_r2", pl_plug, meta=pl_rec["post"])
        collector.capture_plugin(
            CH_FX_PLATE, "plate_post_eq", "persistent_q", pl_pq_plug,
            meta={"hpf_hz": space_plan.plate_hpf_hz, "lpf_hz": space_plan.plate_lpf_hz, "mid_cut_db": -2.5},
        )
    send_meta["plate"] = pl_rec["post"]

    # 4. Layer 3b: Tempo-Synced Spot Delay (kHs Dual Delay native duck=25 + exact Persistent Q -> 1:1 S1 parity)
    dl_plug, dl_rec = v8_chain.load_stage_plugin(pmap["khs_dual_delay"])
    before_dl = v8_chain._snapshot(dl_plug)
    set_vst3_param_strict(dl_plug, "bypass", False)
    configure_khs_dual_delay_spot(
        dl_plug, delay_ms=space_plan.delay_ms, feedback=space_plan.delay_feedback_pct, spread=75.0, duck=25.0, mix_pct=100.0,
    )
    dl_raw = v8_chain.run_plugin(dl_plug, lead_st, sr)
    dl_pq_cfg = _build_fx_filter_eq_cfg(
        hpf_hz=space_plan.delay_hpf_hz, lpf_hz=space_plan.delay_lpf_hz,
        note="v10 Tempo Spot Delay Bandpass",
    )
    dl_pq_plug, _ = v8_chain.load_stage_plugin(pmap["persistent_q"])
    ceq.write_to_plugin(dl_pq_plug, dl_pq_cfg)
    dl_raw = v8_chain.run_plugin(dl_pq_plug, dl_raw, sr).astype(np.float32)
    dl_rms = math.sqrt(float(np.mean(dl_raw[:, a_smask].astype(np.float64) ** 2)) + EPS) if np.any(a_smask) else 0.01
    dl_base_g = (lead_rms / max(dl_rms, 1e-6)) * (10.0 ** (space_plan.delay_send_db / 20.0))
    delay_wet = (dl_raw * dl_base_g).astype(np.float32)
    sends["delay"] = delay_wet
    dl_rec["params"] = v8_chain._changed(before_dl, dl_plug)
    dl_rec["post"] = {
        "delay_ms": space_plan.delay_ms,
        "hpf_hz": space_plan.delay_hpf_hz,
        "lpf_hz": space_plan.delay_lpf_hz,
        "target_wet_db": space_plan.delay_send_db,
        "fx_fader_db": round(float(20.0 * np.log10(max(dl_base_g, 1e-6))), 2),
    }
    log.add({"stage": "v10_send_delay", **dl_rec})
    if collector is not None:
        collector.capture_plugin(CH_FX_DELAY, "delay", "khs_dual_delay", dl_plug, meta=dl_rec["post"])
        collector.capture_plugin(
            CH_FX_DELAY, "delay_post_eq", "persistent_q", dl_pq_plug,
            meta={"hpf_hz": space_plan.delay_hpf_hz, "lpf_hz": space_plan.delay_lpf_hz},
        )
    send_meta["delay"] = dl_rec["post"]

    # 5. Closed-Loop Stereo ER Calibration -> pro-calibrated iacc_voc_mid in [0.78, 0.88]
    #    with strict wet caps (voc_side_mid <= -10.8 dB AND combined DRR >= +11.5 dB).
    base_sum = lead_st.astype(np.float64) + plate_wet.astype(np.float64) + delay_wet.astype(np.float64)
    if harm_in is not None:
        base_sum += harm_in.astype(np.float64)
    wet_fixed = plate_wet.astype(np.float64) + delay_wet.astype(np.float64)
    lead_pwr = float(np.mean(lead_st[:, a_smask].astype(np.float64) ** 2)) if np.any(a_smask) else float(np.mean(lead_st.astype(np.float64) ** 2))

    target_voc_iacc = float(np.clip(space_plan.iacc_inst_mid + space_plan.target_iacc_gap_mid, 0.78, 0.88))
    best_er_db = -19.5
    best_dbl_db = -23.0 if dbl_unit is not None else -60.0
    best_err = 999.0
    best_iacc = 1.0
    best_sm_db = -20.0
    best_drr_db = 15.0
    found_valid = False

    for er_db in np.linspace(-19.5, -12.0, 11):
        er_g = 10.0 ** (float(er_db) / 20.0)
        er_part = er_unit.astype(np.float64) * er_g
        cand = base_sum + er_part
        wet_cand = wet_fixed + er_part
        if dbl_unit is not None:
            d_db = float(np.clip(er_db - 4.5, -23.0, -17.5))
            d_part = dbl_unit.astype(np.float64) * (10.0 ** (d_db / 20.0))
            cand = cand + d_part
            wet_cand = wet_cand + d_part
        else:
            d_db = -60.0
        m_c = 0.5 * (cand[0, a_smask] + cand[1, a_smask]) if np.any(a_smask) else 0.5 * (cand[0] + cand[1])
        s_c = 0.5 * (cand[0, a_smask] - cand[1, a_smask]) if np.any(a_smask) else 0.5 * (cand[0] - cand[1])
        sm_db = 10.0 * math.log10((float(np.mean(s_c ** 2)) + EPS) / (float(np.mean(m_c ** 2)) + EPS))
        wet_pwr = float(np.mean(wet_cand[:, a_smask] ** 2)) if np.any(a_smask) else float(np.mean(wet_cand ** 2))
        drr_db = 10.0 * math.log10((lead_pwr + EPS) / (wet_pwr + EPS))
        if sm_db > -10.8 or drr_db < 11.5:
            continue
        ic = _band_iacc(cand, sr, 500.0, 2500.0, a_smask if np.any(a_smask) else None)
        err = abs(ic - target_voc_iacc)
        if err < best_err:
            best_err = err
            best_er_db = float(er_db)
            best_dbl_db = d_db
            best_iacc = ic
            best_sm_db = sm_db
            best_drr_db = drr_db
            found_valid = True

    if not found_valid:
        er_part = er_unit.astype(np.float64) * (10.0 ** (best_er_db / 20.0))
        cand = base_sum + er_part
        wet_cand = wet_fixed + er_part
        if dbl_unit is not None:
            d_part = dbl_unit.astype(np.float64) * (10.0 ** (best_dbl_db / 20.0))
            cand = cand + d_part
            wet_cand = wet_cand + d_part
        m_c = 0.5 * (cand[0, a_smask] + cand[1, a_smask]) if np.any(a_smask) else 0.5 * (cand[0] + cand[1])
        s_c = 0.5 * (cand[0, a_smask] - cand[1, a_smask]) if np.any(a_smask) else 0.5 * (cand[0] - cand[1])
        best_sm_db = 10.0 * math.log10((float(np.mean(s_c ** 2)) + EPS) / (float(np.mean(m_c ** 2)) + EPS))
        wet_pwr = float(np.mean(wet_cand[:, a_smask] ** 2)) if np.any(a_smask) else float(np.mean(wet_cand ** 2))
        best_drr_db = 10.0 * math.log10((lead_pwr + EPS) / (wet_pwr + EPS))
        best_iacc = _band_iacc(cand, sr, 500.0, 2500.0, a_smask if np.any(a_smask) else None)

    er_final_g = (lead_rms / max(er_rms, 1e-6)) * (10.0 ** (best_er_db / 20.0))
    er_wet = (er_unit * (10.0 ** (best_er_db / 20.0))).astype(np.float32)
    sends["room"] = er_wet
    er_rec["params"] = v8_chain._changed(before_er, er_plug)
    er_rec["post"] = {
        "hpf_hz": space_plan.er_hpf_hz,
        "lpf_hz": space_plan.er_lpf_hz,
        "mid_cut_db": -3.5,
        "calibrated_er_db": round(best_er_db, 2),
        "target_voc_iacc": round(target_voc_iacc, 3),
        "landed_voc_iacc": round(best_iacc, 4),
        "landed_iacc_gap": round(best_iacc - space_plan.iacc_inst_mid, 4),
        "landed_voc_sm_db": round(best_sm_db, 2),
        "landed_drr_db": round(best_drr_db, 2),
        "fx_fader_db": round(float(20.0 * np.log10(max(er_final_g, 1e-6))), 2),
    }
    log.add({"stage": "v10_send_er_room", **er_rec})
    if collector is not None:
        collector.capture_plugin(CH_FX_ROOM, "room_reverb", "phoenix_verb", er_plug, meta=er_rec["post"])
        collector.capture_plugin(
            CH_FX_ROOM, "room_post_eq", "persistent_q", er_pq_plug,
            meta={"hpf_hz": space_plan.er_hpf_hz, "lpf_hz": space_plan.er_lpf_hz, "mid_cut_db": -3.5},
        )
    send_meta["room"] = er_rec["post"]

    vb_raw = base_sum + er_wet.astype(np.float64)
    if dbl_unit is not None and d_plug is not None and d_pq_plug is not None and best_dbl_db > -50.0:
        dbl_wet = (dbl_unit * (10.0 ** (best_dbl_db / 20.0))).astype(np.float32)
        sends["doubler"] = dbl_wet
        vb_raw += dbl_wet.astype(np.float64)
        dbl_final_g = (lead_rms / max(d_rms, 1e-6)) * (10.0 ** (best_dbl_db / 20.0))
        d_rec["post"] = {
            "calibrated_doubler_db": round(best_dbl_db, 2),
            "fx_fader_db": round(float(20.0 * np.log10(max(dbl_final_g, 1e-6))), 2),
        }
        log.add({"stage": "v10_send_doubler", **d_rec})
        if collector is not None:
            collector.capture_plugin(CH_FX_DOUBLER, "doubler", "vocal_doubler", d_plug, meta=d_rec["post"])
            collector.capture_plugin(
                CH_FX_DOUBLER, "doubler_post_eq", "persistent_q", d_pq_plug,
                meta={"hpf_hz": 280.0, "lpf_hz": min(4200.0, space_plan.er_lpf_hz), "mid_cut_db": -18.0},
            )
        send_meta["doubler"] = d_rec["post"]

    vb_cf = vb_raw.astype(np.float32)

    # 6. Vocal Bus Glue (Waves RComp stereo 1.5ms Electro/Warm 3:1 pins Lead+FX+Harmonies
    #    onto one rock-solid, dense front plane; vca fallback in fast_comp)
    vg_key = "vca_compressor" if cfg.fast_comp else ("waves_rcomp" if "waves_rcomp" in pmap else "vca_compressor")
    vg_plug, vg_rec = v8_chain.load_stage_plugin(pmap[vg_key])
    before_vg = v8_chain._snapshot(vg_plug)
    vb_ex = _extract_active_calib_excerpt(vb_cf, sr, target_s=cfg.calib_excerpt_s)
    vb_mask_ex = v8_dsp.active_mask(vb_ex, sr)
    if vg_key == "waves_rcomp":
        for key, val in (
            ("bypass", False),
            ("mix", 100.0),
            ("ratio", 3.0),
            ("attack", 1.5),
            ("release", 55.0),
            ("electro_opto", "Electro "),
            ("warm_smooth", "Warm "),
            ("gain", 0.0),
            ("threshold", v8_chain.RCOMP_NEUTRAL_THR_DB),
        ):
            set_vst3_param_strict(vg_plug, key, val)
        neutral_vg_ex = v8_chain.run_plugin(vg_plug, vb_ex, sr)
        act_vg, _ = v8_dsp.p56_threshold_db(vb_ex, sr)
        lo_vg = float(np.clip(act_vg - 20.0, *v8_chain.RCOMP_THR_RANGE_DB))
        hi_vg = float(v8_chain.RCOMP_THR_RANGE_DB[1])

        def _vg_rc(thr: float) -> np.ndarray:
            set_vst3_param_strict(vg_plug, "threshold", float(thr))
            return v8_chain.run_plugin(vg_plug, vb_ex, sr)

        cal_vg = v8_dsp.calibrate(
            _vg_rc,
            lambda y_: v8_chain._static_gain_comp_gr(vb_ex, y_, neutral_vg_ex, vb_mask_ex, sr),
            float(cfg.vocal_bus_glue_gr_db),
            lo_vg,
            hi_vg,
            iters=5,
            tol=0.15,
        )
        set_vst3_param_strict(vg_plug, "threshold", float(cal_vg.value))
        _, vg_mk_raw = _unity_match_k_lufs(vb_ex, cal_vg.audio, sr, max_db=8.0)
        vg_mk = round(float(np.clip(vg_mk_raw, 0.0, 8.0)), 2) if cal_vg.measured > 0.05 else 0.0
        set_vst3_param_strict(vg_plug, "gain", vg_mk)
        vb_glued = v8_chain.run_plugin(vg_plug, vb_cf, sr)
        vg_rec["params"] = {
            key: str(getattr(vg_plug, key))
            for key in ("threshold", "ratio", "attack", "release", "gain", "mix")
        }
    else:
        configure_softube_vca(
            vg_plug, threshold_db=10.0, ratio=2.5, attack_norm=0.25, release_norm=0.45,
            sc_hpf_hz=90.0, output_db=0.0, dry_wet=100.0, output_drive=0.0,
        )
        neutral_vg_ex = v8_chain.run_plugin(vg_plug, vb_ex, sr)

        def _vg(thr: float) -> np.ndarray:
            set_vst3_param_strict(vg_plug, "compression_db", float(thr))
            return v8_chain.run_plugin(vg_plug, vb_ex, sr)

        cal_vg = v8_dsp.calibrate(_vg, lambda y_: v8_dsp.gr_db(neutral_vg_ex, y_, vb_mask_ex, sr), cfg.vocal_bus_glue_gr_db, 10.0, -40.0, iters=6)
        set_vst3_param_strict(vg_plug, "compression_db", float(cal_vg.value))
        _, vg_mk = _unity_match_k_lufs(vb_ex, cal_vg.audio, sr, max_db=8.0)
        set_vst3_param_strict(vg_plug, "output_db", float(np.clip(vg_mk, -12.0, 12.0)))
        vb_glued = v8_chain.run_plugin(vg_plug, vb_cf, sr)
        vg_rec["params"] = v8_chain._changed(before_vg, vg_plug)
    vg_rec["measured"] = {"plugin": vg_key, "gr_db": round(cal_vg.measured, 3), "unity_makeup_db": vg_mk, "calib_excerpt_s": round(vb_ex.shape[-1] / sr, 1)}
    log.add({"stage": "v10_vocal_bus_glue", **vg_rec})
    if collector is not None:
        collector.capture_plugin(CH_VOCAL_BUS, "vocal_bus_glue", vg_key, vg_plug, meta=vg_rec["measured"])

    vb_synced = vb_glued

    # 7. Canonical K-LUFS V-I Placement + Unified Vocal-Band (250-8kHz) Cross-Song Seating
    #    Places vocal at canonical anchor, then checks vocal-competing 250-8kHz V-I and upper-band
    #    protrusion so sub-heavy tracks (where <150Hz inflates wideband backing LUFS) seat at the
    #    EXACT same perceived depth as mid-dense band/rock tracks.
    cur_vi = _canonical_vi_lu(vb_synced, inst_st, sr)
    bal_gain_db = float(np.clip(cfg.target_canonical_vi_lu - cur_vi, -16.0, 16.0))
    vb_placed = (vb_synced * (10.0 ** (bal_gain_db / 20.0))).astype(np.float32)

    from scipy import signal as _sp_sig_p

    _sos_mb_p = _sp_sig_p.butter(3, [250.0, min(8000.0, sr * 0.45)], btype="bandpass", fs=sr, output="sos")
    _v_mb_p = _sp_sig_p.sosfilt(_sos_mb_p, _to_mono(vb_placed).astype(np.float64))
    _i_mb_p = _sp_sig_p.sosfilt(_sos_mb_p, _to_mono(inst_st).astype(np.float64))
    if np.count_nonzero(a_smask) >= 1024:
        mid_band_vi_db = 10.0 * math.log10((float(np.mean(_v_mb_p[a_smask] ** 2)) + EPS) / (float(np.mean(_i_mb_p[a_smask] ** 2)) + EPS))
    else:
        mid_band_vi_db = 0.0
    mid_band_pull = 0.0
    if mid_band_vi_db > cfg.max_mid_band_vi_db:
        max_m_pull = max(0.0, (cur_vi + bal_gain_db) - (-3.35))
        mid_band_pull = min(1.4, 0.75 * (mid_band_vi_db - cfg.max_mid_band_vi_db), max_m_pull)
        if mid_band_pull > 0.08:
            bal_gain_db -= mid_band_pull
            vb_placed = (vb_synced * (10.0 ** (bal_gain_db / 20.0))).astype(np.float32)
            mid_band_vi_db -= mid_band_pull

    vb_abs, _ = _band_power_db(_to_mono(vb_placed), sr, a_smask)
    in_abs, _ = _band_power_db(_to_mono(inst_st), sr, a_smask)
    post_pres_snr = float(vb_abs["presence"] - in_abs["presence"])
    post_bril_snr = float(vb_abs["brilliance"] - in_abs["brilliance"])
    upper_protrusion_pull = 0.0
    if (post_pres_snr > 1.8 and post_bril_snr > -4.8) or (post_pres_snr > 2.6):
        excess_u = max(post_pres_snr - 1.8, post_bril_snr - (-4.8))
        max_u_pull = max(0.0, (cur_vi + bal_gain_db) - (-3.35))
        upper_protrusion_pull = min(1.2, 0.45 * excess_u, max_u_pull)
        if upper_protrusion_pull > 0.08:
            bal_gain_db -= upper_protrusion_pull
            vb_placed = (vb_synced * (10.0 ** (bal_gain_db / 20.0))).astype(np.float32)

    inst_sub_share = float(compute_inst_mid_high_brightness(inst_st, sr)["sub_share_db"])
    eff_max_cb = cfg.max_comp_band_vi_db + float(np.clip((inst_sub_share - (-8.0)) * 0.45, 0.0, 2.8))
    cb_vi = _competing_band_vi_db(vb_placed, inst_st, sr, a_smask)
    if cb_vi > eff_max_cb:
        max_safe_pull = max(0.0, (cur_vi + bal_gain_db) - (-3.35))
        pullback = min(cb_vi - eff_max_cb, 1.2, max_safe_pull)
        if pullback > 0.05:
            bal_gain_db -= pullback
            vb_placed = (vb_synced * (10.0 ** (bal_gain_db / 20.0))).astype(np.float32)
            cb_vi = _competing_band_vi_db(vb_placed, inst_st, sr, a_smask)

    final_vi = _canonical_vi_lu(vb_placed, inst_st, sr)
    bus_stats = {
        "sends": send_meta,
        "vocal_bus_glue": vg_rec["measured"],
        "balance_gain_db": round(bal_gain_db, 3),
        "control_reported_vi_lu": round(final_vi, 3),
        "mid_band_vi_db": round(mid_band_vi_db, 2),
        "mid_band_pull_db": round(mid_band_pull, 2),
        "comp_band_vi_db": round(cb_vi, 2),
        "eff_max_comp_band_vi_db": round(eff_max_cb, 2),
        "upper_protrusion_pull_db": round(upper_protrusion_pull, 2),
        "macro_rider_points": rider_pts,
    }
    log.add({"stage": "v10_vocal_bus_balance", "plugin": None, **{k: v for k, v in bus_stats.items() if k != "macro_rider_points"}})
    return vb_placed, sends, bus_stats


def run_v10_master_bus(
    mix_cf: np.ndarray,
    sr: int,
    cfg: V10ChainConfig,
    log: v8_chain.StageLog,
    collector: PresetCollector | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Stage 4: Sparse 2-plugin Master Bus (`vca_compressor` light glue + `wave_breaker` limiter)."""
    pmap = get_plugin_map()
    lm = v8_dsp.integrated_lufs(mix_cf, sr)
    g_in = MIX_WORK_LUFS - lm
    x = (mix_cf * (10.0 ** (g_in / 20.0))).astype(np.float32)
    log.add({"stage": "mix_work_gain", "plugin": None, "input_lufs": round(lm, 2), "gain_db": round(g_in, 3)})

    g_plug, g_rec = v8_chain.load_stage_plugin(pmap["vca_compressor"])
    before_g = v8_chain._snapshot(g_plug)
    configure_softube_vca(g_plug, threshold_db=10.0, dry_wet=100.0, **MASTER_GLUE_KW)
    x_ex_m = _extract_active_calib_excerpt(x, sr, target_s=cfg.calib_excerpt_s)
    mask_ex_m = v8_dsp.active_mask(x_ex_m, sr)
    neutral_m_ex = v8_chain.run_plugin(g_plug, x_ex_m, sr)

    def _mglue(thr: float) -> np.ndarray:
        set_vst3_param_strict(g_plug, "compression_db", float(thr))
        return v8_chain.run_plugin(g_plug, x_ex_m, sr)

    cal_g = v8_dsp.calibrate(_mglue, lambda y_: v8_dsp.gr_db(neutral_m_ex, y_, mask_ex_m, sr), cfg.master_glue_gr_db, 10.0, -30.0, iters=6)
    set_vst3_param_strict(g_plug, "compression_db", float(cal_g.value))
    set_vst3_param_strict(g_plug, "dry_wet_wet", float(cfg.master_glue_wet_pct))
    x = v8_chain.run_plugin(g_plug, x, sr)
    g_rec["params"] = v8_chain._changed(before_g, g_plug)
    g_rec["measured"] = {"wet_gr_db": round(cal_g.measured, 3), "wet_pct": cfg.master_glue_wet_pct, "calib_excerpt_s": round(x_ex_m.shape[-1] / sr, 1)}
    log.add({"stage": "v10_master_glue", **g_rec})
    if collector is not None:
        collector.capture_plugin(CH_MASTER, "master_glue", "vca_compressor", g_plug, meta=g_rec["measured"])

    lim_plug, lim_rec = v8_chain.load_stage_plugin(pmap["wave_breaker"])
    before_l = v8_chain._snapshot(lim_plug)
    set_vst3_param_strict(lim_plug, "bypass", False)
    set_vst3_param_strict(lim_plug, "threshold_db", MASTER_LIMITER_THRESHOLD_DB)
    lg = v8_dsp.integrated_lufs(x, sr)
    drive_db = float(np.clip(cfg.master_target_lufs - lg, -10.0, 20.0))
    tries: list[list[float]] = []
    out = x
    lufs_val = lg
    for _ in range(5):
        drive_db = float(np.clip(drive_db, -10.0, 20.0))
        set_vst3_param_strict(lim_plug, "drive_db", drive_db)
        out = v8_chain.run_plugin(lim_plug, x, sr)
        lufs_val = v8_dsp.integrated_lufs(out, sr)
        tries.append([round(drive_db, 3), round(lufs_val, 3)])
        if abs(lufs_val - cfg.master_target_lufs) <= 0.12:
            break
        drive_db += cfg.master_target_lufs - lufs_val
    tp = v8_dsp.true_peak_dbfs(out)
    sp = float(20.0 * np.log10(np.max(np.abs(out)) + 1e-12))
    lim_rec["params"] = v8_chain._changed(before_l, lim_plug)
    lim_rec["measured"] = {"pre_gain_tries": tries, "lufs": round(lufs_val, 3), "true_peak_dbfs": round(tp, 2), "sample_peak_dbfs": round(sp, 2)}
    log.add({"stage": "v10_master_limiter", **lim_rec})
    if collector is not None:
        collector.capture_plugin(CH_MASTER, "master_limiter", "wave_breaker", lim_plug, meta={"drive_db": round(tries[-1][0], 3)})

    return out, {
        "mix_work_gain_db": round(g_in, 3),
        "master_glue_gr_db": round(cal_g.measured, 3),
        "master_lufs": round(lufs_val, 3),
        "true_peak_dbfs": round(tp, 2),
        "sample_peak_dbfs": round(sp, 2),
        "pre_gain_db": tries[-1][0],
    }
