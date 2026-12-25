"""Real VST3 dynamic chain executor, output-dynamics calibrator, and multi-cue distance lock."""

from __future__ import annotations

import contextlib
import time
from typing import Any

import numpy as np
from scipy import signal

from mix_automation.config.plugin_registry import get_plugin_map
from mix_automation.dsp.vst3_adapter import (
    configure_clean_plate_r2,
    configure_early_room_phoenix,
    configure_rx10_spectral_deess,
    configure_slick_eq,
    configure_softube_saturation,
    configure_softube_vca,
    configure_soothe2_precision,
    configure_uad_la2a,
    set_vst3_param_strict,
)
from mix_automation.v8 import chain as v8_chain
from mix_automation.v8 import dsp as v8_dsp
from mix_automation.v9 import s1_automation as s1_auto
from mix_automation.v9.plugin_slots import (
    PresetCollector,
    is_mono_only_plugin,
    lead_mono_plugin_key,
)
from mix_automation.v11.analyzer import (
    VOCAL_LTASS_REF_DB,
    _frame_rms_db,
    _noise_floor_gate_db,
    _to_mono,
    _to_stereo_2xn,
    align_signal_lag,
    detect_vocal_onsets,
    measure_onset_ratios,
    measure_perceived_distance,
    shift_aligned,
)
from mix_automation.v11.models import (
    ChainPlan,
    DistanceCueWeights,
    PluginStageSpec,
    SongDiagnosis,
)
from mix_automation.v11_2 import constants as K2
from mix_automation.v11_2.harmony import (
    GROUP_WIDE,
    HarmonyLane,
    lane_fader_db,
    lane_group,
    lane_hpf_hz,
    mono_sum_loss_db,
    solve_level_for_loss,
    solve_mono_safe_width,
)
from mix_automation.v11_2.parallel import (
    ParallelMidSpec,
    parallel_mid_spec,
    solve_return_fader,
)
from mix_automation.v11_2.perceptual import audibility_loss_fn, hf_reduction_db, sibilance_frames
from mix_automation.v11_2.ride import (
    apply_ride,
    plan_backing_aware_ride,
    plan_local_syllable_ride,
    plan_syllable_ride,
    raw_track_lane_db,
    raw_track_trim_db,
    ride_automation_points,
)
from mix_automation.v11_2.space import distance_automation_db
from mix_automation.v11_2.twins import calibrate_duck_threshold, s1_compressor_twin

LEAD_WORK_LEVEL_DB = -18.0
INST_WORK_LUFS = -18.0
MASTER_TARGET_LUFS = -9.8

CH_LEAD = "Vocal_Lead"
CH_VOCAL_BUS = "Vocal_Bus"
CH_FX_ROOM = "FX_Room"
CH_FX_PLATE = "FX_Plate"
CH_FX_DELAY = "FX_Delay"
CH_MASTER = "Master"

# Empirically verified plugins that MUST be loaded fresh (never reused across calls):
# - phoenix_verb rejects 2nd rvb_time write
# - vocal_doubler drifts +2.2 dB on 2nd call
# - persistent_q global states can linger between distinct pre/post EQ instances (PluginPool.fast_pq_reuse puts one
#   instance back to its factory state instead of loading it again)
_NO_CACHE_KEYS = frozenset({"phoenix_verb", "vocal_doubler", "persistent_q"})


_PQ_FLUSH_S = 0.5


class PluginPool:
    """Safe session-level VST3 cache to eliminate redundant 25s WaveShell reloads across A/B slices."""

    def __init__(self, *, enabled: bool = True, fast_pq_reuse: bool = True) -> None:
        self.enabled = enabled
        self.fast_pq_reuse = fast_pq_reuse
        self._cache: dict[str, tuple[Any, dict[str, Any]]] = {}
        self._pq: tuple[Any, dict[str, Any], bytes] | None = None
        self._roles: dict[tuple[str, str], tuple[Any, dict[str, Any]]] = {}

    def _acquire_pq(self, pmap: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        """One Persistent Q for the whole session: its factory state is written back and the parameter smoothing runs
        out on silence, which takes 0.02 s where a fresh load takes 4-8 s (nulls at -160 dB, render_time.py)."""
        if self._pq is not None:
            plug, rec0, factory = self._pq
            with contextlib.suppress(Exception):
                plug.raw_state = factory
                plug(np.zeros((2, int(K2.SONG_RATE_HZ * _PQ_FLUSH_S)), dtype=np.float32), K2.SONG_RATE_HZ, reset=True)
                return plug, dict(rec0)
            self._pq = None  # the state was refused: fall through to a fresh instance
        plug, rec0 = v8_chain.load_stage_plugin(pmap["persistent_q"])
        with contextlib.suppress(Exception):
            self._pq = (plug, dict(rec0), bytes(plug.raw_state))
        return plug, dict(rec0)

    def acquire_role(self, plugin_key: str, role: str) -> tuple[Any, dict[str, Any]]:
        """An instance of its own for ``role``: it keeps its settings while the shared instance is used elsewhere."""
        slot = (plugin_key, role)
        if not self.enabled or slot not in self._roles:
            plug, rec0 = v8_chain.load_stage_plugin(get_plugin_map()[plugin_key])
            self._roles[slot] = (plug, dict(rec0))
        plug, rec0 = self._roles[slot]
        with contextlib.suppress(Exception):
            plug.reset()
        return plug, dict(rec0)

    def acquire(self, plugin_key: str) -> tuple[Any, dict[str, Any]]:
        pmap = get_plugin_map()
        if plugin_key not in pmap:
            raise KeyError(f"Unknown plugin key: {plugin_key!r}")
        if self.enabled and self.fast_pq_reuse and plugin_key == "persistent_q":
            return self._acquire_pq(pmap)
        if self.enabled and plugin_key not in _NO_CACHE_KEYS and plugin_key in self._cache:
            plug, rec0 = self._cache[plugin_key]
            with contextlib.suppress(Exception):
                plug.reset()
            return plug, dict(rec0)
        plug, rec0 = v8_chain.load_stage_plugin(pmap[plugin_key])
        if self.enabled and plugin_key not in _NO_CACHE_KEYS:
            self._cache[plugin_key] = (plug, dict(rec0))
        return plug, dict(rec0)


def _run_plug(plug: Any, x: np.ndarray, sr: int, *, mono_only: bool = False) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if mono_only:
        m = arr if arr.ndim == 1 else np.mean(arr, axis=0)
        out = plug(m[None, :].astype(np.float32), sr, reset=True)
        return np.asarray(out[0], dtype=np.float32)
    return v8_chain.run_plugin(plug, arr, sr)


def _active_mask_samples(mono: np.ndarray, sr: int) -> np.ndarray:
    rms100 = _frame_rms_db(mono, sr, win_ms=100.0, hop_ms=25.0)
    thr = _noise_floor_gate_db(rms100, rel_drop_db=20.0, floor_margin_db=6.0)
    act_f = rms100 > thr
    hop = max(8, round(sr * 0.025))
    sm = np.repeat(act_f, hop)[: mono.size]
    if sm.size < mono.size:
        sm = np.pad(sm, (0, mono.size - sm.size), mode="edge")
    if int(np.count_nonzero(sm)) < sr // 8:
        return np.ones(mono.size, dtype=bool)
    return sm


def _calib_slice_ranges(mono: np.ndarray, sr: int, max_s: float) -> list[tuple[int, int]] | None:
    """Sample ranges of the calibration slice (None = use the whole signal)."""
    max_n = round(sr * max_s)
    if mono.size <= max_n:
        return None
    # Pick 3 high-activity windows (max_s / 3 each) from early/mid/late song so calibration sees verse + chorus
    chunk = max_n // 3
    seg_len = mono.size // 3
    ranges: list[tuple[int, int]] = []
    win = max(16, round(sr * 0.25))
    for i in range(3):
        lo = i * seg_len
        hi = min(mono.size, (i + 1) * seg_len)
        sub = mono[lo:hi]
        if sub.size <= chunk:
            ranges.append((lo, hi))
            continue
        sq = sub.astype(np.float64) ** 2
        csum = np.concatenate([[0.0], np.cumsum(sq)])
        # Stride by 0.25s to find the most energetic chunk inside this third
        starts = np.arange(0, sub.size - chunk + 1, win)
        energies = csum[starts + chunk] - csum[starts]
        best = int(starts[int(np.argmax(energies))])
        ranges.append((lo + best, lo + best + chunk))
    return ranges


def _extract_calib_slice(mono: np.ndarray, sr: int, max_s: float = 24.0) -> np.ndarray:
    """Extract a fast contiguous/concatenated active calibration buffer (<= 24s) for speed."""
    ranges = _calib_slice_ranges(mono, sr, max_s)
    if ranges is None:
        return mono.astype(np.float32)
    return np.concatenate([mono[lo:hi] for lo, hi in ranges]).astype(np.float32)


def _extract_calib_slice_pair(
    x: np.ndarray,
    ref: np.ndarray,
    sr: int,
    max_s: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Cut the SAME sample ranges (chosen on ``x`` activity) from ``x`` and ``ref``."""
    xm = _to_mono(x)
    rm = _to_mono(ref)
    n = min(xm.size, rm.size)
    xm, rm = xm[:n], rm[:n]
    ranges = _calib_slice_ranges(xm, sr, max_s)
    if ranges is None:
        return xm.astype(np.float32), rm.astype(np.float32)
    return (
        np.concatenate([xm[lo:hi] for lo, hi in ranges]).astype(np.float32),
        np.concatenate([rm[lo:hi] for lo, hi in ranges]).astype(np.float32),
    )


def _measure_micro_dyn_db(mono: np.ndarray, sr: int) -> float:
    """Measure sung-syllable 100ms P90-P10 dynamic spread (excluding quiet breath tails & room noise)."""
    rms100 = _frame_rms_db(mono.astype(np.float64), sr, win_ms=100.0, hop_ms=25.0)
    thr = _noise_floor_gate_db(rms100, rel_drop_db=14.0, floor_margin_db=6.0)
    act = rms100[rms100 > thr]
    if act.size < 4:
        act = rms100
    return float(np.percentile(act, 90) - np.percentile(act, 10))


def _measure_active_lufs_mono(mono: np.ndarray, sr: int) -> float:
    x2 = np.stack([mono.astype(np.float64), mono.astype(np.float64)], axis=0)
    sm = _active_mask_samples(mono.astype(np.float64), sr)
    kx = v8_dsp.k_weight(x2, sr)
    return float(v8_dsp.lufs_ungated(float(np.sum(np.mean(kx[:, sm] ** 2, axis=1)))))


def _measure_active_lufs_stereo(st_2xn: np.ndarray, sr: int) -> float:
    st = _to_stereo_2xn(st_2xn)
    kx = v8_dsp.k_weight(st, sr)
    return float(v8_dsp.lufs_ungated(float(np.sum(np.mean(kx**2, axis=1)))))


def _level_mono_to_work(mono: np.ndarray, sr: int, target_db: float = LEAD_WORK_LEVEL_DB) -> tuple[np.ndarray, float]:
    cur = _measure_active_lufs_mono(mono, sr)
    if not np.isfinite(cur) or cur < -70.0:
        return mono.astype(np.float32), 0.0
    g_db = float(np.clip(target_db - cur, -24.0, 24.0))
    return (mono.astype(np.float64) * (10.0 ** (g_db / 20.0))).astype(np.float32), round(g_db, 2)


def _configure_persistent_q_bands(
    plug: Any,
    *,
    hpf_hz: float | None,
    bands: list[dict[str, float]],
    hpf_slope: float = 18.0,
    dynamic_bands: list[dict[str, Any]] | None = None,
) -> None:
    """Configure Persistent Q cleanly with ONLY the planned bands (no leftover defaults).

    ``dynamic_bands`` (resolved specs with ``threshold_db`` / ``dynamic_range_db``) go into the
    free slots after the static bands as gain-0 band-selective downward dynamic peaks.
    """
    set_vst3_param_strict(plug, "bypass", False)
    set_vst3_param_strict(plug, "mix", 100.0)
    for b_idx in range(1, 19):
        for suffix in ("enabled", "dynamic", "spectral"):
            k = f"band_{b_idx}_{suffix}"
            if k in plug.parameters:
                set_vst3_param_strict(plug, k, False)

    slot = 1
    if hpf_hz is not None and hpf_hz > 25.0:
        set_vst3_param_strict(plug, f"band_{slot}_enabled", True)
        set_vst3_param_strict(plug, f"band_{slot}_type", "Highpass")
        set_vst3_param_strict(plug, f"band_{slot}_frequency", float(np.clip(hpf_hz, 40.0, 200.0)))
        set_vst3_param_strict(plug, f"band_{slot}_slope", float(np.clip(hpf_slope, 6.0, 24.0)))
        slot += 1

    for b in bands:
        if slot > 16:
            break
        g = float(np.clip(b.get("gain_db", 0.0), -6.0, 4.5))
        if abs(g) < 0.2:
            continue
        fc = float(np.clip(b.get("freq_hz", 1000.0), 60.0, 16000.0))
        q = float(np.clip(b.get("q", 1.2), 0.5, 8.0))
        btype = "HighShelf" if b.get("band") == "air" else "Peaking"
        set_vst3_param_strict(plug, f"band_{slot}_enabled", True)
        set_vst3_param_strict(plug, f"band_{slot}_type", btype)
        set_vst3_param_strict(plug, f"band_{slot}_frequency", fc)
        set_vst3_param_strict(plug, f"band_{slot}_gain", g)
        set_vst3_param_strict(plug, f"band_{slot}_q", q)
        slot += 1

    for d in dynamic_bands or []:
        if slot > 16:
            break
        rng = float(np.clip(d.get("dynamic_range_db", d.get("max_range_db", 0.0)), 0.0, 30.0))
        if rng < 0.2:
            continue
        p = f"band_{slot}_"
        set_vst3_param_strict(plug, p + "enabled", True)
        set_vst3_param_strict(plug, p + "type", "Peaking")
        set_vst3_param_strict(plug, p + "frequency", float(np.clip(d.get("freq_hz", 1000.0), 60.0, 16000.0)))
        set_vst3_param_strict(plug, p + "gain", 0.0)
        set_vst3_param_strict(plug, p + "q", float(np.clip(d.get("q", 1.35), 0.5, 8.0)))
        set_vst3_param_strict(plug, p + "dynamic", True)
        set_vst3_param_strict(plug, p + "threshold", float(np.clip(d.get("threshold_db", -30.0), -80.0, 0.0)))
        set_vst3_param_strict(plug, p + "dynamic_range", rng)
        set_vst3_param_strict(plug, p + "ratio", float(np.clip(d.get("ratio", 2.5), 1.0, 10.0)))
        set_vst3_param_strict(plug, p + "knee", float(np.clip(d.get("knee_db", 6.0), 0.0, 12.0)))
        set_vst3_param_strict(plug, p + "attack", float(np.clip(d.get("attack_ms", 10.0), 0.1, 500.0)))
        set_vst3_param_strict(plug, p + "release", float(np.clip(d.get("release_ms", 100.0), 5.0, 2000.0)))
        slot += 1


def _band_frame_db(mono: np.ndarray, sr: int, lo_hz: float, hi_hz: float, win_ms: float = 20.0) -> np.ndarray:
    """20 ms (10 ms hop) frame RMS dB of a zero-phase 4th-order Butterworth band."""
    hi = min(float(hi_hz), 0.45 * sr)
    lo = max(20.0, min(float(lo_hz), 0.9 * hi))
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return _frame_rms_db(signal.sosfiltfilt(sos, mono.astype(np.float64)), sr, win_ms=win_ms, hop_ms=win_ms / 2.0)


def _mask_atten_db(ref_db: np.ndarray, out_db: np.ndarray, mask: np.ndarray) -> float:
    """Power-mean attenuation (dB, + = quieter) of ``out_db`` vs ``ref_db`` over ``mask`` frames."""
    m = min(ref_db.size, out_db.size, mask.size)
    sel = mask[:m]
    if int(np.count_nonzero(sel)) == 0:
        return 0.0
    p_ref = float(np.mean(10.0 ** (ref_db[:m][sel] / 10.0)))
    p_out = float(np.mean(10.0 ** (out_db[:m][sel] / 10.0)))
    return 10.0 * float(np.log10(max(p_ref, 1e-20) / max(p_out, 1e-20)))


def _mask_median_atten_db(ref_db: np.ndarray, out_db: np.ndarray, mask: np.ndarray) -> float:
    """Median per-frame attenuation (dB, + = quieter) of ``out_db`` vs ``ref_db`` over ``mask`` frames."""
    m = min(ref_db.size, out_db.size, mask.size)
    sel = mask[:m]
    if int(np.count_nonzero(sel)) == 0:
        return 0.0
    return float(np.median(ref_db[:m][sel] - out_db[:m][sel]))


def _calibrate_post_eq_dynamic_bands(
    plug: Any,
    x_full: np.ndarray,
    v_raw: np.ndarray,
    sr: int,
    static_bands: list[dict[str, Any]],
    dyn_specs: list[dict[str, Any]],
    *,
    fallback_lowmid_static: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Calibrate Persistent Q dynamic-band thresholds on a paired slice, then render the full take.

    Order: ``lowmid_boom`` first (boom frames vs quiet frames), then ``hf_onset`` against the
    static + resolved low-mid output (chain HF onset gain vs the raw vocal, vowel-frame guard).
    Never adopts a dynamic setting worse than doing nothing, and restores handed-over low-mid
    static cuts if the dynamic low-mid band is dropped at calibration time.
    """
    xm_len = min(_to_mono(x_full).size, _to_mono(v_raw).size)
    slice_ranges = _calib_slice_ranges(_to_mono(x_full)[:xm_len], sr, 20.0)
    cal_x, cal_raw = _extract_calib_slice_pair(x_full, v_raw, sr, max_s=20.0)
    on_t_cal = detect_vocal_onsets(cal_raw, sr)
    # Drop onsets within +/-200 ms of concatenation splices so splice steps never pollute onset ratios
    if slice_ranges is not None and len(slice_ranges) > 1 and on_t_cal.size > 0:
        splice_s: list[float] = []
        acc = 0
        for lo_r, hi_r in slice_ranges[:-1]:
            acc += hi_r - lo_r
            splice_s.append(acc / float(sr))
        keep = np.ones(on_t_cal.size, dtype=bool)
        for sp_t in splice_s:
            keep &= np.abs(on_t_cal - sp_t) >= 0.20
        on_t_cal = on_t_cal[keep]
    raw_onset = measure_onset_ratios(cal_raw, sr, on_t_cal)

    eff_static_bands: list[dict[str, Any]] = list(static_bands)

    def _render(dyn: list[dict[str, Any]], sig: np.ndarray, bands_use: list[dict[str, Any]] | None = None) -> np.ndarray:
        _configure_persistent_q_bands(
            plug,
            hpf_hz=None,
            bands=eff_static_bands if bands_use is None else bands_use,
            dynamic_bands=dyn,
        )
        return _to_mono(_run_plug(plug, sig, sr, mono_only=False)).astype(np.float64)

    y_static = _render([], cal_x)
    # Latency of the whole chain so far (comp / Soothe2 / this EQ) vs the raw vocal, measured once
    lag = align_signal_lag(cal_raw, y_static, sr)

    full_db = _frame_rms_db(y_static, sr, win_ms=20.0, hop_ms=10.0)
    active = full_db > _noise_floor_gate_db(full_db, rel_drop_db=24.0, floor_margin_db=6.0)
    if int(np.count_nonzero(active)) < 10:
        active = np.ones(full_db.size, dtype=bool)
    core_static = _band_frame_db(y_static, sr, 750.0, 2000.0)
    # Shared voiced vowel mask (active & non-sibilant) for core-protection guard
    sib_static = _band_frame_db(y_static, sr, 4500.0, 9000.0)
    body_static = _band_frame_db(y_static, sr, 110.0, 2000.0)
    mv_st = min(active.size, sib_static.size, body_static.size, core_static.size)
    vowel_static = active[:mv_st] & ((sib_static[:mv_st] - body_static[:mv_st]) <= -6.5)
    if int(np.count_nonzero(vowel_static)) < 5:
        vowel_static = active[:mv_st].copy()

    resolved_dyn: list[dict[str, Any]] = []
    dyn_log: list[dict[str, Any]] = []

    # --- 1. Priority 2: dynamic low-mid boom ---
    lowmid_dropped = False
    for spec in (s for s in dyn_specs if s.get("kind") == "lowmid_boom"):
        fc = float(spec["freq_hz"])
        q = float(spec.get("q", 1.35))
        b_lo = float(np.clip(fc / 2.0 ** (0.5 / q), 120.0, 900.0))
        b_hi = float(np.clip(fc * 2.0 ** (0.5 / q), 120.0, 900.0))
        rng = float(spec.get("max_range_db", 2.0))
        tgt_top = float(spec.get("target_top20_atten_db", 1.8))
        max_quiet = float(spec.get("max_bottom50_atten_db", 0.5))
        band_static = _band_frame_db(y_static, sr, b_lo, b_hi)
        m = min(band_static.size, core_static.size, active.size)
        act = active[:m]
        d_t = band_static[:m] - core_static[:m]
        boom_mask = act & (d_t >= float(np.percentile(d_t[act], 80)))
        quiet_mask = act & (d_t <= float(np.percentile(d_t[act], 50)))
        # Quiet phrase tails / soft singing: the actually quiet half of active frames (by full level),
        # so loud-but-not-boomy frames never dilute the protection measure.
        full_m = full_db[:m]
        quiet_tail_mask = act & (full_m <= float(np.percentile(full_m[act], 50)))
        if int(np.count_nonzero(quiet_tail_mask)) < 5:
            quiet_tail_mask = quiet_mask

        # Search around the boom frames' own band level so the bracket never misses them
        if np.any(boom_mask):
            boom_lvl = float(np.percentile(band_static[:m][boom_mask], 80))
        else:
            boom_lvl = float(np.percentile(band_static[:m][act], 70))
        lo_t = float(np.clip(boom_lvl - 10.0, -52.0, -8.0))
        hi_t = float(np.clip(boom_lvl + 10.0, -46.0, -2.0))
        if hi_t <= lo_t:
            hi_t = lo_t + 6.0

        def _eval(  # type: ignore[no-untyped-def]
            thr: float,
            rng_db: float,
            *,
            _s=spec,
            _lo=b_lo,
            _hi=b_hi,
            _bs=band_static,
            _bm=boom_mask,
            _qm=quiet_tail_mask,
        ):
            cand = {**_s, "threshold_db": thr, "dynamic_range_db": rng_db}
            y_c = _render([*resolved_dyn, cand], cal_x)
            band_c = _band_frame_db(y_c, sr, _lo, _hi)
            # Boom frames: power mean toward the target; quiet tails: per-frame median (no loud-frame bias)
            return y_c, _mask_atten_db(_bs, band_c, _bm), _mask_median_atten_db(_bs, band_c, _qm)

        best = (0.5 * (lo_t + hi_t), 1e9, 0.0, 0.0)
        for _ in range(5):
            mid = 0.5 * (lo_t + hi_t)
            _y, att_boom, att_quiet = _eval(mid, rng)
            err = abs(att_boom - tgt_top) + 10.0 * max(0.0, att_quiet - max_quiet)
            if err < best[1]:
                best = (mid, err, att_boom, att_quiet)
            # Lower threshold -> more attenuation; back off when over target or quiet frames suffer
            if att_quiet > max_quiet or att_boom > tgt_top:
                lo_t = mid
            else:
                hi_t = mid
        thr_best, best_err, att_boom, att_quiet = best
        dropped_reason: str | None = None
        guard_steps = 0
        rel_static: dict[str, float] = {}

        # Never adopt a dynamic setting worse than doing nothing (no-op error = tgt_top)
        if best_err >= tgt_top:
            rng = 0.0
            att_boom = 0.0
            att_quiet = 0.0
            dropped_reason = "no_safe_improvement"
        else:
            # Core-protection guard: vowel-frame P25 relative chest/box must not drop below LTASS - 1.5 dB
            def _vowel_p25_rel(y_: np.ndarray, lo_hz: float, hi_hz: float, _vm: np.ndarray = vowel_static) -> float:
                b_db = _band_frame_db(y_, sr, lo_hz, hi_hz)
                c_db = _band_frame_db(y_, sr, 750.0, 2000.0)
                mm = min(b_db.size, c_db.size, _vm.size)
                sel = _vm[:mm]
                if int(np.count_nonzero(sel)) == 0:
                    return 0.0
                return float(np.percentile(b_db[:mm][sel] - c_db[:mm][sel], 25))

            guard_bands = (("chest_prox", 110.0, 280.0), ("box_lowmid", 280.0, 750.0))
            body_hz = spec.get("voice_body_hz")
            if body_hz is not None:
                # v11.3: the fundamentals of this singer's low register must not get audibly weaker on vowels
                guard_bands = (("voice_body", float(body_hz[0]), float(body_hz[1])),)
            rel_static = {name: _vowel_p25_rel(y_static, lo_hz, hi_hz) for name, lo_hz, hi_hz in guard_bands}
            while rng >= 0.2:
                y_c, att_boom, att_quiet = _eval(thr_best, rng)
                rel_now = {name: _vowel_p25_rel(y_c, lo_hz, hi_hz) for name, lo_hz, hi_hz in guard_bands}
                if body_hz is not None:
                    thin = rel_static["voice_body"] - rel_now["voice_body"] > K2.JND_LEVEL_DB
                else:
                    thin = any(
                        rel_now[name] < VOCAL_LTASS_REF_DB[name] - 1.5 and (rel_static[name] - rel_now[name]) > 0.3
                        for name, _lo_hz, _hi_hz in guard_bands
                    )
                if not thin or guard_steps >= 3:
                    break
                rng = round(rng - 1.0, 2)
                guard_steps += 1
            rng = max(0.0, rng)
            if rng < 0.2:
                rng = 0.0
                att_boom = 0.0
                att_quiet = 0.0
                dropped_reason = "core_protection_guard"

        applied = rng >= 0.2
        if applied:
            resolved_dyn.append({**spec, "threshold_db": round(thr_best, 2), "dynamic_range_db": round(rng, 2)})
        else:
            lowmid_dropped = True
        log_entry: dict[str, Any] = {
            "kind": "lowmid_boom",
            "freq_hz": fc,
            "applied": applied,
            "threshold_db": round(thr_best, 2),
            "dynamic_range_db": round(rng, 2),
            "top20_atten_db": round(att_boom, 2),
            "bottom50_atten_db": round(att_quiet, 2),
            "target_top20_atten_db": tgt_top,
            "guard_range_steps": guard_steps,
            "vowel_p25_rel_static_db": {k: round(v_, 2) for k, v_ in rel_static.items()},
        }
        if dropped_reason is not None:
            log_entry["dropped_reason"] = dropped_reason
        dyn_log.append(log_entry)

    # If the dynamic low-mid band was dropped, restore any static low-mid cuts handed over by planner
    if lowmid_dropped and fallback_lowmid_static:
        existing_names = {b.get("band") for b in eff_static_bands}
        restored = [b for b in fallback_lowmid_static if b.get("band") not in existing_names]
        if restored:
            eff_static_bands.extend(restored)
            y_static = _render([], cal_x)
            for item in dyn_log:
                if item.get("kind") == "lowmid_boom" and not item.get("applied"):
                    item["restored_fallback_static"] = True

    # --- 2. Priority 1: dynamic HF onset tamer ---
    for spec in (s for s in dyn_specs if s.get("kind") == "hf_onset"):
        fc = float(spec["freq_hz"])
        rng = float(spec.get("max_range_db", 4.5))
        tgt_gain = float(spec.get("target_chain_onset_gain_hf_db", 0.5))
        max_vowel = float(spec.get("max_vowel_atten_db", 0.75))
        min_sel = float(spec.get("min_selectivity_ratio", 1.4))
        log: dict[str, Any] = {
            "kind": "hf_onset",
            "freq_hz": fc,
            "applied": False,
            "threshold_db": None,
            "dynamic_range_db": 0.0,
        }
        y_base = _render(list(resolved_dyn), cal_x) if resolved_dyn else y_static
        cur_hf = measure_onset_ratios(shift_aligned(y_base, lag), sr, on_t_cal)
        if cur_hf["n_valid_hf"] < 2 or raw_onset["n_valid_hf"] < 2:
            log["skipped_insufficient_onsets"] = True
            dyn_log.append(log)
            continue
        gain_before = float(cur_hf["hf_med_db"] - raw_onset["hf_med_db"])
        log["chain_onset_gain_hf_before_db"] = round(gain_before, 2)
        if gain_before <= tgt_gain:
            log["skipped_already_within_target"] = True
            dyn_log.append(log)
            continue

        # Evaluation bands: consonant attack 3.5-8 kHz (target) vs vowel presence 2-5 kHz (protected)
        hi_base = _band_frame_db(y_base, sr, 3500.0, 8000.0)
        pres_base = _band_frame_db(y_base, sr, 2000.0, 5000.0)
        sib_db = _band_frame_db(y_base, sr, 4500.0, 9000.0)
        body_db = _band_frame_db(y_base, sr, 110.0, 2000.0)
        mv = min(hi_base.size, pres_base.size, sib_db.size, body_db.size, active.size)
        hop_s = 0.010
        fr_t = np.arange(mv) * hop_s + 0.010
        lag_s = float(lag) / float(sr)
        # Union of latency-aligned onset attack windows
        on_win = np.zeros(mv, dtype=bool)
        for t0 in np.asarray(on_t_cal, dtype=np.float64).ravel():
            t0_y = t0 + lag_s
            on_win |= (fr_t >= t0_y - 0.002 - 0.010) & (fr_t <= t0_y + 0.030 + 0.010)
        on_mask = active[:mv] & on_win
        if int(np.count_nonzero(on_mask)) == 0:
            log["skipped_insufficient_onsets"] = True
            dyn_log.append(log)
            continue
        # Vowel frames: active, non-sibilant, outside the onset attack windows
        vowel = active[:mv] & ((sib_db[:mv] - body_db[:mv]) <= -6.5) & ~on_win
        if int(np.count_nonzero(vowel)) < 5:
            vowel = active[:mv].copy()

        tgt_onset_att = round(float(np.clip(0.85 * (gain_before - tgt_gain), 0.9, 2.2)), 2)
        on_lvl = float(np.percentile(hi_base[:mv][on_mask], 80))
        lo_t = float(np.clip(on_lvl - 14.0, -64.0, -8.0))
        hi_t = float(np.clip(on_lvl + 14.0, -56.0, -2.0))
        if hi_t <= lo_t:
            hi_t = lo_t + 6.0

        noop_err = tgt_onset_att
        best = (0.5 * (lo_t + hi_t), 1e9, 0.0, 0.0)
        for _ in range(6):
            mid = 0.5 * (lo_t + hi_t)
            cand = {**spec, "threshold_db": mid, "dynamic_range_db": rng}
            y_c = _render([*resolved_dyn, cand], cal_x)
            o_att = _mask_atten_db(hi_base, _band_frame_db(y_c, sr, 3500.0, 8000.0), on_mask)
            v_att = _mask_atten_db(pres_base, _band_frame_db(y_c, sr, 2000.0, 5000.0), vowel)
            selectivity_ok = o_att >= max(0.35, min_sel * max(v_att, 0.05))
            err = abs(o_att - tgt_onset_att) + 10.0 * max(0.0, v_att - max_vowel) + (0.0 if selectivity_ok else 6.0)
            if err < best[1]:
                best = (mid, err, o_att, v_att)
            # Lower threshold -> more onset taming; back off when vowels suffer or the target is passed
            if v_att > max_vowel or o_att > tgt_onset_att:
                lo_t = mid
            else:
                hi_t = mid
        thr_best, best_err, best_o_att, best_v_att = best
        if best_err >= noop_err or best_o_att < 0.35 or best_v_att > max_vowel + 0.05:
            log.update({
                "applied": False,
                "dropped_reason": "no_safe_improvement",
                "threshold_db": round(thr_best, 2),
                "dynamic_range_db": 0.0,
                "chain_onset_gain_hf_after_db": round(gain_before, 2),
                "onset_3p5_8k_atten_db": 0.0,
                "vowel_atten_db": 0.0,
                "target_onset_atten_db": tgt_onset_att,
                "target_chain_onset_gain_hf_db": tgt_gain,
            })
        else:
            resolved_dyn.append({**spec, "threshold_db": round(thr_best, 2), "dynamic_range_db": round(rng, 2)})
            # Reference only: chain HF onset gain with the adopted setting
            r_ad = measure_onset_ratios(shift_aligned(_render(list(resolved_dyn), cal_x), lag), sr, on_t_cal)
            gain_after = float(r_ad["hf_med_db"] - raw_onset["hf_med_db"]) if r_ad["n_valid_hf"] >= 2 else gain_before
            log.update({
                "applied": True,
                "threshold_db": round(thr_best, 2),
                "dynamic_range_db": round(rng, 2),
                "chain_onset_gain_hf_after_db": round(gain_after, 2),
                "onset_3p5_8k_atten_db": round(best_o_att, 2),
                "vowel_atten_db": round(best_v_att, 2),
                "target_onset_atten_db": tgt_onset_att,
                "selectivity_ratio": round(best_o_att / max(best_v_att, 0.05), 2),
                "target_chain_onset_gain_hf_db": tgt_gain,
            })
        dyn_log.append(log)

    _configure_persistent_q_bands(plug, hpf_hz=None, bands=eff_static_bands, dynamic_bands=resolved_dyn)
    y_full = _to_mono(_run_plug(plug, x_full, sr, mono_only=False)).astype(np.float32)
    return y_full, dyn_log


def _configure_fx_post_eq_pq(plug: Any, hpf_hz: float, lpf_hz: float) -> None:
    """Configure a clean HPF + LPF Persistent Q for FX return channels."""
    set_vst3_param_strict(plug, "bypass", False)
    set_vst3_param_strict(plug, "mix", 100.0)
    for b_idx in range(1, 19):
        for suffix in ("enabled", "dynamic", "spectral"):
            k = f"band_{b_idx}_{suffix}"
            if k in plug.parameters:
                set_vst3_param_strict(plug, k, False)
    set_vst3_param_strict(plug, "band_1_enabled", True)
    set_vst3_param_strict(plug, "band_1_type", "Highpass")
    set_vst3_param_strict(plug, "band_1_frequency", float(np.clip(hpf_hz, 80.0, 800.0)))
    set_vst3_param_strict(plug, "band_1_slope", 12.0)
    set_vst3_param_strict(plug, "band_2_enabled", True)
    set_vst3_param_strict(plug, "band_2_type", "Lowpass")
    set_vst3_param_strict(plug, "band_2_frequency", float(np.clip(lpf_hz, 1800.0, 12000.0)))
    set_vst3_param_strict(plug, "band_2_slope", 12.0)


def _calibrate_peak_catcher(
    plug: Any,
    plugin_key: str,
    x_full: np.ndarray,
    sr: int,
    params: dict[str, Any],
    *,
    mono_only: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Calibrate Stage-1 fast peak-catcher on fast calibration slice, then render full audio."""
    cal_x = _extract_calib_slice(x_full, sr, max_s=20.0)
    mask_cal = v8_dsp.active_mask(cal_x, sr)
    tgt_gr = float(params.get("target_gr_db", 3.0))
    atk_ms = float(params.get("attack_ms", 2.0))
    rel_ms = float(params.get("release_ms", 65.0))
    ratio = float(params.get("ratio", 3.5))

    if plugin_key == "waves_rcomp":
        for k, v in (
            ("bypass", False),
            ("mix", 100.0),
            ("ratio", ratio),
            ("attack", atk_ms),
            ("release", rel_ms),
            ("gain", 0.0),
            ("threshold", 0.0),
        ):
            if k in plug.parameters:
                set_vst3_param_strict(plug, k, v)
        neutral = _run_plug(plug, cal_x, sr, mono_only=mono_only)
        act_in, _ = v8_dsp.p56_threshold_db(cal_x, sr)
        lo = float(np.clip(act_in - 20.0, -55.0, 0.0))
        hi = float(np.clip(act_in + 6.0, -55.0, 0.0))
        cal = v8_dsp.calibrate(
            lambda thr: (set_vst3_param_strict(plug, "threshold", float(thr)), _run_plug(plug, cal_x, sr, mono_only=mono_only))[1],
            lambda y_: v8_chain._static_gain_comp_gr(cal_x, y_, neutral, mask_cal, sr),
            tgt_gr,
            lo,
            hi,
            iters=4,
            tol=0.25,
        )
        set_vst3_param_strict(plug, "threshold", float(cal.value))
        mk = float(np.clip(cal.measured, 0.0, 10.0))
        set_vst3_param_strict(plug, "gain", round(mk, 2))
        y_full = _run_plug(plug, x_full, sr, mono_only=mono_only)
        return y_full, {"gr_db": round(cal.measured, 2), "threshold": round(cal.value, 2), "makeup_db": round(mk, 2)}

    if plugin_key == "waves_c1":
        for k, v in (
            ("bypass", False),
            ("ratio", ratio),
            ("attack", atk_ms),
            ("release", rel_ms),
            ("makeup", 0.0),
            ("threshold", 0.0),
        ):
            if k in plug.parameters:
                set_vst3_param_strict(plug, k, v)
        neutral = _run_plug(plug, cal_x, sr, mono_only=mono_only)
        act_in, _ = v8_dsp.p56_threshold_db(cal_x, sr)
        lo = float(np.clip(act_in - 20.0, -55.0, 0.0))
        hi = float(np.clip(act_in + 6.0, -55.0, 0.0))
        cal = v8_dsp.calibrate(
            lambda thr: (set_vst3_param_strict(plug, "threshold", float(thr)), _run_plug(plug, cal_x, sr, mono_only=mono_only))[1],
            lambda y_: v8_chain._static_gain_comp_gr(cal_x, y_, neutral, mask_cal, sr),
            tgt_gr,
            lo,
            hi,
            iters=4,
            tol=0.25,
        )
        set_vst3_param_strict(plug, "threshold", float(cal.value))
        mk = float(np.clip(cal.measured, 0.0, 10.0))
        if "makeup" in plug.parameters:
            set_vst3_param_strict(plug, "makeup", round(mk, 2))
        y_full = _run_plug(plug, x_full, sr, mono_only=mono_only)
        return y_full, {"gr_db": round(cal.measured, 2), "threshold": round(cal.value, 2), "makeup_db": round(mk, 2)}

    if plugin_key == "waves_cla76":
        for k, v in (
            ("bypass", False),
            ("comp_off", "Cmp On "),
            ("ratio", "4 "),
            ("mix", 100.0),
            ("attack", 4.5),   # CLA-76 higher number = faster attack
            ("release", 6.5),
            ("output", -18.0),
        ):
            if k in plug.parameters:
                set_vst3_param_strict(plug, k, v)
        ref_in = -48.0
        set_vst3_param_strict(plug, "input", ref_in)
        ref_low = _run_plug(plug, cal_x, sr, mono_only=False)
        holder = {"inp": ref_in}

        def _render_76(inp_db: float) -> np.ndarray:
            holder["inp"] = float(inp_db)
            set_vst3_param_strict(plug, "input", float(inp_db))
            return _run_plug(plug, cal_x, sr, mono_only=False)

        def _meas_76(y_: np.ndarray) -> float:
            ref_s = ref_low * (10.0 ** ((holder["inp"] - ref_in) / 20.0))
            return max(0.0, v8_dsp.gr_db(ref_s, y_, mask_cal, sr))

        cal = v8_dsp.calibrate(_render_76, _meas_76, tgt_gr, -34.0, -6.0, iters=4, tol=0.35)
        set_vst3_param_strict(plug, "input", float(cal.value))
        y_probe = _run_plug(plug, cal_x, sr, mono_only=False)
        in_l = _measure_active_lufs_mono(cal_x, sr)
        out_l = _measure_active_lufs_mono(_to_mono(y_probe), sr)
        if np.isfinite(in_l) and np.isfinite(out_l) and "output" in plug.parameters:
            out_knob = float(np.clip(-18.0 + (in_l - out_l), -48.0, 0.0))
            set_vst3_param_strict(plug, "output", round(out_knob, 1))
        y_full = _to_mono(_run_plug(plug, x_full, sr, mono_only=False)).astype(np.float32)
        return y_full, {"gr_db": round(cal.measured, 2), "input": round(cal.value, 2)}

    raise ValueError(f"Unsupported peak_catcher plugin: {plugin_key!r}")


def _calibrate_output_dynamics_leveler(
    plug: Any,
    plugin_key: str,
    x_full: np.ndarray,
    sr: int,
    params: dict[str, Any],
    *,
    mono_only: bool,
    graph_first: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Calibrate optical/leveling compressor directly to OUTPUT 100ms P90-P10 micro-dynamics!

    Respects a hard `max_gr_db` ceiling so the vocal achieves locked internal density without pumping.
    """
    cal_x = _extract_calib_slice(x_full, sr, max_s=24.0)
    mask_cal = v8_dsp.active_mask(cal_x, sr)
    target_micro = float(params.get("target_micro_dyn_db", 5.2))
    max_gr = float(params.get("max_gr_db", 7.5))
    in_micro = _measure_micro_dyn_db(cal_x, sr)
    in_lufs = _measure_active_lufs_mono(cal_x, sr)

    if plugin_key == "uad_la2a":
        configure_uad_la2a(plug, peak_reduct=0.0, gain=35.0, mode="Comp")
        neutral = _to_mono(_run_plug(plug, cal_x, sr, mono_only=False))
        # Binary search peak_reduct in [12, 92] to reach target_micro while keeping GR <= max_gr
        lo, hi = 12.0, 92.0
        best_pr, best_err, best_micro, best_gr = 40.0, 1e9, in_micro, 0.0
        for _ in range(5):
            mid = 0.5 * (lo + hi)
            set_vst3_param_strict(plug, "peak_reduct", round(mid))
            y_c = _to_mono(_run_plug(plug, cal_x, sr, mono_only=False))
            gr = float(v8_chain._static_gain_comp_gr(cal_x, y_c, neutral, mask_cal, sr))
            mic = _measure_micro_dyn_db(y_c, sr)
            err = abs(mic - target_micro) + max(0.0, gr - max_gr) * 3.0
            if err < best_err:
                best_pr, best_err, best_micro, best_gr = mid, err, mic, gr
            # Higher peak_reduct -> smaller micro_dyn and larger GR
            if gr > max_gr or mic < target_micro:
                hi = mid
            else:
                lo = mid
        live_pr = round(best_pr)
        set_vst3_param_strict(plug, "peak_reduct", live_pr)
        # Unity K-LUFS makeup using LA-2A's own gain knob
        cal_g = v8_dsp.calibrate(
            lambda gv: (set_vst3_param_strict(plug, "gain", round(gv)), _to_mono(_run_plug(plug, cal_x, sr, mono_only=False)))[1],
            lambda y_: _measure_active_lufs_mono(y_, sr),
            in_lufs,
            22.0,
            62.0,
            iters=4,
            tol=0.25,
        )
        live_gain = round(cal_g.value)
        set_vst3_param_strict(plug, "gain", live_gain)
        y_full = _to_mono(_run_plug(plug, x_full, sr, mono_only=False)).astype(np.float32)
        return y_full, {
            "peak_reduct": live_pr,
            "gain": live_gain,
            "gr_db": round(best_gr, 2),
            "in_micro_dyn_db": round(in_micro, 2),
            "out_micro_dyn_db": round(best_micro, 2),
            "target_micro_dyn_db": round(target_micro, 2),
        }

    if plugin_key == "waves_cla3a":
        for k, v in (("bypass", False), ("mix", 100.0), ("gain", 5.0), ("peak_reduction", 0.0)):
            if k in plug.parameters:
                set_vst3_param_strict(plug, k, v)
        neutral = _run_plug(plug, cal_x, sr, mono_only=mono_only)
        lo, hi = 0.8, 9.2
        best_pr, best_err, best_micro, best_gr = 4.5, 1e9, in_micro, 0.0
        for _ in range(5):
            mid = 0.5 * (lo + hi)
            set_vst3_param_strict(plug, "peak_reduction", round(mid, 2))
            y_c = _run_plug(plug, cal_x, sr, mono_only=mono_only)
            gr = float(v8_chain._static_gain_comp_gr(cal_x, y_c, neutral, mask_cal, sr))
            mic = _measure_micro_dyn_db(y_c, sr)
            err = abs(mic - target_micro) + max(0.0, gr - max_gr) * 3.0
            if err < best_err:
                best_pr, best_err, best_micro, best_gr = mid, err, mic, gr
            if gr > max_gr or mic < target_micro:
                hi = mid
            else:
                lo = mid
        set_vst3_param_strict(plug, "peak_reduction", round(best_pr, 2))
        if graph_first:
            # Unity loudness through CLA-3A's own Gain knob (no Python-only makeup)
            cal_g = v8_dsp.calibrate(
                lambda gv: (set_vst3_param_strict(plug, "gain", round(float(gv), 2)), _to_mono(_run_plug(plug, cal_x, sr, mono_only=mono_only)))[1],
                lambda y_: _measure_active_lufs_mono(y_, sr),
                in_lufs,
                0.0,
                10.0,
                iters=6,
                tol=0.15,
            )
            set_vst3_param_strict(plug, "gain", round(float(cal_g.value), 2))
            y_full = _run_plug(plug, x_full, sr, mono_only=mono_only)
            mk = {"gain_knob": round(float(cal_g.value), 2)}
        else:
            y_full = _run_plug(plug, x_full, sr, mono_only=mono_only)
            y_full, mk = _level_mono_to_work(y_full, sr, LEAD_WORK_LEVEL_DB)
        return y_full, {
            "peak_reduction": round(best_pr, 2),
            "gr_db": round(best_gr, 2),
            "in_micro_dyn_db": round(in_micro, 2),
            "out_micro_dyn_db": round(best_micro, 2),
            "target_micro_dyn_db": round(target_micro, 2),
            "makeup_db": mk,
        }

    # waves_c1 or waves_rcomp used as single-stage smooth leveler
    ratio = float(params.get("ratio", 2.5))
    atk_ms = float(params.get("attack_ms", 8.0))
    rel_ms = float(params.get("release_ms", 110.0))
    for k, v in (
        ("bypass", False),
        ("mix", 100.0),
        ("ratio", ratio),
        ("attack", atk_ms),
        ("release", rel_ms),
        ("gain", 0.0),
        ("makeup", 0.0),
        ("threshold", 0.0),
    ):
        if k in plug.parameters:
            set_vst3_param_strict(plug, k, v)
    neutral = _run_plug(plug, cal_x, sr, mono_only=mono_only)
    act_in, _ = v8_dsp.p56_threshold_db(cal_x, sr)
    lo, hi = float(np.clip(act_in - 24.0, -55.0, 0.0)), float(np.clip(act_in + 4.0, -55.0, 0.0))
    best_thr, best_err, best_micro, best_gr = 0.5 * (lo + hi), 1e9, in_micro, 0.0
    for _ in range(5):
        mid = 0.5 * (lo + hi)
        set_vst3_param_strict(plug, "threshold", float(mid))
        y_c = _run_plug(plug, cal_x, sr, mono_only=mono_only)
        gr = float(v8_chain._static_gain_comp_gr(cal_x, y_c, neutral, mask_cal, sr))
        mic = _measure_micro_dyn_db(y_c, sr)
        err = abs(mic - target_micro) + max(0.0, gr - max_gr) * 3.0
        if err < best_err:
            best_thr, best_err, best_micro, best_gr = mid, err, mic, gr
        # Lower threshold -> more compression -> smaller micro_dyn and larger GR
        if gr > max_gr or mic < target_micro:
            lo = mid
        else:
            hi = mid
    set_vst3_param_strict(plug, "threshold", float(best_thr))
    mk = float(np.clip(best_gr, 0.0, 10.0))
    if "gain" in plug.parameters:
        set_vst3_param_strict(plug, "gain", round(mk, 2))
    elif "makeup" in plug.parameters:
        set_vst3_param_strict(plug, "makeup", round(mk, 2))
    y_full = _run_plug(plug, x_full, sr, mono_only=mono_only)
    return y_full, {
        "threshold": round(best_thr, 2),
        "gr_db": round(best_gr, 2),
        "in_micro_dyn_db": round(in_micro, 2),
        "out_micro_dyn_db": round(best_micro, 2),
        "target_micro_dyn_db": round(target_micro, 2),
        "makeup_db": round(mk, 2),
    }


def _check_reverb_active(plug: Any, sr: int) -> bool:
    """Detect silent-bypass quirks (e.g. Rev PLATE-140) on an impulse probe."""
    probe = np.zeros((2, int(sr * 0.6)), dtype=np.float32)
    probe[:, int(sr * 0.05) : int(sr * 0.08)] = 0.25
    out = v8_chain.run_plugin(plug, probe, sr)
    tail = out[:, int(sr * 0.15) :]
    return float(np.sqrt(np.mean(tail.astype(np.float64) ** 2))) > 1e-4


def _apply_sidechain_duck(wet: np.ndarray, key_mono: np.ndarray, sr: int, max_duck_db: float) -> np.ndarray:
    """Smooth vocal-keyed ducking on reverb/delay return so tails bloom cleanly in phrase gaps."""
    if max_duck_db <= 0.1:
        return wet
    n = min(wet.shape[1], key_mono.size)
    env = np.abs(key_mono[:n].astype(np.float64))
    # 12ms attack / 160ms release envelope follower (fast vectorized approximation via IIR)
    b, a = signal.butter(1, 1.0 / (2.0 * np.pi * 0.055), btype="low", fs=sr)
    sm = np.maximum(signal.lfilter(b, a, env), 1e-9)
    env_db = 20.0 * np.log10(sm)
    thr_db = float(np.percentile(env_db, 82)) - 12.0
    over = np.maximum(env_db - thr_db, 0.0)
    duck_db = np.minimum(over * 0.45, float(max_duck_db))
    gain = (10.0 ** (-duck_db / 20.0)).astype(np.float32)
    return (wet[:, :n] * gain[None, :]).astype(np.float32)


def _slew_limit_curve(curve_db: np.ndarray, hop_s: float, max_slew_db_per_s: float, max_abs_db: float) -> np.ndarray:
    """Enforce smooth distance-lock automation (bounded slew rate and +/-3 dB hard cap)."""
    clipped = np.clip(curve_db.astype(np.float64), -max_abs_db, max_abs_db)
    max_step = max(0.01, float(max_slew_db_per_s * hop_s))
    out = np.empty_like(clipped)
    if out.size == 0:
        return out
    out[0] = clipped[0]
    for i in range(1, out.size):
        delta = np.clip(clipped[i] - out[i - 1], -max_step, max_step)
        out[i] = out[i - 1] + delta
    return np.clip(out, -max_abs_db, max_abs_db)


def _apply_light_backing_collision_duck(inst_2xn: np.ndarray, vocal_mono: np.ndarray, sr: int, max_db: float = 0.9) -> np.ndarray:
    """Optional ultra-light (<= 1.0 dB) Mid-only 1-3.2kHz collision polish when explicitly enabled."""
    n = min(inst_2xn.shape[1], vocal_mono.size)
    st = inst_2xn[:, :n].astype(np.float64)
    mid = 0.5 * (st[0] + st[1])
    side = 0.5 * (st[0] - st[1])
    sos = signal.butter(2, [1000.0, 3200.0], btype="bandpass", fs=sr, output="sos")
    mid_band = signal.sosfiltfilt(sos, mid)
    mid_rest = mid - mid_band
    v_env = np.abs(signal.sosfiltfilt(sos, vocal_mono[:n].astype(np.float64)))
    b, a = signal.butter(1, 1.0 / (2.0 * np.pi * 0.040), btype="low", fs=sr)
    v_sm = signal.lfilter(b, a, v_env)
    p85 = float(np.percentile(v_sm, 85)) + 1e-9
    norm = np.clip((v_sm / p85 - 0.25) / 0.75, 0.0, 1.0)
    gain = 10.0 ** (-(norm * max_db) / 20.0)
    mid_out = mid_rest + mid_band * gain
    return np.stack([mid_out + side, mid_out - side], axis=0).astype(np.float32)


_MAKEUP_PARAM = {"waves_rcomp": "gain", "waves_c1": "makeup"}
# Graph-First: a centred mono track feeds a stereo bus / send at Studio One's pan law
_S1_PAN_GAIN = float(10.0 ** (K2.S1_MONO_TO_STEREO_PAN_DB / 20.0))


CH_HARMONY_BUS = "Harmony Bus"
CH_HARMONY_CENTER = "Harmony Center"
CH_HARMONY_WIDE = "Harmony Wide"
HARMONY_BUS_FOR_GROUP = {"bus": CH_HARMONY_BUS, "center": CH_HARMONY_CENTER, GROUP_WIDE: CH_HARMONY_WIDE}
_WIDENER_KEY = "waves_doubler2"
_WIDENER_VOICE_RANGE_DB = (-48.0, 0.0)  # Doubler2 voice gain parameter range


def _configure_widener(plug: Any, voice_db: float) -> None:
    """Doubler2 as a pure widener: dry at the centre, two detuned / delayed voices at +-45 deg (factory
    layout), no EQ colour, no feedback, no modulation (deterministic, so Studio One renders the same)."""
    for k, v in (
        ("bypass", False),
        ("master_gain", 0.0),
        ("direct_gain", 0.0),
        ("eqlowgain", 0.0),
        ("eqhighgain", 0.0),
        ("voice1_feedback", 0.0),
        ("voice2_feedback", 0.0),
        ("voice1_gain", round(float(voice_db), 1)),
        ("voice2_gain", round(float(voice_db), 1)),
    ):
        if k in plug.parameters:
            set_vst3_param_strict(plug, k, v)


def _active_lufs_st(st: np.ndarray, sr: int) -> float:
    act = _active_mask_samples(np.mean(st, axis=0), sr)
    kx = v8_dsp.k_weight(np.asarray(st, dtype=np.float64), sr)
    return float(v8_dsp.lufs_ungated(float(np.sum(np.mean(kx[:, act] ** 2, axis=1)))))


def _calibrate_harmony_comp(plug: Any, x: np.ndarray, sr: int) -> tuple[np.ndarray, dict[str, Any]]:
    """RCompressor on a stereo harmony bus: HARMONY_COMP_TARGET_GR_DB on its sung frames, unchanged loudness."""
    ranges = _calib_slice_ranges(np.mean(x, axis=0), sr, 20.0)
    cal_x = x if ranges is None else np.concatenate([x[:, lo:hi] for lo, hi in ranges], axis=1)
    mask = v8_dsp.active_mask(cal_x, sr)
    for k, v in (
        ("bypass", False),
        ("mix", 100.0),
        ("ratio", float(K2.HARMONY_COMP_RATIO)),
        ("attack", float(K2.HARMONY_COMP_ATTACK_MS)),
        ("release", float(K2.HARMONY_COMP_RELEASE_MS)),
        ("gain", 0.0),
        ("threshold", 0.0),
    ):
        if k in plug.parameters:
            set_vst3_param_strict(plug, k, v)
    neutral = v8_chain.run_plugin(plug, cal_x, sr)
    act_in, _ = v8_dsp.p56_threshold_db(cal_x, sr)

    def _render_thr(thr: float) -> np.ndarray:
        set_vst3_param_strict(plug, "threshold", round(float(thr), 2))
        return v8_chain.run_plugin(plug, cal_x, sr)

    cal = v8_dsp.calibrate(
        _render_thr,
        lambda y_: v8_chain._static_gain_comp_gr(cal_x, y_, neutral, mask, sr),
        float(K2.HARMONY_COMP_TARGET_GR_DB),
        float(np.clip(act_in - 24.0, -55.0, 0.0)),
        float(np.clip(act_in + 6.0, -55.0, 0.0)),
        iters=6,
        tol=0.15,
    )
    thr = round(float(cal.value), 2)
    set_vst3_param_strict(plug, "threshold", thr)
    set_vst3_param_strict(plug, "gain", round(float(np.clip(cal.measured, 0.0, 10.0)), 1))
    y, resid = _fold_residual_makeup(plug, "waves_rcomp", x, v8_chain.run_plugin(plug, x, sr), sr, mono_only=False)
    return y, {
        "threshold_db": thr,
        "gr_db": round(cal.measured, 2),
        "makeup_db": round(float(plug.gain), 2),
        "makeup_residual_db": resid,
    }


def _polish_harmony_group(
    pp: PluginPool, x: np.ndarray, bus: str, inst_mono: np.ndarray, sr: int, pocket_hz: float, collector: PresetCollector | None
) -> tuple[np.ndarray, dict[str, Any]]:
    """harmony_bus_polish: pocket / air EQ -> compressor -> de-esser on one harmony bus (after its widener).

    Each plugin is calibrated, rendered over the whole take and captured before the next one, so the exported presets are
    the settings this audio was made with, in slot order.
    """
    log: dict[str, Any] = {}

    def _capture(role: str, key: str, plug: Any, meta: dict[str, Any]) -> None:
        log[role] = meta
        if collector is not None:
            collector.capture_plugin(bus, role, key, plug, meta=meta)

    pq, _ = pp.acquire("persistent_q")
    bands: list[dict[str, Any]] = [
        {"band": "pocket", "freq_hz": round(pocket_hz, 1), "gain_db": K2.HARMONY_POCKET_DB, "q": K2.HARMONY_POCKET_Q},
        {"band": "air", "freq_hz": K2.HARMONY_AIR_HZ, "gain_db": K2.HARMONY_AIR_DB, "q": K2.HARMONY_AIR_Q},
    ]
    _configure_persistent_q_bands(pq, hpf_hz=None, bands=bands)
    y = v8_chain.run_plugin(pq, x.astype(np.float32), sr)
    _capture("harmony_pocket_eq", "persistent_q", pq, {"bands": bands})

    comp, _ = pp.acquire("waves_rcomp")
    y, meta = _calibrate_harmony_comp(comp, y, sr)
    _capture("harmony_comp", "waves_rcomp", comp, meta)

    deess, _ = pp.acquire("rx10_deess")
    y, meta = _calibrate_deesser_to_excess(
        deess,
        y,
        inst_mono,
        sr,
        5400.0,
        residual_db=K2.HARMONY_DEESS_RESIDUAL_JND * K2.JND_LEVEL_DB,
        attack_guard_db=K2.HARMONY_DEESS_ATTACK_JND * K2.JND_LEVEL_DB,
    )
    _capture("harmony_deesser", "rx10_deess", deess, meta)
    return np.asarray(y, dtype=np.float64), log


def _render_harmony(
    pp: PluginPool,
    lanes: list[HarmonyLane],
    sr: int,
    n: int,
    pan_g: float,
    lead_heard_lufs: float,
    *,
    staged: bool,
    level_offset_db: float,
    collector: PresetCollector | None,
    level_budget: bool = False,
    masking_refs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    polish_pocket_hz: float | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Harmony lanes -> group buses -> Main, executed as the exported .song graph.

    Unstaged: fader-only tracks (centre pan) on one Harmony Bus. Staged (harmony_role_staging): each
    lane gets an HPF from its own lowest notes, octave-below lanes go to a centre bus, all others to a
    Harmony Wide bus whose widener is as wide as a mono fold-down allows (<= 1 JND loss).

    With ``polish_pocket_hz`` (harmony_bus_polish) every group bus also gets ``_polish_harmony_group``. The lane faders
    then only balance the lanes and the common harmony level sits on the bus faders: turning the lanes down instead would
    take the compressor away from the level it was calibrated at.
    """
    polish = polish_pocket_hz is not None and masking_refs is not None
    log: dict[str, Any] = {"staged": staged, "level_offset_db": level_offset_db}
    prepared: list[tuple[HarmonyLane, np.ndarray, str, float]] = []
    for lane in lanes:
        a = lane.audio[..., :n].astype(np.float32)
        hpf_eff = 0.0
        if staged:
            hpf = lane_hpf_hz(a if a.ndim == 1 else np.mean(a, axis=0), sr)
            if hpf > 0.0:
                plug_q, _rq = pp.acquire("persistent_q")
                _configure_persistent_q_bands(plug_q, hpf_hz=hpf, bands=[], hpf_slope=K2.HPF_SLOPE_DB_PER_OCT)
                y = _run_plug(plug_q, a, sr, mono_only=False)
                a = _to_mono(y) if a.ndim == 1 else np.asarray(y, dtype=np.float32)[:, :n]
                hpf_eff = float(np.clip(hpf, 40.0, 200.0))  # Persistent Q HPF range used by the lead chain
                if collector is not None:
                    collector.capture_plugin(lane.track_name, "harmony_hpf", "persistent_q", plug_q, meta={"hpf_hz": round(hpf_eff, 1)})
        a64 = a.astype(np.float64)
        st = a64 if lane.stereo else np.stack([a64 * pan_g, a64 * pan_g], axis=0)
        prepared.append((lane, st, lane_group(lane.role) if staged else "bus", hpf_eff))

    widener = None
    wide = [p for p in prepared if p[2] == GROUP_WIDE]
    if wide:
        widener, _rw = pp.acquire(_WIDENER_KEY)
        if widener is None:
            log["width"] = {"error": "widener not loadable: wide lanes stay at the centre"}
    if widener is not None:
        # Calibrate on the wide group as it will be balanced (pre-width faders), active windows only.
        cal = np.zeros((2, n), dtype=np.float64)
        for lane, st, _g, _h in wide:
            g0, _lim = lane_fader_db(lead_heard_lufs, _active_lufs_st(st, sr), lane.rel_lead_db + level_offset_db)
            cal += st * (10.0 ** (g0 / 20.0))
        ranges = _calib_slice_ranges(np.mean(cal, axis=0), sr, 20.0)
        cal_st = cal if ranges is None else np.concatenate([cal[:, lo:hi] for lo, hi in ranges], axis=1)
        cal_st = cal_st.astype(np.float32)

        def _render_width(level_db: float) -> np.ndarray:
            _configure_widener(widener, level_db)
            return v8_chain.run_plugin(widener, cal_st, sr)

        voice_db, loss = solve_mono_safe_width(_render_width, *_WIDENER_VOICE_RANGE_DB)
        _configure_widener(widener, voice_db)
        log["width"] = {
            "plugin": _WIDENER_KEY,
            "voice_gain_db": round(voice_db, 2),
            "mono_loss_db": round(loss, 3),
            "mono_loss_unwidened_db": round(mono_sum_loss_db(cal_st), 3),
        }

    def _through_group(st: np.ndarray, group: str) -> np.ndarray:
        if group == GROUP_WIDE and widener is not None:
            return np.asarray(v8_chain.run_plugin(widener, st.astype(np.float32), sr), dtype=np.float64)[:, :n]
        return st

    measured: list[tuple[HarmonyLane, np.ndarray, str, float, float]] = []
    for lane, st, group, hpf_eff in prepared:
        lane_lufs = _active_lufs_st(_through_group(st, group), sr)
        if np.isfinite(lane_lufs) and np.isfinite(lead_heard_lufs):
            measured.append((lane, st, group, hpf_eff, lane_lufs))

    def _mix(common_db: float) -> tuple[np.ndarray, list[dict[str, Any]]]:
        meta_m: list[dict[str, Any]] = []
        bus_in: dict[str, np.ndarray] = {}
        for lane, st, group, hpf_eff, lane_lufs in measured:
            rel = lane.rel_lead_db + common_db
            g_db, limited = lane_fader_db(lead_heard_lufs, lane_lufs, rel)
            if polish:
                g_db = round(g_db, 2)  # the exported fader
            bus_in[group] = bus_in.get(group, np.zeros((2, n))) + st * (10.0 ** (g_db / 20.0))
            meta_m.append({
                "name": lane.name,
                "track": lane.track_name,
                "role": lane.role,
                "group": group,
                "bus": HARMONY_BUS_FOR_GROUP[group],
                "stereo": lane.stereo,
                "hpf_hz": round(hpf_eff, 1),
                "rel_lead_db": round(rel, 2),
                "fader_db": round(g_db, 2),
                "fader_limited": limited,
                "lane_lufs": round(lane_lufs, 2),
            })
        out = np.zeros((2, n), dtype=np.float64)
        for group, x in bus_in.items():
            y = _through_group(x, group)
            if polish and masking_refs is not None and polish_pocket_hz is not None:
                bus = HARMONY_BUS_FOR_GROUP[group]
                if group == GROUP_WIDE and widener is not None and collector is not None:
                    collector.capture_plugin(CH_HARMONY_WIDE, "harmony_width", _WIDENER_KEY, widener, meta=log.get("width"))
                y, bus_log = _polish_harmony_group(pp, y, bus, _to_mono(masking_refs[1]), sr, polish_pocket_hz, collector)
                log.setdefault("polish", {})[bus] = bus_log
            out += y
        return out, meta_m

    if polish and measured:
        harm, meta = _mix(0.0)  # calibrates, renders and captures every bus once
        common_db = 0.0
        if level_budget and masking_refs is not None:
            loss = audibility_loss_fn(masking_refs[0], masking_refs[1], harm, sr, raw_vocal=masking_refs[2])
            lo_db, hi_db = K2.HARMONY_GAIN_SEARCH_DB
            common_db, at = solve_level_for_loss(loss, K2.HARMONY_LEAD_LOSS_DB, lo_db, min(hi_db, K2.S1_FADER_MAX_DB))
            log["level_budget"] = {
                "budget_db": K2.HARMONY_LEAD_LOSS_DB,
                "common_gain_db": round(common_db, 2),
                "lead_a_loss_db": round(at, 3),
                "lead_a_loss_at_rel_constants_db": round(loss(0.0), 3),
            }
        bus_fader_db = round(min(common_db + level_offset_db, K2.S1_FADER_MAX_DB), 2)
        for m in meta:
            m["rel_lead_db"] = round(m["rel_lead_db"] + bus_fader_db, 2)
            m["bus_fader_db"] = bus_fader_db
        return harm * 10.0 ** (bus_fader_db / 20.0), meta, log

    common_db = 0.0
    if level_budget and measured and masking_refs is not None:
        # Common harmony level: the lead's vowel audibility may drop by HARMONY_LEAD_LOSS_DB at most
        lead_heard, backing, raw = masking_refs
        harm0, _m0 = _mix(0.0)
        loss = audibility_loss_fn(lead_heard, backing, harm0, sr, raw_vocal=raw)
        common_db, at = solve_level_for_loss(loss, K2.HARMONY_LEAD_LOSS_DB, *K2.HARMONY_GAIN_SEARCH_DB)
        log["level_budget"] = {
            "budget_db": K2.HARMONY_LEAD_LOSS_DB,
            "common_gain_db": round(common_db, 2),
            "lead_a_loss_db": round(at, 3),
            "lead_a_loss_at_rel_constants_db": round(loss(0.0), 3),
        }
    harm, meta = _mix(common_db + level_offset_db)
    if widener is not None and collector is not None:
        collector.capture_plugin(CH_HARMONY_WIDE, "harmony_width", _WIDENER_KEY, widener, meta=log.get("width"))
    return harm, meta, log


def _fold_residual_makeup(
    plug: Any, plugin_key: str, x_in: np.ndarray, y: np.ndarray, sr: int, *, mono_only: bool
) -> tuple[np.ndarray, float]:
    """Graph-First: put the stage's residual loudness change into its own makeup knob and re-render."""
    knob = _MAKEUP_PARAM.get(plugin_key)
    if knob is None or knob not in plug.parameters:
        return y, 0.0
    l_in = _measure_active_lufs_mono(_to_mono(x_in), sr)
    l_out = _measure_active_lufs_mono(_to_mono(y), sr)
    if not (np.isfinite(l_in) and np.isfinite(l_out)):
        return y, 0.0
    resid = float(l_in - l_out)
    if abs(resid) < 0.05:
        return y, 0.0
    p = plug.parameters[knob]
    cur = float(getattr(plug, knob))
    new = float(np.clip(cur + resid, float(p.min_value), float(p.max_value)))
    set_vst3_param_strict(plug, knob, round(new, 1))
    return _run_plug(plug, x_in, sr, mono_only=mono_only), round(resid, 2)


def _calibrate_deesser_to_excess(
    plug: Any,
    x: np.ndarray,
    inst_mono: np.ndarray,
    sr: int,
    cutoff_hz: float,
    *,
    residual_db: float = K2.JND_LEVEL_DB,
    attack_guard_db: float = K2.JND_LEVEL_DB,
) -> tuple[np.ndarray, dict[str, Any]]:
    """RX De-ess threshold (real range -60..0 dB) set so the sibilant excess S falls to ``residual_db`` (1 JND).

    S = sibilant HF over both the singer's own voiced HF (P90) and the backing HF at that moment.
    Hard guards (M4.1): voiced-frame HF and consonant-attack HF may each lose at most 1 JND. The
    M4 blind test lost demon's shot when the de-esser took 2.4 dB off the consonant attacks
    ("attacks crushed, lyrics unclear, too far"). No excess, or no setting inside the guards -> bypassed.
    ``x`` is the mono lead or a stereo harmony bus (calibrated on its mono sum, rendered in stereo).
    """
    cal_x, cal_b = _extract_calib_slice_pair(x, inst_mono, sr, max_s=20.0)
    frames = sibilance_frames(cal_x, cal_b, sr)
    s_db = float(frames["s_db"])
    configure_rx10_spectral_deess(plug, threshold_db=0.0, cutoff_hz=cutoff_hz, spectral_shaping=42.0)
    target = s_db - residual_db if np.isfinite(s_db) else 0.0
    if target <= 0.0:
        set_vst3_param_strict(plug, "global_bypass", True)
        return x, {"bypassed": True, "sibilant_excess_db": round(s_db, 2) if np.isfinite(s_db) else None}
    lo, hi = -60.0, 0.0
    best: tuple[float, float, float, float] | None = None
    for _ in range(7):
        mid = 0.5 * (lo + hi)
        set_vst3_param_strict(plug, "threshold", round(mid, 2))
        y_c = _to_mono(_run_plug(plug, cal_x, sr, mono_only=False))
        red_sib, red_voi, red_att = hf_reduction_db(cal_x, y_c, sr, frames)
        ok = (
            bool(np.isfinite(red_sib))
            and (not np.isfinite(red_voi) or red_voi <= K2.JND_LEVEL_DB)
            and (not np.isfinite(red_att) or red_att <= attack_guard_db)
        )
        if ok:
            best = (mid, red_sib, red_voi, red_att)
        # Lower threshold -> more de-essing; stop deepening once the target is met or a guard is hit
        if (not ok) or red_sib >= target:
            lo = mid
        else:
            hi = mid
    if best is None:
        set_vst3_param_strict(plug, "global_bypass", True)
        return x, {"bypassed": True, "reason": "no_setting_within_consonant_guards", "sibilant_excess_db": round(s_db, 2)}
    thr, red_sib, red_voi, red_att = best
    set_vst3_param_strict(plug, "threshold", round(thr, 2))
    y_full = _run_plug(plug, x, sr, mono_only=False)
    if x.ndim == 1:
        y_full = _to_mono(y_full).astype(np.float32)
    return y_full, {
        "threshold_db": round(thr, 2),
        "sibilant_excess_db": round(s_db, 2),
        "target_reduction_db": round(target, 2),
        "sibilant_reduction_db": round(float(red_sib), 2),
        "voiced_hf_reduction_db": round(float(red_voi), 2) if np.isfinite(red_voi) else None,
        "attack_hf_reduction_db": round(float(red_att), 2) if np.isfinite(red_att) else None,
        "f_sib_lo_hz": round(float(frames["f_sib_lo_hz"]), 1),
    }


def _legacy_duck_mean_db(key_mono: np.ndarray, sr: int, max_duck_db: float, active: np.ndarray) -> float:
    """Mean reverb duck (dB, positive) the v11 numpy ducker applied on singing samples."""
    ones = np.ones((1, key_mono.size), dtype=np.float32)
    g = _apply_sidechain_duck(ones, key_mono, sr, max_duck_db)[0].astype(np.float64)
    m = min(g.size, active.size)
    if not np.any(active[:m]):
        return 0.0
    return float(-np.mean(20.0 * np.log10(np.maximum(g[:m][active[:m]], 1e-9))))


def _gf_fx_returns(
    pp: PluginPool,
    plan: ChainPlan,
    diag: SongDiagnosis,
    lead_mono: np.ndarray,
    sr: int,
    *,
    faders: dict[str, float] | None = None,
    duck_thr: dict[str, float] | None = None,
    collector: PresetCollector | None = None,
    pan_gain: float = _S1_PAN_GAIN,
) -> tuple[np.ndarray, dict[str, Any], dict[str, float], dict[str, float]]:
    """Graph-First FX channels: plugin -> Persistent Q (HPF/LPF) -> native SC Compressor -> fader.

    ``lead_mono`` is the post-fader Lead signal feeding the sends and the sidechain keys. The Lead
    is a mono track, so Studio One feeds each side of the stereo sends at the -3.01 dB pan law
    (``pan_gain``; 1.0 when the Lead is the stereo Vocal Lead bus of the non-destructive ride).
    With ``faders`` / ``duck_thr`` None they are derived here (pass 1); pass 2 reuses them unchanged.
    """
    sp = plan.space
    lead = (_to_mono(lead_mono) * pan_gain).astype(np.float32)
    lead_st = np.stack([lead, lead], axis=0)
    act = _active_mask_samples(lead.astype(np.float64), sr)
    dry_rms = float(np.sqrt(np.mean(lead[act].astype(np.float64) ** 2) + 1e-12))
    fx_sum = np.zeros_like(lead_st, dtype=np.float64)
    meta: dict[str, Any] = {}
    out_faders: dict[str, float] = {}
    out_thr: dict[str, float] = {}
    chans = {"room": CH_FX_ROOM, "plate": CH_FX_PLATE, "delay": CH_FX_DELAY}

    def _post_eq(name: str, wet: np.ndarray, hpf: float, lpf: float) -> np.ndarray:
        pq, _ = pp.acquire("persistent_q")
        _configure_fx_post_eq_pq(pq, hpf, lpf)
        out = v8_chain.run_plugin(pq, wet, sr)
        if collector is not None:
            collector.capture_plugin(chans[name], f"{name}_post_eq", "persistent_q", pq)
        return out

    def _place(name: str, wet: np.ndarray, target_rel_db: float, lo: float, hi: float) -> tuple[np.ndarray, float]:
        if faders is not None and name in faders:
            fdr = float(faders[name])
        else:
            wet_rms = float(np.sqrt(np.mean(wet[:, act].astype(np.float64) ** 2) + 1e-12))
            fdr = float(np.clip(20.0 * np.log10(dry_rms / wet_rms) + target_rel_db, lo, hi))
            if plan.feature_flags.is_v11_3:
                fdr = round(fdr, 2)  # the exported fader (older presets keep the unrounded value they were judged with)
        out_faders[name] = fdr
        return wet.astype(np.float64) * (10.0 ** (fdr / 20.0)), fdr

    def _duck(name: str, wet: np.ndarray, legacy_max_db: float) -> np.ndarray:
        if legacy_max_db <= 0.1:
            return wet
        if duck_thr is not None and name in duck_thr:
            thr = float(duck_thr[name])
        else:
            thr = calibrate_duck_threshold(lead, sr, act, _legacy_duck_mean_db(lead, sr, legacy_max_db, act))
        out_thr[name] = thr
        return s1_compressor_twin(wet, lead, sr, threshold_db=thr).astype(np.float64)

    if sp.room_plugin != "none":
        plug_r, rec_r = pp.acquire(sp.room_plugin)
        configure_early_room_phoenix(
            plug_r, size_m=8.0, rvb_time=sp.room_decay_s, predelay_ms=sp.room_predelay_ms, damp_fc=sp.room_lpf_hz
        )
        wet = v8_chain.run_plugin(plug_r, lead_st, sr)
        if collector is not None:
            collector.capture_plugin(CH_FX_ROOM, "room_reverb", sp.room_plugin, plug_r)
        wet = _post_eq("room", wet, sp.room_hpf_hz, sp.room_lpf_hz)
        wet, fdr = _place("room", wet, sp.room_send_db, -36.0, 6.0)
        fx_sum += wet
        meta["room"] = {"plugin": sp.room_plugin, "fader_db": round(fdr, 2), "target_rel_db": sp.room_send_db, **rec_r}

    if sp.plate_plugin != "none":
        eff_p = sp.plate_plugin
        plug_p, rec_p = pp.acquire(eff_p)
        if eff_p == "rev_plate_140":
            set_vst3_param_strict(plug_p, "on_off", "Active")
            set_vst3_param_strict(plug_p, "blend_dry_wet", 1.0)
            set_vst3_param_strict(plug_p, "pre_delay_ms", float(sp.plate_predelay_ms))
            set_vst3_param_strict(plug_p, "decay_time", float(sp.plate_decay_s))
            set_vst3_param_strict(plug_p, "hp_filter_hz", float(sp.plate_hpf_hz))
            set_vst3_param_strict(plug_p, "post_eq_on_off", False)
            if not _check_reverb_active(plug_p, sr):
                eff_p = "exponential_r2"
                plug_p, rec_p = pp.acquire(eff_p)
        if eff_p == "exponential_r2":
            configure_clean_plate_r2(
                plug_p,
                rvb_time=float(np.clip(sp.plate_decay_s, 0.55, 1.8)),
                predelay_ms=sp.plate_predelay_ms,
                lpf_hz=sp.plate_lpf_hz,
            )
        wet = v8_chain.run_plugin(plug_p, lead_st, sr)
        if collector is not None:
            collector.capture_plugin(CH_FX_PLATE, "main_reverb", eff_p, plug_p)
        wet = _post_eq("plate", wet, sp.plate_hpf_hz, sp.plate_lpf_hz)
        wet, fdr = _place("plate", wet, sp.plate_send_db, -36.0, 6.0)
        wet = _duck("plate", wet, sp.plate_duck_db)
        fx_sum += wet
        meta["plate"] = {
            "plugin": eff_p,
            "fader_db": round(fdr, 2),
            "target_rel_db": sp.plate_send_db,
            "duck_db": sp.plate_duck_db,
            **rec_p,
        }

    if sp.delay_plugin != "none":
        plug_d, rec_d = pp.acquire(sp.delay_plugin)
        delay_ms = float(np.clip((60000.0 / max(diag.tempo_bpm, 55.0)) * 0.5, 160.0, 520.0))
        if sp.delay_plugin == "waves_h_delay":
            for k, v in (
                ("bypass", False),
                ("mix", 100.0),
                ("sync", "MS"),
                ("delay_sec", delay_ms),
                ("bpm", float(np.clip(diag.tempo_bpm, 40.0, 240.0))),
                ("feedback", 16.0),
                ("pingpong", True),
                ("hipass", sp.delay_hpf_hz),
                ("lopass", sp.delay_lpf_hz),
                ("analog", "Off"),
            ):
                if k in plug_d.parameters:
                    with contextlib.suppress(Exception):
                        set_vst3_param_strict(plug_d, k, v)
        else:
            for k, v in (("bypass", False), ("mix", 100.0), ("delay_time", delay_ms / 1000.0), ("feedback", 18.0)):
                if k in plug_d.parameters:
                    with contextlib.suppress(Exception):
                        set_vst3_param_strict(plug_d, k, v)
        wet = v8_chain.run_plugin(plug_d, lead_st, sr)
        if collector is not None:
            collector.capture_plugin(CH_FX_DELAY, "delay", sp.delay_plugin, plug_d)
        wet = _post_eq("delay", wet, sp.delay_hpf_hz, sp.delay_lpf_hz)
        wet, fdr = _place("delay", wet, sp.delay_send_db, -38.0, 4.0)
        wet = _duck("delay", wet, 4.0)
        fx_sum += wet
        meta["delay"] = {"plugin": sp.delay_plugin, "fader_db": round(fdr, 2), "delay_ms": round(delay_ms, 1), **rec_d}

    for name, thr in out_thr.items():
        meta[name]["sc_duck"] = {
            "threshold_db": round(thr, 2),
            "ratio": round(float(K2.DUCK_RATIO), 3),
            "attack_ms": round(float(K2.DUCK_ATTACK_S) * 1000.0, 2),
            "release_ms": round(float(K2.DUCK_RELEASE_S) * 1000.0, 2),
            "knee_db": float(K2.DUCK_KNEE_DB),
            "lookahead": False,
            "twin": "provisional (S1 parity bounce pending)",
        }
    return fx_sum, meta, out_faders, out_thr


def _configure_mid_band_pq(plug: Any, hpf_hz: float | None, lpf_hz: float, lpf_slope: float) -> None:
    """Persistent Q for the parallel mid channel: [12 dB/oct high-pass +] low-pass, nothing else."""
    _configure_persistent_q_bands(plug, hpf_hz=None, bands=[])
    passes = [("Lowpass", float(np.clip(lpf_hz, 1800.0, 16000.0)), lpf_slope)]
    if hpf_hz is not None:
        passes.insert(0, ("Highpass", float(np.clip(hpf_hz, 80.0, 800.0)), 12.0))
    for i, (kind, freq, slope) in enumerate(passes, start=1):
        set_vst3_param_strict(plug, f"band_{i}_enabled", True)
        set_vst3_param_strict(plug, f"band_{i}_type", kind)
        set_vst3_param_strict(plug, f"band_{i}_frequency", freq)
        set_vst3_param_strict(plug, f"band_{i}_slope", slope)


def _configure_parallel_saturator(plug: Any, st: PluginStageSpec, drive_scale: float) -> dict[str, Any]:
    if st.plugin_key == "saturation_knob":
        amt = round(float(np.clip(float(st.params.get("amount", 1.2)) * drive_scale, 0.1, 10.0)), 1)
        configure_softube_saturation(plug, amount=amt, sat_type=str(st.params.get("sat_type", "NEUTRAL")))
        return {"plugin": st.plugin_key, "amount": amt}
    drive = round(float(np.clip(float(st.params.get("drive_db", 3.2)) * drive_scale, 0.0, 14.0)), 2)
    configure_slick_eq(
        plug,
        out_stage=str(st.params.get("out_stage", "Silky")),
        drive_db=drive,
        eq_model=str(st.params.get("eq_model", "American")),
        high_gain_db=0.0,
    )
    if "auto_gain" in plug.parameters:
        set_vst3_param_strict(plug, "auto_gain", True)
    return {"plugin": st.plugin_key, "drive_db": drive}


def _gf_parallel_mid(
    pp: PluginPool,
    spec: ParallelMidSpec,
    lead_mono: np.ndarray,
    sr: int,
    *,
    pan_gain: float,
    frozen: dict[str, Any] | None = None,
    collector: PresetCollector | None = None,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """FX Mid Sat / FX Mid Body channel: band-pass -> [compressor] -> [saturator] -> low-pass -> return fader.

    ``lead_mono`` is the post-fader lead feeding the send. Without ``frozen`` (pass 1) the compressor and the return
    fader are calibrated; pass 2 runs the same settings on the automated lead and captures the presets.
    Returns (2xN return as it reaches the Vocal Bus, channel record, settings for pass 2).
    """
    lead = (_to_mono(lead_mono) * pan_gain).astype(np.float32)
    x: np.ndarray = lead if frozen is None else np.stack([lead, lead], axis=0)
    settings: dict[str, Any] = {} if frozen is None else frozen

    def _capture(role: str, key: str, plug: Any, meta: dict[str, Any] | None = None) -> None:
        if collector is not None:
            collector.capture_plugin(spec.channel, role, key, plug, meta=meta)

    pq, _ = pp.acquire("persistent_q")
    _configure_mid_band_pq(pq, *spec.band_hz, spec.lpf_slope)
    y = v8_chain.run_plugin(pq, x, sr)
    _capture("mid_band_pass", "persistent_q", pq)

    if spec.comp_plugin is not None:
        if frozen is None:
            plug_c, _ = pp.acquire_role(spec.comp_plugin, spec.channel)
            y, comp_log = _calibrate_peak_catcher(
                plug_c, spec.comp_plugin, y, sr, dict(spec.comp_params or {}), mono_only=False
            )
            settings["comp"] = (plug_c, {"plugin": spec.comp_plugin, **comp_log})
        else:
            y = v8_chain.run_plugin(settings["comp"][0], y, sr)
        _capture("mid_comp", spec.comp_plugin, *settings["comp"])

    if spec.saturator is not None:
        if frozen is None:
            plug_s, _ = pp.acquire_role(spec.saturator.plugin_key, spec.channel)
            settings["sat"] = (plug_s, _configure_parallel_saturator(plug_s, spec.saturator, spec.drive_scale))
        y = v8_chain.run_plugin(settings["sat"][0], y, sr)
        _capture("mid_saturator", spec.saturator.plugin_key, *settings["sat"])

    pq, _ = pp.acquire("persistent_q")
    _configure_mid_band_pq(pq, None, spec.band_hz[1], spec.lpf_slope)
    y = v8_chain.run_plugin(pq, y, sr)
    _capture("mid_post_lpf", "persistent_q", pq)

    if frozen is None:
        act = _active_mask_samples(lead.astype(np.float64), sr)
        settings["fader_db"], settings["sum"] = solve_return_fader(lead, y, sr, spec.band_hz, spec.return_rel_db, act)
        y = np.stack([y, y], axis=0)
    meta = {
        "channel": spec.channel,
        "fader_db": settings["fader_db"],
        "band_hz": list(spec.band_hz),
        "lpf_slope_db_per_oct": spec.lpf_slope,
        **{k: settings[k][1] for k in ("comp", "sat") if k in settings},
        **settings["sum"],
    }
    return y.astype(np.float64) * (10.0 ** (settings["fader_db"] / 20.0)), meta, settings


def execute_v11_chain(
    vocal_mono: np.ndarray,
    inst_stereo: np.ndarray,
    sr: int,
    diag: SongDiagnosis,
    plan: ChainPlan,
    *,
    cue_weights: DistanceCueWeights | None = None,
    pool: PluginPool | None = None,
    collector: PresetCollector | None = None,
    harmony_lanes: list[HarmonyLane] | None = None,
    harmony_level_offset_db: float = 0.0,
) -> dict[str, Any]:
    """Execute the dynamically planned VST3 chain and return rendered stems, telemetry, and presets."""
    pp = pool or PluginPool(enabled=True)
    stage_log: list[dict[str, Any]] = []
    gf = bool(plan.feature_flags.graph_first_parity)
    par_spec = parallel_mid_spec(plan)
    if plan.feature_flags.pending or plan.feature_flags.ignored_without_graph_first:
        stage_log.append({
            "stage": "switches_without_effect",
            "not_implemented_yet": list(plan.feature_flags.pending),
            "need_graph_first_parity": list(plan.feature_flags.ignored_without_graph_first),
        })

    v_raw = _to_mono(vocal_mono)
    inst_raw = _to_stereo_2xn(inst_stereo)
    n = min(v_raw.size, inst_raw.shape[1])
    v_raw = v_raw[:n].astype(np.float32)
    inst_raw = inst_raw[:, :n].astype(np.float32)

    # ------------------------------------------------------------------
    # 0. Gain-stage backing to -18 LUFS & lead to -18 dBFS active work level
    # ------------------------------------------------------------------
    inst_cur_lufs = _measure_active_lufs_stereo(inst_raw, sr)
    inst_gain_db = float(np.clip(INST_WORK_LUFS - inst_cur_lufs, -24.0, 24.0)) if np.isfinite(inst_cur_lufs) else 0.0
    inst_work = (inst_raw.astype(np.float64) * (10.0 ** (inst_gain_db / 20.0))).astype(np.float32)

    x, lead_in_gain_db = _level_mono_to_work(v_raw, sr, LEAD_WORK_LEVEL_DB)
    stage_log.append({
        "stage": "gain_staging",
        "lead_in_gain_db": lead_in_gain_db,
        "inst_in_gain_db": round(inst_gain_db, 2),
    })
    ride_info: dict[str, Any] | None = None
    lead_staged = x.astype(np.float32)
    # True: the Lead is a stereo bus fed by a "Vocal Raw" track whose volume lane is the ride
    lead_on_bus = False
    if plan.ride_strength > 0.0:
        # v11.2 M5: pre-compression syllable ride (uniform gain per syllable keeps the consonant balance)
        t_r = time.perf_counter()
        if plan.feature_flags.carbon_backing_ride:
            ride = plan_backing_aware_ride(x, inst_work, sr, plan.ride_strength, diag.tempo_bpm)
        elif plan.feature_flags.opus_local_ride:
            ride = plan_local_syllable_ride(x, sr, plan.ride_strength, diag.tempo_bpm)
        else:
            ride = plan_syllable_ride(x, sr, plan.ride_strength)
        ride_info = ride.to_dict()
        ride_points: list[tuple[float, float]] = []
        if gf and plan.feature_flags.non_destructive_ride_s1:
            ride_points = ride_automation_points(ride.times_s, ride.gains_db)
        if ride_points:
            # Vocal Raw (mono, fader = ride + 3.01 dB) -> pan law -3.01 dB per side -> Vocal Lead bus: both sides
            # receive exactly staged take x ride, the level the printed ride had
            lead_on_bus = True
            curve_db = s1_auto.eval_piecewise_linear_db(np.arange(x.size, dtype=np.float64) / float(sr), ride_points)
            x = (x.astype(np.float64) * 10.0 ** (curve_db / 20.0)).astype(np.float32)
            trim_db = raw_track_trim_db(ride_points)
            ride_info["raw_track"] = {"trim_db": trim_db, "lane_points_s_db": raw_track_lane_db(ride_points, trim_db)}
        else:
            x = apply_ride(x, sr, ride)
        stage_log.append({"stage": "syllable_ride", **ride.stats, "strength": plan.ride_strength,
                          "elapsed_s": round(time.perf_counter() - t_r, 2)})
    lead_chain_input = x.astype(np.float32)

    # ------------------------------------------------------------------
    # 1. Execute Dynamically Planned Lead Stages (exact order & count from planner)
    # ------------------------------------------------------------------
    for st in plan.lead_stages:
        t_stage = time.perf_counter()
        if par_spec is not None and st is par_spec.saturator:
            stage_log.append({
                "slot_id": st.slot_id, "role": st.role, "plugin": st.plugin_key, "moved_to": par_spec.channel,
            })
            continue
        # A bus is stereo in Studio One: the mono Waves variants only exist on the mono track version of the Lead
        actual_key = st.plugin_key if lead_on_bus else lead_mono_plugin_key(st.plugin_key)
        mono_only = is_mono_only_plugin(actual_key)
        plug, rec0 = pp.acquire(actual_key)
        measured: dict[str, Any] = {}

        if st.role == "pre_surgical_eq":
            _configure_persistent_q_bands(
                plug,
                hpf_hz=st.params.get("hpf_hz"),
                bands=list(st.params.get("bands", [])),
                hpf_slope=float(st.params.get("hpf_slope", 18.0)),
            )
            x = _to_mono(_run_plug(plug, x, sr, mono_only=False)).astype(np.float32)
            measured = {
                "hpf_hz": st.params.get("hpf_hz"),
                "hpf_slope": float(st.params.get("hpf_slope", 18.0)),
                "n_bands": len(st.params.get("bands", [])),
            }

        elif st.role == "resonance_suppressor":
            cal_x = _extract_calib_slice(x, sr, max_s=20.0)
            mask_cal = v8_dsp.active_mask(cal_x, sr)
            configure_soothe2_precision(
                plug,
                depth=1.4,
                sharpness=5.2,
                selectivity=4.8,
                attack=0.9,
                release=1.8,
                low_cut_hz=float(st.params.get("focus_lo_hz", 1200.0)),
                high_cut_hz=float(st.params.get("focus_hi_hz", 9000.0)),
                bite_sens_db=1.8,
                sibilance_sens_db=3.2,
                hf_sizzle_sens_db=2.2,
                mode="soft",
                resolution="high",
            )
            tgt_att = float(np.clip(st.params.get("depth", 2.0) * 0.45, 0.5, 1.8))
            cal = v8_dsp.calibrate(
                lambda dv, _p=plug, _cx=cal_x: (set_vst3_param_strict(_p, "depth", float(dv)), _to_mono(_run_plug(_p, _cx, sr, mono_only=False)))[1],
                lambda y_, _cx=cal_x, _mc=mask_cal: v8_chain.band_attenuation_db(_cx, y_, sr, _mc, (1200.0, 9000.0)),
                tgt_att,
                -14.0,
                6.0,
                iters=5,
                tol=0.10,
            )
            set_vst3_param_strict(plug, "depth", float(cal.value))
            x = _to_mono(_run_plug(plug, x, sr, mono_only=False)).astype(np.float32)
            measured = {"depth": round(cal.value, 2), "atten_db": round(cal.measured, 2), "target_atten_db": round(tgt_att, 2)}

        elif st.role == "peak_catcher":
            x_in = x
            x, measured = _calibrate_peak_catcher(plug, st.plugin_key, x, sr, st.params, mono_only=mono_only)
            if gf:
                x, resid = _fold_residual_makeup(plug, st.plugin_key, x_in, x, sr, mono_only=mono_only)
                measured["makeup_residual_db"] = resid
            else:
                x, _ = _level_mono_to_work(x, sr, LEAD_WORK_LEVEL_DB)

        elif st.role == "output_dyn_leveler":
            x_in = x
            x, measured = _calibrate_output_dynamics_leveler(
                plug, st.plugin_key, x, sr, st.params, mono_only=mono_only, graph_first=gf
            )
            if gf:
                x, resid = _fold_residual_makeup(plug, st.plugin_key, x_in, x, sr, mono_only=mono_only)
                measured["makeup_residual_db"] = resid
            else:
                x, _ = _level_mono_to_work(x, sr, LEAD_WORK_LEVEL_DB)

        elif st.role == "harmonic_saturator":
            if st.plugin_key == "saturation_knob":
                amt = float(st.params.get("amount", 1.2))
                configure_softube_saturation(plug, amount=amt, sat_type=str(st.params.get("sat_type", "NEUTRAL")))
                if gf:
                    # Graph-First: the .song inserts Saturation Knob full-band on Vocal Lead; render exactly that
                    x = _to_mono(_run_plug(plug, x, sr, mono_only=False)).astype(np.float32)
                    measured = {"amount": amt, "full_band": True}
                else:
                    # Band-limit saturation strictly to 220-3500 Hz so HF never gets gritty!
                    lo_hz = float(st.params.get("bandpass_lo_hz", 220.0))
                    hi_hz = float(st.params.get("bandpass_hi_hz", 3500.0))
                    sos_bp = signal.butter(2, [lo_hz, hi_hz], btype="bandpass", fs=sr, output="sos")
                    mid_x = signal.sosfiltfilt(sos_bp, x.astype(np.float64)).astype(np.float32)
                    rest_x = x - mid_x
                    mid_sat = _to_mono(_run_plug(plug, mid_x, sr, mono_only=False)).astype(np.float32)
                    # Level-match mid band so saturation only adds harmonic density, never gain jump
                    g_m = float(np.sqrt((np.mean(mid_x.astype(np.float64) ** 2) + 1e-12) / (np.mean(mid_sat.astype(np.float64) ** 2) + 1e-12)))
                    x = (rest_x + mid_sat * g_m).astype(np.float32)
                    measured = {"amount": amt, "bandpass_hz": [lo_hz, hi_hz]}
            else:
                drive = float(st.params.get("drive_db", 3.2))
                configure_slick_eq(
                    plug,
                    out_stage=str(st.params.get("out_stage", "Silky")),
                    drive_db=drive,
                    eq_model=str(st.params.get("eq_model", "American")),
                    high_gain_db=0.0,
                )
                if "auto_gain" in plug.parameters:
                    set_vst3_param_strict(plug, "auto_gain", True)
                x = _to_mono(_run_plug(plug, x, sr, mono_only=False)).astype(np.float32)
                measured = {"drive_db": drive}
            if not gf:
                x, _ = _level_mono_to_work(x, sr, LEAD_WORK_LEVEL_DB)

        elif st.role == "post_tonal_eq":
            bands = list(st.params.get("bands", []))
            dyn_log: list[dict[str, Any]] = []
            if st.plugin_key == "slick_eq":
                low_g = next((b["gain_db"] for b in bands if b["band"] == "chest_prox"), 0.0)
                mid_g = next((b["gain_db"] for b in bands if b["band"] == "presence"), 0.0)
                hi_g = next((b["gain_db"] for b in bands if b["band"] == "air"), 0.0)
                configure_slick_eq(plug, out_stage="Linear", drive_db=0.0, eq_model="American", high_gain_db=hi_g)
                for k, v in (
                    ("eq_sat", False),
                    ("auto_gain", True),
                    ("low_shape", "Bell"),
                    ("low_freq_hz", 200.0),
                    ("low_gain_db", float(np.clip(low_g, -4.0, 4.0))),
                    ("mid_freq_hz", 2600.0),
                    ("mid_gain_db", float(np.clip(mid_g, -4.0, 4.0))),
                    ("high_freq_hz", 10000.0),
                ):
                    if k in plug.parameters:
                        with contextlib.suppress(Exception):
                            set_vst3_param_strict(plug, k, v)
                x = _to_mono(_run_plug(plug, x, sr, mono_only=False)).astype(np.float32)
            else:
                dyn_specs = list(st.params.get("dynamic_bands") or [])
                if dyn_specs:
                    x, dyn_log = _calibrate_post_eq_dynamic_bands(
                        plug,
                        x,
                        v_raw,
                        sr,
                        bands,
                        dyn_specs,
                        fallback_lowmid_static=list(st.params.get("fallback_lowmid_static") or []),
                    )
                else:
                    _configure_persistent_q_bands(plug, hpf_hz=None, bands=bands)
                    x = _to_mono(_run_plug(plug, x, sr, mono_only=False)).astype(np.float32)
            if not gf:
                x, _ = _level_mono_to_work(x, sr, LEAD_WORK_LEVEL_DB)
            measured = {"bands": bands}
            if dyn_log:
                measured["dynamic_bands"] = dyn_log

        elif st.role == "post_comp_deesser":
            cutoff = float(st.params.get("cutoff_hz", 5400.0))
            if st.params.get("calibrate_to_excess"):
                x, measured = _calibrate_deesser_to_excess(plug, x, _to_mono(inst_work), sr, cutoff)
                measured["cutoff_hz"] = cutoff
            else:
                thr = float(np.clip(st.params.get("threshold_db", -12.0), -18.0, -2.0))
                configure_rx10_spectral_deess(plug, threshold_db=thr, cutoff_hz=cutoff, spectral_shaping=42.0)
                x = _to_mono(_run_plug(plug, x, sr, mono_only=False)).astype(np.float32)
                measured = {"threshold_db": thr, "cutoff_hz": cutoff}

        stage_log.append({
            "slot_id": st.slot_id,
            "role": st.role,
            "plugin": actual_key,
            "measured": measured,
            "elapsed_s": round(time.perf_counter() - t_stage, 2),
            **rec0,
        })
        if collector is not None:
            collector.capture_plugin(CH_LEAD, st.role, actual_key, plug, meta=measured)

    lead_dry = x.astype(np.float32)
    # Per-channel dry Lead as it arrives on the stereo Vocal Bus (Studio One pan law under Graph-First)
    lane_pan_g = _S1_PAN_GAIN if gf else 1.0  # mono harmony tracks
    pan_g = 1.0 if lead_on_bus else lane_pan_g
    lead_ch = (lead_dry.astype(np.float64) * pan_g).astype(np.float32)
    lead_stereo = np.stack([lead_ch, lead_ch], axis=0)

    # ------------------------------------------------------------------
    # 2. Diffuse-Field-Matched Spatial Sends (Room, Plate, optional Delay)
    # ------------------------------------------------------------------
    sp = plan.space
    fx_sum = np.zeros_like(lead_stereo, dtype=np.float64)
    fx_meta: dict[str, Any] = {}
    gf_faders: dict[str, float] = {}
    gf_duck_thr: dict[str, float] = {}
    if gf:
        # Pass 1 (measurement): Graph-First FX channels keyed by the un-automated Lead
        t_fx = time.perf_counter()
        fx_sum, fx_meta, gf_faders, gf_duck_thr = _gf_fx_returns(pp, plan, diag, lead_dry, sr, pan_gain=pan_g)
        stage_log.append({
            "stage": "fx_graph_first_pass1",
            "faders_db": {k: round(v, 2) for k, v in gf_faders.items()},
            "duck_threshold_db": {k: round(v, 2) for k, v in gf_duck_thr.items()},
            "elapsed_s": round(time.perf_counter() - t_fx, 2),
        })

    # Dry Lead per side of the Vocal Bus, including the parallel mid return (voice, not space)
    direct_ch = lead_ch
    par_settings: dict[str, Any] = {}
    if par_spec is not None:
        t_fx = time.perf_counter()
        par_ret, par_meta, par_settings = _gf_parallel_mid(pp, par_spec, lead_dry, sr, pan_gain=pan_g)
        direct_ch = (lead_ch.astype(np.float64) + np.mean(par_ret, axis=0)).astype(np.float32)
        stage_log.append({"stage": "fx_parallel_mid", **par_meta, "elapsed_s": round(time.perf_counter() - t_fx, 2)})

    # Room (Early reflection cohesion)
    t_fx = time.perf_counter()
    if not gf and sp.room_plugin != "none":
        plug_r, rec_r = pp.acquire(sp.room_plugin)
        configure_early_room_phoenix(
            plug_r,
            size_m=8.0,
            rvb_time=sp.room_decay_s,
            predelay_ms=sp.room_predelay_ms,
            damp_fc=sp.room_lpf_hz,
        )
        wet_r = v8_chain.run_plugin(plug_r, lead_stereo, sr)
        wet_r = v8_dsp.butter_filter(v8_dsp.butter_filter(wet_r, sr, "highpass", sp.room_hpf_hz), sr, "lowpass", sp.room_lpf_hz)
        # Level wet return strictly relative to active lead dry RMS
        sm = _active_mask_samples(lead_dry.astype(np.float64), sr)
        dry_rms = float(np.sqrt(np.mean(lead_dry[sm].astype(np.float64) ** 2) + 1e-12))
        wet_rms = float(np.sqrt(np.mean(wet_r[:, sm].astype(np.float64) ** 2) + 1e-12))
        fdr_r = float(np.clip(20.0 * np.log10(dry_rms / wet_rms) + sp.room_send_db, -36.0, 6.0))
        wet_r_scaled = (wet_r.astype(np.float64) * (10.0 ** (fdr_r / 20.0)))
        fx_sum += wet_r_scaled
        fx_meta["room"] = {"plugin": sp.room_plugin, "fader_db": round(fdr_r, 2), "target_rel_db": sp.room_send_db}
        stage_log.append({"stage": "fx_room", **fx_meta["room"], "elapsed_s": round(time.perf_counter() - t_fx, 2), **rec_r})
        if collector is not None:
            collector.capture_plugin(CH_FX_ROOM, "room_reverb", sp.room_plugin, plug_r, meta=fx_meta["room"])
            pq_r, _ = pp.acquire("persistent_q")
            _configure_fx_post_eq_pq(pq_r, sp.room_hpf_hz, sp.room_lpf_hz)
            collector.capture_plugin(CH_FX_ROOM, "room_post_eq", "persistent_q", pq_r)

    # Plate (Ducked tail)
    t_fx = time.perf_counter()
    if not gf and sp.plate_plugin != "none":
        eff_p = sp.plate_plugin
        plug_p, rec_p = pp.acquire(eff_p)
        if eff_p == "rev_plate_140":
            set_vst3_param_strict(plug_p, "on_off", "Active")
            set_vst3_param_strict(plug_p, "blend_dry_wet", 1.0)
            set_vst3_param_strict(plug_p, "pre_delay_ms", float(sp.plate_predelay_ms))
            set_vst3_param_strict(plug_p, "decay_time", float(sp.plate_decay_s))
            set_vst3_param_strict(plug_p, "hp_filter_hz", float(sp.plate_hpf_hz))
            set_vst3_param_strict(plug_p, "post_eq_on_off", False)
            if not _check_reverb_active(plug_p, sr):
                eff_p = "exponential_r2"
                plug_p, rec_p = pp.acquire(eff_p)
        if eff_p == "exponential_r2":
            configure_clean_plate_r2(
                plug_p,
                rvb_time=float(np.clip(sp.plate_decay_s, 0.55, 1.8)),
                predelay_ms=sp.plate_predelay_ms,
                lpf_hz=sp.plate_lpf_hz,
            )
        wet_p = v8_chain.run_plugin(plug_p, lead_stereo, sr)
        wet_p = v8_dsp.butter_filter(v8_dsp.butter_filter(wet_p, sr, "highpass", sp.plate_hpf_hz), sr, "lowpass", sp.plate_lpf_hz)
        sm = _active_mask_samples(lead_dry.astype(np.float64), sr)
        dry_rms = float(np.sqrt(np.mean(lead_dry[sm].astype(np.float64) ** 2) + 1e-12))
        wet_rms = float(np.sqrt(np.mean(wet_p[:, sm].astype(np.float64) ** 2) + 1e-12))
        fdr_p = float(np.clip(20.0 * np.log10(dry_rms / wet_rms) + sp.plate_send_db, -36.0, 6.0))
        wet_p_ducked = _apply_sidechain_duck((wet_p * (10.0 ** (fdr_p / 20.0))).astype(np.float32), lead_dry, sr, sp.plate_duck_db)
        fx_sum += wet_p_ducked.astype(np.float64)
        fx_meta["plate"] = {"plugin": eff_p, "fader_db": round(fdr_p, 2), "target_rel_db": sp.plate_send_db, "duck_db": sp.plate_duck_db}
        stage_log.append({"stage": "fx_plate", **fx_meta["plate"], "elapsed_s": round(time.perf_counter() - t_fx, 2), **rec_p})
        if collector is not None:
            collector.capture_plugin(CH_FX_PLATE, "main_reverb", eff_p, plug_p, meta=fx_meta["plate"])
            pq_p, _ = pp.acquire("persistent_q")
            _configure_fx_post_eq_pq(pq_p, sp.plate_hpf_hz, sp.plate_lpf_hz)
            collector.capture_plugin(CH_FX_PLATE, "plate_post_eq", "persistent_q", pq_p)

    # Optional Delay
    t_fx = time.perf_counter()
    if not gf and sp.delay_plugin != "none":
        plug_d, rec_d = pp.acquire(sp.delay_plugin)
        delay_ms = float(np.clip((60000.0 / max(diag.tempo_bpm, 55.0)) * 0.5, 160.0, 520.0))  # 1/8 note
        if sp.delay_plugin == "waves_h_delay":
            for k, v in (
                ("bypass", False),
                ("mix", 100.0),
                ("sync", "MS"),
                ("delay_sec", delay_ms),
                ("bpm", float(np.clip(diag.tempo_bpm, 40.0, 240.0))),
                ("feedback", 16.0),
                ("pingpong", True),
                ("hipass", sp.delay_hpf_hz),
                ("lopass", sp.delay_lpf_hz),
                ("analog", "Off"),
            ):
                if k in plug_d.parameters:
                    with contextlib.suppress(Exception):
                        set_vst3_param_strict(plug_d, k, v)
        else:
            for k, v in (("bypass", False), ("mix", 100.0), ("delay_time", delay_ms / 1000.0), ("feedback", 18.0)):
                if k in plug_d.parameters:
                    with contextlib.suppress(Exception):
                        set_vst3_param_strict(plug_d, k, v)
        wet_d = v8_chain.run_plugin(plug_d, lead_stereo, sr)
        wet_d = v8_dsp.butter_filter(v8_dsp.butter_filter(wet_d, sr, "highpass", sp.delay_hpf_hz), sr, "lowpass", sp.delay_lpf_hz)
        sm = _active_mask_samples(lead_dry.astype(np.float64), sr)
        dry_rms = float(np.sqrt(np.mean(lead_dry[sm].astype(np.float64) ** 2) + 1e-12))
        wet_rms = float(np.sqrt(np.mean(wet_d[:, sm].astype(np.float64) ** 2) + 1e-12))
        fdr_d = float(np.clip(20.0 * np.log10(dry_rms / wet_rms) + sp.delay_send_db, -38.0, 4.0))
        wet_d_ducked = _apply_sidechain_duck((wet_d * (10.0 ** (fdr_d / 20.0))).astype(np.float32), lead_dry, sr, 4.0)
        fx_sum += wet_d_ducked.astype(np.float64)
        fx_meta["delay"] = {"plugin": sp.delay_plugin, "fader_db": round(fdr_d, 2), "delay_ms": round(delay_ms, 1)}
        stage_log.append({"stage": "fx_delay", **fx_meta["delay"], "elapsed_s": round(time.perf_counter() - t_fx, 2), **rec_d})
        if collector is not None:
            collector.capture_plugin(CH_FX_DELAY, "delay", sp.delay_plugin, plug_d, meta=fx_meta["delay"])

    vocal_bus = (lead_stereo.astype(np.float64) + fx_sum).astype(np.float32)
    if par_spec is not None:
        vocal_bus = (lead_stereo.astype(np.float64) + par_ret + fx_sum).astype(np.float32)

    # ------------------------------------------------------------------
    # 3. Optional Vocal Bus Glue (ONLY if 3-stage comp plan selected it)
    # ------------------------------------------------------------------
    bus_glue_plugs: list[Any] = []
    for st in plan.bus_stages:
        if st.role == "bus_glue_comp":
            plug_b, rec_b = pp.acquire(st.plugin_key)
            cal_b = _extract_calib_slice(_to_mono(vocal_bus), sr, max_s=20.0)
            cal_b_st = np.stack([cal_b, cal_b], axis=0)
            mask_b = v8_dsp.active_mask(cal_b, sr)
            vca_kw = {
                "ratio": float(st.params.get("ratio", 2.5)),
                "attack_norm": float(st.params.get("attack_norm", 0.9)),
                "release_norm": float(st.params.get("release_norm", 0.65)),
                "sc_hpf_hz": 120.0,
                "output_db": 0.0,
                "dry_wet": 100.0,
                "output_drive": 0.1,
            }
            configure_softube_vca(plug_b, threshold_db=10.0, **vca_kw)
            neutral_b = v8_chain.run_plugin(plug_b, cal_b_st, sr)
            cal = v8_dsp.calibrate(
                lambda thr, _pb=plug_b, _cb=cal_b_st: (set_vst3_param_strict(_pb, "compression_db", float(thr)), v8_chain.run_plugin(_pb, _cb, sr))[1],
                lambda y_, _cb=cal_b_st, _nb=neutral_b, _mb=mask_b: v8_chain._static_gain_comp_gr(_cb, y_, _nb, _mb, sr),
                float(st.params.get("target_gr_db", 1.8)),
                -36.0,
                -8.0,
                iters=4,
                tol=0.25,
            )
            set_vst3_param_strict(plug_b, "compression_db", float(cal.value))
            mk_b = float(np.clip(cal.measured, 0.0, 8.0))
            set_vst3_param_strict(plug_b, "output_db", round(mk_b, 2))
            vocal_bus = v8_chain.run_plugin(plug_b, vocal_bus, sr)
            bus_glue_plugs.append(plug_b)
            mb = {"gr_db": round(cal.measured, 2), "makeup_db": round(mk_b, 2)}
            stage_log.append({"slot_id": st.slot_id, "role": st.role, "plugin": st.plugin_key, "measured": mb, **rec_b})
            if collector is not None:
                collector.capture_plugin(CH_VOCAL_BUS, st.role, st.plugin_key, plug_b, meta=mb)

    # ------------------------------------------------------------------
    # 4. Multi-Cue Perceived Auditory Distance Placement & Smooth Automation
    # ------------------------------------------------------------------
    tel0, _fwd_curve = measure_perceived_distance(
        vocal_bus,
        direct_ch,
        inst_work,
        sr,
        weights=cue_weights,
        target_mid_margin_db=plan.target_mid_margin_db,
        target_micro_dyn_db=plan.target_output_micro_dyn_db,
        backing_diffuse_ratio=diag.backing.diffuse_energy_ratio,
        compute_extensions=False,
    )
    # Place base bus gain using joint perceptual K-LUFS + mid-band masking anchor
    # so bass-heavy dense tracks (e.g. rock walls) and mid-balanced tracks land at the
    # exact same perceived depth plane instead of drifting by 2+ dB across songs.
    target_k_vi_lu = float(np.clip(-1.2 + plan.macro_intent.depth_offset_db, -4.0, 1.5))
    err_k_vi = target_k_vi_lu - tel0.k_vi_lu
    err_mid = plan.target_mid_margin_db - tel0.mid_margin_db
    base_place_db = float(np.clip(0.65 * err_k_vi + 0.35 * err_mid, -10.0, 10.0))
    if plan.feature_flags.is_v11_3:
        base_place_db = round(base_place_db, 2)  # the exported Vocal Bus fader
    vocal_placed = (vocal_bus.astype(np.float64) * (10.0 ** (base_place_db / 20.0))).astype(np.float32)

    # Re-measure frame forwardness at placed level and compute smooth slew-limited distance-lock automation
    _tel1, fwd_placed = measure_perceived_distance(
        vocal_placed,
        direct_ch * (10.0 ** (base_place_db / 20.0)),
        inst_work,
        sr,
        weights=cue_weights,
        target_mid_margin_db=plan.target_mid_margin_db,
        target_micro_dyn_db=plan.target_output_micro_dyn_db,
        backing_diffuse_ratio=diag.backing.diffuse_energy_ratio,
        compute_extensions=False,
    )
    hop_s = 0.050
    # Compute 50ms vocal-active mask so silent/breakdown gaps NEVER drag automation median down!
    rms_50 = _frame_rms_db(lead_dry.astype(np.float64), sr, win_ms=100.0, hop_ms=50.0)
    m_len = min(fwd_placed.size, rms_50.size)
    fwd_p = fwd_placed[:m_len].astype(np.float64)
    r50 = rms_50[:m_len]
    act_50 = r50 > (float(np.percentile(r50, 95)) - 22.0)
    if int(np.count_nonzero(act_50)) < 4:
        act_50 = np.ones(m_len, dtype=bool)

    # Center strictly on vocal-active frames and neutralize silent frames to 0.0 dB before smoothing
    med_act = float(np.median(fwd_p[act_50]))
    fwd_act_centered = np.where(act_50, fwd_p - med_act, 0.0)
    # Smooth with 0.8s moving window so automation reacts to musical phrases, not syllables
    k_win = max(3, round(0.8 / hop_s))
    fwd_smooth = np.convolve(fwd_act_centered, np.ones(k_win) / float(k_win), mode="same")
    raw_auto_db = -float(plan.macro_intent.distance_lock_strength) * 0.70 * fwd_smooth
    auto_frames_db = _slew_limit_curve(
        raw_auto_db,
        hop_s=hop_s,
        max_slew_db_per_s=plan.max_slew_db_per_s,
        max_abs_db=plan.max_automation_db,
    )
    if plan.feature_flags.space_diffuse_match_v2:
        # v11.3: per bar, against the main arrangement, no lifts in breakdowns, no flat tops
        lane = distance_automation_db(
            np.mean(vocal_placed, axis=0),
            _to_mono(inst_work),
            sr,
            tempo_bpm=diag.tempo_bpm,
            follow=float(plan.macro_intent.distance_lock_strength) * K2.DISTANCE_FOLLOW_SCALE,
            max_abs_db=plan.max_automation_db,
            max_slew_db_per_s=plan.max_slew_db_per_s,
        )
        auto_frames_db, hop_s = lane.values_db, lane.hop_s
        stage_log.append({"stage": "distance_automation_v2", **lane.stats})

    # Upsample frame automation smoothly to sample rate and apply to vocal_placed
    t_frames = np.arange(auto_frames_db.size, dtype=np.float64) * hop_s
    t_samps = np.arange(n, dtype=np.float64) / float(sr)
    gf_auto_points: list[tuple[float, float]] | None = None
    lead_auto = lead_dry
    if gf:
        # Pass 2 (render = .song graph): distance automation on the Lead track volume (the exact
        # piecewise-linear points exported), post-fader sends and sidechain keys from that Lead,
        # Vocal Bus glue, then the placement on the Vocal Bus fader.
        t_p2 = time.perf_counter()
        gf_auto_points = s1_auto.simplify_automation_points(t_frames, auto_frames_db, tol_db=0.12)
        auto_samp_db = s1_auto.eval_piecewise_linear_db(t_samps, gf_auto_points)
        lead_auto = (lead_dry.astype(np.float64) * (10.0 ** (auto_samp_db / 20.0))).astype(np.float32)
        fx_sum, fx_meta, _f2, _t2 = _gf_fx_returns(
            pp, plan, diag, lead_auto, sr, faders=gf_faders, duck_thr=gf_duck_thr, collector=collector, pan_gain=pan_g
        )
        lead_auto_ch = lead_auto.astype(np.float64) * pan_g
        bus_in = (np.stack([lead_auto_ch, lead_auto_ch], axis=0) + fx_sum).astype(np.float32)
        if par_spec is not None:
            par_ret, fx_meta[par_spec.key], _s = _gf_parallel_mid(
                pp, par_spec, lead_auto, sr, pan_gain=pan_g, frozen=par_settings, collector=collector
            )
            bus_in = (np.stack([lead_auto_ch, lead_auto_ch], axis=0) + par_ret + fx_sum).astype(np.float32)
        for plug_b in bus_glue_plugs:
            bus_in = v8_chain.run_plugin(plug_b, bus_in, sr)
        vocal_final = (bus_in.astype(np.float64) * (10.0 ** (base_place_db / 20.0))).astype(np.float32)
        stage_log.append({
            "stage": "graph_first_pass2",
            "automation_points": len(gf_auto_points),
            "vocal_bus_fader_db": round(base_place_db, 2),
            "elapsed_s": round(time.perf_counter() - t_p2, 2),
        })
    else:
        auto_samp_db = np.interp(t_samps, t_frames, auto_frames_db) if auto_frames_db.size > 1 else np.zeros(n)
        vocal_final = (vocal_placed.astype(np.float64) * (10.0 ** (auto_samp_db[None, :] / 20.0))).astype(np.float32)

    # ------------------------------------------------------------------
    # 5. Backing (Untouched by default — vocal-first discipline!) + Master Bus
    # ------------------------------------------------------------------
    if plan.backing_ducking_enabled:
        inst_final = _apply_light_backing_collision_duck(inst_work, lead_dry, sr, max_db=0.9)
    else:
        inst_final = inst_work

    mix_sum = (inst_final.astype(np.float64) + vocal_final.astype(np.float64)).astype(np.float32)
    harmony_meta: list[dict[str, Any]] = []
    harm_bus = None
    if harmony_lanes:
        n_h = min(n, auto_samp_db.size)
        pocket_hz = diag.lowmid_snr.presence_pocket_hz if diag.lowmid_snr is not None else 0.0
        heard = direct_ch[:n_h].astype(np.float64) * (10.0 ** ((base_place_db + auto_samp_db[:n_h]) / 20.0))
        lead_heard_lufs = _measure_active_lufs_mono(heard, sr)
        harm_bus, harmony_meta, harm_log = _render_harmony(
            pp,
            harmony_lanes,
            sr,
            n,
            lane_pan_g,
            lead_heard_lufs,
            staged=bool(plan.feature_flags.harmony_role_staging),
            level_offset_db=harmony_level_offset_db,
            collector=collector,
            level_budget=bool(plan.feature_flags.harmony_level_budget),
            masking_refs=(vocal_final, inst_final, lead_chain_input),
            polish_pocket_hz=(
                (pocket_hz if pocket_hz > 0.0 else float(K2.HARMONY_POCKET_DEFAULT_HZ)) if plan.feature_flags.harmony_bus_polish else None
            ),
        )
        stage_log.append({"stage": "harmony_lanes", "lead_heard_lufs": round(lead_heard_lufs, 2), **harm_log, "lanes": harmony_meta})
        mix_sum = (mix_sum.astype(np.float64) + harm_bus).astype(np.float32)

    # Final distance telemetry on the real rendered mix.
    # The 2nd positional dry arg stays as before (legacy spatial_dryness_db compatibility); Stage 1
    # direct dry/wet measurements use the placed + automated dry and the pre-bus FX return.
    n_meas = min(lead_dry.size, fx_sum.shape[1], auto_samp_db.size)
    meas_gain = 10.0 ** ((base_place_db + auto_samp_db[:n_meas]) / 20.0)
    if gf:
        # pass-2 returns already carry the automation; only the Vocal Bus fader is left to apply
        fx_meas = fx_sum[:, :n_meas] * (10.0 ** (base_place_db / 20.0))
    else:
        fx_meas = fx_sum[:, :n_meas] * meas_gain[None, :]
    final_tel, _ = measure_perceived_distance(
        vocal_final,
        direct_ch * (10.0 ** (base_place_db / 20.0)),
        inst_final,
        sr,
        weights=cue_weights,
        target_mid_margin_db=plan.target_mid_margin_db,
        target_micro_dyn_db=plan.target_output_micro_dyn_db,
        backing_diffuse_ratio=diag.backing.diffuse_energy_ratio,
        automation_curve_db=auto_frames_db,
        fx_wet_stereo=fx_meas,
        raw_vocal_mono=v_raw,
        direct_dry_mono=direct_ch[:n_meas].astype(np.float64) * meas_gain,
    )

    # Transparent Master Glue & True Peak Limiter
    master = mix_sum
    for st in plan.master_stages:
        plug_m, rec_m = pp.acquire(st.plugin_key)
        if st.role == "master_bus_glue":
            configure_softube_vca(
                plug_m,
                threshold_db=-16.0,
                ratio=float(st.params.get("ratio", 2.0)),
                attack_norm=float(st.params.get("attack_norm", 2.1)),
                release_norm=float(st.params.get("release_norm", 0.7)),
                sc_hpf_hz=float(st.params.get("sc_hpf_hz", 110.0)),
                output_db=0.0,
                dry_wet=50.0,
                output_drive=0.1,
            )
            master = v8_chain.run_plugin(plug_m, master, sr)
            stage_log.append({"slot_id": st.slot_id, "role": st.role, "plugin": st.plugin_key, **rec_m})
            if collector is not None:
                collector.capture_plugin(CH_MASTER, st.role, st.plugin_key, plug_m)
        elif st.role == "master_true_peak_limiter":
            # Push cleanly to commercial target LUFS (-9.8 LUFS) before Wave Breaker -0.8 dBTP safety
            cur_m_lufs = _measure_active_lufs_stereo(master, sr)
            push_db = float(np.clip(MASTER_TARGET_LUFS - cur_m_lufs, -6.0, 10.0)) if np.isfinite(cur_m_lufs) else 0.0
            thr = float(st.params.get("threshold_db", -0.8))
            for k, v in (("bypass", False), ("threshold", thr)):
                if k in plug_m.parameters:
                    with contextlib.suppress(Exception):
                        set_vst3_param_strict(plug_m, k, v)
            if gf and "drive_db" in plug_m.parameters:
                # Graph-First: the push lives in Wave Breaker's own Drive (exported with the preset)
                push_db = float(np.clip(push_db, -10.0, 10.0))
                set_vst3_param_strict(plug_m, "drive_db", round(push_db, 2))
                master = v8_chain.run_plugin(plug_m, master, sr)
            else:
                master_in = (master.astype(np.float64) * (10.0 ** (push_db / 20.0))).astype(np.float32)
                master = v8_chain.run_plugin(plug_m, master_in, sr)
                # Hard safety clip guard at -0.5 dBFS
                pk = float(np.max(np.abs(master))) + 1e-12
                if pk > 0.944:
                    master = (master * (0.944 / pk)).astype(np.float32)
            stage_log.append({"slot_id": st.slot_id, "role": st.role, "plugin": st.plugin_key, "push_db": round(push_db, 2), **rec_m})
            if collector is not None:
                collector.capture_plugin(CH_MASTER, st.role, st.plugin_key, plug_m)

    # Loudness-matched -14.0 LUFS listening copy (for zero-bias human A/B comparison!)
    m_lufs = _measure_active_lufs_stereo(master, sr)
    l14_gain_db = float(np.clip(-14.0 - m_lufs, -16.0, 12.0)) if np.isfinite(m_lufs) else 0.0
    master_14 = (master.astype(np.float64) * (10.0 ** (l14_gain_db / 20.0))).astype(np.float32)
    pk14 = float(np.max(np.abs(master_14))) + 1e-12
    if pk14 > 0.96:
        master_14 = (master_14 * (0.96 / pk14)).astype(np.float32)

    return {
        "master": master,
        "master_14lufs": master_14,
        "vocal_bus": vocal_final,
        "lead_dry": lead_dry,
        "inst_final": inst_final,
        "base_place_db": round(base_place_db, 2),
        "lead_in_gain_db": lead_in_gain_db,
        "inst_in_gain_db": round(inst_gain_db, 2),
        "auto_times_s": t_frames,
        "auto_values_db": auto_frames_db,
        "fx_meta": fx_meta,
        "distance": final_tel,
        "stage_log": stage_log,
        "graph_first": gf,
        "lead_chain_input": lead_chain_input,
        "lead_staged": lead_staged,
        "lead_on_bus": lead_on_bus,
        "ride": ride_info,
        "harmony": harmony_meta,
        "harmony_bus": None if harm_bus is None else harm_bus.astype(np.float32),
        "lead_auto_points_s": gf_auto_points,
        "vocal_bus_fader_db": round(base_place_db, 2) if gf else None,
    }
