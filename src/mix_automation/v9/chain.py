"""v9.11.0 deterministic, guardrail-bounded multi-plugin VST3 processing chain.

v9.11.0 upgrades over v9.10.0:
  - Protects syllable articulation & 粒立ち: Soothe2 low-cut raised to 2.2 kHz (bite sens 1.2 dB),
    CLA-76 parallel switched to punchy 4:1 / slower attack 2.5, kHs Clipper off by default
    (and peak-referenced p99.98 if explicitly enabled so it never shaves 6-7 dB).
  - Separates quiet intro/outro sections from normal verse fader calibration so normal verses
    are never dragged down while quiet sections ride smoothly via `.envelopex`.
  - Seats the vocal naturally inside the backing's acoustic stage via shorter early-room
    pre-delay (8 ms), lighter room ducking (<= 1.2 dB), and warm high-passed returns.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import suppress
from typing import TYPE_CHECKING, Any

import numpy as np

from mix_automation.config.plugin_registry import get_plugin_map
from mix_automation.dsp.vst3_adapter import (
    configure_clean_plate_r2,
    configure_early_room_phoenix,
    configure_khs_dual_delay_spot,
    configure_rx10_voice_denoise,
    configure_slick_eq,
    configure_softube_saturation,
    configure_softube_vca,
    configure_soothe2_precision,
    configure_uad_la2a,
    configure_uad_pultec,
    set_vst3_param_strict,
)
from mix_automation.v8 import chain as v8_chain
from mix_automation.v8 import correction_eq as ceq
from mix_automation.v8 import dsp as v8_dsp
from mix_automation.v9 import dsp as v9_dsp
from mix_automation.v9.config import AblationFlags, V9Profile, density_blend_factor
from mix_automation.v9.plugin_slots import (
    PresetCollector,
    V9PluginRack,
    is_mono_only_plugin,
    lead_mono_plugin_key,
)


def _run_plug(plug: Any, x: np.ndarray, sr: int, *, mono_only: bool = False) -> np.ndarray:
    """Run a VST3 plugin safely on 1D mono or 2D stereo audio (true 1ch for Mono-only Waves)."""
    a = np.asarray(x, dtype=np.float32)
    if mono_only and a.ndim == 1:
        y = plug(a[None, :], sr, reset=True)
        y_arr = np.asarray(y, dtype=np.float32)
        y_1d = y_arr[0] if y_arr.ndim == 2 else y_arr
        return v8_chain.fit_len(y_1d, a.shape[-1])
    return v8_chain.run_plugin(plug, a, sr)


if TYPE_CHECKING:
    from mix_automation.v8.sections import SectionMap

LEAD_WORK_LEVEL_DB = v8_chain.LEAD_WORK_LEVEL_DB
INST_WORK_LUFS = v8_chain.INST_WORK_LUFS
MIX_WORK_LUFS = v8_chain.MIX_WORK_LUFS
MASTER_SAT_TYPE = v8_chain.MASTER_SAT_TYPE
MASTER_GLUE_KW = v8_chain.MASTER_GLUE_KW
MASTER_LIMITER_THRESHOLD_DB = v8_chain.MASTER_LIMITER_THRESHOLD_DB

CH_LEAD = "Vocal Lead"
CH_LEAD_VERSE = "Lead A (Verse)"
CH_LEAD_PRECHORUS = "Lead B (Pre-Chorus)"
CH_LEAD_CHORUS = "Lead C (Chorus)"
ROLE_CHANNEL_NAMES: dict[str, str] = {
    "verse": CH_LEAD_VERSE,
    "prechorus": CH_LEAD_PRECHORUS,
    "chorus": CH_LEAD_CHORUS,
}
CH_FX_PAR_COMP = "FX Parallel Comp"
CH_FX_MID_SAT = "FX Mid Saturation"
CH_FX_DOUBLER = "FX Doubler"
CH_FX_ROOM = "FX Room"
CH_FX_PLATE = "FX Plate"
CH_FX_DELAY = "FX Delay"
CH_VOCAL_BUS = "Vocal Bus"
CH_MASTER = "メイン"


def _build_fx_filter_eq_cfg(
    *,
    hpf_hz: float | None = None,
    lpf_hz: float | None = None,
    mid_cut_db: float | None = None,
    high_shelf: tuple[float, float] | None = None,
    bell: tuple[float, float, float] | None = None,
    note: str = "",
) -> dict[str, Any]:
    """Construct a validated `Persistent Q` filter config for FX return channels."""
    bands: list[dict[str, Any]] = []
    idx = 1
    if hpf_hz is not None:
        bands.append(
            {
                "band": idx,
                "enabled": True,
                "type": "Highpass",
                "frequency_hz": float(hpf_hz),
                "gain_db": 0.0,
                "q": 0.7,
                "slope_db_oct": 18.0,
                "placement": "Stereo",
                "extra": {},
            }
        )
        idx += 1
    if lpf_hz is not None:
        bands.append(
            {
                "band": idx,
                "enabled": True,
                "type": "Lowpass",
                "frequency_hz": float(lpf_hz),
                "gain_db": 0.0,
                "q": 0.7,
                "slope_db_oct": 18.0,
                "placement": "Stereo",
                "extra": {},
            }
        )
        idx += 1
    if mid_cut_db is not None and abs(mid_cut_db) > 0.05:
        bands.append(
            {
                "band": idx,
                "enabled": True,
                "type": "HighShelf",
                "frequency_hz": 40.0,
                "gain_db": float(mid_cut_db),
                "q": 0.5,
                "slope_db_oct": None,
                "placement": "Mid",
                "extra": {},
            }
        )
        idx += 1
    if high_shelf is not None and abs(high_shelf[1]) > 0.05:
        bands.append(
            {
                "band": idx,
                "enabled": True,
                "type": "HighShelf",
                "frequency_hz": float(high_shelf[0]),
                "gain_db": float(high_shelf[1]),
                "q": 0.7,
                "slope_db_oct": None,
                "placement": "Stereo",
                "extra": {},
            }
        )
        idx += 1
    if bell is not None and abs(bell[1]) > 0.05:
        bands.append(
            {
                "band": idx,
                "enabled": True,
                "type": "Peaking",
                "frequency_hz": float(bell[0]),
                "gain_db": float(bell[1]),
                "q": float(bell[2]),
                "slope_db_oct": None,
                "placement": "Stereo",
                "extra": {},
            }
        )
    return ceq.validate(
        {
            "format": ceq.FORMAT,
            "voice": ceq.DEFAULT_VOICE,
            "plugin": ceq.PLUGIN,
            "source": {"note": note or "v9 FX channel filter"},
            "global": {},
            "bands": bands,
        }
    )


def _capture_pq_filter(
    collector: PresetCollector | None,
    channel: str,
    role: str,
    *,
    hpf_hz: float | None = None,
    lpf_hz: float | None = None,
    mid_cut_db: float | None = None,
    high_shelf: tuple[float, float] | None = None,
    bell: tuple[float, float, float] | None = None,
    note: str = "",
) -> None:
    if collector is None:
        return
    pmap = get_plugin_map()
    plug, _ = v8_chain.load_stage_plugin(pmap["persistent_q"])
    if "output_gain" in plug.parameters:
        set_vst3_param_strict(plug, "output_gain", 0.0)
    cfg = _build_fx_filter_eq_cfg(
        hpf_hz=hpf_hz,
        lpf_hz=lpf_hz,
        mid_cut_db=mid_cut_db,
        high_shelf=high_shelf,
        bell=bell,
        note=note,
    )
    ceq.write_to_plugin(plug, cfg)
    collector.capture_plugin(
        channel,
        role,
        "persistent_q",
        plug,
        meta={
            "hpf_hz": hpf_hz,
            "lpf_hz": lpf_hz,
            "mid_cut_db": mid_cut_db,
            "high_shelf": list(high_shelf) if high_shelf else None,
            "bell": list(bell) if bell else None,
        },
    )


def _apply_high_shelf_stereo(audio: np.ndarray, sr: int, freq_hz: float, gain_db: float) -> np.ndarray:
    """RBJ smooth high-shelf filter matching Persistent Q HighShelf on FX returns."""
    from scipy import signal

    if abs(gain_db) < 0.05:
        return np.asarray(audio, dtype=np.float32)
    a = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * np.pi * min(float(freq_hz), 0.45 * sr) / float(sr)
    cw, sw = float(np.cos(w0)), float(np.sin(w0))
    alpha = sw / np.sqrt(2.0)
    s2a = 2.0 * np.sqrt(a) * alpha
    b0 = a * ((a + 1.0) + (a - 1.0) * cw + s2a)
    b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cw)
    b2 = a * ((a + 1.0) + (a - 1.0) * cw - s2a)
    a0 = (a + 1.0) - (a - 1.0) * cw + s2a
    a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cw)
    a2 = (a + 1.0) - (a - 1.0) * cw - s2a
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    return signal.sosfilt(sos, np.asarray(audio, dtype=np.float64), axis=-1).astype(np.float32)


def v9_lead_clean(
    lead: np.ndarray,
    sr: int,
    log: v8_chain.StageLog,
) -> tuple[np.ndarray, np.ndarray]:
    """Input trim -> light RX De-click -> light RX De-noise (before section detection)."""
    pmap = get_plugin_map()
    x, g0 = v8_chain._level_to(lead, sr, LEAD_WORK_LEVEL_DB)
    log.add(
        {
            "stage": "lead_input_trim",
            "plugin": None,
            "gain_db": round(g0, 3),
            "target_active_dbfs": LEAD_WORK_LEVEL_DB,
        }
    )
    mask = v8_dsp.active_mask(x, sr)

    plug, rec = v8_chain.load_stage_plugin(pmap["rx10_mouth_declick"])
    before = v8_chain._snapshot(plug)
    set_vst3_param_strict(plug, "global_bypass", False)
    set_vst3_param_strict(plug, "output_clicks_only", False)
    set_vst3_param_strict(plug, "sensitivity", 4.0)
    rec["params"] = v8_chain._changed(before, plug) | {"sensitivity": str(plug.sensitivity)}
    y = v8_chain.run_plugin(plug, x, sr)
    rec["measured"] = {"level_change_db": round(-v8_dsp.gr_db(x, y, mask, sr), 3)}
    log.add({"stage": "lead_mouth_declick", **rec})
    x = y

    plug, rec = v8_chain.load_stage_plugin(pmap["rx10_voice_denoise"])
    before = v8_chain._snapshot(plug)
    configure_rx10_voice_denoise(plug, reduction_db=3.5)
    rec["params"] = v8_chain._changed(before, plug)
    y = v8_chain.run_plugin(plug, x, sr)
    rec["measured"] = {"level_change_db": round(-v8_dsp.gr_db(x, y, mask, sr), 3)}
    log.add({"stage": "lead_voice_denoise", **rec})
    return y, v8_dsp.active_mask(y, sr)


def v9_lead_micro_level(
    lead_clean: np.ndarray,
    smap: SectionMap | None,
    sr: int,
    profile: V9Profile,
    log: v8_chain.StageLog,
    *,
    inst_stereo: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Section-local consonant-safe syllable micro-levelling + pre-EQ active-level trim."""
    spans = None if smap is None else [(float(s["t0"]), float(s["t1"])) for s in smap.sections]
    x, micro_stats = v9_dsp.syllable_micro_level(
        lead_clean,
        sr=sr,
        strength=profile.micro_level_strength,
        max_cut_db=profile.micro_level_max_cut_db,
        max_boost_db=profile.micro_level_max_boost_db,
        section_spans=spans,
        inst_stereo=inst_stereo,
    )
    log.add(
        {
            "stage": "lead_syllable_micro_level",
            "plugin": None,
            "dsp": "v9.dsp.syllable_micro_level",
            **micro_stats,
        }
    )
    x, g_post = v8_chain._level_to(x, sr, LEAD_WORK_LEVEL_DB)
    log.add({"stage": "lead_pre_eq_trim", "plugin": None, "gain_db": round(g_post, 3)})
    return x, v8_dsp.active_mask(x, sr), micro_stats


def _calibrate_rcomp(
    plug: Any,
    x: np.ndarray,
    mask: np.ndarray,
    sr: int,
    ratio: float,
    attack_ms: float,
    release_ms: float,
    target_gr_db: float,
    rec0: dict[str, Any],
    *,
    apply_unity_makeup: bool = True,
    mono_only: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Calibrate Waves RCompressor to an exact safe GR target (+ optional unity makeup)."""
    for key, val in (
        ("bypass", False),
        ("mix", 100.0),
        ("ratio", float(ratio)),
        ("attack", float(attack_ms)),
        ("release", float(release_ms)),
        ("gain", 0.0),
        ("threshold", v8_chain.RCOMP_NEUTRAL_THR_DB),
    ):
        set_vst3_param_strict(plug, key, val)
    neutral = _run_plug(plug, x, sr, mono_only=mono_only)
    act_in, _ = v8_dsp.p56_threshold_db(x, sr)
    lo = float(np.clip(act_in - 22.0, *v8_chain.RCOMP_THR_RANGE_DB))
    hi = float(np.clip(act_in + 8.0, *v8_chain.RCOMP_THR_RANGE_DB))

    def render(thr: float) -> np.ndarray:
        set_vst3_param_strict(plug, "threshold", float(thr))
        return _run_plug(plug, x, sr, mono_only=mono_only)

    cal = v8_dsp.calibrate(
        render,
        lambda y_: v8_chain._static_gain_comp_gr(x, y_, neutral, mask, sr),
        float(target_gr_db),
        lo,
        hi,
        iters=4,
        tol=0.2,
    )
    set_vst3_param_strict(plug, "threshold", float(cal.value))
    out_audio = cal.audio
    makeup_db = 0.0
    if apply_unity_makeup and cal.measured > 0.05:
        makeup_db = float(np.clip(cal.measured, 0.0, 12.0))
        set_vst3_param_strict(plug, "gain", round(makeup_db, 2))
        out_audio = (cal.audio * (10.0 ** (makeup_db / 20.0))).astype(np.float32)

    rec = {
        **rec0,
        "params": {
            key: str(getattr(plug, key))
            for key in ("threshold", "ratio", "attack", "release", "gain", "mix")
        },
        "calibration": cal.summary(),
        "measured": {
            "gr_db": round(cal.measured, 3),
            "target_gr_db": round(float(target_gr_db), 3),
            "makeup_db": round(makeup_db, 2),
            "input_active_db": round(act_in, 2),
        },
    }
    return out_audio, rec


def _calibrate_c1(
    plug: Any,
    x: np.ndarray,
    mask: np.ndarray,
    sr: int,
    ratio: float,
    attack_ms: float,
    release_ms: float,
    target_gr_db: float,
    rec0: dict[str, Any],
    *,
    mono_only: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Calibrate Waves C1 comp to an exact safe GR target + unity makeup."""
    for key, val in (
        ("bypass", False),
        ("ratio", float(ratio)),
        ("attack", float(attack_ms)),
        ("release", float(release_ms)),
        ("makeup", 0.0),
        ("threshold", 0.0),
    ):
        if key in plug.parameters:
            set_vst3_param_strict(plug, key, val)
    neutral = _run_plug(plug, x, sr, mono_only=mono_only)
    act_in, _ = v8_dsp.p56_threshold_db(x, sr)
    lo = float(np.clip(act_in - 22.0, -60.0, 0.0))
    hi = float(np.clip(act_in + 8.0, -60.0, 0.0))

    def render(thr: float) -> np.ndarray:
        set_vst3_param_strict(plug, "threshold", float(thr))
        return _run_plug(plug, x, sr, mono_only=mono_only)

    cal = v8_dsp.calibrate(
        render,
        lambda y_: v8_chain._static_gain_comp_gr(x, y_, neutral, mask, sr),
        float(target_gr_db),
        lo,
        hi,
        iters=4,
        tol=0.2,
    )
    set_vst3_param_strict(plug, "threshold", float(cal.value))
    makeup_db = float(np.clip(cal.measured, 0.0, 12.0))
    if "makeup" in plug.parameters and makeup_db > 0.05:
        set_vst3_param_strict(plug, "makeup", round(makeup_db, 2))
    out_audio = (cal.audio * (10.0 ** (makeup_db / 20.0))).astype(np.float32)

    rec = {
        **rec0,
        "params": {
            key: str(getattr(plug, key))
            for key in ("threshold", "ratio", "attack", "release", "makeup")
            if key in plug.parameters
        },
        "calibration": cal.summary(),
        "measured": {
            "gr_db": round(cal.measured, 3),
            "target_gr_db": round(float(target_gr_db), 3),
            "makeup_db": round(makeup_db, 2),
            "input_active_db": round(act_in, 2),
        },
    }
    return out_audio, rec


def _calibrate_vca(
    plug: Any,
    x: np.ndarray,
    mask: np.ndarray,
    sr: int,
    ratio: float,
    attack_norm: float,
    release_norm: float,
    target_gr_db: float,
    rec0: dict[str, Any],
    *,
    apply_unity_makeup: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Calibrate Softube VCA Compressor to an exact safe GR target + optional unity makeup."""
    before = v8_chain._snapshot(plug)
    vca_kw = {
        "ratio": float(ratio),
        "attack_norm": float(attack_norm),
        "release_norm": float(release_norm),
        "sc_hpf_hz": 120.0,
        "output_db": 0.0,
        "dry_wet": 100.0,
        "output_drive": 0.1,
    }
    configure_softube_vca(plug, threshold_db=10.0, **vca_kw)
    neutral = v8_chain.run_plugin(plug, x, sr)

    def render(thr: float) -> np.ndarray:
        set_vst3_param_strict(plug, "compression_db", float(thr))
        return v8_chain.run_plugin(plug, x, sr)

    cal = v8_dsp.calibrate(
        render,
        lambda y_: v8_chain._static_gain_comp_gr(x, y_, neutral, mask, sr),
        float(target_gr_db),
        -38.0,
        -6.0,
    )
    set_vst3_param_strict(plug, "compression_db", float(cal.value))
    makeup_db = 0.0
    out_audio = cal.audio
    if apply_unity_makeup and cal.measured > 0.05:
        # Measure true end-to-end active stereo K-LUFS drop (matches solve_vocal_balance_gain_db
        # & perceptual_audit energy weighting, avoiding +1 LU drift on dynamic vocals).
        from mix_automation.v9 import perceptual_metrics as _v9_pm

        x2 = np.asarray(x, dtype=np.float64)
        x2 = np.stack([x2, x2]) if x2.ndim == 1 else x2
        y2 = np.asarray(cal.audio, dtype=np.float64)
        y2 = np.stack([y2, y2]) if y2.ndim == 1 else y2
        n_m = min(x2.shape[1], y2.shape[1])
        sm = _v9_pm._active_sample_mask_from_frames(mask, n_m)
        if int(np.count_nonzero(sm)) >= sr // 8:
            kx = v8_dsp.k_weight(x2[:, :n_m], sr)
            ky = v8_dsp.k_weight(y2[:, :n_m], sr)
            true_drop_db = float(
                v8_dsp.lufs_ungated(float(np.sum(np.mean(kx[:, sm] ** 2, axis=1))))
                - v8_dsp.lufs_ungated(float(np.sum(np.mean(ky[:, sm] ** 2, axis=1))))
            )
        else:
            true_drop_db = float(v8_dsp.gr_db(x, cal.audio, mask, sr))
        raw_mk = true_drop_db if np.isfinite(true_drop_db) else float(cal.measured)
        makeup_db = float(np.clip(raw_mk, 0.0, 12.0))
        set_vst3_param_strict(plug, "output_db", round(makeup_db, 2))
        out_audio = (cal.audio * (10.0 ** (makeup_db / 20.0))).astype(np.float32)

    rec = {
        **rec0,
        "params": v8_chain._changed(before, plug),
        "calibration": cal.summary(),
        "measured": {
            "gr_db": round(cal.measured, 3),
            "target_gr_db": round(float(target_gr_db), 3),
            "makeup_db": round(makeup_db, 2),
        },
    }
    return out_audio, rec


def _calibrate_cla76_gr(
    plug: Any,
    x: np.ndarray,
    mask: np.ndarray,
    sr: int,
    target_gr_db: float,
    *,
    ratio: str = "4 ",
    attack: float = 2.5,
    release: float = 7.0,
) -> v8_dsp.CalibResult:
    """Calibrate CLA-76 input knob to `target_gr_db` using ONLY verified plugin parameters."""
    for key, val in (
        ("bypass", False),
        ("comp_off", "Cmp On "),
        ("ratio", ratio),
        ("mix", 100.0),
        ("attack", float(attack)),
        ("release", float(release)),
    ):
        set_vst3_param_strict(plug, key, val)

    ref_in_db = -48.0
    set_vst3_param_strict(plug, "input", ref_in_db)
    ref_low = v8_chain.run_plugin(plug, x, sr)
    holder = {"inp": ref_in_db}

    def render(inp_db: float) -> np.ndarray:
        holder["inp"] = float(inp_db)
        set_vst3_param_strict(plug, "input", float(inp_db))
        return v8_chain.run_plugin(plug, x, sr)

    def measure(y_: np.ndarray) -> float:
        ref_scaled = ref_low * (10.0 ** ((holder["inp"] - ref_in_db) / 20.0))
        return max(0.0, v8_dsp.gr_db(ref_scaled, y_, mask, sr))

    return v8_dsp.calibrate(render, measure, float(target_gr_db), -34.0, -4.0, iters=4, tol=0.5)


def _calibrate_la2a_gr(
    plug: Any,
    x: np.ndarray,
    neutral: np.ndarray,
    mask: np.ndarray,
    sr: int,
    target_gr_db: float,
) -> v8_dsp.CalibResult:
    def render(pr: float) -> np.ndarray:
        set_vst3_param_strict(plug, "peak_reduct", round(pr))
        return v8_chain.run_plugin(plug, x, sr)

    return v8_dsp.calibrate(
        render,
        lambda y_: v8_chain._static_gain_comp_gr(x, y_, neutral, mask, sr),
        float(target_gr_db),
        10.0,
        85.0,
        iters=4,
        tol=0.2,
    )


def _calibrate_cla3a_gr(
    plug: Any,
    x: np.ndarray,
    mask: np.ndarray,
    sr: int,
    target_gr_db: float,
    *,
    mono_only: bool = False,
) -> v8_dsp.CalibResult:
    """Calibrate Waves CLA-3A peak_reduction knob to `target_gr_db`."""
    for key, val in (
        ("bypass", False),
        ("mix", 100.0),
        ("gain", 5.0),
        ("peak_reduction", 0.0),
    ):
        if key in plug.parameters:
            set_vst3_param_strict(plug, key, val)
    neutral = _run_plug(plug, x, sr, mono_only=mono_only)

    def render(pr: float) -> np.ndarray:
        set_vst3_param_strict(plug, "peak_reduction", round(float(pr), 2))
        return _run_plug(plug, x, sr, mono_only=mono_only)

    return v8_dsp.calibrate(
        render,
        lambda y_: v8_chain._static_gain_comp_gr(x, y_, neutral, mask, sr),
        float(target_gr_db),
        0.5,
        9.5,
        iters=4,
        tol=0.25,
    )


def _run_level_comp_slot(
    plugin_key: str,
    slot_num: int,
    x: np.ndarray,
    mask: np.ndarray,
    sr: int,
    ratio: float,
    target_gr: float,
    attack_ms: float,
    release_ms: float,
    log: v8_chain.StageLog,
    collector: PresetCollector | None,
    *,
    channel: str = CH_LEAD,
    stage_prefix: str = "lead",
    use_stereo_bus: bool = False,
) -> np.ndarray:
    if plugin_key == "none":
        return x
    pmap = get_plugin_map()
    actual_key = plugin_key if use_stereo_bus else lead_mono_plugin_key(plugin_key)
    mono_only = False if use_stereo_bus else is_mono_only_plugin(actual_key)
    plug, rec0 = v8_chain.load_stage_plugin(pmap[actual_key])
    if plugin_key == "waves_rcomp":
        y, rec = _calibrate_rcomp(
            plug, x, mask, sr, ratio, attack_ms, release_ms, target_gr, rec0, mono_only=mono_only
        )
    elif plugin_key == "waves_c1":
        y, rec = _calibrate_c1(
            plug, x, mask, sr, ratio, attack_ms, release_ms, target_gr, rec0, mono_only=mono_only
        )
    elif plugin_key == "vca_compressor":
        atk_norm = float(np.clip(attack_ms / 24.0, 0.35, 1.2))
        rel_norm = float(np.clip(release_ms / 110.0, 0.45, 1.5))
        y, rec = _calibrate_vca(plug, x, mask, sr, ratio, atk_norm, rel_norm, target_gr, rec0)
    else:
        raise ValueError(f"unsupported level_comp plugin: {plugin_key!r}")

    log.add({"stage": f"{stage_prefix}_level_comp{slot_num}", **rec})
    if collector is not None:
        collector.capture_plugin(
            channel, f"level_comp{slot_num}", actual_key, plug, meta=rec.get("measured")
        )
    y_norm, _ = v8_chain._level_to(y, sr, LEAD_WORK_LEVEL_DB)
    return y_norm


def _run_body_comp_slot(
    plugin_key: str,
    x: np.ndarray,
    mask: np.ndarray,
    chorus_env: np.ndarray | None,
    sr: int,
    profile: V9Profile,
    log: v8_chain.StageLog,
    collector: PresetCollector | None,
    *,
    channel: str = CH_LEAD,
    stage_prefix: str = "lead",
    target_gr_override: float | None = None,
    use_stereo_bus: bool = False,
) -> np.ndarray:
    if plugin_key == "none":
        return x
    pmap = get_plugin_map()
    actual_key = plugin_key if use_stereo_bus else lead_mono_plugin_key(plugin_key)
    mono_only = False if use_stereo_bus else is_mono_only_plugin(actual_key)
    plug, rec = v8_chain.load_stage_plugin(pmap[actual_key])
    gr_other = float(target_gr_override if target_gr_override is not None else profile.la2a_gr_other_db)
    gr_chorus_tgt = float(
        target_gr_override if target_gr_override is not None else profile.la2a_gr_chorus_db
    )

    if plugin_key == "uad_la2a":
        configure_uad_la2a(plug, peak_reduct=0.0, gain=35.0, mode="Comp")
        neutral = v8_chain.run_plugin(plug, x, sr)
        cal_other = _calibrate_la2a_gr(plug, x, neutral, mask, sr, gr_other)
        chorus_makeup_db = 0.0
        if chorus_env is not None and abs(gr_chorus_tgt - gr_other) > 0.15:
            cal_chorus = _calibrate_la2a_gr(plug, x, neutral, mask, sr, gr_chorus_tgt)
            act_o, _ = v8_dsp.p56_threshold_db(cal_other.audio, sr)
            act_c, _ = v8_dsp.p56_threshold_db(cal_chorus.audio, sr)
            valid_act = np.isfinite(act_o) and np.isfinite(act_c)
            chorus_makeup_db = float(act_o - act_c) if valid_act else 0.0
            yc_comp = cal_chorus.audio.astype(np.float64) * (10.0 ** (chorus_makeup_db / 20.0))
            y = (
                cal_other.audio.astype(np.float64) * (1.0 - chorus_env) + yc_comp * chorus_env
            ).astype(np.float32)
            pr_chorus = round(cal_chorus.value)
            gr_chorus = round(cal_chorus.measured, 3)
            live_pr = round(0.55 * cal_other.value + 0.45 * cal_chorus.value)
            set_vst3_param_strict(plug, "peak_reduct", live_pr)
        else:
            y = cal_other.audio
            pr_chorus = round(cal_other.value)
            gr_chorus = round(cal_other.measured, 3)
            live_pr = round(cal_other.value)
            set_vst3_param_strict(plug, "peak_reduct", live_pr)

        act_in, _ = v8_dsp.p56_threshold_db(x, sr)
        if np.isfinite(act_in):
            cal_gain = v8_dsp.calibrate(
                lambda g_v: (
                    set_vst3_param_strict(plug, "gain", round(float(g_v))),
                    v8_chain.run_plugin(plug, x, sr),
                )[1],
                lambda y_: float(v8_dsp.p56_threshold_db(y_, sr)[0]),
                float(act_in),
                20.0,
                60.0,
                iters=4,
                tol=0.2,
            )
            set_vst3_param_strict(plug, "gain", round(float(cal_gain.value)))
            live_gain = round(float(cal_gain.value))
            y = cal_gain.audio
        else:
            live_gain = 35

        rec["params"] = {
            "peak_reduct_other": round(cal_other.value),
            "peak_reduct_chorus": pr_chorus,
            "peak_reduct_live": live_pr,
            "gain_live": str(live_gain),
        }
        rec["measured"] = {
            "gr_other_db": round(cal_other.measured, 3),
            "gr_chorus_db": gr_chorus,
            "chorus_makeup_db": round(chorus_makeup_db, 3),
            "target_other_db": gr_other,
            "target_chorus_db": gr_chorus_tgt,
        }
        log.add({"stage": f"{stage_prefix}_body_comp", **rec})
        if collector is not None:
            collector.capture_plugin(channel, "body_comp", plugin_key, plug, meta=rec["measured"])
        y_norm, _ = v8_chain._level_to(y, sr, LEAD_WORK_LEVEL_DB)
        return y_norm

    if plugin_key == "waves_cla3a":
        cal_other = _calibrate_cla3a_gr(plug, x, mask, sr, gr_other, mono_only=mono_only)
        chorus_makeup_db = 0.0
        if chorus_env is not None and abs(gr_chorus_tgt - gr_other) > 0.15:
            cal_chorus = _calibrate_cla3a_gr(plug, x, mask, sr, gr_chorus_tgt, mono_only=mono_only)
            act_o, _ = v8_dsp.p56_threshold_db(cal_other.audio, sr)
            act_c, _ = v8_dsp.p56_threshold_db(cal_chorus.audio, sr)
            valid_act = np.isfinite(act_o) and np.isfinite(act_c)
            chorus_makeup_db = float(act_o - act_c) if valid_act else 0.0
            yc_comp = cal_chorus.audio.astype(np.float64) * (10.0 ** (chorus_makeup_db / 20.0))
            y = (
                cal_other.audio.astype(np.float64) * (1.0 - chorus_env) + yc_comp * chorus_env
            ).astype(np.float32)
            live_pr = round(0.55 * cal_other.value + 0.45 * cal_chorus.value, 2)
            set_vst3_param_strict(plug, "peak_reduction", live_pr)
            gr_chorus = round(cal_chorus.measured, 3)
        else:
            y = cal_other.audio
            live_pr = round(cal_other.value, 2)
            set_vst3_param_strict(plug, "peak_reduction", live_pr)
            gr_chorus = round(cal_other.measured, 3)

        rec["params"] = {
            "peak_reduction_other": round(cal_other.value, 2),
            "peak_reduction_live": live_pr,
            "gain": str(getattr(plug, "gain", "5.0")),
        }
        rec["measured"] = {
            "gr_other_db": round(cal_other.measured, 3),
            "gr_chorus_db": gr_chorus,
            "chorus_makeup_db": round(chorus_makeup_db, 3),
        }
        log.add({"stage": f"{stage_prefix}_body_comp", **rec})
        if collector is not None:
            collector.capture_plugin(channel, "body_comp", actual_key, plug, meta=rec["measured"])
        y_norm, _ = v8_chain._level_to(y, sr, LEAD_WORK_LEVEL_DB)
        return y_norm

    if plugin_key == "waves_rcomp":
        target_mid = 0.5 * (gr_other + gr_chorus_tgt)
        y, rec2 = _calibrate_rcomp(
            plug, x, mask, sr, 2.0, 22.0, 140.0, target_mid, rec, mono_only=mono_only
        )
        log.add({"stage": f"{stage_prefix}_body_comp", **rec2})
        if collector is not None:
            collector.capture_plugin(channel, "body_comp", actual_key, plug, meta=rec2["measured"])
        y_norm, _ = v8_chain._level_to(y, sr, LEAD_WORK_LEVEL_DB)
        return y_norm

    raise ValueError(f"unsupported body_comp plugin: {plugin_key!r}")


def _run_color_eq_slot(
    plugin_key: str,
    x: np.ndarray,
    mask: np.ndarray,
    sr: int,
    log: v8_chain.StageLog,
    collector: PresetCollector | None,
    *,
    channel: str = CH_LEAD,
    stage_prefix: str = "lead",
    drive_db: float = 4.2,
    low_body_db: float = 0.0,
    mid_push_db: float = 0.0,
    air_gain_db: float = 0.0,
) -> np.ndarray:
    if plugin_key == "none":
        return x
    pmap = get_plugin_map()
    plug, rec = v8_chain.load_stage_plugin(pmap[plugin_key])
    before = v8_chain._snapshot(plug)
    if plugin_key == "slick_eq":
        configure_slick_eq(
            plug,
            out_stage="Silky",
            drive_db=float(drive_db),
            eq_model="American",
            high_gain_db=float(np.clip(air_gain_db, -2.0, 3.8)),
        )
        for k, v in (
            ("eq_sat", True),
            ("auto_gain", True),
            ("low_shape", "Bell"),
            ("low_freq_hz", 250.0),
            ("low_gain_db", float(np.clip(low_body_db, 0.0, 2.5))),
            ("mid_freq_hz", 2500.0),
            ("mid_gain_db", float(np.clip(mid_push_db, 0.0, 2.0))),
            ("high_freq_hz", 10000.0),
        ):
            if k in plug.parameters:
                set_vst3_param_strict(plug, k, v)
    elif plugin_key == "uad_pultec_eqp1a":
        configure_uad_pultec(
            plug, lf_boost=1.8, hf_boost=0.0, lf_freq="100 CPS", hf_freq="12 KCS", hf_q=4.5
        )
        set_vst3_param_strict(plug, "lf_atten", 1.8)
    elif plugin_key == "uad_pultec_meq5":
        for k, v in (
            ("power", True),
            ("master_bypass", False),
            ("enable", "In"),
            ("dip_freq", "500 CPS"),
            ("dip", 0.8),
            ("high_peak_freq", "2 KCS"),
            ("high_peak", 0.8),
        ):
            if k in plug.parameters:
                set_vst3_param_strict(plug, k, v)
    else:
        raise ValueError(f"unsupported color_eq plugin: {plugin_key!r}")

    rec["params"] = v8_chain._changed(before, plug)
    y = v8_chain.run_plugin(plug, x, sr)
    rec["measured"] = {
        "level_change_db": round(-v8_dsp.gr_db(x, y, mask, sr), 3),
        "low_body_db": round(float(low_body_db), 2),
        "mid_push_db": round(float(mid_push_db), 2),
        "air_gain_db": round(float(air_gain_db), 2),
    }
    log.add({"stage": f"{stage_prefix}_color_eq", **rec})
    if collector is not None:
        collector.capture_plugin(channel, "color_eq", plugin_key, plug, meta=rec["measured"])
    y_norm, _ = v8_chain._level_to(y, sr, LEAD_WORK_LEVEL_DB)
    return y_norm


def _run_resonance_tamer_slot(
    plugin_key: str,
    x: np.ndarray,
    mask: np.ndarray,
    sr: int,
    profile: V9Profile,
    log: v8_chain.StageLog,
    collector: PresetCollector | None,
    *,
    channel: str = CH_LEAD,
    stage_prefix: str = "lead",
    target_atten_override: float | None = None,
) -> np.ndarray:
    """Smooth harsh upper resonances ONLY (low_cut=2.2 kHz so syllable 粒立ち stays intact)."""
    tgt = float(
        target_atten_override if target_atten_override is not None else profile.soothe_target_db
    )
    if plugin_key == "none" or tgt <= 0.05:
        return x
    pmap = get_plugin_map()
    plug, rec = v8_chain.load_stage_plugin(pmap[plugin_key])
    before = v8_chain._snapshot(plug)
    if plugin_key != "soothe2":
        raise ValueError(f"unsupported resonance_tamer plugin: {plugin_key!r}")

    configure_soothe2_precision(
        plug,
        depth=1.4,
        sharpness=5.4,
        selectivity=5.0,
        attack=0.9,
        release=1.7,
        low_cut_hz=2200.0,
        high_cut_hz=13500.0,
        bite_sens_db=1.2,
        sibilance_sens_db=3.6,
        hf_sizzle_sens_db=2.6,
        mode="soft",
        resolution="high",
    )

    def soothe_render(depth_v: float) -> np.ndarray:
        set_vst3_param_strict(plug, "depth", float(depth_v))
        return v8_chain.run_plugin(plug, x, sr)

    cal = v8_dsp.calibrate(
        soothe_render,
        lambda y_: v8_chain.band_attenuation_db(x, y_, sr, mask, (2200.0, 12000.0)),
        tgt,
        -14.0,
        6.0,
        iters=6,
        tol=0.08,
    )
    set_vst3_param_strict(plug, "depth", float(cal.value))
    rec["params"] = v8_chain._changed(before, plug)
    rec["calibration"] = cal.summary()
    rec["measured"] = {
        "resonance_atten_db": round(cal.measured, 3),
        "target_atten_db": round(tgt, 3),
    }
    log.add({"stage": f"{stage_prefix}_resonance_tamer", **rec})
    if collector is not None:
        collector.capture_plugin(channel, "resonance_tamer", plugin_key, plug, meta=rec["measured"])
    y_norm, _ = v8_chain._level_to(cal.audio, sr, LEAD_WORK_LEVEL_DB)
    return y_norm


def _run_deesser_slot(
    plugin_key: str,
    x: np.ndarray,
    mask: np.ndarray,
    sr: int,
    profile: V9Profile,
    log: v8_chain.StageLog,
    collector: PresetCollector | None,
    *,
    channel: str = CH_LEAD,
    stage_prefix: str = "lead",
) -> np.ndarray:
    if plugin_key == "none" or profile.deess_target_db <= 0.0:
        return x
    pmap = get_plugin_map()
    plug, rec = v8_chain.load_stage_plugin(pmap[plugin_key])
    before = v8_chain._snapshot(plug)
    sib = v8_chain.sibilant_mask(x, sr, mask)

    if plugin_key == "rx10_deess":
        set_vst3_param_strict(plug, "global_bypass", False)
        set_vst3_param_strict(plug, "output_ess_only", False)
        set_vst3_param_strict(plug, "algorithm", "Spectral De-ess")
        set_vst3_param_strict(plug, "absolute_mode", False)
        set_vst3_param_strict(plug, "cutoff_freq", float(profile.deess_cutoff_hz))
        set_vst3_param_strict(plug, "spectral_shaping", 40.0)
        set_vst3_param_strict(plug, "speed", "Fast")

        deess_lo = float(profile.deess_cutoff_hz)
        deess_hi = min(14000.0, deess_lo + 5500.0)
        deess_band = (deess_lo, deess_hi)

        def deess_render(thr: float) -> np.ndarray:
            set_vst3_param_strict(plug, "threshold", float(thr))
            return v8_chain.run_plugin(plug, x, sr)

        cal = v8_dsp.calibrate(
            deess_render,
            lambda y_: v8_chain.band_attenuation_db(x, y_, sr, sib, deess_band),
            profile.deess_target_db,
            -28.0,
            -2.0,
        )
        set_vst3_param_strict(plug, "threshold", float(cal.value))
    elif plugin_key == "soothe2":
        configure_soothe2_precision(
            plug,
            depth=2.0,
            sharpness=5.5,
            selectivity=5.0,
            attack=0.7,
            release=1.6,
            low_cut_hz=1200.0,
            high_cut_hz=16500.0,
            bite_sens_db=1.5,
            sibilance_sens_db=6.5,
            hf_sizzle_sens_db=4.5,
            mode="soft",
            resolution="high",
        )

        def soothe_render(depth_v: float) -> np.ndarray:
            set_vst3_param_strict(plug, "depth", float(depth_v))
            return v8_chain.run_plugin(plug, x, sr)

        cal = v8_dsp.calibrate(
            soothe_render,
            lambda y_: v8_chain.band_attenuation_db(x, y_, sr, sib, v8_chain._DEESS_BAND),
            profile.deess_target_db,
            -14.0,
            8.0,
            iters=6,
        )
        set_vst3_param_strict(plug, "depth", float(cal.value))
    else:
        raise ValueError(f"unsupported deesser plugin: {plugin_key!r}")

    rec["params"] = v8_chain._changed(before, plug)
    rec["calibration"] = cal.summary()
    rec["measured"] = {
        "sibilant_5_10k_atten_db": round(cal.measured, 3),
        "target_db": profile.deess_target_db,
    }
    log.add({"stage": f"{stage_prefix}_deess", **rec})
    if collector is not None:
        collector.capture_plugin(channel, "deesser", plugin_key, plug, meta=rec["measured"])
    return cal.audio


def _run_lead_limiter_slot(
    plugin_key: str,
    x: np.ndarray,
    sr: int,
    profile: V9Profile,
    log: v8_chain.StageLog,
    collector: PresetCollector | None,
    *,
    channel: str = CH_LEAD,
    stage_prefix: str = "lead",
    target_peak_gr_override: float | None = None,
    use_stereo_bus: bool = False,
) -> np.ndarray:
    tgt_gr = float(
        target_peak_gr_override if target_peak_gr_override is not None else profile.lead_limiter_peak_gr_db
    )
    if plugin_key == "none" or tgt_gr <= 0.0:
        return x
    pmap = get_plugin_map()
    actual_key = plugin_key if use_stereo_bus else lead_mono_plugin_key(plugin_key)
    mono_only = False if use_stereo_bus else is_mono_only_plugin(actual_key)
    spec = pmap.get(actual_key, v8_chain.KHS_LIMITER)
    plug, rec = v8_chain.load_stage_plugin(spec)
    before = v8_chain._snapshot(plug)
    peak_db = float(20.0 * np.log10(np.max(np.abs(x)) + 1e-12))

    if plugin_key == "khs_limiter":
        set_vst3_param_strict(plug, "bypass", False)
        lo = float(np.clip(peak_db - 8.5, -20.0, 6.0))
        hi = float(np.clip(peak_db - 0.5, -20.0, 6.0))
        holder: dict[str, float] = {}

        def lim_render(thr: float) -> np.ndarray:
            holder["thr"] = thr
            v8_chain.set_khs_db(plug, "threshold", float(thr), -20.0, 6.0)
            return v8_chain.run_plugin(plug, x, sr)

        cal = v8_dsp.calibrate(
            lim_render,
            lambda y_: v8_chain.limiter_peak_gr_db(x, y_, sr, holder["thr"]),
            tgt_gr,
            hi,
            lo,
        )
        v8_chain.set_khs_db(plug, "threshold", float(cal.value), -20.0, 6.0)
    elif plugin_key == "waves_l1":
        set_vst3_param_strict(plug, "bypass", False)
        if "auto_release" in plug.parameters:
            set_vst3_param_strict(plug, "auto_release", "On ")
        lo = float(np.clip(peak_db - 8.5, -30.0, 0.0))
        hi = float(np.clip(peak_db - 0.5, -30.0, 0.0))
        holder_l1: dict[str, float] = {}

        def l1_render(thr: float) -> np.ndarray:
            holder_l1["thr"] = thr
            set_vst3_param_strict(plug, "threshold", float(thr))
            set_vst3_param_strict(plug, "ceiling", float(thr))
            return _run_plug(plug, x, sr, mono_only=mono_only)

        cal = v8_dsp.calibrate(
            l1_render,
            lambda y_: v8_chain.limiter_peak_gr_db(x, y_, sr, holder_l1["thr"]),
            tgt_gr,
            hi,
            lo,
        )
        set_vst3_param_strict(plug, "threshold", float(cal.value))
        set_vst3_param_strict(plug, "ceiling", float(cal.value))
    else:
        raise ValueError(f"unsupported lead_limiter plugin: {plugin_key!r}")

    rec["params"] = v8_chain._changed(before, plug)
    rec["calibration"] = cal.summary()
    rec["measured"] = {
        "peak_gr_p99_db": round(cal.measured, 3),
        "target_peak_gr_db": tgt_gr,
    }
    log.add({"stage": f"{stage_prefix}_limiter", **rec})
    if collector is not None:
        collector.capture_plugin(channel, "lead_limiter", actual_key, plug, meta=rec["measured"])
    y_norm, _ = v8_chain._level_to(cal.audio, sr, LEAD_WORK_LEVEL_DB)
    return y_norm


def _apply_mid_cut_stereo(stereo: np.ndarray, mid_cut_db: float) -> np.ndarray:
    """Attenuate Mid channel while preserving Side 100% untouched (pure stereo halo)."""
    if abs(mid_cut_db) < 0.05:
        return np.asarray(stereo, dtype=np.float32)
    x = np.asarray(stereo, dtype=np.float64)
    mid = 0.5 * (x[0] + x[1]) * (10.0 ** (float(mid_cut_db) / 20.0))
    side = 0.5 * (x[0] - x[1])
    return np.stack([mid + side, mid - side]).astype(np.float32)


def _concat_role_slice(x: np.ndarray, role_rows: list[dict[str, Any]], rname: str, sr: int) -> np.ndarray:
    """Concatenate audio spans belonging to `rname` for fast, section-accurate plugin calibration."""
    n = len(x)
    chunks: list[np.ndarray] = []
    for row in role_rows:
        if row.get("mix_role") != rname:
            continue
        s0 = max(0, round(float(row["t0"]) * sr))
        s1 = min(n, round(float(row["t1"]) * sr))
        if s1 - s0 >= 256:
            chunks.append(x[s0:s1])
    if not chunks:
        return x
    return np.concatenate(chunks).astype(np.float32)


def _role_sample_mask(n: int, role_rows: list[dict[str, Any]], rname: str, sr: int) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    for row in role_rows:
        if row.get("mix_role") != rname:
            continue
        s0 = max(0, round(float(row["t0"]) * sr))
        s1 = min(n, round(float(row["t1"]) * sr))
        m[s0:s1] = True
    return m


def _active_padded_spans(
    env: np.ndarray | None,
    n: int,
    sr: int,
    pad_s: float = 1.5,
) -> list[tuple[int, int]]:
    """Compute merged contiguous sample spans where `env > 1e-4`, padded by `pad_s` on both sides."""
    if env is None or len(env) < n:
        return [(0, n)]
    active = np.flatnonzero(np.asarray(env[:n]) > 1e-4)
    if len(active) == 0:
        return [(0, n)]
    pad = round(pad_s * sr)
    breaks = np.flatnonzero(np.diff(active) > max(1, 2 * pad))
    starts = np.concatenate(([active[0]], active[breaks + 1]))
    ends = np.concatenate((active[breaks], [active[-1]]))
    spans: list[tuple[int, int]] = []
    for s0, s1 in zip(starts.tolist(), ends.tolist(), strict=True):
        a0 = max(0, int(s0) - pad)
        a1 = min(n, int(s1) + 1 + pad)
        if spans and a0 <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], a1))
        else:
            spans.append((a0, a1))
    return spans


def _run_plug_on_spans(
    plug: Any,
    x: np.ndarray,
    spans: list[tuple[int, int]],
    sr: int,
    *,
    mono_only: bool = False,
) -> np.ndarray:
    """Bit-identical plugin run restricted to active padded spans (skips 0-weight silence)."""
    if len(spans) == 1 and spans[0] == (0, len(x)):
        return _run_plug(plug, x, sr, mono_only=mono_only)
    out = np.zeros_like(x, dtype=np.float32)
    for a0, a1 in spans:
        seg = x[a0:a1]
        if len(seg) < 64:
            out[a0:a1] = seg
            continue
        out[a0:a1] = _run_plug(plug, seg, sr, mono_only=mono_only)
    return out


def _run_role_lead_chain(
    rname: str,
    lead_staged: np.ndarray,
    inst_work: np.ndarray,
    role_rows: list[dict[str, Any]],
    sr: int,
    profile: V9Profile,
    rack: V9PluginRack,
    log: v8_chain.StageLog,
    collector: PresetCollector | None,
    voice: str,
    role_env: np.ndarray | None = None,
    use_stereo_bus: bool = False,
    backing_density: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Calibrate and render one role's live VST3 chain (`Lead A` / `Lead B` / `Lead C`)."""
    pmap = get_plugin_map()
    ch = ROLE_CHANNEL_NAMES[rname]
    prefix = f"lead_{rname}"
    n = len(lead_staged)
    span_guide = (
        np.maximum(role_env, (np.abs(lead_staged) > 1e-5).astype(np.float32))
        if (use_stereo_bus and role_env is not None)
        else role_env
    )
    active_spans = _active_padded_spans(span_guide, n, sr, pad_s=1.5)

    t_dens = 1.0 if backing_density is None else density_blend_factor(backing_density)
    dens_air_scale = 0.78 + 0.22 * t_dens

    if rname == "verse":
        c1_gr = max(1.2, profile.rcomp1_gr_db * 0.72)
        c2_gr = max(1.2, profile.rcomp2_gr_db * 0.75)
        body_gr = profile.la2a_gr_other_db
        lim_gr = max(1.2, profile.lead_limiter_peak_gr_db * 0.80)
        slick_drv = 3.2 + 0.6 * t_dens
    elif rname == "prechorus":
        c1_gr = max(1.4, profile.rcomp1_gr_db * 0.88)
        c2_gr = max(1.4, profile.rcomp2_gr_db * 0.90)
        body_gr = 0.5 * (profile.la2a_gr_other_db + profile.la2a_gr_chorus_db)
        lim_gr = max(1.4, profile.lead_limiter_peak_gr_db * 0.90)
        slick_drv = 3.8 + 1.0 * t_dens
    else:
        c1_gr = profile.rcomp1_gr_db
        c2_gr = profile.rcomp2_gr_db
        body_gr = profile.la2a_gr_chorus_db
        lim_gr = profile.lead_limiter_peak_gr_db
        slick_drv = 4.4 + 1.4 * t_dens

    rmask = _role_sample_mask(n, role_rows, rname, sr)
    x_cal = _concat_role_slice(lead_staged, role_rows, rname, sr)
    cal_mask = v8_dsp.active_mask(x_cal, sr)

    eq_cfg = v9_dsp.backing_guided_eq_profile(
        lead_staged,
        inst_work,
        sr=sr,
        profile=profile,
        voice=voice,
        sample_mask_override=rmask,
        section_tag=rname,
        backing_density=backing_density,
    )
    plug_eq, rec_eq = v8_chain.load_stage_plugin(pmap[rack.sculpt_eq])
    if "output_gain" in plug_eq.parameters:
        set_vst3_param_strict(plug_eq, "output_gain", 0.0)
    before = v8_chain._snapshot(plug_eq)
    ceq.write_to_plugin(plug_eq, eq_cfg)
    rec_eq["params"] = v8_chain._changed(before, plug_eq)
    rec_eq["bands"] = ceq.active_bands(eq_cfg)
    y_cal = v8_chain.run_plugin(plug_eq, x_cal, sr)
    rec_eq["measured"] = {"level_change_db": round(-v8_dsp.gr_db(x_cal, y_cal, cal_mask, sr), 3)}
    y_cal, g_eq = v8_chain._level_to(y_cal, sr, LEAD_WORK_LEVEL_DB)
    if "output_gain" in plug_eq.parameters and abs(g_eq) > 0.05:
        g_eq_cl = float(np.clip(g_eq, -12.0, 12.0))
        set_vst3_param_strict(plug_eq, "output_gain", g_eq_cl)
        rec_eq["measured"]["live_output_gain_db"] = round(g_eq_cl, 3)
    log.add({"stage": f"{prefix}_sculpt_eq", **rec_eq})
    if collector is not None:
        collector.capture_plugin(ch, "sculpt_eq", rack.sculpt_eq, plug_eq, meta=rec_eq["measured"])
    x_full = _run_plug_on_spans(plug_eq, lead_staged, active_spans, sr, mono_only=False)
    if "output_gain" in plug_eq.parameters:
        set_vst3_param_strict(plug_eq, "output_gain", 0.0)
    x_cal = y_cal

    def _apply_live_stage(
        role_slot_fn: Any,
        plugin_key: str,
        is_mono_role: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        nonlocal x_cal, x_full
        x_cal = role_slot_fn(x_cal)
        if plugin_key == "none":
            return x_cal, x_full
        actual_key = (
            lead_mono_plugin_key(plugin_key) if (is_mono_role and not use_stereo_bus) else plugin_key
        )
        plug, _ = v8_chain.load_stage_plugin(pmap[actual_key])
        x_full = _run_plug_on_spans(
            plug,
            x_full,
            active_spans,
            sr,
            mono_only=False if use_stereo_bus else is_mono_only_plugin(actual_key),
        )
        return x_cal, x_full

    comp1_gr = (
        profile.fast_vca_gr_db
        if (rack.level_comp2 == "none" and rack.level_comp1 == "vca_compressor")
        else c1_gr
    )
    use_clean_sub = (
        float(getattr(profile, "perceptual_closed_loop", 0.0)) >= 0.5
        and float(getattr(profile, "clean_subtractive_eq", 0.0)) >= 0.5
    )
    role_atk1_ms = float(profile.rcomp1_attack_ms) + (
        (3.5 if rname == "verse" else (1.5 if rname == "prechorus" else 0.0))
        if use_clean_sub
        else 0.0
    )
    _apply_live_stage(
        lambda s: _run_level_comp_slot(
            rack.level_comp1,
            1,
            s,
            cal_mask,
            sr,
            profile.rcomp1_ratio,
            comp1_gr,
            role_atk1_ms,
            profile.rcomp1_release_ms,
            log,
            collector,
            channel=ch,
            stage_prefix=prefix,
            use_stereo_bus=use_stereo_bus,
        ),
        rack.level_comp1,
    )

    _apply_live_stage(
        lambda s: _run_level_comp_slot(
            rack.level_comp2,
            2,
            s,
            cal_mask,
            sr,
            profile.rcomp2_ratio,
            c2_gr,
            profile.rcomp_attack_ms,
            profile.rcomp_release_ms,
            log,
            collector,
            channel=ch,
            stage_prefix=prefix,
            use_stereo_bus=use_stereo_bus,
        ),
        rack.level_comp2,
    )

    _apply_live_stage(
        lambda s: _run_body_comp_slot(
            rack.body_comp,
            s,
            cal_mask,
            None,
            sr,
            profile,
            log,
            collector,
            channel=ch,
            stage_prefix=prefix,
            target_gr_override=body_gr,
            use_stereo_bus=use_stereo_bus,
        ),
        rack.body_comp,
    )

    eq_src = eq_cfg.get("source") or {}
    body_rel = float(eq_src.get("body_180_700_rel_db", 0.0))
    air_rel = float(eq_src.get("air_8k_14k_rel_db", -15.0))
    cl_air_scale = (
        (0.30 if use_clean_sub else 0.48)
        if float(getattr(profile, "perceptual_closed_loop", 0.0)) >= 0.5
        else 1.0
    )
    sec_air_scale = (
        (0.72 if rname == "verse" else (0.90 if rname == "prechorus" else 1.0))
        * dens_air_scale
        * cl_air_scale
    )
    low_body_db = (
        float(np.clip((-0.5 - body_rel) * 0.42, 0.4, profile.slick_low_body_max_db))
        if (profile.slick_low_body_max_db > 0.05 and body_rel < -0.5)
        else 0.0
    )
    mid_push_db = (
        round(
            profile.slick_mid_push_max_db
            * (0.45 if rname == "verse" else (0.75 if rname == "prechorus" else 1.0)),
            2,
        )
        if profile.slick_mid_push_max_db > 0.05
        else 0.0
    )
    air_cap_db = profile.slick_air_max_db * cl_air_scale
    air_gain_db = (
        float(np.clip((-15.0 - air_rel) * 0.42 * sec_air_scale, 0.0, air_cap_db))
        if air_rel < -15.0
        else 0.0
    )
    _apply_live_stage(
        lambda s: _run_color_eq_slot(
            rack.color_eq,
            s,
            cal_mask,
            sr,
            log,
            collector,
            channel=ch,
            stage_prefix=prefix,
            drive_db=slick_drv,
            low_body_db=low_body_db,
            mid_push_db=mid_push_db,
            air_gain_db=air_gain_db,
        ),
        rack.color_eq,
        is_mono_role=False,
    )

    if rack.resonance_tamer != "none" and rack.resonance_tamer != rack.deesser:
        soothe_tgt = (
            profile.soothe_target_db * 0.78
            if rname == "verse"
            else (profile.soothe_target_db * 0.90 if rname == "prechorus" else profile.soothe_target_db)
        )
        _apply_live_stage(
            lambda s: _run_resonance_tamer_slot(
                rack.resonance_tamer,
                s,
                cal_mask,
                sr,
                profile,
                log,
                collector,
                channel=ch,
                stage_prefix=prefix,
                target_atten_override=soothe_tgt,
            ),
            rack.resonance_tamer,
            is_mono_role=False,
        )

    _apply_live_stage(
        lambda s: _run_deesser_slot(
            rack.deesser,
            s,
            cal_mask,
            sr,
            profile,
            log,
            collector,
            channel=ch,
            stage_prefix=prefix,
        ),
        rack.deesser,
        is_mono_role=False,
    )

    _apply_live_stage(
        lambda s: _run_lead_limiter_slot(
            rack.lead_limiter,
            s,
            sr,
            profile,
            log,
            collector,
            channel=ch,
            stage_prefix=prefix,
            target_peak_gr_override=lim_gr,
            use_stereo_bus=use_stereo_bus,
        ),
        rack.lead_limiter,
    )

    role_act, _ = v8_dsp.p56_threshold_db(x_full[rmask] if np.any(rmask) else x_full, sr)
    if np.isfinite(role_act):
        x_full = (x_full * (10.0 ** ((LEAD_WORK_LEVEL_DB - role_act) / 20.0))).astype(np.float32)
    return x_full, eq_cfg


def _role_chain_mp_worker(
    args: tuple[
        str,
        np.ndarray,
        np.ndarray,
        list[dict[str, Any]],
        int,
        V9Profile,
        V9PluginRack,
        str,
        np.ndarray,
        bool,
        bool,
        float | None,
    ],
) -> tuple[str, np.ndarray, dict[str, Any], list[dict[str, Any]], dict[str, bytes], list[Any]]:
    """Isolated multi-core worker running one role chain (bit-identical to serial)."""
    (
        rname,
        lead_staged,
        inst_work,
        role_rows,
        sr,
        profile,
        rack,
        voice,
        role_env,
        capture,
        use_stereo_bus,
        backing_density,
    ) = args
    w_log = v8_chain.StageLog()
    w_col = PresetCollector() if capture else None
    with v8_chain.plugin_cache():
        y_role, eq_r = _run_role_lead_chain(
            rname,
            lead_staged,
            inst_work,
            role_rows,
            sr,
            profile,
            rack,
            w_log,
            w_col,
            voice,
            role_env=role_env,
            use_stereo_bus=use_stereo_bus,
            backing_density=backing_density,
        )
    return (
        rname,
        y_role,
        eq_r,
        w_log.stages,
        w_col.presets if w_col is not None else {},
        w_col.inserts if w_col is not None else [],
    )


def v9_lead_sculpt_and_comp(
    lead_front: np.ndarray,
    mask: np.ndarray,
    inst_work: np.ndarray,
    smap: SectionMap,
    sr: int,
    tempo_bpm: float,
    profile: V9Profile,
    log: v8_chain.StageLog,
    *,
    rack: V9PluginRack | None = None,
    collector: PresetCollector | None = None,
    fast_comp: bool = False,
    voice: str = "ryo",
    individual_main_stems: list[Any] | None = None,
    individual_pre_audios: list[np.ndarray] | None = None,
    backing_density: float | None = None,
    skip_phrase_rider: bool = False,
) -> tuple[np.ndarray, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """v9.11 3-section adaptive lead processing: Verse / Pre-Chorus / Chorus live chains."""
    from mix_automation.v8.sections import RAMP_BEATS, ramped_steps
    from mix_automation.v9.lead_stems import (
        build_role_inputs_from_clips,
        extract_unbroken_phrase_clips,
        match_same_role_section_tonal_balance,
        match_same_role_stem_tonal_balance,
    )

    pmap = get_plugin_map()
    n = len(lead_front)
    if rack is None:
        from mix_automation.v9.plugin_slots import resolve_v9_plugin_rack

        rack, _ = resolve_v9_plugin_rack("ryo_default", fast_comp=fast_comp)

    role_rows, role_envs = v9_dsp.classify_section_roles(
        lead_front, inst_work, smap, sr=sr, tempo_bpm=tempo_bpm, work_level_db=LEAD_WORK_LEVEL_DB
    )
    bounds = [float(r["t1"]) for r in role_rows[:-1]]
    ramp_s = min(0.35, RAMP_BEATS * 60.0 / max(tempo_bpm, 40.0))
    pre_trims = [float(r["pre_trim_db"]) for r in role_rows]
    pre_trim_env = (
        ramped_steps(pre_trims, bounds, n, sr, ramp_s) if pre_trims else np.zeros(n, dtype=np.float64)
    )
    lead_staged = (lead_front.astype(np.float64) * (10.0 ** (pre_trim_env / 20.0))).astype(np.float32)
    log.add({"stage": "lead_section_roles_pre_trim", "plugin": None, "sections": role_rows})

    active_roles = [
        r for r in ("verse", "prechorus", "chorus") if any(row["mix_role"] == r for row in role_rows)
    ]
    if not active_roles:
        active_roles = ["verse"]

    multi_stem_lead = bool(
        individual_main_stems
        and individual_pre_audios
        and len(individual_main_stems) >= 2
    )
    lead_stem_clips: list[Any] = []
    role_inputs: dict[str, np.ndarray] = {}
    matched_pre_audios: list[np.ndarray] | None = None
    stem_tonal_match_info: dict[str, Any] = {"enabled": False, "adjusted": []}
    section_tonal_match_info: dict[str, Any] = {"enabled": False, "adjusted": []}
    use_cl_tonal = float(getattr(profile, "perceptual_closed_loop", 0.0)) >= 0.5
    if multi_stem_lead and individual_main_stems and individual_pre_audios:
        lead_stem_clips = extract_unbroken_phrase_clips(
            individual_main_stems, individual_pre_audios, role_rows, sr
        )
        matched_pre_audios = list(individual_pre_audios)
        if use_cl_tonal and float(getattr(profile, "section_tonal_match_strength", 0.0)) > 0.02:
            matched_pre_audios, section_tonal_match_info = match_same_role_section_tonal_balance(
                matched_pre_audios,
                role_rows,
                sr,
                strength=float(profile.section_tonal_match_strength),
            )
            log.add(
                {"stage": "lead_section_tonal_match", "plugin": None, **section_tonal_match_info}
            )
        elif use_cl_tonal and float(getattr(profile, "stem_tonal_match_strength", 0.0)) > 0.02:
            matched_pre_audios, stem_tonal_match_info = match_same_role_stem_tonal_balance(
                matched_pre_audios,
                lead_stem_clips,
                sr,
                strength=float(profile.stem_tonal_match_strength),
            )
            log.add({"stage": "lead_stem_tonal_match", "plugin": None, **stem_tonal_match_info})
        role_inputs = build_role_inputs_from_clips(
            matched_pre_audios, lead_stem_clips, active_roles, n, sr
        )
    elif use_cl_tonal and float(getattr(profile, "section_tonal_match_strength", 0.0)) > 0.02:
        matched_single, section_tonal_match_info = match_same_role_section_tonal_balance(
            [lead_staged],
            role_rows,
            sr,
            strength=float(profile.section_tonal_match_strength),
        )
        lead_staged = matched_single[0]
        log.add({"stage": "lead_section_tonal_match", "plugin": None, **section_tonal_match_info})
        active_with_clips = [r for r in active_roles if any(c.role == r for c in lead_stem_clips)]
        if active_with_clips:
            active_roles = active_with_clips

    role_audio: dict[str, np.ndarray] = {}
    role_eq_cfgs: dict[str, dict[str, Any]] = {}
    use_parallel = (
        len(active_roles) >= 2
        and os.environ.get("MIX_AUTO_SERIAL_ROLES", "0") != "1"
        and "PYTEST_CURRENT_TEST" not in os.environ
    )
    ran_parallel = False
    if use_parallel:
        try:
            tasks = [
                (
                    rname,
                    role_inputs[rname] if multi_stem_lead else lead_staged,
                    inst_work,
                    role_rows,
                    sr,
                    profile,
                    rack,
                    voice,
                    role_envs[rname],
                    collector is not None,
                    multi_stem_lead,
                    backing_density,
                )
                for rname in active_roles
            ]
            with ProcessPoolExecutor(max_workers=min(3, len(tasks))) as ex:
                results = list(ex.map(_role_chain_mp_worker, tasks))
            for rname, y_role, eq_r, w_stages, w_presets, w_inserts in results:
                role_audio[rname] = y_role
                role_eq_cfgs[rname] = eq_r
                for st in w_stages:
                    log.add(st)
                if collector is not None:
                    collector.presets.update(w_presets)
                    collector.inserts.extend(w_inserts)
                    for ins in w_inserts:
                        cur = collector._slot_counters.get(ins.channel, 0)
                        collector._slot_counters[ins.channel] = max(cur, ins.slot)
            ran_parallel = True
        except Exception:  # noqa: BLE001
            role_audio.clear()
            role_eq_cfgs.clear()

    if not ran_parallel:
        for rname in active_roles:
            y_role, eq_r = _run_role_lead_chain(
                rname,
                role_inputs[rname] if multi_stem_lead else lead_staged,
                inst_work,
                role_rows,
                sr,
                profile,
                rack,
                log,
                collector,
                voice,
                role_env=role_envs[rname],
                use_stereo_bus=multi_stem_lead,
                backing_density=backing_density,
            )
            role_audio[rname] = y_role
            role_eq_cfgs[rname] = eq_r

    primary_eq_cfg = role_eq_cfgs.get("chorus") or role_eq_cfgs[active_roles[0]]

    lead_pre_fader = np.zeros(n, dtype=np.float64)
    for rname, y_r in role_audio.items():
        if multi_stem_lead:
            lead_pre_fader += y_r.astype(np.float64)
        else:
            lead_pre_fader += y_r.astype(np.float64) * role_envs[rname].astype(np.float64)
    lead_pre_fader_f32 = lead_pre_fader.astype(np.float32)

    kl = v8_dsp.k_weight(np.stack([lead_pre_fader_f32, lead_pre_fader_f32]), sr)
    ki = v8_dsp.k_weight(inst_work, sr)
    fmask_post = v8_dsp.active_mask(lead_pre_fader_f32, sr)
    sm_post = np.zeros(n, dtype=bool)
    for idx in np.flatnonzero(fmask_post):
        sm_post[idx * v8_dsp.HOP : min(n, idx * v8_dsp.HOP + v8_dsp.N_FFT)] = True

    role_vi: dict[str, float] = {}
    role_wt: dict[str, float] = {}
    for rname in active_roles:
        rm = _role_sample_mask(n, role_rows, rname, sr) & sm_post
        if rname == "verse":
            non_quiet_rows = [r for r in role_rows if r.get("orig_type") != "quiet"]
            rm_nq = _role_sample_mask(n, non_quiet_rows, "verse", sr) & sm_post
            if int(np.count_nonzero(rm_nq)) >= round(1.5 * sr):
                rm = rm_nq
        if int(np.count_nonzero(rm)) < round(0.8 * sr):
            continue
        ev = float(np.sum(np.mean(kl[:, rm] ** 2, axis=1)))
        ei = float(np.sum(np.mean(ki[:, rm] ** 2, axis=1)))
        role_vi[rname] = v8_dsp.lufs_ungated(ev) - v8_dsp.lufs_ungated(ei)
        role_wt[rname] = float(np.count_nonzero(rm)) / sr

    role_faders_db: dict[str, float] = dict.fromkeys(active_roles, 0.0)
    sec_bal_rows: list[dict[str, Any]] = []
    if role_vi:
        w_sum = sum(role_wt.values())
        base_vi = sum(role_vi[r] * role_wt[r] for r in role_vi) / max(w_sum, 1e-6)
        role_bias = {
            "verse": 0.0,
            "prechorus": 0.40 * profile.section_chorus_lift_lu,
            "chorus": float(profile.section_chorus_lift_lu),
        }
        bias_mean = sum(role_bias[r] * role_wt[r] for r in role_vi) / max(w_sum, 1e-6)
        for rname in active_roles:
            if rname not in role_vi:
                continue
            tgt_vi = base_vi + (role_bias[rname] - bias_mean)
            fdr = float(
                np.clip(
                    profile.section_balance_follow * (tgt_vi - role_vi[rname]),
                    -profile.section_balance_max_db,
                    profile.section_balance_max_db,
                )
            )
            if rname == "verse":
                fdr = max(fdr, float(profile.verse_fader_floor_db))
            role_faders_db[rname] = round(fdr, 2)
            sec_bal_rows.append(
                {
                    "label": ROLE_CHANNEL_NAMES[rname],
                    "type": rname,
                    "before_vi_lu": round(role_vi[rname], 2),
                    "target_vi_lu": round(tgt_vi, 2),
                    "adjust_db": round(fdr, 2),
                }
            )

    if multi_stem_lead:
        lead_dry_faded_acc = np.zeros(n, dtype=np.float64)
        for rname, y_r in role_audio.items():
            lead_dry_faded_acc += y_r.astype(np.float64) * (10.0 ** (role_faders_db[rname] / 20.0))
        lead_dry_faded = lead_dry_faded_acc.astype(np.float32)
    else:
        fader_env_db = np.zeros(n, dtype=np.float64)
        for rname in active_roles:
            fader_env_db += role_faders_db[rname] * role_envs[rname].astype(np.float64)
        lead_dry_faded = (lead_pre_fader * (10.0 ** (fader_env_db / 20.0))).astype(np.float32)

    if skip_phrase_rider:
        lead_dry_ridden = lead_dry_faded
        role_auto_s_db = {r: [(0.0, round(float(f), 3))] for r, f in role_faders_db.items()}
        phrase_rider_stats = {"enabled": False, "delegated_to": "v9_12_calm_distance_control"}
    else:
        lead_dry_ridden, role_auto_s_db, phrase_rider_stats = (
            v9_dsp.compute_phrase_distance_automation(
                lead_dry_faded,
                inst_work,
                role_rows,
                role_faders_db,
                sr,
                strength=profile.phrase_rider_strength,
                max_boost_db=profile.phrase_rider_max_boost_db,
                max_cut_db=profile.phrase_rider_max_cut_db,
            )
        )
    log.add(
        {
            "stage": "lead_phrase_distance_rider",
            "plugin": None,
            "dsp": "v9.dsp.compute_phrase_distance_automation",
            **phrase_rider_stats,
        }
    )

    par_comp_info: dict[str, Any] = {"enabled": False}
    if rack.parallel_comp != "none" and profile.cla76_mix_chorus > 0.0:
        plug_p, rec_p = v8_chain.load_stage_plugin(pmap[rack.parallel_comp])
        cal_ref = _concat_role_slice(
            lead_dry_ridden, role_rows, "chorus" if "chorus" in active_roles else active_roles[0], sr
        )
        cal_ref_mask = v8_dsp.active_mask(cal_ref, sr)
        if rack.parallel_comp == "waves_cla76":
            cal_par = _calibrate_cla76_gr(
                plug_p,
                cal_ref,
                cal_ref_mask,
                sr,
                profile.cla76_target_gr_db,
                ratio="4 ",
                attack=2.5,
                release=7.0,
            )
            set_vst3_param_strict(plug_p, "input", float(cal_par.value))
            par_params = {
                key: str(getattr(plug_p, key))
                for key in ("input", "attack", "release", "ratio", "mix")
            }
            par_gr = cal_par.measured
            par_cal_sum = cal_par.summary()
            wet_ref = np.asarray(cal_par.audio, dtype=np.float64)
        elif rack.parallel_comp == "vca_compressor":
            wet_arr, rec_v = _calibrate_vca(
                plug_p,
                cal_ref,
                cal_ref_mask,
                sr,
                4.0,
                0.55,
                0.40,
                profile.cla76_target_gr_db,
                rec_p,
                apply_unity_makeup=False,
            )
            wet_ref = np.asarray(wet_arr, dtype=np.float64)
            par_params = rec_v["params"]
            par_gr = float(rec_v["measured"]["gr_db"])
            par_cal_sum = rec_v["calibration"]
        else:
            raise ValueError(f"unsupported parallel_comp plugin: {rack.parallel_comp!r}")

        act_x, _ = v8_dsp.p56_threshold_db(cal_ref, sr)
        act_w, _ = v8_dsp.p56_threshold_db(wet_ref, sr)
        match_db = float(act_x - act_w) if (np.isfinite(act_x) and np.isfinite(act_w)) else 0.0

        par_fader_db = float(
            np.clip(20.0 * np.log10(max(profile.cla76_mix_chorus, 1e-4)) + match_db, -30.0, 3.0)
        )
        mix_v = max(profile.cla76_mix_other, 1e-4)
        mix_b = 0.5 * (mix_v + profile.cla76_mix_chorus)
        mix_c = max(profile.cla76_mix_chorus, 1e-4)
        role_par_send_db = {
            "verse": round(float(np.clip(20.0 * np.log10(mix_v / mix_c), -24.0, 0.0)), 2),
            "prechorus": round(float(np.clip(20.0 * np.log10(mix_b / mix_c), -24.0, 0.0)), 2),
            "chorus": 0.0,
        }
        send_lin_env = (
            (10.0 ** (role_par_send_db["verse"] / 20.0)) * role_envs["verse"].astype(np.float64)
            + (10.0 ** (role_par_send_db["prechorus"] / 20.0))
            * role_envs["prechorus"].astype(np.float64)
            + 1.0 * role_envs["chorus"].astype(np.float64)
        )
        par_in = (lead_dry_ridden.astype(np.float64) * send_lin_env).astype(np.float32)
        par_wet_full = v8_chain.run_plugin(plug_p, par_in, sr).astype(np.float64)
        par_wet_out = (par_wet_full * (10.0 ** (par_fader_db / 20.0))).astype(np.float32)

        rec_p["params"] = par_params
        rec_p["calibration"] = par_cal_sum
        rec_p["measured"] = {
            "gr_db": round(par_gr, 3),
            "target_gr_db": profile.cla76_target_gr_db,
            "wet_match_db": round(match_db, 2),
            "fx_fader_db": round(par_fader_db, 2),
            "role_sends_db": role_par_send_db,
            "live_send_db": round(par_fader_db, 2),
        }
        log.add({"stage": "lead_parallel_comp", **rec_p})
        if collector is not None:
            collector.capture_plugin(
                CH_FX_PAR_COMP, "parallel_comp", rack.parallel_comp, plug_p, meta=rec_p["measured"]
            )
        par_comp_info = {
            "enabled": True,
            "wet": par_wet_out,
            "fx_fader_db": round(par_fader_db, 2),
            "role_sends_db": role_par_send_db,
        }

    if par_comp_info.get("enabled"):
        lead_with_par = (
            lead_dry_ridden.astype(np.float64) + par_comp_info["wet"].astype(np.float64)
        ).astype(np.float32)
    else:
        lead_with_par = lead_dry_ridden

    log.add({"stage": "lead_section_balance", "plugin": None, "sections": sec_bal_rows})
    section_bundle: dict[str, Any] = {
        "active_roles": active_roles,
        "role_rows": role_rows,
        "role_envs": role_envs,
        "role_faders_db": role_faders_db,
        "role_eq_cfgs": role_eq_cfgs,
        "role_automation_s_db": role_auto_s_db,
        "phrase_rider": phrase_rider_stats,
        "par_comp": {k: v for k, v in par_comp_info.items() if k != "wet"},
        "lead_dry_only": lead_dry_ridden,
        "par_comp_wet": par_comp_info.get("wet"),
        "multi_stem_lead": multi_stem_lead,
        "lead_stem_clips": lead_stem_clips,
        "matched_pre_audios": matched_pre_audios,
        "stem_tonal_match": stem_tonal_match_info,
        "section_tonal_match": section_tonal_match_info,
    }
    return lead_with_par, primary_eq_cfg, role_rows, sec_bal_rows, section_bundle


def _role_send_envelope_lin(
    role_envs: dict[str, np.ndarray] | None,
    chorus_env: np.ndarray | None,
    n: int,
    role_send_db: dict[str, float],
) -> np.ndarray:
    """Compute per-sample linear send gain across Verse / Pre-Chorus / Chorus."""
    if role_envs is not None:
        g_db = (
            float(role_send_db["verse"]) * v8_chain.fit_len(role_envs["verse"], n).astype(np.float64)
            + float(role_send_db["prechorus"])
            * v8_chain.fit_len(role_envs["prechorus"], n).astype(np.float64)
            + float(role_send_db["chorus"])
            * v8_chain.fit_len(role_envs["chorus"], n).astype(np.float64)
        )
        return (10.0 ** (g_db / 20.0)).astype(np.float32)
    if chorus_env is not None:
        c = v8_chain.fit_len(chorus_env, n).astype(np.float64)
        g_db = float(role_send_db["verse"]) * (1.0 - c) + float(role_send_db["chorus"]) * c
        return (10.0 ** (g_db / 20.0)).astype(np.float32)
    return np.full(n, 10.0 ** (float(role_send_db["chorus"]) / 20.0), dtype=np.float32)


def _check_reverb_tail_ok(plug: Any, sr: int) -> bool:
    """Guard against silent-bypass VST3 reverbs (e.g. Arturia Rev PLATE-140 in Pedalboard)."""
    rng = np.random.default_rng(7)
    burst = np.zeros((2, sr * 2), dtype=np.float32)
    b = rng.standard_normal(sr // 3).astype(np.float32) * 0.15
    burst[0, 512 : 512 + len(b)] = b
    burst[1, 512 : 512 + len(b)] = b
    y = v8_chain.run_plugin(plug, burst, sr)
    tail = y[:, int(0.6 * sr) :]
    tail_db = float(20.0 * np.log10(np.sqrt(np.mean(tail.astype(np.float64) ** 2)) + 1e-12))
    side_db = float(
        20.0 * np.log10(np.sqrt(np.mean((0.5 * (tail[0] - tail[1])).astype(np.float64) ** 2)) + 1e-12)
    )
    return tail_db > -80.0 and side_db > -90.0


def _calibrate_wet_return_fader_db(
    wet_stereo: np.ndarray,
    lead_dry: np.ndarray,
    cal_sample_mask: np.ndarray,
    target_rel_db: float,
) -> tuple[np.ndarray, float, float]:
    """Calibrate FX channel return fader so actual active wet RMS hits `target_rel_db` rel dry."""
    n = min(wet_stereo.shape[-1], len(lead_dry), len(cal_sample_mask))
    m = cal_sample_mask[:n]
    if int(np.count_nonzero(m)) < 512:
        return np.asarray(wet_stereo, dtype=np.float32), 0.0, target_rel_db
    dry_rms = float(np.sqrt(np.mean(lead_dry[:n][m].astype(np.float64) ** 2) + 1e-18))
    wet_rms = float(np.sqrt(np.mean(wet_stereo[:, :n][:, m].astype(np.float64) ** 2) + 1e-18))
    actual_rel = float(20.0 * np.log10((wet_rms + 1e-18) / (dry_rms + 1e-18)))
    fader_db = float(np.clip(target_rel_db - actual_rel, -18.0, 5.5))
    scaled = (wet_stereo.astype(np.float64) * (10.0 ** (fader_db / 20.0))).astype(np.float32)
    return scaled, round(fader_db, 2), round(actual_rel + fader_db, 2)


def v9_build_sends(
    lead_dry: np.ndarray,
    sr: int,
    plan: v9_dsp.SpacePlan,
    profile: V9Profile,
    smap: SectionMap | None,
    log: v8_chain.StageLog,
    *,
    rack: V9PluginRack | None = None,
    collector: PresetCollector | None = None,
    role_envs: dict[str, np.ndarray] | None = None,
    inst_stereo: np.ndarray | None = None,
    extra_doubler_in: np.ndarray | None = None,
    extra_room_in: np.ndarray | None = None,
    extra_plate_in: np.ndarray | None = None,
    space_auto_out: dict[str, list[list[float]]] | None = None,
) -> dict[str, np.ndarray]:
    """v9.11 depth-seated early room + warm plate + gentler ducking + live S1 parity."""
    from mix_automation.v9 import s1_automation as v9_auto
    from mix_automation.v9.slice_lab import backing_coupled_space_envelope

    pmap = get_plugin_map()
    if rack is None:
        rack = V9PluginRack()
    n = len(lead_dry)
    stereo_in = np.stack([lead_dry, lead_dry]).astype(np.float32)
    chorus_env = (
        None
        if smap is None
        else v8_chain.fit_len(np.asarray(smap.chorus_env, np.float64), n)
    )
    fm_dry = v8_dsp.active_mask(lead_dry, sr)
    sm_dry = np.zeros(n, dtype=bool)
    for idx in np.flatnonzero(fm_dry):
        sm_dry[idx * v8_dsp.HOP : min(n, idx * v8_dsp.HOP + v8_dsp.N_FFT)] = True
    if role_envs is not None and "chorus" in role_envs:
        c_mask = sm_dry & (v8_chain.fit_len(role_envs["chorus"], n) > 0.5)
        cal_mask = c_mask if int(np.count_nonzero(c_mask)) >= sr else sm_dry
    else:
        cal_mask = sm_dry

    bk_max = float(profile.space_backing_follow_max_db)
    if inst_stereo is not None and bk_max > 0.1:
        g_bk_plate = backing_coupled_space_envelope(inst_stereo[:, :n], sr, max_atten_db=bk_max)
        g_bk_room = backing_coupled_space_envelope(
            inst_stereo[:, :n], sr, max_atten_db=min(2.4, 0.35 * bk_max)
        )
        if space_auto_out is not None and n >= sr:
            hop_a = max(1, int(0.10 * sr))
            idx_a = np.arange(0, n, hop_a)
            t_a = idx_a.astype(np.float64) / float(sr)
            db_plate = 20.0 * np.log10(np.maximum(g_bk_plate[idx_a].astype(np.float64), 1e-4))
            db_room = 20.0 * np.log10(np.maximum(g_bk_room[idx_a].astype(np.float64), 1e-4))
            pts_p = v9_auto.simplify_automation_points(
                t_a, db_plate, tol_db=0.30, min_dt_s=0.18, max_points=320
            )
            pts_r = v9_auto.simplify_automation_points(
                t_a, db_room, tol_db=0.25, min_dt_s=0.20, max_points=260
            )
            space_auto_out[CH_FX_ROOM] = [[t, v] for t, v in pts_r]
            space_auto_out[CH_FX_PLATE] = [[t, v] for t, v in pts_p]
            space_auto_out[CH_FX_DELAY] = [[t, v] for t, v in pts_p]
    else:
        g_bk_plate = np.ones(n, dtype=np.float32)
        g_bk_room = np.ones(n, dtype=np.float32)

    ref_send_c = -6.0
    sends: dict[str, np.ndarray] = {}

    # 1. Warm Zero-Mid Stereo Doubler (260 Hz - 5.2 kHz + Mid -18 dB)
    if rack.doubler != "none":
        plug, rec = v8_chain.load_stage_plugin(pmap[rack.doubler])
        before = v8_chain._snapshot(plug)
        if rack.doubler == "vocal_doubler":
            set_vst3_param_strict(plug, "bypass", False)
            set_vst3_param_strict(plug, "effect_only", True)
            set_vst3_param_strict(plug, "amount", 100.0)
            set_vst3_param_strict(plug, "separation", 100.0)
        elif rack.doubler == "waves_doubler2":
            set_vst3_param_strict(plug, "bypass", False)
            if "direct_onoff" in plug.parameters:
                set_vst3_param_strict(plug, "direct_onoff", False)
        else:
            raise ValueError(f"unsupported doubler plugin: {rack.doubler!r}")
        rec["params"] = v8_chain._changed(before, plug)

        doubler_target_c = float(
            min(plan.doubler_send_db + plan.doubler_chorus_extra_db, profile.doubler_max_send_db)
        )
        doubler_roles_db = {
            "verse": round(ref_send_c - 7.5, 2),
            "prechorus": round(ref_send_c - 3.2, 2),
            "chorus": ref_send_c,
        }
        send_env = _role_send_envelope_lin(role_envs, chorus_env, n, doubler_roles_db)
        wet_raw = v8_chain.run_plugin(plug, (stereo_in * send_env[None, :]).astype(np.float32), sr)
        wet = v8_dsp.doubler_post(wet_raw, sr, center_db=-18.0, lpf_hz=5200.0)
        wet = v8_dsp.butter_filter(wet, sr, "highpass", 260.0).astype(np.float32)
        wet, fx_fdr, landed_db = _calibrate_wet_return_fader_db(wet, lead_dry, cal_mask, doubler_target_c)
        if extra_doubler_in is not None and float(np.max(np.abs(extra_doubler_in))) > 1e-6:
            aux_d_raw = v8_chain.run_plugin(plug, extra_doubler_in[:, :n].astype(np.float32), sr)[:, :n]
            aux_d = v8_dsp.doubler_post(aux_d_raw, sr, center_db=-18.0, lpf_hz=5200.0)
            aux_d = v8_dsp.butter_filter(aux_d, sr, "highpass", 260.0).astype(np.float32)
            wet = (
                wet.astype(np.float64) + aux_d.astype(np.float64) * (10.0 ** (fx_fdr / 20.0))
            ).astype(np.float32)
        sends["doubler"] = (wet * g_bk_room[None, :]).astype(np.float32)
        rec["post"] = {
            "center_db": -18.0,
            "hpf_hz": 260.0,
            "lpf_hz": 5200.0,
            "target_wet_db": round(doubler_target_c, 2),
            "landed_wet_db": landed_db,
            "fx_fader_db": fx_fdr,
            "send_db": doubler_roles_db["chorus"],
            "role_sends_db": doubler_roles_db,
        }
        log.add({"stage": "send_doubler", **rec})
        if collector is not None:
            collector.capture_plugin(CH_FX_DOUBLER, "doubler", rack.doubler, plug, meta=rec["post"])
            _capture_pq_filter(
                collector,
                CH_FX_DOUBLER,
                "doubler_post_eq",
                hpf_hz=260.0,
                lpf_hz=5200.0,
                mid_cut_db=-18.0,
                note="Warm Zero-Mid Doubler: 260 Hz HPF + 5.2 kHz LPF + Mid -18 dB",
            )

    # 2. Seated Early Room (8 ms pre-delay, 300 Hz HPF, 4.2 kHz LPF, Mid -1.5 dB, light ducking)
    room_wet: np.ndarray | None = None
    if rack.room_reverb != "none":
        plug, rec = v8_chain.load_stage_plugin(pmap[rack.room_reverb])
        before = v8_chain._snapshot(plug)
        set_vst3_param_strict(plug, "bypass", False)
        room_size = 8.5 if plan.archetype == "lush_ballad" else 6.8
        configure_early_room_phoenix(plug, size_m=room_size, rvb_time=plan.room_decay_s, predelay_ms=8.0)
        rec["params"] = v8_chain._changed(before, plug)
        v_room_att = min(1.8, 0.60 * float(profile.verse_space_attenuation_db))
        room_roles_db = {
            "verse": round(ref_send_c - v_room_att, 2),
            "prechorus": round(ref_send_c - 0.45 * v_room_att, 2),
            "chorus": round(min(0.0, ref_send_c + 1.0), 2),
        }
        send_env = _role_send_envelope_lin(role_envs, chorus_env, n, room_roles_db)
        wet = v8_chain.run_plugin(plug, (stereo_in * send_env[None, :]).astype(np.float32), sr)
        wet = v8_dsp.butter_filter(
            v8_dsp.butter_filter(wet, sr, "highpass", 300.0), sr, "lowpass", 4200.0
        )
        wet = _apply_mid_cut_stereo(wet, -1.5)
        room_wet, fx_fdr, landed_db = _calibrate_wet_return_fader_db(
            wet, lead_dry, cal_mask, float(plan.room_send_db)
        )
        if extra_room_in is not None and float(np.max(np.abs(extra_room_in))) > 1e-6:
            aux_r = v8_chain.run_plugin(plug, extra_room_in[:, :n].astype(np.float32), sr)[:, :n]
            aux_r = v8_dsp.butter_filter(
                v8_dsp.butter_filter(aux_r, sr, "highpass", 300.0), sr, "lowpass", 4200.0
            )
            aux_r = _apply_mid_cut_stereo(aux_r, -1.5)
            room_wet = (
                room_wet.astype(np.float64) + aux_r.astype(np.float64) * (10.0 ** (fx_fdr / 20.0))
            ).astype(np.float32)
        rec["post"] = {
            "hpf_hz": 300.0,
            "lpf_hz": 4200.0,
            "mid_cut_db": -1.5,
            "target_wet_db": round(float(plan.room_send_db), 2),
            "landed_wet_db": landed_db,
            "fx_fader_db": fx_fdr,
            "send_db": room_roles_db["chorus"],
            "role_sends_db": room_roles_db,
            "sc_duck": {
                "threshold_db": -20.0,
                "ratio": 1.6,
                "attack_ms": 14.0,
                "release_ms": 130.0,
            },
        }
        log.add({"stage": "send_room", **rec})
        if collector is not None:
            collector.capture_plugin(CH_FX_ROOM, "room_reverb", rack.room_reverb, plug, meta=rec["post"])
            _capture_pq_filter(
                collector,
                CH_FX_ROOM,
                "room_post_eq",
                hpf_hz=300.0,
                lpf_hz=4200.0,
                mid_cut_db=-1.5,
                note="Seated Early Room: 8 ms predelay + 300 Hz HPF + 4.2 kHz LPF + Mid -1.5 dB",
            )

    # 3. Tempo-Locked Warm Plate (shorter predelay 20-28 ms, 380 Hz HPF, 4.4 kHz LPF, Mid -1.8 dB)
    plate: np.ndarray | None = None
    if rack.main_reverb != "none":
        eff_reverb_key = rack.main_reverb
        plug, rec = v8_chain.load_stage_plugin(pmap[eff_reverb_key])
        before = v8_chain._snapshot(plug)
        if eff_reverb_key == "rev_plate_140":
            set_vst3_param_strict(plug, "on_off", "Active")
            set_vst3_param_strict(plug, "blend_dry_wet", 1.0)
            set_vst3_param_strict(plug, "pre_delay_ms", float(plan.plate_predelay_ms))
            set_vst3_param_strict(plug, "decay_time", float(plan.plate_decay_s))
            set_vst3_param_strict(plug, "hp_filter_hz", 380.0)
            set_vst3_param_strict(plug, "post_eq_on_off", False)
            if not _check_reverb_tail_ok(plug, sr):
                eff_reverb_key = "exponential_r2"
                plug, rec = v8_chain.load_stage_plugin(pmap[eff_reverb_key])
                before = v8_chain._snapshot(plug)
                rec["fallback_from"] = "rev_plate_140 (silent-bypass detected)"
        if eff_reverb_key == "exponential_r2":
            configure_clean_plate_r2(
                plug,
                rvb_time=float(plan.plate_decay_s),
                predelay_ms=float(plan.plate_predelay_ms),
                lpf_hz=4400.0,
            )
        elif eff_reverb_key != "rev_plate_140":
            raise ValueError(f"unsupported main_reverb plugin: {eff_reverb_key!r}")

        rec["params"] = v8_chain._changed(before, plug)
        v_att = float(profile.verse_space_attenuation_db)
        plate_roles_db = {
            "verse": round(ref_send_c - v_att, 2),
            "prechorus": round(ref_send_c - 0.5 * v_att, 2),
            "chorus": ref_send_c,
        }
        send_env = _role_send_envelope_lin(role_envs, chorus_env, n, plate_roles_db)
        wet = v8_chain.run_plugin(plug, (stereo_in * send_env[None, :]).astype(np.float32), sr)
        wet = v8_dsp.butter_filter(
            v8_dsp.butter_filter(wet, sr, "highpass", 380.0), sr, "lowpass", 4400.0
        )
        wet = _apply_mid_cut_stereo(wet, -1.8)
        plate, fx_fdr, landed_db = _calibrate_wet_return_fader_db(
            wet, lead_dry, cal_mask, float(plan.plate_send_db)
        )
        if extra_plate_in is not None and float(np.max(np.abs(extra_plate_in))) > 1e-6:
            aux_p = v8_chain.run_plugin(plug, extra_plate_in[:, :n].astype(np.float32), sr)[:, :n]
            aux_p = v8_dsp.butter_filter(
                v8_dsp.butter_filter(aux_p, sr, "highpass", 380.0), sr, "lowpass", 4400.0
            )
            aux_p = _apply_mid_cut_stereo(aux_p, -1.8)
            plate = (
                plate.astype(np.float64) + aux_p.astype(np.float64) * (10.0 ** (fx_fdr / 20.0))
            ).astype(np.float32)
        rec["post"] = {
            "hpf_hz": 380.0,
            "lpf_hz": 4400.0,
            "mid_cut_db": -1.8,
            "decay_s": round(float(plan.plate_decay_s), 2),
            "target_wet_db": round(float(plan.plate_send_db), 2),
            "landed_wet_db": landed_db,
            "fx_fader_db": fx_fdr,
            "send_db": plate_roles_db["chorus"],
            "verse_attenuation_db": v_att,
            "backing_follow_max_db": bk_max,
            "role_sends_db": plate_roles_db,
            "sc_duck": {
                "threshold_db": -22.0,
                "ratio": 3.5,
                "attack_ms": 10.0,
                "release_ms": 145.0,
            },
        }
        log.add({"stage": "send_plate", **rec})
        if collector is not None:
            collector.capture_plugin(CH_FX_PLATE, "main_reverb", eff_reverb_key, plug, meta=rec["post"])
            _capture_pq_filter(
                collector,
                CH_FX_PLATE,
                "plate_post_eq",
                hpf_hz=380.0,
                lpf_hz=4400.0,
                mid_cut_db=-1.8,
                note="Tempo-Locked Warm Plate: 380 Hz HPF + 4.4 kHz LPF + Mid -1.8 dB",
            )

    # 4. Tight Warm Stereo Delay (420 Hz - 3.5 kHz, gentler 14% feedback on 1/8)
    delay: np.ndarray | None = None
    if rack.delay != "none":
        start_note = "1/8" if int(plan.delay_type) == 1 else "1/16"
        note_s, _note_lbl = v8_chain.delay_note_s(plan.tempo_bpm, start=start_note)
        delay_ms = float(np.clip(float(note_s) * 1000.0, 80.0, 750.0))
        fb_pct = 12.0 if int(plan.delay_type) == 0 else 14.0
        delay_roles_db = {
            "verse": round(ref_send_c - 4.0, 2),
            "prechorus": round(ref_send_c - 2.0, 2),
            "chorus": ref_send_c,
        }
        send_env = _role_send_envelope_lin(role_envs, chorus_env, n, delay_roles_db)
        if rack.delay == "khs_dual_delay":
            plug, rec = v8_chain.load_stage_plugin(pmap["khs_dual_delay"])
            before = v8_chain._snapshot(plug)
            configure_khs_dual_delay_spot(
                plug, delay_ms=delay_ms, feedback=fb_pct, spread=80.0, duck=36.0, mix_pct=100.0
            )
            rec["params"] = v8_chain._changed(before, plug)
            raw_d = v8_chain.run_plugin(plug, (stereo_in * send_env[None, :]).astype(np.float32), sr)
            delay = v8_dsp.butter_filter(
                v8_dsp.butter_filter(raw_d, sr, "highpass", 420.0), sr, "lowpass", 3500.0
            )
            delay = _apply_mid_cut_stereo(delay, -2.5)
            delay, fx_fdr, landed_db = _calibrate_wet_return_fader_db(
                delay, lead_dry, cal_mask, float(plan.delay_send_db)
            )
            rec["post"] = {
                "delay_ms": round(delay_ms, 1),
                "feedback_pct": fb_pct,
                "hpf_hz": 420.0,
                "lpf_hz": 3500.0,
                "mid_cut_db": -2.5,
                "target_wet_db": round(float(plan.delay_send_db), 2),
                "landed_wet_db": landed_db,
                "fx_fader_db": fx_fdr,
                "send_db": delay_roles_db["chorus"],
                "role_sends_db": delay_roles_db,
                "sc_duck": {
                    "threshold_db": -24.0,
                    "ratio": 4.5,
                    "attack_ms": 8.0,
                    "release_ms": 140.0,
                },
            }
            log.add({"stage": "send_delay", **rec})
            if collector is not None:
                collector.capture_plugin(CH_FX_DELAY, "delay", "khs_dual_delay", plug, meta=rec["post"])
                _capture_pq_filter(
                    collector,
                    CH_FX_DELAY,
                    "delay_post_eq",
                    hpf_hz=420.0,
                    lpf_hz=3500.0,
                    mid_cut_db=-2.5,
                    note="Warm Tight Delay: 420 Hz HPF + 3.5 kHz LPF + Mid -2.5 dB",
                )
        elif rack.delay == "waves_h_delay":
            plug, rec = v8_chain.load_stage_plugin(pmap["waves_h_delay"])
            before = v8_chain._snapshot(plug)
            for k, v in (
                ("bypass", False),
                ("mix", 100.0),
                ("sync", "MS"),
                ("delay_sec", delay_ms),
                ("bpm", float(np.clip(plan.tempo_bpm, 40.0, 240.0))),
                ("feedback", fb_pct),
                ("pingpong", True),
                ("hipass", 420.0),
                ("lopass", 3500.0),
                ("analog", "Off"),
            ):
                if k in plug.parameters:
                    with suppress(ValueError, KeyError):
                        set_vst3_param_strict(plug, k, v)
            rec["params"] = v8_chain._changed(before, plug)
            raw_d = v8_chain.run_plugin(plug, (stereo_in * send_env[None, :]).astype(np.float32), sr)
            delay = v8_dsp.butter_filter(
                v8_dsp.butter_filter(raw_d, sr, "highpass", 420.0), sr, "lowpass", 3500.0
            )
            delay = _apply_mid_cut_stereo(delay, -2.5)
            delay, fx_fdr, landed_db = _calibrate_wet_return_fader_db(
                delay, lead_dry, cal_mask, float(plan.delay_send_db)
            )
            rec["post"] = {
                "delay_ms": round(delay_ms, 1),
                "feedback_pct": fb_pct,
                "hpf_hz": 420.0,
                "lpf_hz": 3500.0,
                "mid_cut_db": -2.5,
                "target_wet_db": round(float(plan.delay_send_db), 2),
                "landed_wet_db": landed_db,
                "fx_fader_db": fx_fdr,
                "send_db": delay_roles_db["chorus"],
                "role_sends_db": delay_roles_db,
                "sc_duck": {
                    "threshold_db": -24.0,
                    "ratio": 4.5,
                    "attack_ms": 8.0,
                    "release_ms": 140.0,
                },
            }
            log.add({"stage": "send_delay", **rec})
            if collector is not None:
                collector.capture_plugin(CH_FX_DELAY, "delay", "waves_h_delay", plug, meta=rec["post"])
                _capture_pq_filter(
                    collector,
                    CH_FX_DELAY,
                    "delay_post_eq",
                    hpf_hz=420.0,
                    lpf_hz=3500.0,
                    mid_cut_db=-2.5,
                    note="Warm Tight H-Delay: 420 Hz HPF + 3.5 kHz LPF + Mid -2.5 dB",
                )
        elif rack.delay == "dsp_delay":
            raw_d, drec = v8_chain.render_delay(lead_dry, sr, int(plan.delay_type), plan.tempo_bpm)
            delay = v8_dsp.butter_filter(
                v8_dsp.butter_filter(raw_d, sr, "highpass", 420.0), sr, "lowpass", 3500.0
            )
            delay = _apply_mid_cut_stereo((delay * send_env[None, :]).astype(np.float32), -2.5)
            delay, fx_fdr, landed_db = _calibrate_wet_return_fader_db(
                delay, lead_dry, cal_mask, float(plan.delay_send_db)
            )
            log.add(
                {
                    "stage": "send_delay",
                    "plugin": None,
                    **drec,
                    "tempo_bpm": plan.tempo_bpm,
                    "fx_fader_db": fx_fdr,
                    "landed_wet_db": landed_db,
                    "send_db": delay_roles_db["chorus"],
                    "role_sends_db": delay_roles_db,
                }
            )
        else:
            raise ValueError(f"unsupported delay plugin: {rack.delay!r}")

    act, thr = v8_dsp.p56_threshold_db(lead_dry, sr)
    if room_wet is not None:
        g_room = v8_dsp.duck_gain(
            lead_dry, sr, min(1.2, 0.30 * plan.fx_duck_db), thr, act - thr, attack_ms=14.0, release_ms=130.0
        )
        sends["room"] = (
            room_wet * (g_room[: room_wet.shape[-1]] * g_bk_room[: room_wet.shape[-1]])[None, :]
        ).astype(np.float32)

    if plate is not None or delay is not None:
        g = v8_dsp.duck_gain(
            lead_dry, sr, plan.fx_duck_db, thr, act - thr, attack_ms=10.0, release_ms=145.0
        )
        if plate is not None:
            sends["plate"] = (
                plate * (g[: plate.shape[-1]] * g_bk_plate[: plate.shape[-1]])[None, :]
            ).astype(np.float32)
        if delay is not None:
            sends["delay"] = (
                delay * (g[: delay.shape[-1]] * g_bk_plate[: delay.shape[-1]])[None, :]
            ).astype(np.float32)
        gr = -20.0 * np.log10(g + 1e-12)
        bk_gr = -20.0 * np.log10(g_bk_plate + 1e-12)
        log.add(
            {
                "stage": "send_fx_duck",
                "plugin": None,
                "dsp": "v8.dsp.duck_gain + backing_coupled_space_envelope",
                "depth_db": plan.fx_duck_db,
                "backing_follow_max_db": bk_max,
                "attack_ms": 10.0,
                "release_ms": 145.0,
                "measured": {
                    "mean_gr_db": round(float(np.mean(gr)), 3),
                    "max_gr_db": round(float(np.max(gr)), 3),
                    "backing_follow_mean_db": round(float(np.mean(bk_gr)), 3),
                    "backing_follow_max_db": round(float(np.max(bk_gr)), 3),
                },
            }
        )
    return sends


def v9_vocal_bus_clipper(
    vb_stereo: np.ndarray,
    mask: np.ndarray,
    sr: int,
    profile: V9Profile,
    rack: V9PluginRack,
    log: v8_chain.StageLog,
    collector: PresetCollector | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Optional peak-referenced Vocal Bus clipper (OFF by default in v9.11 to protect 粒立ち)."""
    key = rack.vocal_bus_clipper
    clip_gr = float(profile.vocal_bus_clip_gr_db)
    if key == "none" or clip_gr <= 0.05:
        return np.asarray(vb_stereo, dtype=np.float32), {"enabled": False}
    if key != "khs_clipper":
        raise ValueError(f"unsupported vocal_bus_clipper plugin: {key!r}")

    pmap = get_plugin_map()
    x = np.asarray(vb_stereo, dtype=np.float32)
    n = x.shape[-1]
    sm = np.zeros(n, dtype=bool)
    for idx in np.flatnonzero(mask):
        sm[idx * v8_dsp.HOP : min(n, idx * v8_dsp.HOP + v8_dsp.N_FFT)] = True
    if int(np.count_nonzero(sm)) < sr // 4:
        sm = np.abs(0.5 * (x[0] + x[1])) > 1.5e-3
    if not np.any(sm):
        return x, {"enabled": False}

    peak_ref_db = float(20.0 * np.log10(np.percentile(np.abs(x[:, sm]), 99.98) + 1e-12))
    thr_db = float(np.clip(peak_ref_db - clip_gr, -28.0, -0.5))
    knee_db = float(profile.vocal_bus_clip_knee_db)

    plug, rec0 = v8_chain.load_stage_plugin(pmap["khs_clipper"])
    set_vst3_param_strict(plug, "bypass", False)
    set_vst3_param_strict(plug, "input_gain", 0.0)
    set_vst3_param_strict(plug, "output_gain", 0.0)
    set_vst3_param_strict(plug, "knee", knee_db)
    set_vst3_param_strict(plug, "threshold", thr_db)
    y0 = v8_chain.run_plugin(plug, x, sr)

    rms_in = float(np.sqrt(np.mean(x[:, sm].astype(np.float64) ** 2) + 1e-18))
    rms_out = float(np.sqrt(np.mean(y0[:, sm].astype(np.float64) ** 2) + 1e-18))
    makeup_db = float(np.clip(20.0 * np.log10(rms_in / max(rms_out, 1e-12)), -3.0, 3.0))
    set_vst3_param_strict(plug, "output_gain", makeup_db)
    y = (y0.astype(np.float64) * (10.0 ** (makeup_db / 20.0))).astype(np.float32)

    pk_in = float(20.0 * np.log10(np.max(np.abs(x[:, sm])) + 1e-12))
    pk_out = float(20.0 * np.log10(np.max(np.abs(y[:, sm])) + 1e-12))
    measured = {
        "threshold_db": round(thr_db, 2),
        "knee_db": round(knee_db, 2),
        "makeup_db": round(makeup_db, 2),
        "peak_shaved_db": round(max(0.0, pk_in - pk_out), 2),
    }
    log.add({"stage": "vocal_bus_clipper", **rec0, "measured": measured})
    if collector is not None:
        collector.capture_plugin(CH_VOCAL_BUS, "vocal_bus_clipper", "khs_clipper", plug, meta=measured)
    return y, {"enabled": True, "plugin": "khs_clipper", **measured}


def v9_vocal_bus_glue(
    vb_stereo: np.ndarray,
    mask: np.ndarray,
    sr: int,
    profile: V9Profile,
    rack: V9PluginRack,
    log: v8_chain.StageLog,
    collector: PresetCollector | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Gentle Vocal Bus cohesion glue fusing Lead + Parallel + Space."""
    key = rack.vocal_bus_glue
    tgt_gr = float(profile.vocal_bus_glue_gr_db)
    if key == "none" or tgt_gr <= 0.05:
        return np.asarray(vb_stereo, dtype=np.float32), {"enabled": False}
    pmap = get_plugin_map()
    x = np.asarray(vb_stereo, dtype=np.float32)
    plug, rec0 = v8_chain.load_stage_plugin(pmap[key])

    if key == "vca_compressor":
        y, rec = _calibrate_vca(
            plug, x, mask, sr, 2.0, 0.90, 0.55, tgt_gr, rec0, apply_unity_makeup=True
        )
    elif key == "waves_rcomp":
        y, rec = _calibrate_rcomp(
            plug, x, mask, sr, 2.0, 24.0, 110.0, tgt_gr, rec0, apply_unity_makeup=True, mono_only=False
        )
    elif key == "uad_la2a":
        configure_uad_la2a(plug, peak_reduct=0.0, gain=35.0, mode="Comp")
        neutral = v8_chain.run_plugin(plug, x, sr)
        cal = _calibrate_la2a_gr(plug, x, neutral, mask, sr, tgt_gr)
        set_vst3_param_strict(plug, "peak_reduct", round(cal.value))
        act_in, _ = v8_dsp.p56_threshold_db(x.mean(axis=0), sr)
        if np.isfinite(act_in):
            cal_g = v8_dsp.calibrate(
                lambda gv: (
                    set_vst3_param_strict(plug, "gain", round(float(gv))),
                    v8_chain.run_plugin(plug, x, sr),
                )[1],
                lambda y_: float(v8_dsp.p56_threshold_db(y_.mean(axis=0), sr)[0]),
                float(act_in),
                20.0,
                60.0,
                iters=4,
                tol=0.2,
            )
            set_vst3_param_strict(plug, "gain", round(float(cal_g.value)))
            y = cal_g.audio
        else:
            y = cal.audio
        rec = {
            **rec0,
            "params": {"peak_reduct": round(cal.value), "gain": str(plug.gain)},
            "measured": {"gr_db": round(cal.measured, 3), "target_gr_db": round(tgt_gr, 3)},
        }
    else:
        raise ValueError(f"unsupported vocal_bus_glue plugin: {key!r}")

    log.add({"stage": "vocal_bus_glue", **rec})
    if collector is not None:
        collector.capture_plugin(CH_VOCAL_BUS, "vocal_bus_glue", key, plug, meta=rec.get("measured"))
    return np.asarray(y, dtype=np.float32), {"enabled": True, "plugin": key, **(rec.get("measured") or {})}


def v9_master_bus(
    mix: np.ndarray,
    sr: int,
    profile: V9Profile,
    flags: AblationFlags,
    log: v8_chain.StageLog,
    *,
    rack: V9PluginRack | None = None,
    collector: PresetCollector | None = None,
    fixed_glue_compression_db: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """100% VST3-reproducible 2mix bus: (optional Sat + Mid/Parallel Glue) -> Wave Breaker."""
    pmap = get_plugin_map()
    if rack is None:
        rack = V9PluginRack()
    lm = v8_dsp.integrated_lufs(mix, sr)
    g_in = MIX_WORK_LUFS - lm
    x = (mix * (10.0 ** (g_in / 20.0))).astype(np.float32)
    log.add(
        {
            "stage": "mix_work_gain",
            "plugin": None,
            "input_lufs": round(lm, 2),
            "gain_db": round(g_in, 3),
        }
    )
    mask = v8_dsp.active_mask(x, sr)

    glue_gr = 0.0
    glue_comp_db = 10.0
    ms_mid_gr = 0.0
    if flags.enable_2mix_glue:
        if rack.master_saturator != "none":
            plug, rec = v8_chain.load_stage_plugin(pmap[rack.master_saturator])
            before = v8_chain._snapshot(plug)
            configure_softube_saturation(
                plug, amount=profile.master_sat_amount, sat_type=MASTER_SAT_TYPE
            )
            rec["params"] = v8_chain._changed(before, plug) | {"saturation": str(plug.saturation)}
            y = v8_chain.run_plugin(plug, x, sr)
            rec["measured"] = {"level_change_db": round(-v8_dsp.gr_db(x, y, mask, sr), 3)}
            log.add({"stage": "mix_saturation", **rec})
            if collector is not None:
                collector.capture_plugin(
                    CH_MASTER, "master_saturator", rack.master_saturator, plug, meta=rec["measured"]
                )
            x = y

        if profile.master_ms_mid_glue_gr_db > 0.1:
            mid_rms_db = float(
                10.0 * np.log10(np.mean((0.5 * (x[0] + x[1])).astype(np.float64) ** 2) + 1e-18)
            )
            cal_ms = v8_dsp.calibrate(
                lambda thr: v8_dsp.ms_compress(
                    x, sr, thr_db=float(thr), ratio=2.0, attack_ms=14.0, release_ms=95.0
                ),
                lambda res: float(res[1].get("mean_gr_db", 0.0)),
                float(profile.master_ms_mid_glue_gr_db),
                mid_rms_db - 10.0,
                mid_rms_db + 10.0,
                iters=5,
                tol=0.2,
            )
            x = cal_ms.audio[0].astype(np.float32)
            ms_mid_gr = float(cal_ms.measured)
            log.add(
                {
                    "stage": "mix_ms_mid_glue",
                    "plugin": None,
                    "dsp": "v8.dsp.ms_compress",
                    "target_gr_db": round(float(profile.master_ms_mid_glue_gr_db), 2),
                    "measured": {
                        "mean_gr_db": round(ms_mid_gr, 3),
                        "thr_db": round(float(cal_ms.value), 2),
                    },
                }
            )

        if rack.master_glue == "vca_compressor":
            plug, rec = v8_chain.load_stage_plugin(pmap["vca_compressor"])
            before = v8_chain._snapshot(plug)
            configure_softube_vca(plug, threshold_db=10.0, dry_wet=100.0, **MASTER_GLUE_KW)
            if fixed_glue_compression_db is not None:
                glue_comp_db = float(fixed_glue_compression_db)
                set_vst3_param_strict(plug, "compression_db", glue_comp_db)
                set_vst3_param_strict(plug, "dry_wet_wet", float(profile.master_glue_wet * 100.0))
                rec["params"] = v8_chain._changed(before, plug)
                rec["calibration"] = {"reused": True, "value": round(glue_comp_db, 4)}
                x = v8_chain.run_plugin(plug, x, sr)
                rec["measured"] = {"wet_gr_db": None, "target_wet_gr_db": profile.master_glue_gr_db}
            else:
                neutral = v8_chain.run_plugin(plug, x, sr)

                def glue_render(thr: float) -> np.ndarray:
                    set_vst3_param_strict(plug, "compression_db", float(thr))
                    return v8_chain.run_plugin(plug, x, sr)

                cal = v8_dsp.calibrate(
                    glue_render,
                    lambda y_: v8_chain._static_gain_comp_gr(x, y_, neutral, mask, sr),
                    profile.master_glue_gr_db,
                    -32.0,
                    -6.0,
                    tol=0.35,
                )
                glue_comp_db = float(cal.value)
                glue_gr = float(cal.measured)
                set_vst3_param_strict(plug, "compression_db", glue_comp_db)
                set_vst3_param_strict(plug, "dry_wet_wet", float(profile.master_glue_wet * 100.0))
                rec["params"] = v8_chain._changed(before, plug)
                rec["calibration"] = cal.summary()
                x = v8_chain.run_plugin(plug, x, sr)
                rec["measured"] = {
                    "wet_gr_db": round(glue_gr, 3),
                    "target_wet_gr_db": profile.master_glue_gr_db,
                }
            log.add({"stage": "mix_parallel_glue", **rec})
            if collector is not None:
                collector.capture_plugin(
                    CH_MASTER, "master_glue", "vca_compressor", plug, meta=rec["measured"]
                )
        elif rack.master_glue == "waves_rcomp":
            plug, rec0 = v8_chain.load_stage_plugin(pmap["waves_rcomp"])
            _y_wet, rec = _calibrate_rcomp(
                plug, x, mask, sr, 2.0, 20.0, 120.0, profile.master_glue_gr_db, rec0, apply_unity_makeup=False
            )
            set_vst3_param_strict(plug, "mix", float(profile.master_glue_wet * 100.0))
            glue_gr = float(rec["measured"]["gr_db"])
            glue_comp_db = float(rec["calibration"]["value"])
            x = v8_chain.run_plugin(plug, x, sr)
            log.add({"stage": "mix_parallel_glue", **rec})
            if collector is not None:
                collector.capture_plugin(
                    CH_MASTER, "master_glue", "waves_rcomp", plug, meta=rec["measured"]
                )

    plug, rec = v8_chain.load_stage_plugin(pmap[rack.master_limiter])
    before = v8_chain._snapshot(plug)
    set_vst3_param_strict(plug, "bypass", False)
    set_vst3_param_strict(plug, "threshold_db", MASTER_LIMITER_THRESHOLD_DB)
    rec["params"] = v8_chain._changed(before, plug) | {"threshold_db": str(plug.threshold_db)}

    lg = v8_dsp.integrated_lufs(x, sr)
    pre = profile.master_target_lufs - lg
    tries: list[list[float]] = []
    out = x
    lufs_val = float("nan")
    for _ in range(5):
        out = v8_chain.run_plugin(plug, (x * (10.0 ** (pre / 20.0))).astype(np.float32), sr)
        lufs_val = v8_dsp.integrated_lufs(out, sr)
        tries.append([round(pre, 3), round(lufs_val, 3)])
        if abs(lufs_val - profile.master_target_lufs) <= 0.12:
            break
        pre += profile.master_target_lufs - lufs_val

    tp = v8_dsp.true_peak_dbfs(out)
    sp = float(20.0 * np.log10(np.max(np.abs(out)) + 1e-12))
    rec["measured"] = {
        "pre_gain_tries": tries,
        "lufs": round(lufs_val, 3),
        "true_peak_dbfs_approx": round(tp, 2),
        "sample_peak_dbfs": round(sp, 2),
    }
    log.add({"stage": "mix_limiter", **rec})
    if collector is not None:
        drive_db = float(np.clip(tries[-1][0], -10.0, 20.0))
        set_vst3_param_strict(plug, "drive_db", drive_db)
        collector.capture_plugin(
            CH_MASTER, "master_limiter", rack.master_limiter, plug, meta={"drive_db": round(drive_db, 3)}
        )

    glue_pct = (
        profile.master_glue_wet * 100.0
        if (flags.enable_2mix_glue and rack.master_glue != "none")
        else 0.0
    )
    stats = {
        "glue_enabled": flags.enable_2mix_glue and rack.master_glue != "none",
        "glue_plugin": rack.master_glue,
        "glue_compression_db": round(glue_comp_db, 4),
        "glue_wet_gr_db": round(glue_gr, 3),
        "glue_wet_pct": round(glue_pct, 1),
        "ms_mid_glue_gr_db": round(ms_mid_gr, 3) if flags.enable_2mix_glue else 0.0,
        "master_lufs": round(lufs_val, 3),
        "true_peak_dbfs_approx": round(tp, 2),
        "input_lufs": round(lm, 3),
        "pre_gain_db": tries[-1][0],
    }
    return out, stats


def solve_vocal_balance_gain_db(
    vocal_bus: np.ndarray,
    inst: np.ndarray,
    sr: int,
    target_lu: float,
    active_frame_mask: np.ndarray,
    max_adjust_db: float = 12.0,
    *,
    climax_anchored: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Align active-region (or main-arrangement) K-LUFS vocal-minus-backing directly to `target_lu`."""
    anchor_mask = (
        v9_dsp.main_arrangement_frame_mask(active_frame_mask, inst, sr)
        if climax_anchored
        else active_frame_mask
    )
    bal = v9_dsp.compute_competing_balance_db(vocal_bus, inst, sr, anchor_mask)
    gain_db = float(np.clip(target_lu - bal["k_vi_lu"], -max_adjust_db, max_adjust_db))
    return gain_db, {
        **bal,
        "anchor_mode": "main_arrangement" if climax_anchored else "all_active",
        "target_k_vi_lu": round(float(target_lu), 3),
        "applied_gain_db": round(gain_db, 3),
    }
