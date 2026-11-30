"""v9.4 deterministic, guardrail-bounded multi-plugin VST3 processing chain.

Upgrades over v9.2:
  - Role-based pluggable VST3 slots (`V9PluginRack`) so each role (levelling comp 1/2,
    parallel attack comp, optical body comp, optional color EQ, de-esser, mid saturator,
    lead peak limiter, doubler, room, main reverb, beat-locked delay, master glue) can swap
    cleanly among multiple verified real VST3 plugins per song.
  - Captures calibrated native Steinberg `.vstpreset` bytes directly during the render pass
    via `PresetCollector` (zero extra Waves/UAD load time, zero JUCE wrapper leaks) so
    Studio One 5.5 receives the exact full live plugin chain.
"""

from __future__ import annotations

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
    configure_trash2_vocal_grit,
    configure_uad_la2a,
    configure_uad_pultec,
    set_vst3_param_strict,
)
from mix_automation.v8 import chain as v8_chain
from mix_automation.v8 import correction_eq as ceq
from mix_automation.v8 import dsp as v8_dsp
from mix_automation.v9 import dsp as v9_dsp
from mix_automation.v9.config import AblationFlags, V9Profile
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

# Canonical Studio One live channel names used when capturing presets
CH_LEAD = "Vocal Lead"
CH_FX_PAR_COMP = "FX Parallel Comp"
CH_FX_MID_SAT = "FX Mid Saturation"
CH_FX_DOUBLER = "FX Doubler"
CH_FX_ROOM = "FX Room"
CH_FX_PLATE = "FX Plate"
CH_FX_DELAY = "FX Delay"
CH_MASTER = "メイン"


def _build_fx_filter_eq_cfg(
    *,
    hpf_hz: float | None = None,
    lpf_hz: float | None = None,
    mid_cut_db: float | None = None,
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
    note: str = "",
) -> None:
    if collector is None:
        return
    pmap = get_plugin_map()
    plug, _ = v8_chain.load_stage_plugin(pmap["persistent_q"])
    if "output_gain" in plug.parameters:
        set_vst3_param_strict(plug, "output_gain", 0.0)
    cfg = _build_fx_filter_eq_cfg(hpf_hz=hpf_hz, lpf_hz=lpf_hz, mid_cut_db=mid_cut_db, note=note)
    ceq.write_to_plugin(plug, cfg)
    collector.capture_plugin(
        channel,
        role,
        "persistent_q",
        plug,
        meta={"hpf_hz": hpf_hz, "lpf_hz": lpf_hz, "mid_cut_db": mid_cut_db},
    )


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


# ---- Pluggable compressor / color / de-ess / limiter calibrators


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
        makeup_db = float(np.clip(cal.measured, 0.0, 12.0))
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
) -> v8_dsp.CalibResult:
    """Calibrate CLA-76 input knob to `target_gr_db` using ONLY verified plugin parameters."""
    for key, val in (
        ("bypass", False),
        ("comp_off", "Cmp On "),
        ("ratio", v8_chain.CLA76_RATIO),
        ("mix", 100.0),
        ("attack", 2.0),
        ("release", 7.0),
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

    return v8_dsp.calibrate(render, measure, float(target_gr_db), -34.0, -8.0, iters=4, tol=0.5)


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
) -> np.ndarray:
    if plugin_key == "none":
        return x
    pmap = get_plugin_map()
    actual_key = lead_mono_plugin_key(plugin_key)
    mono_only = is_mono_only_plugin(actual_key)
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

    log.add({"stage": f"lead_level_comp{slot_num}", **rec})
    if collector is not None:
        collector.capture_plugin(
            CH_LEAD, f"level_comp{slot_num}", actual_key, plug, meta=rec.get("measured")
        )
    y_norm, _ = v8_chain._level_to(y, sr, LEAD_WORK_LEVEL_DB)
    return y_norm


def _run_body_comp_slot(
    plugin_key: str,
    x: np.ndarray,
    mask: np.ndarray,
    chorus_env: np.ndarray,
    sr: int,
    profile: V9Profile,
    log: v8_chain.StageLog,
    collector: PresetCollector | None,
) -> np.ndarray:
    if plugin_key == "none":
        return x
    pmap = get_plugin_map()
    actual_key = lead_mono_plugin_key(plugin_key)
    mono_only = is_mono_only_plugin(actual_key)
    plug, rec = v8_chain.load_stage_plugin(pmap[actual_key])

    if plugin_key == "uad_la2a":
        configure_uad_la2a(plug, peak_reduct=0.0, gain=35.0, mode="Comp")
        neutral = v8_chain.run_plugin(plug, x, sr)
        cal_other = _calibrate_la2a_gr(plug, x, neutral, mask, sr, profile.la2a_gr_other_db)
        chorus_makeup_db = 0.0
        if abs(profile.la2a_gr_chorus_db - profile.la2a_gr_other_db) > 0.15:
            cal_chorus = _calibrate_la2a_gr(plug, x, neutral, mask, sr, profile.la2a_gr_chorus_db)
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
            # Leave Studio One live plugin at weighted midpoint peak_reduct for best full-song match
            live_pr = round(0.55 * cal_other.value + 0.45 * cal_chorus.value)
            set_vst3_param_strict(plug, "peak_reduct", live_pr)
        else:
            y = cal_other.audio
            pr_chorus = round(cal_other.value)
            gr_chorus = round(cal_other.measured, 3)
            live_pr = round(cal_other.value)
            set_vst3_param_strict(plug, "peak_reduct", live_pr)

        # Calibrate LA-2A gain knob for Studio One live unity staging (3 quick steps)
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
            "target_other_db": profile.la2a_gr_other_db,
            "target_chorus_db": profile.la2a_gr_chorus_db,
        }
        log.add({"stage": "lead_body_comp", **rec})
        if collector is not None:
            collector.capture_plugin(CH_LEAD, "body_comp", plugin_key, plug, meta=rec["measured"])
        return y

    if plugin_key == "waves_cla3a":
        cal_other = _calibrate_cla3a_gr(
            plug, x, mask, sr, profile.la2a_gr_other_db, mono_only=mono_only
        )
        chorus_makeup_db = 0.0
        if abs(profile.la2a_gr_chorus_db - profile.la2a_gr_other_db) > 0.15:
            cal_chorus = _calibrate_cla3a_gr(
                plug, x, mask, sr, profile.la2a_gr_chorus_db, mono_only=mono_only
            )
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
        log.add({"stage": "lead_body_comp", **rec})
        if collector is not None:
            collector.capture_plugin(CH_LEAD, "body_comp", actual_key, plug, meta=rec["measured"])
        return y

    if plugin_key == "waves_rcomp":
        target_mid = 0.5 * (profile.la2a_gr_other_db + profile.la2a_gr_chorus_db)
        y, rec2 = _calibrate_rcomp(
            plug, x, mask, sr, 2.0, 22.0, 160.0, target_mid, rec, mono_only=mono_only
        )
        log.add({"stage": "lead_body_comp", **rec2})
        if collector is not None:
            collector.capture_plugin(CH_LEAD, "body_comp", actual_key, plug, meta=rec2["measured"])
        return y

    raise ValueError(f"unsupported body_comp plugin: {plugin_key!r}")


def _run_color_eq_slot(
    plugin_key: str,
    x: np.ndarray,
    mask: np.ndarray,
    sr: int,
    log: v8_chain.StageLog,
    collector: PresetCollector | None,
) -> np.ndarray:
    if plugin_key == "none":
        return x
    pmap = get_plugin_map()
    plug, rec = v8_chain.load_stage_plugin(pmap[plugin_key])
    before = v8_chain._snapshot(plug)
    if plugin_key == "slick_eq":
        configure_slick_eq(plug, out_stage="Silky", drive_db=2.5, eq_model="American", high_gain_db=0.0)
    elif plugin_key == "uad_pultec_eqp1a":
        configure_uad_pultec(
            plug, lf_boost=1.5, hf_boost=0.0, lf_freq="100 CPS", hf_freq="12 KCS", hf_q=4.5
        )
        set_vst3_param_strict(plug, "lf_atten", 2.0)
    elif plugin_key == "uad_pultec_meq5":
        for k, v in (
            ("power", True),
            ("master_bypass", False),
            ("enable", "In"),
            ("dip_freq", "500 CPS"),
            ("dip", 1.2),
            ("high_peak_freq", "2 KCS"),
            ("high_peak", 0.8),
        ):
            if k in plug.parameters:
                set_vst3_param_strict(plug, k, v)
    else:
        raise ValueError(f"unsupported color_eq plugin: {plugin_key!r}")

    rec["params"] = v8_chain._changed(before, plug)
    y = v8_chain.run_plugin(plug, x, sr)
    rec["measured"] = {"level_change_db": round(-v8_dsp.gr_db(x, y, mask, sr), 3)}
    log.add({"stage": "lead_color_eq", **rec})
    if collector is not None:
        collector.capture_plugin(CH_LEAD, "color_eq", plugin_key, plug, meta=rec["measured"])
    y_norm, _ = v8_chain._level_to(y, sr, LEAD_WORK_LEVEL_DB)
    return y_norm


def _run_deesser_slot(
    plugin_key: str,
    x: np.ndarray,
    mask: np.ndarray,
    sr: int,
    profile: V9Profile,
    log: v8_chain.StageLog,
    collector: PresetCollector | None,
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
        set_vst3_param_strict(plug, "cutoff_freq", 5200.0)
        set_vst3_param_strict(plug, "spectral_shaping", 45.0)
        set_vst3_param_strict(plug, "speed", "Fast")

        def deess_render(thr: float) -> np.ndarray:
            set_vst3_param_strict(plug, "threshold", float(thr))
            return v8_chain.run_plugin(plug, x, sr)

        cal = v8_dsp.calibrate(
            deess_render,
            lambda y_: v8_chain.band_attenuation_db(x, y_, sr, sib, v8_chain._DEESS_BAND),
            profile.deess_target_db,
            -50.0,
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
            0.4,
            5.5,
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
    log.add({"stage": "lead_deess", **rec})
    if collector is not None:
        collector.capture_plugin(CH_LEAD, "deesser", plugin_key, plug, meta=rec["measured"])
    return cal.audio


def _run_lead_limiter_slot(
    plugin_key: str,
    x: np.ndarray,
    sr: int,
    profile: V9Profile,
    log: v8_chain.StageLog,
    collector: PresetCollector | None,
) -> np.ndarray:
    if plugin_key == "none" or profile.lead_limiter_peak_gr_db <= 0.0:
        return x
    pmap = get_plugin_map()
    actual_key = lead_mono_plugin_key(plugin_key)
    mono_only = is_mono_only_plugin(actual_key)
    spec = pmap.get(actual_key, v8_chain.KHS_LIMITER)
    plug, rec = v8_chain.load_stage_plugin(spec)
    before = v8_chain._snapshot(plug)
    peak_db = float(20.0 * np.log10(np.max(np.abs(x)) + 1e-12))

    if plugin_key == "khs_limiter":
        set_vst3_param_strict(plug, "bypass", False)
        lo = float(np.clip(peak_db - 8.0, -20.0, 6.0))
        hi = float(np.clip(peak_db - 0.5, -20.0, 6.0))
        holder: dict[str, float] = {}

        def lim_render(thr: float) -> np.ndarray:
            holder["thr"] = thr
            v8_chain.set_khs_db(plug, "threshold", float(thr), -20.0, 6.0)
            return v8_chain.run_plugin(plug, x, sr)

        cal = v8_dsp.calibrate(
            lim_render,
            lambda y_: v8_chain.limiter_peak_gr_db(x, y_, sr, holder["thr"]),
            profile.lead_limiter_peak_gr_db,
            hi,
            lo,
        )
        v8_chain.set_khs_db(plug, "threshold", float(cal.value), -20.0, 6.0)
    elif plugin_key == "waves_l1":
        set_vst3_param_strict(plug, "bypass", False)
        if "auto_release" in plug.parameters:
            set_vst3_param_strict(plug, "auto_release", True)
        lo = float(np.clip(peak_db - 8.0, -30.0, 0.0))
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
            profile.lead_limiter_peak_gr_db,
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
        "target_peak_gr_db": profile.lead_limiter_peak_gr_db,
    }
    log.add({"stage": "lead_limiter", **rec})
    if collector is not None:
        collector.capture_plugin(CH_LEAD, "lead_limiter", actual_key, plug, meta=rec["measured"])
    y_norm, _ = v8_chain._level_to(cal.audio, sr, LEAD_WORK_LEVEL_DB)
    return y_norm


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
) -> tuple[np.ndarray, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """EQ -> section drive -> pluggable comp -> color -> de-ess -> mid sat -> limiter -> balance."""
    pmap = get_plugin_map()
    n = len(lead_front)
    if rack is None:
        from mix_automation.v9.plugin_slots import resolve_v9_plugin_rack

        rack, _ = resolve_v9_plugin_rack("ryo_default", fast_comp=fast_comp)

    eq_cfg = v9_dsp.backing_guided_eq_profile(
        lead_front, inst_work, sr=sr, profile=profile, voice=voice
    )
    plug, rec = v8_chain.load_stage_plugin(pmap[rack.sculpt_eq])
    if "output_gain" in plug.parameters:
        set_vst3_param_strict(plug, "output_gain", 0.0)
    before = v8_chain._snapshot(plug)
    ceq.write_to_plugin(plug, eq_cfg)
    rec["params"] = v8_chain._changed(before, plug)
    rec["bands"] = ceq.active_bands(eq_cfg)
    x = v8_chain.run_plugin(plug, lead_front, sr)
    rec["measured"] = {"level_change_db": round(-v8_dsp.gr_db(lead_front, x, mask, sr), 3)}
    x, g_eq = v8_chain._level_to(x, sr, LEAD_WORK_LEVEL_DB)
    # Write unity output_gain into Persistent Q so Studio One live comp 1 sees the exact -18 dBFS level
    if "output_gain" in plug.parameters and abs(g_eq) > 0.05:
        set_vst3_param_strict(plug, "output_gain", float(np.clip(g_eq, -12.0, 12.0)))
        rec["measured"]["live_output_gain_db"] = round(float(np.clip(g_eq, -12.0, 12.0)), 3)
    log.add({"stage": "lead_backing_guided_eq", **rec})
    if collector is not None:
        collector.capture_plugin(CH_LEAD, "sculpt_eq", rack.sculpt_eq, plug, meta=rec["measured"])
    if "output_gain" in plug.parameters:
        set_vst3_param_strict(plug, "output_gain", 0.0)

    log.add({"stage": "lead_post_eq_trim", "plugin": None, "gain_db": round(g_eq, 3)})

    pre_env, post_env, sec_rows = v9_dsp.section_drive_envelope(
        x,
        inst_work,
        smap,
        sr=sr,
        tempo_bpm=tempo_bpm,
        drive_scale=profile.section_drive_scale,
        drive_max_db=profile.section_drive_max_db,
        restore_max_db=profile.section_restore_max_db,
    )
    chorus_env = v8_chain.fit_len(np.asarray(smap.chorus_env, dtype=np.float64), n)
    x = (x * (10.0 ** (np.asarray(pre_env, dtype=np.float64) / 20.0))).astype(np.float32)
    log.add({"stage": "lead_section_drive_pre", "plugin": None, "sections": sec_rows})

    # Serial levelling compressors (pluggable: RComp / C1 / VCA / none)
    comp1_gr = profile.fast_vca_gr_db if (rack.level_comp2 == "none" and rack.level_comp1 == "vca_compressor") else profile.rcomp1_gr_db
    x = _run_level_comp_slot(
        rack.level_comp1,
        1,
        x,
        mask,
        sr,
        profile.rcomp1_ratio,
        comp1_gr,
        profile.rcomp_attack_ms,
        profile.rcomp_release_ms,
        log,
        collector,
    )
    x = _run_level_comp_slot(
        rack.level_comp2,
        2,
        x,
        mask,
        sr,
        profile.rcomp2_ratio,
        profile.rcomp2_gr_db,
        max(8.0, profile.rcomp_attack_ms * 0.75),
        max(60.0, profile.rcomp_release_ms * 0.9),
        log,
        collector,
    )

    # Parallel attack compressor (pluggable: CLA-76 / VCA / none)
    if rack.parallel_comp != "none" and profile.cla76_mix_chorus > 0.0:
        plug, rec = v8_chain.load_stage_plugin(pmap[rack.parallel_comp])
        if rack.parallel_comp == "waves_cla76":
            cal_par = _calibrate_cla76_gr(plug, x, mask, sr, profile.cla76_target_gr_db)
            set_vst3_param_strict(plug, "input", float(cal_par.value))
            wet = np.asarray(cal_par.audio, dtype=np.float64)
            par_params = {
                key: str(getattr(plug, key))
                for key in ("input", "attack", "release", "ratio", "mix")
            }
            par_gr = cal_par.measured
            par_cal_sum = cal_par.summary()
        elif rack.parallel_comp == "vca_compressor":
            wet_arr, rec_v = _calibrate_vca(
                plug, x, mask, sr, 8.0, 0.30, 0.40, profile.cla76_target_gr_db, rec, apply_unity_makeup=False
            )
            wet = np.asarray(wet_arr, dtype=np.float64)
            par_params = rec_v["params"]
            par_gr = float(rec_v["measured"]["gr_db"])
            par_cal_sum = rec_v["calibration"]
        else:
            raise ValueError(f"unsupported parallel_comp plugin: {rack.parallel_comp!r}")

        act_x, _ = v8_dsp.p56_threshold_db(x, sr)
        act_w, _ = v8_dsp.p56_threshold_db(wet, sr)
        match_db = float(act_x - act_w) if np.isfinite(act_w) else 0.0
        wet *= 10.0 ** (match_db / 20.0)
        delta_mix = profile.cla76_mix_chorus - profile.cla76_mix_other
        mix_env = profile.cla76_mix_other + delta_mix * chorus_env
        x = (x + mix_env * wet).astype(np.float32)
        avg_mix = 0.5 * (profile.cla76_mix_other + profile.cla76_mix_chorus)
        rec["params"] = par_params
        rec["calibration"] = par_cal_sum
        rec["measured"] = {
            "gr_db": round(par_gr, 3),
            "target_gr_db": profile.cla76_target_gr_db,
            "wet_match_db": round(match_db, 2),
            "mix_other": profile.cla76_mix_other,
            "mix_chorus": profile.cla76_mix_chorus,
            "live_send_db": round(20.0 * np.log10(max(avg_mix, 1e-4)) + match_db, 2),
        }
        log.add({"stage": "lead_parallel_comp", **rec})
        if collector is not None:
            collector.capture_plugin(
                CH_FX_PAR_COMP, "parallel_comp", rack.parallel_comp, plug, meta=rec["measured"]
            )
        x, _ = v8_chain._level_to(x, sr, LEAD_WORK_LEVEL_DB)

    # Optical / body compressor (pluggable: LA-2A / CLA-3A / RComp / none)
    x = _run_body_comp_slot(rack.body_comp, x, mask, chorus_env, sr, profile, log, collector)

    # Optional tonal color EQ (pluggable: none / SlickEQ / Pultec EQP-1A / MEQ-5)
    x = _run_color_eq_slot(rack.color_eq, x, mask, sr, log, collector)

    x = (x * (10.0 ** (np.asarray(post_env, dtype=np.float64) / 20.0))).astype(np.float32)
    x, g_comp = v8_chain._level_to(x, sr, LEAD_WORK_LEVEL_DB)
    log.add({"stage": "lead_post_comp_trim", "plugin": None, "gain_db": round(g_comp, 3)})

    # Single-stage de-esser (pluggable: RX 10 De-ess / soothe2 / none)
    x = _run_deesser_slot(rack.deesser, x, mask, sr, profile, log, collector)

    # Band-limited 240Hz-4kHz parallel saturation (pluggable: Saturation Knob / Trash 2 / none)
    if rack.mid_saturator != "none" and profile.mid_sat_amount > 0.05 and profile.mid_sat_wet > 0.0:
        plug, rec = v8_chain.load_stage_plugin(pmap[rack.mid_saturator])
        before = v8_chain._snapshot(plug)
        if rack.mid_saturator == "saturation_knob":
            configure_softube_saturation(plug, amount=profile.mid_sat_amount, sat_type="KEEP LOW")
            rec["params"] = v8_chain._changed(before, plug) | {"saturation": str(plug.saturation)}
        elif rack.mid_saturator == "izotope_trash2":
            configure_trash2_vocal_grit(
                plug,
                drive=float(np.clip(profile.mid_sat_amount * 1.4, 0.8, 4.0)),
                style=0.35,
                wet_mix=100.0,
                low_cut_hz=260.0,
                high_cut_hz=4000.0,
            )
            rec["params"] = v8_chain._changed(before, plug)
        else:
            raise ValueError(f"unsupported mid_saturator plugin: {rack.mid_saturator!r}")

        mid_bp = v9_dsp.midrange_bandpass(x, sr, 240.0, 4000.0)
        sat_wet = v8_chain.run_plugin(plug, mid_bp, sr).astype(np.float64)
        act_bp, _ = v8_dsp.p56_threshold_db(mid_bp, sr)
        act_sw, _ = v8_dsp.p56_threshold_db(sat_wet, sr)
        sat_match_db = float(act_bp - act_sw) if (np.isfinite(act_bp) and np.isfinite(act_sw)) else 0.0
        sat_wet *= 10.0 ** (sat_match_db / 20.0)
        x = (x.astype(np.float64) + profile.mid_sat_wet * sat_wet).astype(np.float32)
        x, _ = v8_chain._level_to(x, sr, LEAD_WORK_LEVEL_DB)
        rec["band_hz"] = [240.0, 4000.0]
        rec["wet_ratio"] = profile.mid_sat_wet
        rec["live_send_db"] = round(
            20.0 * np.log10(max(profile.mid_sat_wet, 1e-4)) + sat_match_db, 2
        )
        log.add({"stage": "lead_mid_parallel_saturation", **rec})
        if collector is not None:
            _capture_pq_filter(
                collector,
                CH_FX_MID_SAT,
                "mid_sat_bandpass",
                hpf_hz=240.0,
                lpf_hz=4000.0,
                note="240Hz-4kHz bandpass before Mid Saturation (zero HF sizzle)",
            )
            collector.capture_plugin(
                CH_FX_MID_SAT,
                "mid_saturator",
                rack.mid_saturator,
                plug,
                meta={"live_send_db": rec["live_send_db"]},
            )

    # Lead peak limiter (pluggable: kHs Limiter / Waves L1 / none)
    x = _run_lead_limiter_slot(rack.lead_limiter, x, sr, profile, log, collector)

    x, sec_bal_rows = v9_dsp.balance_sections_to_backing(
        x,
        inst_work,
        smap,
        sr=sr,
        tempo_bpm=tempo_bpm,
        follow=profile.section_balance_follow,
        chorus_lift_lu=profile.section_chorus_lift_lu,
        quiet_tuck_lu=profile.section_quiet_tuck_lu,
        max_adjust_db=profile.section_balance_max_db,
    )
    log.add({"stage": "lead_section_balance", "plugin": None, "sections": sec_bal_rows})
    return x, eq_cfg, sec_rows, sec_bal_rows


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
) -> dict[str, np.ndarray]:
    """Backing-driven pluggable spatial returns + live FX bus preset capture."""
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
    sends: dict[str, np.ndarray] = {}

    # 1. Doubler (pluggable: Vocal Doubler / Waves Doubler2 / none)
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
        wet_raw = v8_chain.run_plugin(plug, stereo_in, sr)
        wet = v8_dsp.doubler_post(wet_raw, sr, center_db=-6.0, lpf_hz=7500.0)
        if chorus_env is not None and plan.doubler_chorus_extra_db > 0.0:
            lift = 10.0 ** (plan.doubler_chorus_extra_db * chorus_env / 20.0)
            wet = (wet * lift).astype(np.float32)
        sends["doubler"] = (wet * (10.0 ** (plan.doubler_send_db / 20.0))).astype(np.float32)
        rec["post"] = {
            "center_db": -6.0,
            "lpf_hz": 7500.0,
            "send_db": plan.doubler_send_db,
            "chorus_extra_db": plan.doubler_chorus_extra_db,
        }
        log.add({"stage": "send_doubler", **rec})
        if collector is not None:
            collector.capture_plugin(CH_FX_DOUBLER, "doubler", rack.doubler, plug, meta=rec["post"])
            _capture_pq_filter(
                collector,
                CH_FX_DOUBLER,
                "doubler_post_eq",
                lpf_hz=7500.0,
                mid_cut_db=-6.0,
                note="Doubler post filter: Mid -6 dB + 7.5 kHz LPF",
            )

    # 2. Small Room (pluggable: PhoenixVerb / none)
    if rack.room_reverb != "none":
        plug, rec = v8_chain.load_stage_plugin(pmap[rack.room_reverb])
        before = v8_chain._snapshot(plug)
        set_vst3_param_strict(plug, "bypass", False)
        configure_early_room_phoenix(plug, size_m=6.0, rvb_time=plan.room_decay_s, predelay_ms=10.0)
        rec["params"] = v8_chain._changed(before, plug)
        wet = v8_chain.run_plugin(plug, stereo_in, sr)
        wet = v8_dsp.butter_filter(
            v8_dsp.butter_filter(wet, sr, "highpass", 150.0), sr, "lowpass", 2600.0
        )
        sends["room"] = (wet * (10.0 ** (plan.room_send_db / 20.0))).astype(np.float32)
        rec["post"] = {"hpf_hz": 150.0, "lpf_hz": 2600.0, "send_db": plan.room_send_db}
        log.add({"stage": "send_room", **rec})
        if collector is not None:
            collector.capture_plugin(CH_FX_ROOM, "room_reverb", rack.room_reverb, plug, meta=rec["post"])
            _capture_pq_filter(
                collector,
                CH_FX_ROOM,
                "room_post_eq",
                hpf_hz=150.0,
                lpf_hz=2600.0,
                note="Room post filter: 150 Hz HPF + 2.6 kHz LPF",
            )

    # 3. Main Reverb / Plate (pluggable: Rev PLATE-140 / Exponential R2 / none)
    plate: np.ndarray | None = None
    if rack.main_reverb != "none":
        plug, rec = v8_chain.load_stage_plugin(pmap[rack.main_reverb])
        before = v8_chain._snapshot(plug)
        if rack.main_reverb == "rev_plate_140":
            set_vst3_param_strict(plug, "on_off", "Active")
            set_vst3_param_strict(plug, "blend_dry_wet", 1.0)
            set_vst3_param_strict(plug, "pre_delay_ms", float(plan.plate_predelay_ms))
            set_vst3_param_strict(plug, "decay_time", float(plan.plate_decay_s))
            set_vst3_param_strict(plug, "hp_filter_hz", 400.0)
            set_vst3_param_strict(plug, "post_eq_on_off", False)
        elif rack.main_reverb == "exponential_r2":
            configure_clean_plate_r2(
                plug,
                rvb_time=float(plan.plate_decay_s),
                predelay_ms=float(plan.plate_predelay_ms),
                lpf_hz=3200.0,
            )
        else:
            raise ValueError(f"unsupported main_reverb plugin: {rack.main_reverb!r}")
        rec["params"] = v8_chain._changed(before, plug)
        wet = v8_dsp.butter_filter(
            v8_dsp.butter_filter(v8_chain.run_plugin(plug, stereo_in, sr), sr, "highpass", 400.0),
            sr,
            "lowpass",
            2800.0,
        )
        wet = v9_dsp.apply_section_space_automation(wet, chorus_env, profile.verse_space_attenuation_db)
        plate = wet * (10.0 ** (plan.plate_send_db / 20.0))
        rec["post"] = {
            "hpf_hz": 400.0,
            "lpf_hz": 2800.0,
            "send_db": plan.plate_send_db,
            "verse_attenuation_db": profile.verse_space_attenuation_db,
        }
        log.add({"stage": "send_plate", **rec})
        if collector is not None:
            collector.capture_plugin(CH_FX_PLATE, "main_reverb", rack.main_reverb, plug, meta=rec["post"])
            _capture_pq_filter(
                collector,
                CH_FX_PLATE,
                "plate_post_eq",
                hpf_hz=400.0,
                lpf_hz=2800.0,
                note="Main reverb post filter: 400 Hz HPF + 2.8 kHz LPF",
            )

    # 4. Beat-locked Delay (pluggable: kHs Dual Delay / Waves H-Delay / dsp_delay / none)
    delay: np.ndarray | None = None
    if rack.delay != "none":
        start_note = "1/8" if int(plan.delay_type) == 1 else "1/16"
        note_s, _note_lbl = v8_chain.delay_note_s(plan.tempo_bpm, start=start_note)
        delay_ms = float(np.clip(float(note_s) * 1000.0, 80.0, 750.0))
        fb_pct = 18.0 if int(plan.delay_type) == 0 else 28.0
        if rack.delay == "khs_dual_delay":
            plug, rec = v8_chain.load_stage_plugin(pmap["khs_dual_delay"])
            before = v8_chain._snapshot(plug)
            configure_khs_dual_delay_spot(
                plug, delay_ms=delay_ms, feedback=fb_pct, spread=80.0, duck=28.0, mix_pct=100.0
            )
            rec["params"] = v8_chain._changed(before, plug)
            raw_d = v8_chain.run_plugin(plug, stereo_in, sr)
            delay = v8_dsp.butter_filter(
                v8_dsp.butter_filter(raw_d, sr, "highpass", 400.0), sr, "lowpass", 3500.0
            )
            delay = delay * (10.0 ** (plan.delay_send_db / 20.0))
            rec["post"] = {
                "delay_ms": round(delay_ms, 1),
                "feedback_pct": fb_pct,
                "hpf_hz": 400.0,
                "lpf_hz": 3500.0,
                "send_db": plan.delay_send_db,
            }
            log.add({"stage": "send_delay", **rec})
            if collector is not None:
                collector.capture_plugin(CH_FX_DELAY, "delay", "khs_dual_delay", plug, meta=rec["post"])
                _capture_pq_filter(
                    collector,
                    CH_FX_DELAY,
                    "delay_post_eq",
                    hpf_hz=400.0,
                    lpf_hz=3500.0,
                    note="Delay post filter: 400 Hz HPF + 3.5 kHz LPF",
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
                ("hipass", 400.0),
                ("lopass", 3500.0),
                ("analog", "Off"),
            ):
                if k in plug.parameters:
                    try:
                        set_vst3_param_strict(plug, k, v)
                    except (ValueError, KeyError):
                        pass
            rec["params"] = v8_chain._changed(before, plug)
            raw_d = v8_chain.run_plugin(plug, stereo_in, sr)
            delay = v8_dsp.butter_filter(
                v8_dsp.butter_filter(raw_d, sr, "highpass", 400.0), sr, "lowpass", 3500.0
            )
            delay = delay * (10.0 ** (plan.delay_send_db / 20.0))
            rec["post"] = {
                "delay_ms": round(delay_ms, 1),
                "feedback_pct": fb_pct,
                "hpf_hz": 400.0,
                "lpf_hz": 3500.0,
                "send_db": plan.delay_send_db,
            }
            log.add({"stage": "send_delay", **rec})
            if collector is not None:
                collector.capture_plugin(CH_FX_DELAY, "delay", "waves_h_delay", plug, meta=rec["post"])
                _capture_pq_filter(
                    collector,
                    CH_FX_DELAY,
                    "delay_post_eq",
                    hpf_hz=400.0,
                    lpf_hz=3500.0,
                    note="H-Delay post filter: 400 Hz HPF + 3.5 kHz LPF",
                )
        elif rack.delay == "dsp_delay":
            raw_d, drec = v8_chain.render_delay(lead_dry, sr, int(plan.delay_type), plan.tempo_bpm)
            delay = v8_dsp.butter_filter(
                v8_dsp.butter_filter(raw_d, sr, "highpass", 400.0), sr, "lowpass", 3500.0
            )
            delay = delay * (10.0 ** (plan.delay_send_db / 20.0))
            log.add(
                {
                    "stage": "send_delay",
                    "plugin": None,
                    **drec,
                    "tempo_bpm": plan.tempo_bpm,
                    "send_db": plan.delay_send_db,
                }
            )
        else:
            raise ValueError(f"unsupported delay plugin: {rack.delay!r}")

    # 5. Gentle vocal-keyed ducking (3-5 dB) on plate + delay
    if plate is not None or delay is not None:
        act, thr = v8_dsp.p56_threshold_db(lead_dry, sr)
        g = v8_dsp.duck_gain(
            lead_dry, sr, plan.fx_duck_db, thr, act - thr, attack_ms=15.0, release_ms=180.0
        )
        if plate is not None:
            sends["plate"] = (plate * g[: plate.shape[-1]].astype(np.float32)).astype(np.float32)
        if delay is not None:
            sends["delay"] = (delay * g[: delay.shape[-1]].astype(np.float32)).astype(np.float32)
        gr = -20.0 * np.log10(g + 1e-12)
        log.add(
            {
                "stage": "send_fx_duck",
                "plugin": None,
                "dsp": "v8.dsp.duck_gain",
                "depth_db": plan.fx_duck_db,
                "measured": {
                    "mean_gr_db": round(float(np.mean(gr)), 3),
                    "max_gr_db": round(float(np.max(gr)), 3),
                },
            }
        )
    return sends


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
    """100% VST3-reproducible 2mix bus: (optional Sat + Parallel Glue) -> Wave Breaker."""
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
    for _ in range(3):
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
        # Set Wave Breaker drive_db directly for Studio One live master parity
        drive_db = float(np.clip(tries[-1][0], -10.0, 20.0))
        set_vst3_param_strict(plug, "drive_db", drive_db)
        collector.capture_plugin(
            CH_MASTER, "master_limiter", rack.master_limiter, plug, meta={"drive_db": round(drive_db, 3)}
        )

    glue_pct = profile.master_glue_wet * 100.0 if (flags.enable_2mix_glue and rack.master_glue != "none") else 0.0
    stats = {
        "glue_enabled": flags.enable_2mix_glue and rack.master_glue != "none",
        "glue_plugin": rack.master_glue,
        "glue_compression_db": round(glue_comp_db, 4),
        "glue_wet_gr_db": round(glue_gr, 3),
        "glue_wet_pct": round(glue_pct, 1),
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
) -> tuple[float, dict[str, float]]:
    """Align active-region K-LUFS vocal-minus-backing directly to `target_lu`."""
    bal = v9_dsp.compute_competing_balance_db(vocal_bus, inst, sr, active_frame_mask)
    gain_db = float(np.clip(target_lu - bal["k_vi_lu"], -max_adjust_db, max_adjust_db))
    return gain_db, {
        **bal,
        "target_k_vi_lu": round(float(target_lu), 3),
        "applied_gain_db": round(gain_db, 3),
    }
