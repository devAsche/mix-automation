"""v9.2 deterministic, guardrail-bounded VST3 processing chain.

v9.2 refinements:
  - Doubler LPF tightened to 7.5 kHz with warmer blend level so Side/Mid widens smoothly.
  - `v9_master_bus` supports reusing a calibrated `fixed_glue_compression_db` across ablation
    level variants, cutting multi-variant render time substantially without changing audio.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from mix_automation.config.plugin_registry import get_plugin_map
from mix_automation.dsp.vst3_adapter import (
    configure_early_room_phoenix,
    configure_rx10_voice_denoise,
    configure_softube_saturation,
    configure_softube_vca,
    configure_uad_la2a,
    set_vst3_param_strict,
)
from mix_automation.v8 import chain as v8_chain
from mix_automation.v8 import correction_eq as ceq
from mix_automation.v8 import dsp as v8_dsp
from mix_automation.v9 import dsp as v9_dsp
from mix_automation.v9.config import AblationFlags, V9Profile

if TYPE_CHECKING:
    from mix_automation.v8.sections import SectionMap

LEAD_WORK_LEVEL_DB = v8_chain.LEAD_WORK_LEVEL_DB
INST_WORK_LUFS = v8_chain.INST_WORK_LUFS
MIX_WORK_LUFS = v8_chain.MIX_WORK_LUFS
MASTER_SAT_TYPE = v8_chain.MASTER_SAT_TYPE
MASTER_GLUE_KW = v8_chain.MASTER_GLUE_KW
MASTER_LIMITER_THRESHOLD_DB = v8_chain.MASTER_LIMITER_THRESHOLD_DB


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
) -> tuple[np.ndarray, dict[str, Any]]:
    """Calibrate one Waves RCompressor stage to an exact safe GR target."""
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
    neutral = v8_chain.run_plugin(plug, x, sr)
    act_in, _ = v8_dsp.p56_threshold_db(x, sr)
    lo = float(np.clip(act_in - 22.0, *v8_chain.RCOMP_THR_RANGE_DB))
    hi = float(np.clip(act_in + 8.0, *v8_chain.RCOMP_THR_RANGE_DB))

    def render(thr: float) -> np.ndarray:
        set_vst3_param_strict(plug, "threshold", float(thr))
        return v8_chain.run_plugin(plug, x, sr)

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
            "input_active_db": round(act_in, 2),
        },
    }
    return cal.audio, rec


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
    fast_comp: bool = False,
    voice: str = "ryo",
) -> tuple[np.ndarray, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """EQ -> section drive -> guarded comp -> de-ess -> mid sat -> limiter -> balance."""
    pmap = get_plugin_map()
    n = len(lead_front)

    eq_cfg = v9_dsp.backing_guided_eq_profile(
        lead_front, inst_work, sr=sr, profile=profile, voice=voice
    )
    plug, rec = v8_chain.load_stage_plugin(pmap["persistent_q"])
    before = v8_chain._snapshot(plug)
    ceq.write_to_plugin(plug, eq_cfg)
    rec["params"] = v8_chain._changed(before, plug)
    rec["bands"] = ceq.active_bands(eq_cfg)
    x = v8_chain.run_plugin(plug, lead_front, sr)
    rec["measured"] = {"level_change_db": round(-v8_dsp.gr_db(lead_front, x, mask, sr), 3)}
    log.add({"stage": "lead_backing_guided_eq", **rec})

    x, g_eq = v8_chain._level_to(x, sr, LEAD_WORK_LEVEL_DB)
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

    if fast_comp:
        plug, rec = v8_chain.load_stage_plugin(pmap["vca_compressor"])
        before = v8_chain._snapshot(plug)
        vca_kw = {
            "ratio": 3.0,
            "attack_norm": 0.55,
            "release_norm": 0.85,
            "sc_hpf_hz": 120.0,
            "output_db": 0.0,
            "dry_wet": 100.0,
            "output_drive": 0.1,
        }
        configure_softube_vca(plug, threshold_db=10.0, **vca_kw)
        neutral = v8_chain.run_plugin(plug, x, sr)

        def vca_render(thr: float) -> np.ndarray:
            set_vst3_param_strict(plug, "compression_db", float(thr))
            return v8_chain.run_plugin(plug, x, sr)

        cal = v8_dsp.calibrate(
            vca_render,
            lambda y_: v8_chain._static_gain_comp_gr(x, y_, neutral, mask, sr),
            profile.fast_vca_gr_db,
            -38.0,
            -6.0,
        )
        set_vst3_param_strict(plug, "compression_db", float(cal.value))
        rec["params"] = v8_chain._changed(before, plug)
        rec["calibration"] = cal.summary()
        rec["measured"] = {"gr_db": round(cal.measured, 3), "target_gr_db": profile.fast_vca_gr_db}
        log.add({"stage": "lead_fast_vca", **rec})
        x, _ = v8_chain._level_to(cal.audio, sr, LEAD_WORK_LEVEL_DB)
    else:
        plug, rec0 = v8_chain.load_stage_plugin(pmap["waves_rcomp"])
        rcomp_specs = (
            (
                profile.rcomp1_ratio,
                profile.rcomp1_gr_db,
                profile.rcomp_attack_ms,
                profile.rcomp_release_ms,
            ),
            (
                profile.rcomp2_ratio,
                profile.rcomp2_gr_db,
                max(8.0, profile.rcomp_attack_ms * 0.75),
                max(60.0, profile.rcomp_release_ms * 0.9),
            ),
        )
        for k, (ratio, target_gr, atk, rel) in enumerate(rcomp_specs, start=1):
            y, rec = _calibrate_rcomp(plug, x, mask, sr, ratio, atk, rel, target_gr, rec0)
            log.add({"stage": f"lead_rcomp{k}", **rec})
            x, _ = v8_chain._level_to(y, sr, LEAD_WORK_LEVEL_DB)

        if profile.cla76_mix_chorus > 0.0:
            plug, rec = v8_chain.load_stage_plugin(pmap["waves_cla76"])
            cal76 = _calibrate_cla76_gr(plug, x, mask, sr, profile.cla76_target_gr_db)
            set_vst3_param_strict(plug, "input", float(cal76.value))
            wet = np.asarray(cal76.audio, dtype=np.float64)
            act_x, _ = v8_dsp.p56_threshold_db(x, sr)
            act_w, _ = v8_dsp.p56_threshold_db(wet, sr)
            match_db = float(act_x - act_w) if np.isfinite(act_w) else 0.0
            wet *= 10.0 ** (match_db / 20.0)
            delta_mix = profile.cla76_mix_chorus - profile.cla76_mix_other
            mix_env = profile.cla76_mix_other + delta_mix * chorus_env
            x = (x + mix_env * wet).astype(np.float32)
            rec["params"] = {
                key: str(getattr(plug, key))
                for key in ("input", "attack", "release", "ratio", "mix")
            }
            rec["calibration"] = cal76.summary()
            rec["measured"] = {
                "gr_db": round(cal76.measured, 3),
                "target_gr_db": profile.cla76_target_gr_db,
                "wet_match_db": round(match_db, 2),
                "mix_other": profile.cla76_mix_other,
                "mix_chorus": profile.cla76_mix_chorus,
            }
            log.add({"stage": "lead_cla76_parallel", **rec})
            x, _ = v8_chain._level_to(x, sr, LEAD_WORK_LEVEL_DB)

    plug, rec = v8_chain.load_stage_plugin(pmap["uad_la2a"])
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
            cal_other.audio.astype(np.float64) * (1.0 - chorus_env)
            + yc_comp * chorus_env
        ).astype(np.float32)
        pr_chorus = round(cal_chorus.value)
        gr_chorus = round(cal_chorus.measured, 3)
    else:
        y = cal_other.audio
        pr_chorus = round(cal_other.value)
        gr_chorus = round(cal_other.measured, 3)
    rec["params"] = {
        "peak_reduct_other": round(cal_other.value),
        "peak_reduct_chorus": pr_chorus,
        "gain": "35",
    }
    rec["measured"] = {
        "gr_other_db": round(cal_other.measured, 3),
        "gr_chorus_db": gr_chorus,
        "chorus_makeup_db": round(chorus_makeup_db, 3),
        "target_other_db": profile.la2a_gr_other_db,
        "target_chorus_db": profile.la2a_gr_chorus_db,
    }
    log.add({"stage": "lead_la2a", **rec})
    x = y

    x = (x * (10.0 ** (np.asarray(post_env, dtype=np.float64) / 20.0))).astype(np.float32)
    x, g_comp = v8_chain._level_to(x, sr, LEAD_WORK_LEVEL_DB)
    log.add({"stage": "lead_post_comp_trim", "plugin": None, "gain_db": round(g_comp, 3)})

    if profile.deess_target_db > 0.0:
        plug, rec = v8_chain.load_stage_plugin(pmap["rx10_deess"])
        before = v8_chain._snapshot(plug)
        set_vst3_param_strict(plug, "global_bypass", False)
        set_vst3_param_strict(plug, "output_ess_only", False)
        set_vst3_param_strict(plug, "algorithm", "Spectral De-ess")
        set_vst3_param_strict(plug, "absolute_mode", False)
        set_vst3_param_strict(plug, "cutoff_freq", 5200.0)
        set_vst3_param_strict(plug, "spectral_shaping", 45.0)
        set_vst3_param_strict(plug, "speed", "Fast")
        sib = v8_chain.sibilant_mask(x, sr, mask)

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
        rec["params"] = v8_chain._changed(before, plug)
        rec["calibration"] = cal.summary()
        rec["measured"] = {
            "sibilant_5_10k_atten_db": round(cal.measured, 3),
            "target_db": profile.deess_target_db,
        }
        log.add({"stage": "lead_deess", **rec})
        x = cal.audio

    if profile.mid_sat_amount > 0.05 and profile.mid_sat_wet > 0.0:
        plug, rec = v8_chain.load_stage_plugin(pmap["saturation_knob"])
        before = v8_chain._snapshot(plug)
        configure_softube_saturation(plug, amount=profile.mid_sat_amount, sat_type="KEEP LOW")
        rec["params"] = v8_chain._changed(before, plug) | {"saturation": str(plug.saturation)}
        mid_bp = v9_dsp.midrange_bandpass(x, sr, 240.0, 4000.0)
        sat_wet = v8_chain.run_plugin(plug, mid_bp, sr).astype(np.float64)
        act_bp, _ = v8_dsp.p56_threshold_db(mid_bp, sr)
        act_sw, _ = v8_dsp.p56_threshold_db(sat_wet, sr)
        if np.isfinite(act_bp) and np.isfinite(act_sw):
            sat_wet *= 10.0 ** ((act_bp - act_sw) / 20.0)
        x = (x.astype(np.float64) + profile.mid_sat_wet * sat_wet).astype(np.float32)
        x, _ = v8_chain._level_to(x, sr, LEAD_WORK_LEVEL_DB)
        rec["band_hz"] = [240.0, 4000.0]
        rec["wet_ratio"] = profile.mid_sat_wet
        log.add({"stage": "lead_mid_parallel_saturation", **rec})

    plug, rec = v8_chain.load_stage_plugin(v8_chain.KHS_LIMITER)
    before = v8_chain._snapshot(plug)
    set_vst3_param_strict(plug, "bypass", False)
    peak_db = float(20.0 * np.log10(np.max(np.abs(x)) + 1e-12))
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
    rec["params"] = v8_chain._changed(before, plug)
    rec["calibration"] = cal.summary()
    rec["measured"] = {
        "peak_gr_p99_db": round(cal.measured, 3),
        "target_peak_gr_db": profile.lead_limiter_peak_gr_db,
    }
    log.add({"stage": "lead_limiter", **rec})
    x, _ = v8_chain._level_to(cal.audio, sr, LEAD_WORK_LEVEL_DB)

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
) -> dict[str, np.ndarray]:
    """Backing-driven spatial returns tuned for natural width & smooth blend."""
    pmap = get_plugin_map()
    n = len(lead_dry)
    stereo_in = np.stack([lead_dry, lead_dry]).astype(np.float32)
    chorus_env = (
        None
        if smap is None
        else v8_chain.fit_len(np.asarray(smap.chorus_env, np.float64), n)
    )
    sends: dict[str, np.ndarray] = {}

    # 1. Doubler: Mid -6 dB, LPF 7.5 kHz (warm width without top-end smear)
    plug, rec = v8_chain.load_stage_plugin(pmap["vocal_doubler"])
    before = v8_chain._snapshot(plug)
    set_vst3_param_strict(plug, "bypass", False)
    set_vst3_param_strict(plug, "effect_only", True)
    set_vst3_param_strict(plug, "amount", 100.0)
    set_vst3_param_strict(plug, "separation", 100.0)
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

    # 2. Small Room (early-reflection glue across verse & chorus)
    plug, rec = v8_chain.load_stage_plugin(pmap["phoenix_verb"])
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

    # 3. Plate (HPF 400 Hz / LPF 2.8 kHz, gentle verse attenuation)
    plug, rec = v8_chain.load_stage_plugin(pmap["rev_plate_140"])
    before = v8_chain._snapshot(plug)
    set_vst3_param_strict(plug, "on_off", "Active")
    set_vst3_param_strict(plug, "blend_dry_wet", 1.0)
    set_vst3_param_strict(plug, "pre_delay_ms", float(plan.plate_predelay_ms))
    set_vst3_param_strict(plug, "decay_time", float(plan.plate_decay_s))
    set_vst3_param_strict(plug, "hp_filter_hz", 400.0)
    set_vst3_param_strict(plug, "post_eq_on_off", False)
    rec["params"] = v8_chain._changed(before, plug)
    wet = v8_dsp.butter_filter(v8_chain.run_plugin(plug, stereo_in, sr), sr, "lowpass", 2800.0)
    wet = v9_dsp.apply_section_space_automation(wet, chorus_env, profile.verse_space_attenuation_db)
    plate = wet * (10.0 ** (plan.plate_send_db / 20.0))
    rec["post"] = {
        "lpf_hz": 2800.0,
        "send_db": plan.plate_send_db,
        "verse_attenuation_db": profile.verse_space_attenuation_db,
    }
    log.add({"stage": "send_plate", **rec})

    # 4. Beat-locked Delay (400 Hz-3.5 kHz)
    delay, drec = v8_chain.render_delay(lead_dry, sr, int(plan.delay_type), plan.tempo_bpm)
    delay = v8_dsp.butter_filter(
        v8_dsp.butter_filter(delay, sr, "highpass", 400.0), sr, "lowpass", 3500.0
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

    # 5. Gentler vocal-keyed ducking (3-5 dB) so space stays present while singing
    act, thr = v8_dsp.p56_threshold_db(lead_dry, sr)
    g = v8_dsp.duck_gain(
        lead_dry, sr, plan.fx_duck_db, thr, act - thr, attack_ms=15.0, release_ms=180.0
    )
    g = g[: plate.shape[-1]].astype(np.float32)
    sends["plate"] = (plate * g).astype(np.float32)
    sends["delay"] = (delay * g).astype(np.float32)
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
    fixed_glue_compression_db: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """100% VST3-reproducible 2mix bus: (optional Sat + Parallel Glue) -> Wave Breaker."""
    pmap = get_plugin_map()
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
        plug, rec = v8_chain.load_stage_plugin(pmap["saturation_knob"])
        before = v8_chain._snapshot(plug)
        configure_softube_saturation(
            plug, amount=profile.master_sat_amount, sat_type=MASTER_SAT_TYPE
        )
        rec["params"] = v8_chain._changed(before, plug) | {"saturation": str(plug.saturation)}
        y = v8_chain.run_plugin(plug, x, sr)
        rec["measured"] = {"level_change_db": round(-v8_dsp.gr_db(x, y, mask, sr), 3)}
        log.add({"stage": "mix_saturation", **rec})
        x = y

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

    plug, rec = v8_chain.load_stage_plugin(pmap["wave_breaker"])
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
    glue_pct = profile.master_glue_wet * 100.0 if flags.enable_2mix_glue else 0.0
    stats = {
        "glue_enabled": flags.enable_2mix_glue,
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
