"""Transparent Dynamic Chain & Plugin Selector for MIX Automation v11.

Decides plugin count, order, and character from objective vocal + backing acoustic diagnosis
plus the user's 8-dimensional macro intent — never forcing a rigid fixed chain or song-specific
hardcoded EQ/space bans.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from mix_automation.v11.analyzer import compute_bidirectional_tonal_targets
from mix_automation.v11.models import (
    PLANNER_VERSION,
    V11_2_PLANNER_VERSION,
    V11_3_PLANNER_VERSION,
    ChainPlan,
    PluginStageSpec,
    SongDiagnosis,
    SpacePlan,
    V11FeatureFlags,
    V11MacroIntent,
    default_feature_flags,
)
from mix_automation.v11_2 import constants as K2
from mix_automation.v11_2.parallel import CH_FX_MID_BODY, CH_FX_MID_SAT, singer_mid_band_hz
from mix_automation.v11_2.space import distance_slew_db_per_s, space_send_corrections
from mix_automation.v11_2.tonal import peaking_edges_hz, plan_lowmid_eq

CH_LEAD = "Vocal_Lead"
CH_VOCAL_BUS = "Vocal_Bus"
CH_MASTER = "Master"


def _plan_space(diag: SongDiagnosis, intent: V11MacroIntent, *, diffuse_match_v2: bool = False) -> SpacePlan:
    """Derive Room / Plate / Delay plan from backing diffuse-field analysis + lyric density.

    Zero hardcoded 'always dark/short' rule:
    - High space_confidence -> trusts measured backing diffuse LPF, width, and blind RT60.
    - Low space_confidence (dense wall-of-sound) -> smoothly blends toward backing spectral tilt
      (color match) and vocal syllable-rate headroom (decay/ducking).
    """
    b = diag.backing
    v = diag.vocal
    conf = float(np.clip(b.space_confidence, 0.1, 0.95))

    # 1. Color / LPF target: blend measured diffuse 80% rolloff with backing tilt expectation
    # Warm backing tilt (~ -6.2) -> ~3600 Hz; bright pop tilt (~ -3.8) -> ~7200 Hz
    bk_bright_idx = float(np.clip((b.spectral_tilt_db_per_oct - (-5.1)) / 1.5, -1.0, 1.0))
    fallback_lpf_hz = float(np.clip(5000.0 + 1800.0 * bk_bright_idx, 2800.0, 8200.0))
    measured_lpf_hz = float(np.clip(b.diffuse_lpf_80pct_hz * 1.05, 2600.0, 9000.0))
    base_lpf_hz = conf * measured_lpf_hz + (1.0 - conf) * fallback_lpf_hz
    # User macro brightness shift (+/- 35%)
    bright_mult = float(2.0 ** (0.45 * intent.space_brightness))
    plate_lpf_hz = round(float(np.clip(base_lpf_hz * bright_mult, 2400.0, 9500.0)), 0)
    # Early room is naturally slightly warmer than plate tail to keep vocal seated without fizz
    room_lpf_hz = round(float(np.clip(plate_lpf_hz * 0.80, 2200.0, 7800.0)), 0)

    # 2. Decay time: blend blind_rt60 with lyric speed / backing packing headroom
    # Fast dense lyrics (syllable_rate > 4.5/s) need tighter decay to stay intelligible;
    # slow ballads (< 2.5/s) welcome lush decay.
    lyric_headroom = float(np.clip((4.8 - v.syllable_rate_hz) / 2.6, 0.0, 1.0))
    fallback_rt60 = float(np.clip(0.95 + 1.15 * lyric_headroom - 0.35 * b.packing_density, 0.70, 2.40))
    measured_rt60 = float(np.clip(b.blind_rt60_s, 0.55, 2.80))
    eff_rt60 = conf * measured_rt60 + (1.0 - conf) * fallback_rt60
    # Tempo-aware plate decay (1 to 3 beats bounded by eff_rt60)
    beat_s = 60.0 / max(diag.tempo_bpm, 55.0)
    plate_decay_s = round(float(np.clip(0.65 * eff_rt60 + 0.35 * (2.0 * beat_s), 0.75, 2.50)), 2)
    room_decay_s = round(float(np.clip(0.32 + 0.18 * (eff_rt60 - 0.8), 0.30, 0.65)), 2)

    # 3. Predelay: sync gently to tempo / lyric rate so consonants stay crisp before tail enters
    room_predelay_ms = round(float(np.clip(8.0 + 4.0 * (1.0 - b.packing_density), 6.0, 16.0)), 1)
    plate_predelay_ms = round(float(np.clip(beat_s * 1000.0 / 16.0, 18.0, 48.0)), 1)

    # 4. Wet send levels (relative to dry vocal): driven by backing diffuse ratio + user macro
    # Baseline calibrated (+1.8..+2.0 dB vs initial draft) from 2-song blind ear confirmation
    # (snow mile & Eva both flagged +8 dB dryness as slightly dry).
    diff_bias_db = float(np.clip((b.diffuse_energy_ratio - 0.25) * 12.0, -3.0, 3.0))
    amt_shift_db = float(3.5 * intent.space_amount)
    room_send_db = round(float(np.clip(-13.5 + 0.7 * diff_bias_db + 0.8 * amt_shift_db, -20.0, -7.5)), 2)
    plate_send_db = round(
        float(np.clip(-15.2 + diff_bias_db + 1.5 * lyric_headroom - 1.5 * b.packing_density + amt_shift_db, -22.0, -8.5)),
        2,
    )

    # Plate ducking scales with lyric speed & packing density so tails bloom in gaps, never smearing words
    plate_duck_db = round(float(np.clip(2.0 + 2.2 * b.packing_density + 1.2 * (1.0 - lyric_headroom), 1.5, 5.5)), 2)

    # 5. Choose Reverb & Delay plugins dynamically by musical character
    room_plugin = "phoenix_verb"
    # Warm/vintage/organic tracks favor Rev PLATE-140 (with runtime silent-bypass safety fallback to R2);
    # bright/modern/electronic tracks favor clean Exponential Audio R2
    plate_plugin = "exponential_r2" if (bk_bright_idx >= 0.05 or b.backing_archetype == "bright_pop_electronic") else "rev_plate_140"

    # Delay: skip on ultra-sparse acoustic ballads unless user asks for more space;
    # choose warm analog H-Delay on warm/rock tracks, clean kHs Dual Delay on crisp modern tracks
    if b.backing_archetype == "sparse_acoustic" and intent.space_amount < 0.15:
        delay_plugin = "none"
        delay_send_db = -60.0
    else:
        delay_plugin = "khs_dual_delay" if bk_bright_idx >= 0.15 else "waves_h_delay"
        delay_send_db = round(float(np.clip(-21.5 + 0.7 * amt_shift_db, -28.0, -14.0)), 2)

    v2_note = ""
    if diffuse_match_v2:
        fix = space_send_corrections(
            plate_lpf_hz=plate_lpf_hz,
            decay_db_per_s=diag.recorded_decay_db_per_s,
            depth_offset_db=intent.depth_offset_db,
            packing_density=b.packing_density,
        )
        room_send_db = round(float(np.clip(room_send_db + fix.room_db, -20.0, -7.5)), 2)
        plate_send_db = round(float(np.clip(plate_send_db + fix.plate_db, -22.0, -8.5)), 2)
        if delay_plugin != "none":
            delay_send_db = round(float(np.clip(delay_send_db + fix.delay_db, -28.0, -14.0)), 2)
        v2_note = (
            f" / 送り量の補正 v2: 残響の明るさ {fix.parts['brightness_db']:+.2f}dB, "
            f"録音の部屋鳴り {fix.parts['recorded_room_db']:+.2f}dB, 初期反射 {fix.parts['early_reflections_db']:+.2f}dB"
        )

    room_hpf_hz = 260.0
    plate_hpf_hz = round(float(np.clip(320.0 + 120.0 * b.mid_occupancy, 280.0, 480.0)), 0)
    delay_hpf_hz = 380.0
    delay_lpf_hz = round(float(np.clip(plate_lpf_hz * 0.72, 2000.0, 5200.0)), 0)

    rationale = (
        f"オケ拡散音場分析 (conf={conf:.2f}, diffuse={b.diffuse_energy_ratio:.2f}, "
        f"diff_lpf80={b.diffuse_lpf_80pct_hz:.0f}Hz, blind_RT60={b.blind_rt60_s:.2f}s) ＋ "
        f"歌詞速度 ({v.syllable_rate_hz:.1f}/s) から決定: "
        f"Room={room_plugin} (LPF {room_lpf_hz:.0f}Hz, {room_decay_s}s, {room_send_db:+.1f}dB), "
        f"Plate={plate_plugin} (LPF {plate_lpf_hz:.0f}Hz, {plate_decay_s}s, {plate_send_db:+.1f}dB, duck {plate_duck_db}dB), "
        f"Delay={delay_plugin}{v2_note}"
    )
    return SpacePlan(
        room_plugin=room_plugin,
        room_send_db=room_send_db,
        room_decay_s=room_decay_s,
        room_predelay_ms=room_predelay_ms,
        room_hpf_hz=room_hpf_hz,
        room_lpf_hz=room_lpf_hz,
        plate_plugin=plate_plugin,
        plate_send_db=plate_send_db,
        plate_decay_s=plate_decay_s,
        plate_predelay_ms=plate_predelay_ms,
        plate_hpf_hz=plate_hpf_hz,
        plate_lpf_hz=plate_lpf_hz,
        plate_duck_db=plate_duck_db,
        delay_plugin=delay_plugin,
        delay_send_db=delay_send_db,
        delay_lpf_hz=delay_lpf_hz,
        delay_hpf_hz=delay_hpf_hz,
        confidence_used=round(conf, 3),
        rationale=rationale,
    )


def build_chain_plan(
    diag: SongDiagnosis,
    intent: V11MacroIntent | None = None,
    *,
    enable_backing_ducking: bool = False,
    feature_flags: V11FeatureFlags | None = None,
    ride_strength: float | None = None,
    extra_params: dict[str, Any] | None = None,
) -> ChainPlan:
    """Dynamically select plugins, stage count, order, and acoustic targets from SongDiagnosis."""
    mi = intent or V11MacroIntent()
    flags = feature_flags or default_feature_flags()
    if flags.mid_occupancy_v2 and diag.backing.mid_occupancy_v2 >= 0.0:
        # v11.2 M4: corrected vocal-band occupancy drives tonal targets and the plate HPF (anchors untouched)
        b_eff = replace(diag.backing, mid_occupancy=diag.backing.mid_occupancy_v2)
        diag = replace(diag, backing=b_eff, tonal_target_delta_db=compute_bidirectional_tonal_targets(diag.vocal, b_eff))
    v = diag.vocal
    b = diag.backing

    lead_stages: list[PluginStageSpec] = []
    bus_stages: list[PluginStageSpec] = []
    master_stages: list[PluginStageSpec] = []
    summary: list[str] = []

    # ------------------------------------------------------------------
    # 1. Pre-Comp Surgical Cleanup (ONLY if resonance/rumble/boxiness warrants it)
    # ------------------------------------------------------------------
    pre_cuts: list[dict[str, float]] = []
    # HPF always needed if sub_rumble exists or low-end mic prox is heavy
    if flags.hpf_jnd_rule and v.hpf_jnd_hz > 0.0:
        # v11.2 M4: highest cutoff that keeps the lowest sung notes within 1 JND (no clamps)
        hpf_hz = round(float(v.hpf_jnd_hz), 1)
        hpf_slope = float(K2.HPF_SLOPE_DB_PER_OCT)
        hpf_note = f", HPF=JND(F0_p10={v.f0_p10_hz:.0f}Hz)"
    elif flags.f0_adaptive_hpf and v.f0_p5_hz > 0.0:
        # Track the singer's lowest sung fundamental; steepen to 24 dB/oct only for heavy rumble
        hpf_hz = round(float(np.clip(0.75 * v.f0_p5_hz, 70.0, 160.0)), 1)
        hpf_slope = 24.0 if v.ltass_dev_db.get("sub_rumble", -26.0) > 10.0 else 18.0
        hpf_note = f", F0_p5={v.f0_p5_hz:.0f}Hz"
    else:
        hpf_hz = 85.0 if v.ltass_dev_db.get("chest_prox", 0.0) < 1.5 else 100.0
        hpf_slope = 18.0
        hpf_note = ""
    needs_box_cut = v.ltass_dev_db.get("box_lowmid", 0.0) >= 1.6
    needs_prox_cut = v.ltass_dev_db.get("chest_prox", 0.0) >= 1.8
    # v11.3: low-mids measured against this backing and kept above this singer's body floor replace the fixed
    # 185 / 440 Hz rules (which stay the fallback for a diagnosis without the measurement)
    lowmid_eq = plan_lowmid_eq(diag.lowmid_snr) if flags.lowmid_snr_excess_eq and diag.lowmid_snr is not None else None
    if lowmid_eq is not None:
        needs_box_cut = needs_prox_cut = False
    if flags.formant_aware_resonance:
        # v11.2 M4: only resonances also present in unvoiced fricatives (fixed mic / room colour)
        res_peaks = tuple(v.fixed_resonance_peaks_hz)
        res_sev = float(v.fixed_resonance_severity_db)
        needs_res_cuts = len(res_peaks) > 0
    else:
        res_peaks = tuple(v.resonance_peaks_hz)
        res_sev = float(v.resonance_severity_db)
        needs_res_cuts = v.resonance_severity_db >= 2.8 and len(v.resonance_peaks_hz) > 0

    if needs_prox_cut:
        cut_db = round(float(np.clip(-0.55 * v.ltass_dev_db["chest_prox"], -3.5, -1.0)), 2)
        pre_cuts.append({"freq_hz": 185.0, "gain_db": cut_db, "q": 1.3})
    if needs_box_cut:
        cut_db = round(float(np.clip(-0.55 * v.ltass_dev_db["box_lowmid"], -3.5, -1.0)), 2)
        pre_cuts.append({"freq_hz": 440.0, "gain_db": cut_db, "q": 1.6})
    if lowmid_eq is not None and lowmid_eq.static_db < 0.0:
        pre_cuts.append({
            "freq_hz": round(lowmid_eq.center_hz, 1), "gain_db": round(lowmid_eq.static_db, 2), "q": round(lowmid_eq.q, 3),
        })
    if needs_res_cuts:
        for f_hz, prom_db in res_peaks[:3]:
            if diag.lowmid_snr is not None and lowmid_eq is not None:
                floor_hz = K2.LOWMID_EDGE_OVER_FLOOR * diag.lowmid_snr.f_floor_hz
                if peaking_edges_hz(f_hz, 4.8)[0] < floor_hz:
                    continue  # a notch there would thin the fundamentals of the low notes
            if flags.formant_aware_resonance:
                # prom_db is the fixed-resonance gain seen in fricatives; same partial-correction share as v11
                cut_db = round(float(np.clip(-0.55 * prom_db, -4.5, 0.0)), 2)
            else:
                cut_db = round(float(np.clip(-0.55 * prom_db, -4.5, -1.2)), 2)
            pre_cuts.append({"freq_hz": f_hz, "gain_db": cut_db, "q": 4.8})

    pre_surgical_enabled = bool(pre_cuts) or v.ltass_dev_db.get("sub_rumble", -26.0) > -18.0
    if pre_surgical_enabled:
        reason = (
            f"コンプ前整理が必要 (res={v.resonance_severity_db:.1f}dB, "
            f"prox_dev={v.ltass_dev_db.get('chest_prox', 0):+.1f}dB, "
            f"box_dev={v.ltass_dev_db.get('box_lowmid', 0):+.1f}dB{hpf_note}) "
            f"→ HPF {hpf_hz:.0f}Hz/{hpf_slope:.0f}dB + 減算 {len(pre_cuts)} バンド"
        )
        lead_stages.append(
            PluginStageSpec(
                slot_id="pre_eq",
                role="pre_surgical_eq",
                plugin_key="persistent_q",
                channel=CH_LEAD,
                reason=reason,
                params={"hpf_hz": hpf_hz, "hpf_slope": hpf_slope, "bands": pre_cuts},
            )
        )
        summary.append(f"[Pre-EQ] Persistent Q 採用: {reason}")
    else:
        summary.append("[Pre-EQ] 省略: 生ボーカルの低域・共振が十分クリーンなため不要")
    if lowmid_eq is not None and diag.lowmid_snr is not None:
        lm = diag.lowmid_snr
        summary.append(
            f"[Low-mid SNR] オケに対する低中域の余り {lm.x_excess_db:+.1f}dB (常時分 {lm.x_persistent_db:+.1f}dB, "
            f"中心 {lm.x_center_hz:.0f}Hz, 声域の床 {lm.f_floor_hz:.0f}Hz) → コンプ前 {lowmid_eq.static_db:+.1f}dB, "
            f"コンプ後 動的 {-lowmid_eq.dynamic_target_db:+.1f}dB @ {lowmid_eq.center_hz:.0f}Hz Q{lowmid_eq.q:.2f}, "
            f"プレゼンス {lowmid_eq.presence_db:+.1f}dB @ {lowmid_eq.presence_hz:.0f}Hz"
        )

    # Compressor topology is decided here (pure computation, identical values to before) so the
    # Stage 4 post-EQ dynamic-band decisions can shape Soothe2 before it is planned.
    # Compute target output 100ms P90-P10 (smaller = tighter internal pressure, locked distance)
    # Dense rock wall needs tighter vocal (~4.5 dB); sparse acoustic allows natural breath (~6.8 dB)
    base_target_micro = float(np.clip(7.0 - 2.4 * b.packing_density, 4.4, 7.2))
    target_micro_dyn = round(float(np.clip(base_target_micro - 1.2 * mi.compression_tightness, 3.6, 8.2)), 2)
    light = flags.light_serial_comp
    if light:
        target_micro_dyn = round(float(np.clip(target_micro_dyn + K2.LIGHT_COMP_MICRO_RELAX_DB, *K2.LIGHT_COMP_MICRO_RANGE_DB)), 2)

    dyn_demand = (
        max(0.0, v.micro_dyn_p90_p10_db - target_micro_dyn) * 0.55
        + max(0.0, v.macro_swing_p95_p15_db - 10.0) * 0.35
        + max(0.0, v.crest_db - 12.5) * 0.30
        + b.packing_density * 2.5
    )

    if dyn_demand < 3.6 and b.packing_density < 0.45 and mi.compression_tightness < 0.35:
        comp_stages = 1
    elif dyn_demand >= 7.2 or (b.packing_density >= 0.62 and v.macro_swing_p95_p15_db >= 12.5):
        comp_stages = 3
    else:
        comp_stages = 2
    peak_gr_2 = round(float(np.clip(2.4 + 0.25 * max(0.0, v.crest_db - 12.0) + 0.6 * mi.compression_tightness, 1.8, 4.8)), 2)
    peak_gr_3 = round(float(np.clip(3.2 + 0.25 * max(0.0, v.crest_db - 12.5) + 1.4 * mi.compression_tightness, 2.5, 6.2)), 2)
    light_opto = False
    light_max_gr = 0.0
    if light:
        if comp_stages == 3 and not (
            b.packing_density >= K2.LIGHT_COMP_THREE_STAGE_DENSITY and v.macro_swing_p95_p15_db >= K2.LIGHT_COMP_THREE_STAGE_SWING_DB
        ):
            comp_stages = 2
        peak_gr_2, peak_gr_3 = (
            round(float(np.clip(K2.LIGHT_COMP_PEAK_SCALE * g, *K2.LIGHT_COMP_PEAK_GR_RANGE_DB)), 2) for g in (peak_gr_2, peak_gr_3)
        )
        light_max_gr = float(K2.LIGHT_COMP_LEVELER_MAX_GR_DB[comp_stages - 1])
        warm = b.backing_archetype in ("sparse_acoustic", "warm_band") and b.spectral_tilt_db_per_oct <= K2.LIGHT_COMP_OPTO_TILT
        light_opto = warm or mi.saturation_drive > K2.LIGHT_COMP_OPTO_DRIVE

    # Stage 4: post-EQ dynamic band needs (Persistent Q band-selective detection)
    prox_dev = float(v.ltass_dev_db.get("chest_prox", 0.0))
    box_dev = float(v.ltass_dev_db.get("box_lowmid", 0.0))
    needs_dyn_lowmid = flags.dynamic_lowmid_tamer and max(prox_dev, box_dev) >= 3.0
    if lowmid_eq is not None:
        needs_dyn_lowmid = lowmid_eq.dynamic_target_db > 0.0
    if comp_stages == 1:
        est_comp_gr = 5.5 if mi.compression_tightness >= 0.3 else 3.5
    elif comp_stages == 2:
        est_comp_gr = peak_gr_2 + 5.5
    else:
        est_comp_gr = peak_gr_3 + 6.5
    if light:
        est_comp_gr = light_max_gr + {1: 0.0, 2: peak_gr_2, 3: peak_gr_3}[comp_stages]
    needs_dyn_onset = flags.dynamic_onset_tamer and (est_comp_gr >= 6.0 or v.onset_ratio_hf_p80_db >= 2.5)

    # Conditional Soothe2: ONLY when harsh/boxy resonance severity actually demands dynamic taming
    mic_eff = v.mic_character
    if flags.formant_aware_resonance and mic_eff == "boxy_roomy" and v.ltass_dev_db.get("box_lowmid", 0.0) < 2.5 and res_sev < 5.5:
        mic_eff = "neutral"  # v11 labelled it boxy only because sung formants read as resonances
    soothe_enabled = (
        res_sev >= 4.0
        or mic_eff in ("bright_harsh", "boxy_roomy")
        or v.ltass_dev_db.get("sibilance_harsh", 0.0) >= 2.2
    )
    if soothe_enabled:
        soothe_depth = round(
            float(np.clip(1.6 + 0.25 * max(0.0, res_sev - 3.0) + 0.3 * max(0.0, v.ltass_dev_db.get("sibilance_harsh", 0.0)), 1.5, 3.8)),
            2,
        )
        soothe_focus_lo = 1800.0 if mic_eff == "bright_harsh" else 450.0
        soothe_note = ""
        if needs_dyn_lowmid and soothe_focus_lo < 600.0:
            # The post-EQ dynamic low-mid band owns ~240-420 Hz; keep Soothe2 off it (no double control)
            soothe_focus_lo = 600.0
            if lowmid_eq is not None:
                soothe_focus_lo = max(600.0, round(peaking_edges_hz(lowmid_eq.center_hz, lowmid_eq.q)[1], 0))
            soothe_note += f", focus_lo→{soothe_focus_lo:.0f}Hz (動的低中域と分担)"
        if needs_dyn_onset and soothe_focus_lo >= 1200.0:
            # The post-EQ dynamic HF-onset band already tames 3-4.4 kHz attacks; relax Soothe2 depth
            soothe_depth = round(soothe_depth * 0.80, 2)
            soothe_note += ", depth×0.80 (動的上中域と分担)"
        reason = (
            f"動的共振抑制が必要 (mic={mic_eff}, res={res_sev:.1f}dB, "
            f"harsh_dev={v.ltass_dev_db.get('sibilance_harsh', 0):+.1f}dB) → Soothe2 depth={soothe_depth}{soothe_note}"
        )
        lead_stages.append(
            PluginStageSpec(
                slot_id="pre_soothe",
                role="resonance_suppressor",
                plugin_key="soothe2",
                channel=CH_LEAD,
                reason=reason,
                params={"depth": soothe_depth, "focus_lo_hz": soothe_focus_lo, "focus_hi_hz": 8500.0},
            )
        )
        summary.append(f"[Resonance] Soothe2 採用: {reason}")
    else:
        summary.append("[Resonance] Soothe2 省略: 動的共振抑制が必要なレベルの刺さり・箱鳴りなし")

    # ------------------------------------------------------------------
    # 2. Dynamic Compressor Topology (1, 2, or 3 stages — calibrated to OUTPUT micro-dynamics!)
    # ------------------------------------------------------------------
    # (target_micro_dyn / comp_stages / peak_gr_* are computed above, before Soothe2.)
    if comp_stages == 1:
        # 1-stage gentle cohesive leveling
        plug_k = "uad_la2a" if b.spectral_tilt_db_per_oct <= -4.9 else "waves_c1"
        if light and not light_opto:
            plug_k = "waves_c1"
        reason = (
            f"1 段コンプ選定 ({plug_k}): ボーカルの元ダイナミクスが安定 "
            f"(micro={v.micro_dyn_p90_p10_db:.1f}dB, macro={v.macro_swing_p95_p15_db:.1f}dB) かつ疎なオケ "
            f"(density={b.packing_density:.2f}) → 出力 micro={target_micro_dyn:.1f}dB 目標"
        )
        lead_stages.append(
            PluginStageSpec(
                slot_id="comp_1",
                role="output_dyn_leveler",
                plugin_key=plug_k,
                channel=CH_LEAD,
                reason=reason,
                params={
                    "target_micro_dyn_db": target_micro_dyn,
                    "max_gr_db": light_max_gr if light else 5.5,
                    "attack_ms": 8.0,
                    "release_ms": 110.0,
                    "ratio": 2.5,
                },
            )
        )
        summary.append(f"[Comp: 1段] {reason}")

    elif comp_stages == 2:
        # 2-stage: Fast peak catcher + Output-dynamics-calibrated optical body leveler
        if flags.onset_based_comp1_attack:
            # Faster attack only when broadband syllable onsets actually spike above the vowel body
            fast_atk = round(float(np.clip(4.5 - 0.65 * max(0.0, v.onset_ratio_bb_p80_db - 1.0), 1.2, 4.5)), 1)
        else:
            fast_atk = round(float(np.clip(5.0 - 0.35 * max(0.0, v.crest_db - 11.0), 1.0, 5.0)), 1)
        stage1_plug = "waves_c1" if b.backing_archetype == "bright_pop_electronic" else "waves_rcomp"
        stage2_plug = "waves_cla3a" if (b.backing_archetype == "dense_rock_wall" and b.spectral_tilt_db_per_oct > -5.2) else "uad_la2a"
        peak_gr = peak_gr_2
        ratio_2 = 3.2
        level_params: dict[str, Any] = {"target_micro_dyn_db": target_micro_dyn, "max_gr_db": 7.5}
        if light:
            fast_atk = min(fast_atk, float(K2.LIGHT_COMP_PEAK_ATTACK_MS))
            ratio_2 = float(K2.LIGHT_COMP_PEAK_RATIO[0])
            level_params["max_gr_db"] = light_max_gr
            if not light_opto:
                stage2_plug = "waves_c1" if stage1_plug == "waves_rcomp" else "waves_rcomp"

        r1 = f"2 段コンプ [1/2] ピーク制御 ({stage1_plug}, atk={fast_atk}ms, ratio={ratio_2}, peak_gr={peak_gr}dB): 語頭の飛び出しのみ抑制"
        r2 = f"2 段コンプ [2/2] 内圧・母音維持 ({stage2_plug}): 出力 micro_dyn={target_micro_dyn:.1f}dB 目標で実測較正"
        lead_stages.append(
            PluginStageSpec(
                slot_id="comp_1",
                role="peak_catcher",
                plugin_key=stage1_plug,
                channel=CH_LEAD,
                reason=r1,
                params={"target_gr_db": peak_gr, "attack_ms": fast_atk, "release_ms": 65.0, "ratio": ratio_2},
            )
        )
        lead_stages.append(
            PluginStageSpec(
                slot_id="comp_2",
                role="output_dyn_leveler",
                plugin_key=stage2_plug,
                channel=CH_LEAD,
                reason=r2,
                params=level_params,
            )
        )
        summary.append(f"[Comp: 2段] {stage1_plug} (ピーク) → {stage2_plug} (出力 micro={target_micro_dyn:.1f}dB 目標)")

    else:
        # 3-stage: Fast FET/RComp transient control -> Deep Opto body -> Vocal Bus VCA glue
        use_76 = v.crest_db >= 14.5 or b.backing_archetype == "dense_rock_wall"
        stage1_plug = "waves_cla76" if use_76 else "waves_rcomp"
        stage2_plug = "uad_la2a"
        peak_gr = peak_gr_3
        bus_glue_gr = round(float(np.clip(1.6 + 1.1 * mi.compression_tightness, 1.0, 3.2)), 2)
        opto_max_gr = round(float(np.clip(7.5 + 2.0 * max(0.0, mi.compression_tightness), 6.5, 9.5)), 2)
        ratio_3 = 4.0
        if light:
            # CLA-76 has no ratio under 4:1, so the gentle peak stage is always RCompressor
            stage1_plug = "waves_rcomp"
            stage2_plug = "uad_la2a" if light_opto else "waves_c1"
            ratio_3 = float(K2.LIGHT_COMP_PEAK_RATIO[1])
            bus_glue_gr = min(bus_glue_gr, float(K2.LIGHT_COMP_GLUE_MAX_GR_DB))
            opto_max_gr = light_max_gr

        r1 = f"3 段コンプ [1/3] 高速ピーク制御 ({stage1_plug}, peak_gr={peak_gr}dB): 高クレスト/高密度オケ対応"
        r2 = f"3 段コンプ [2/3] 内圧・母音レベリング ({stage2_plug}): 出力 micro_dyn={target_micro_dyn:.1f}dB 目標で実測較正"
        r3 = f"3 段コンプ [3/3] バス接着 ({'vca_compressor'}, glue_gr={bus_glue_gr}dB): 距離感の最終ロック"
        lead_stages.append(
            PluginStageSpec(
                slot_id="comp_1",
                role="peak_catcher",
                plugin_key=stage1_plug,
                channel=CH_LEAD,
                reason=r1,
                params={"target_gr_db": peak_gr, "attack_ms": 1.2, "release_ms": 55.0, "ratio": ratio_3},
            )
        )
        lead_stages.append(
            PluginStageSpec(
                slot_id="comp_2",
                role="output_dyn_leveler",
                plugin_key=stage2_plug,
                channel=CH_LEAD,
                reason=r2,
                params={"target_micro_dyn_db": target_micro_dyn, "max_gr_db": opto_max_gr},
            )
        )
        bus_stages.append(
            PluginStageSpec(
                slot_id="bus_glue",
                role="bus_glue_comp",
                plugin_key="vca_compressor",
                channel=CH_VOCAL_BUS,
                reason=r3,
                params={"target_gr_db": bus_glue_gr, "ratio": 2.5, "attack_norm": 0.9, "release_norm": 0.65},
            )
        )
        summary.append(
            f"[Comp: 3段] {stage1_plug} → {stage2_plug} (出力 micro={target_micro_dyn:.1f}dB) → Bus VCA Glue ({bus_glue_gr}dB)"
        )
    if light:
        summary.append(f"[Comp: 軽め] 直列コンプの合計は最大 {est_comp_gr:.1f}dB (言葉の聞き取りはライドと並列の芯が受け持つ)")

    # ------------------------------------------------------------------
    # 3. Conditional Saturation (OFF when clean/acoustic/already gritty; ON only when backing calls for it)
    # ------------------------------------------------------------------
    sat_score = (b.harmonic_grit - 0.42) + 0.35 * (0.50 - v.harmonic_density) + 0.55 * mi.saturation_drive
    if mi.saturation_drive <= -0.45 or (b.backing_archetype == "sparse_acoustic" and mi.saturation_drive < 0.25):
        saturation_enabled = False
    else:
        saturation_enabled = sat_score > 0.08

    if saturation_enabled:
        if b.backing_archetype == "dense_rock_wall" or mi.saturation_drive > 0.45:
            sat_plug = "saturation_knob"
            sat_amt = round(float(np.clip(0.9 + 0.9 * sat_score, 0.7, 2.2)), 2)
            sat_params = {"amount": sat_amt, "sat_type": "NEUTRAL", "bandpass_lo_hz": 220.0, "bandpass_hi_hz": 3500.0}
            reason = f"高密度オケ (grit={b.harmonic_grit:.2f}) に対し中域限定サチュレーション採用 (Saturation Knob amt={sat_amt}, 220-3500Hz)"
        else:
            sat_plug = "slick_eq"
            sat_drive = round(float(np.clip(2.5 + 2.5 * sat_score, 2.0, 5.5)), 2)
            sat_params = {"drive_db": sat_drive, "out_stage": "Silky", "eq_model": "American"}
            reason = f"自然な倍音補強を採用 (TDR VOS SlickEQ Silky drive={sat_drive}dB)"
        lead_stages.append(
            PluginStageSpec(
                slot_id="saturation",
                role="harmonic_saturator",
                plugin_key=sat_plug,
                channel=CH_LEAD,
                reason=reason,
                params=sat_params,
            )
        )
        summary.append(f"[Saturation] {sat_plug} 採用: {reason}")
        if flags.graph_first_parity and (flags.parallel_mid_sat or flags.parallel_mid_body):
            bus = CH_FX_MID_BODY if flags.parallel_mid_body else CH_FX_MID_SAT
            lead_stages[-1] = replace(lead_stages[-1], channel=bus)
            summary.append(f"[Saturation] リードへの直列挿入をやめ、並列バス `{bus}` で中域だけに掛ける")
    else:
        summary.append(
            f"[Saturation] 省略 (未インサート): オケ構成 ({b.backing_archetype}, grit={b.harmonic_grit:.2f}) と声の倍音量に対し不要"
        )

    # ------------------------------------------------------------------
    # 4. Bidirectional Post-Comp Tonal Shaping EQ (allows BOTH boosts for dark mics AND cuts for harsh mics)
    # ------------------------------------------------------------------
    base_deltas = dict(diag.tonal_target_delta_db)
    # Apply user macro intent (tonal_warmth & presence_clarity) cleanly:
    # Warmth smooths upper-mid/HF harshness (and adds at most a gentle low-end cushion),
    # NEVER pumping 460Hz box_lowmid mud!
    post_bands_map = {
        "chest_prox": round(float(np.clip(base_deltas.get("chest_prox", 0.0) + 0.35 * mi.tonal_warmth, -3.5, 1.0)), 2),
        "box_lowmid": round(float(np.clip(base_deltas.get("box_lowmid", 0.0) - 0.5 * max(0.0, mi.presence_clarity), -3.5, 0.0)), 2),
        "presence": round(
            float(np.clip(base_deltas.get("presence", 0.0) + 1.5 * mi.presence_clarity - 0.4 * mi.tonal_warmth, -3.5, 3.8)),
            2,
        ),
        "sibilance_harsh": round(
            float(np.clip(base_deltas.get("sibilance_harsh", 0.0) - 1.4 * mi.tonal_warmth, -4.0, 2.2)),
            2,
        ),
        "air": round(float(np.clip(base_deltas.get("air", 0.0) - 1.2 * mi.tonal_warmth, -3.5, 2.5)), 2),
    }
    if lowmid_eq is not None:
        post_bands_map["chest_prox"] = post_bands_map["box_lowmid"] = 0.0
        # The microphone correction and the lift share one band; the clarity / warmth taste is added on top of either
        mic_gain = base_deltas.get("presence", 0.0)
        taste = 1.5 * mi.presence_clarity - 0.4 * mi.tonal_warmth
        top = max(K2.PRESENCE_LIFT_DB[1], mic_gain + taste)
        post_bands_map["presence"] = round(float(np.clip(min(lowmid_eq.presence_with(mic_gain) + taste, top), -3.5, 3.8)), 2)
    # Subtract any pre-EQ chest/box cuts already applied so we never double-cut
    if needs_prox_cut and post_bands_map["chest_prox"] < 0.0:
        post_bands_map["chest_prox"] = round(post_bands_map["chest_prox"] * 0.35, 2)
    if needs_box_cut and post_bands_map["box_lowmid"] < 0.0:
        post_bands_map["box_lowmid"] = round(post_bands_map["box_lowmid"] * 0.35, 2)

    band_centers = {
        "chest_prox": (190.0, 1.1),
        "box_lowmid": (460.0, 1.3),
        "presence": (2600.0, 1.0),
        "sibilance_harsh": (6200.0, 1.4),
        "air": (10500.0, 0.8),
    }

    presence_lift = lowmid_eq is not None and lowmid_eq.presence_db > 0.0 and post_bands_map["presence"] > 0.0
    if lowmid_eq is not None and presence_lift:
        band_centers["presence"] = (round(lowmid_eq.presence_hz, 1), float(K2.PRESENCE_Q))

    dynamic_bands: list[dict[str, Any]] = []
    fallback_lowmid_static: list[dict[str, Any]] = []
    # Priority 2: dynamic low-mid boom (cuts only loud boomy moments, keeps quiet phrase tails full)
    if needs_dyn_lowmid and lowmid_eq is not None:
        dynamic_bands.append({
            "kind": "lowmid_boom",
            "freq_hz": round(lowmid_eq.center_hz, 1),
            "q": round(lowmid_eq.q, 3),
            "attack_ms": 12.0,
            "release_ms": 110.0,
            "ratio": 4.5,
            "knee_db": 1.5,
            "max_range_db": round(lowmid_eq.dynamic_range_db, 2),
            "target_top20_atten_db": round(lowmid_eq.dynamic_target_db, 2),
            "max_bottom50_atten_db": 0.5,
            # Guard on this singer's fundamentals instead of the average spectrum (VOCAL_LTASS_REF_DB)
            "voice_body_hz": [round(f, 1) for f in lowmid_eq.voice_body_hz],
        })
    elif needs_dyn_lowmid:
        lm_dev = max(prox_dev, box_dev)
        w_box = float(np.clip((box_dev - 1.5) / max(prox_dev + box_dev - 2.0, 1.0), 0.0, 1.0))
        dyn_fc = round(float(np.clip(240.0 + 180.0 * w_box, 240.0, 420.0)), 0)
        # Total-cut cap: pre-EQ static cut of the corresponding band + dynamic range
        pre_fc = 185.0 if dyn_fc < 320.0 else 440.0
        pre_static = max((abs(float(c["gain_db"])) for c in pre_cuts if abs(float(c["freq_hz"]) - pre_fc) < 1.0), default=0.0)
        total_cap = 7.5 if dyn_fc < 320.0 else 6.5
        dyn_range = float(np.clip(2.0 + 0.25 * (lm_dev - 3.0), 2.0, 4.5))
        dyn_range = min(dyn_range, total_cap - pre_static)
        if dyn_range >= 0.8:
            # Hand any extra static post-EQ low-mid cut over to the dynamic band ONLY after it is confirmed;
            # keep a fallback copy so runtime can restore static cuts if dynamic calibration drops the band.
            for bname in ("chest_prox", "box_lowmid"):
                g_prev = post_bands_map[bname]
                if g_prev < 0.0:
                    if abs(g_prev) >= 0.55:
                        fc_s, q_s = band_centers[bname]
                        fallback_lowmid_static.append({"band": bname, "freq_hz": fc_s, "gain_db": g_prev, "q": q_s})
                    post_bands_map[bname] = 0.0
            dynamic_bands.append({
                "kind": "lowmid_boom",
                "freq_hz": dyn_fc,
                "q": 1.35,
                # Hard-ish knee keeps quiet phrase tails out of the gain computer (probe: knee 8 leaked)
                "attack_ms": 12.0,
                "release_ms": 110.0,
                "ratio": 4.5,
                "knee_db": 1.5,
                "max_range_db": round(dyn_range, 2),
                "target_top20_atten_db": round(float(np.clip(1.8 + 0.15 * (lm_dev - 3.0), 1.8, 3.0)), 2),
                "max_bottom50_atten_db": 0.5,
            })
    # Priority 1: dynamic upper-mid onset tamer (catches consonant attacks the compressors exaggerate)
    if needs_dyn_onset:
        bk_bright_idx = float(np.clip((b.spectral_tilt_db_per_oct - (-5.1)) / 1.5, -1.0, 1.0))
        # 4.4-5.6 kHz: consonant-attack core above the singer's formant (2.5-3.5 kHz), so vowels are spared
        onset_fc = round(float(np.clip(4800.0 + 400.0 * bk_bright_idx, 4400.0, 5600.0)), 0)
        dynamic_bands.append({
            "kind": "hf_onset",
            "freq_hz": onset_fc,
            "q": 1.2,
            "attack_ms": 0.8,
            "release_ms": 30.0,
            "ratio": 5.0,
            "knee_db": 1.5,
            "max_range_db": 4.5,
            "target_chain_onset_gain_hf_db": 0.5,
            "max_vowel_atten_db": 0.75,
            "min_selectivity_ratio": 1.4,
        })

    active_post_bands: list[dict[str, float]] = []
    for bname, g_db in post_bands_map.items():
        if abs(g_db) >= 0.55:
            fc, q = band_centers[bname]
            active_post_bands.append({"band": bname, "freq_hz": fc, "gain_db": g_db, "q": q})

    if active_post_bands or dynamic_bands:
        # Use musical broad SlickEQ if simple <=2-band tilt (and SlickEQ isn't already used as saturator),
        # otherwise precise multi-band Persistent Q (always Persistent Q when a dynamic band is planned)
        has_slick = any(s.plugin_key == "slick_eq" for s in lead_stages)
        if (
            not dynamic_bands
            and not presence_lift
            and len(active_post_bands) <= 2
            and not has_slick
            and all(b_["band"] in ("chest_prox", "presence", "air") for b_ in active_post_bands)
        ):
            eq_plug = "slick_eq"
        else:
            eq_plug = "persistent_q"
        desc = ", ".join(f"{b_['band']}({b_['freq_hz']:.0f}Hz)={b_['gain_db']:+.1f}dB" for b_ in active_post_bands)
        if dynamic_bands:
            dyn_desc = "dyn[" + ", ".join(f"{d['kind']}@{d['freq_hz']:.0f}Hz" for d in dynamic_bands) + "]"
            desc = f"{desc}, {dyn_desc}" if desc else dyn_desc
        reason = f"双方向トーン整合 (mic={v.mic_character}, オケ傾斜={b.spectral_tilt_db_per_oct:+.1f}dB/oct): {desc}"
        post_params: dict[str, Any] = {"bands": active_post_bands}
        if dynamic_bands:
            post_params["dynamic_bands"] = dynamic_bands
        if fallback_lowmid_static:
            post_params["fallback_lowmid_static"] = fallback_lowmid_static
        lead_stages.append(
            PluginStageSpec(
                slot_id="post_eq",
                role="post_tonal_eq",
                plugin_key=eq_plug,
                channel=CH_LEAD,
                reason=reason,
                params=post_params,
            )
        )
        summary.append(f"[Post-EQ] {eq_plug} 採用: {desc}")
    else:
        summary.append("[Post-EQ] 省略: オケ傾斜と声の帯域バランスが既に整合範囲内")

    # ------------------------------------------------------------------
    # 5. Post-Comp De-Esser (catches sibilance raised by compression without lisping)
    # ------------------------------------------------------------------
    deesser_enabled = v.sibilance_excess_db > -0.5 or comp_stages >= 2
    if deesser_enabled:
        deess_thr = round(float(np.clip(-20.0 - 0.8 * max(0.0, v.sibilance_excess_db), -28.0, -16.0)), 1)
        reason = f"コンプ後ディエッサー採用 (sib_ex={v.sibilance_excess_db:+.1f}dB, comp={comp_stages}段): 歯擦音ピークのみ自然制御"
        lead_stages.append(
            PluginStageSpec(
                slot_id="post_deess",
                role="post_comp_deesser",
                plugin_key="rx10_deess",
                channel=CH_LEAD,
                reason=reason,
                params={
                    "threshold_db": deess_thr,
                    "cutoff_hz": 5400.0,
                    "calibrate_to_excess": bool(flags.deesser_target_calibration),
                },
            )
        )
        summary.append(f"[De-Esser] RX 10 De-ess 採用: {reason}")
    else:
        summary.append("[De-Esser] 省略: 歯擦音過多が認められないため不要")

    # ------------------------------------------------------------------
    # 6. Space Plan (Backing Diffuse-Field + Confidence + Lyric Speed)
    # ------------------------------------------------------------------
    space = _plan_space(diag, mi, diffuse_match_v2=flags.space_diffuse_match_v2)
    summary.append(f"[Space] {space.rationale}")

    # ------------------------------------------------------------------
    # 7. Master Safety Chain (minimal, transparent)
    # ------------------------------------------------------------------
    master_stages.append(
        PluginStageSpec(
            slot_id="master_glue",
            role="master_bus_glue",
            plugin_key="vca_compressor",
            channel=CH_MASTER,
            reason="2mix 全体の軽い接着 (parallel/light glue <= 1.2dB)",
            params={"target_gr_db": 0.9, "ratio": 2.0, "attack_norm": 2.1, "release_norm": 0.7, "sc_hpf_hz": 110.0},
        )
    )
    master_stages.append(
        PluginStageSpec(
            slot_id="master_limiter",
            role="master_true_peak_limiter",
            plugin_key="wave_breaker",
            channel=CH_MASTER,
            reason="トゥルーピーク保護 (-0.8 dBTP)",
            params={"threshold_db": -0.8},
        )
    )

    mid_band_hz: tuple[float, float] | None = None
    if flags.graph_first_parity and flags.parallel_mid_body and diag.lowmid_snr is not None:
        mid_band_hz = singer_mid_band_hz(diag.lowmid_snr)
        summary.append(f"[FX Mid Body] 声に合わせた帯域 {mid_band_hz[0]:.0f}-{mid_band_hz[1]:.0f}Hz")

    # Target mid-band (300-3500 Hz) masking margin:
    # Because bass/drums/highs live outside 300-3500 Hz, a seated vocal (k_vi_lu ~ -1.5..-0.3 LU)
    # sits roughly +2.8..+3.6 dB above the backing inside the vocal mid-band itself.
    target_mid_margin = round(float(np.clip(2.8 + 0.6 * b.packing_density + mi.depth_offset_db, 0.2, 6.0)), 2)

    if enable_backing_ducking:
        summary.append("[Backing Ducking] 有効 (最終仕上げモード: 衝突帯域のみ <= 1.0 dB)")
    else:
        summary.append("[Backing Ducking] OFF (ボーカル単体処理でオケへ収める原則を徹底)")

    return ChainPlan(
        song_name=diag.song_name,
        comp_stage_count=comp_stages,
        saturation_enabled=saturation_enabled,
        pre_surgical_enabled=pre_surgical_enabled,
        soothe_enabled=soothe_enabled,
        deesser_enabled=deesser_enabled,
        backing_ducking_enabled=enable_backing_ducking,
        target_output_micro_dyn_db=target_micro_dyn,
        target_mid_margin_db=target_mid_margin,
        max_automation_db=3.0,
        max_slew_db_per_s=round(distance_slew_db_per_s(diag.tempo_bpm), 3) if flags.space_diffuse_match_v2 else 1.2,
        lead_stages=tuple(lead_stages),
        bus_stages=tuple(bus_stages),
        master_stages=tuple(master_stages),
        space=space,
        macro_intent=mi,
        summary_lines=tuple(summary),
        planner_version=(
            V11_3_PLANNER_VERSION if flags.is_v11_3 else V11_2_PLANNER_VERSION if flags.is_v11_2 else PLANNER_VERSION
        ),
        feature_flags=flags,
        extra_params=dict(extra_params or {}),
        parallel_mid_band_hz=mid_band_hz,
        ride_strength=(
            float(K2.RIDE_STRENGTH_DEFAULT if ride_strength is None else ride_strength) if flags.syllable_ride else 0.0
        ),
    )


def _format_version_line(plan: ChainPlan) -> str:
    flag_d = plan.feature_flags.to_dict()
    on = [k for k, v in flag_d.items() if v]
    off = [k for k, v in flag_d.items() if not v]
    return (
        f"- planner: `{plan.planner_version}` / space baseline: `v{plan.space_baseline_version}` / "
        f"feature flags ON: `{', '.join(on) or '-'}` / OFF: `{', '.join(off) or '-'}`"
    )


def format_plan_markdown(diag: SongDiagnosis, plan: ChainPlan) -> str:
    """Format a readable Japanese report explaining the diagnosis and dynamic plugin choices."""
    lines = [
        f"# MIX Automation v11 音響診断 & 動的プラグイン選定レポート: {diag.song_name}",
        "",
        _format_version_line(plan),
        f"- BPM: `{diag.tempo_bpm:.2f}` / 長さ: `{diag.duration_s:.1f}s` / SR: `{diag.sr} Hz`",
        f"- 選定コンプ段数: **`{plan.comp_stage_count} 段`** / 出力 micro-dynamics 目標: **`{plan.target_output_micro_dyn_db:.2f} dB`**",
        f"- サチュレーション: **`{'ON' if plan.saturation_enabled else 'OFF (未インサート)'}`** / オケダッキング: **`{'ON (軽微)' if plan.backing_ducking_enabled else 'OFF (ボーカル単体主義)'}`**",
        "",
        "## 1. 音響診断サマリー",
    ]
    for note in diag.notes:
        lines.append(f"- {note}")

    lines.extend(["", "## 2. 動的選定チェーン（Lead → Vocal Bus → Master）", ""])
    lines.append("| チャンネル | スロット | 選定プラグイン | 選定理由 |")
    lines.append("| :--- | :--- | :--- | :--- |")
    for st in (*plan.lead_stages, *plan.bus_stages, *plan.master_stages):
        lines.append(f"| `{st.channel}` | `{st.slot_id}` | `{st.plugin_key}` | {st.reason} |")

    lines.extend([
        "",
        "## 3. 拡散音場ベースの空間設計",
        f"- {plan.space.rationale}",
        "",
        "## 4. 選定サマリー",
    ])
    for s in plan.summary_lines:
        lines.append(f"- {s}")
    lines.append("")
    return "\n".join(lines)
