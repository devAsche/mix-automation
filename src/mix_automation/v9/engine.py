"""v9.14.0 engine entry point: reversible perceptual closed-loop + tucked blend, crisp articulation, & explicit inst/bpm/stem support."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import ndimage

from mix_automation.config.plugin_registry import get_plugin_map
from mix_automation.io.audio_loader import (
    consolidate_vocal_stem_folder,
    filename_section_hint,
    load_audio,
    set_stem_role_overrides,
)
from mix_automation.provenance import render_provenance
from mix_automation.v8 import chain as v8_chain
from mix_automation.v8 import correction_eq as ceq
from mix_automation.v8 import dsp as v8_dsp
from mix_automation.v8.engine import (
    SR,
    _json_default,
    estimate_tempo_bpm,
    fresh_output_dir,
    song_slug,
)
from mix_automation.v8.sections import RAMP_BEATS, build_section_map, ramped_steps
from mix_automation.v9 import chain as v9_chain
from mix_automation.v9 import dsp as v9_dsp
from mix_automation.v9.config import (
    V9_VERSION,
    V9_VERSION_TAG,
    AblationFlags,
    V9Profile,
    V9Stage,
    adapt_profile_for_backing_density,
    load_v9_profile,
    validate_v9_profile,
)
from mix_automation.v9.plugin_slots import (
    PresetCollector,
    V9PluginRack,
    resolve_v9_plugin_rack,
)

ENGINE_NAME = "v9"


def _write(path: Path, x: np.ndarray, sr: int, subtype: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(x, dtype=np.float32)
    sf.write(str(path), a.T if a.ndim == 2 else a, sr, subtype=subtype)


def _apply_filename_section_hints(
    smap: Any,
    ind_mains: list[Any],
    tempo_bpm: float,
    sr: int,
    n: int,
    log: v8_chain.StageLog,
) -> None:
    """Relabel sections when lead stem filenames explicitly mark chorus ('サビ') or quiet ('落ち')."""
    if not ind_mains or not getattr(smap, "sections", None):
        return

    hop = max(1, int(0.05 * sr))
    bridge_fr = max(1, round(1.5 / 0.05))
    hints: list[tuple[float, float, str]] = []
    for s_obj in ind_mains:
        hint = filename_section_hint(Path(str(s_obj.source_file)).stem)
        if hint not in ("chorus", "quiet"):
            continue
        raw = np.asarray(s_obj.raw_mono, dtype=np.float32)
        nf = int(np.ceil(len(raw) / hop))
        if nf < 4:
            continue
        pad = np.pad(raw, (0, nf * hop - len(raw)))
        rms = np.sqrt(np.mean(pad.reshape(nf, hop) ** 2, axis=1))
        closed = ndimage.binary_closing(rms > 1.5e-3, structure=np.ones(bridge_fr, dtype=bool))
        lbl, n_isl = ndimage.label(closed)
        for k in range(1, n_isl + 1):
            pts = np.flatnonzero(lbl == k)
            t0 = round(float(pts[0]) * 0.05, 2)
            t1 = round(min(n / float(sr), float(pts[-1] + 1) * 0.05), 2)
            if t1 - t0 >= 2.0:
                hints.append((t0, t1, hint))

    if not hints:
        return

    suffix_by_type = {"chorus": "Chorus", "quiet": "Quiet_Bridge_Verse"}
    relabels: list[dict[str, Any]] = []
    for sec in smap.sections:
        cur_t = sec.get("type")
        a_s = float(sec.get("active_s") or 0.0)
        if cur_t is None or a_s < 1.0:
            continue
        s0, s1 = float(sec["t0"]), float(sec["t1"])
        ov_by_hint = {"chorus": 0.0, "quiet": 0.0}
        for h0, h1, ht in hints:
            ov = max(0.0, min(s1, h1) - max(s0, h0))
            if ov > 0.0:
                ov_by_hint[ht] += ov
        best_ht = max(ov_by_hint, key=lambda k: ov_by_hint[k])
        best_ov = ov_by_hint[best_ht]
        if best_ht != cur_t and best_ov >= max(3.0, 0.45 * a_s):
            old_lbl = str(sec["label"])
            num_head, sep, _rest = old_lbl.partition("_")
            new_lbl = (
                f"{num_head}_{suffix_by_type[best_ht]}"
                if (sep and num_head.isdigit())
                else suffix_by_type[best_ht]
            )
            sec["type"] = best_ht
            sec["label"] = new_lbl
            relabels.append(
                {
                    "t0": round(s0, 2),
                    "t1": round(s1, 2),
                    "from": old_lbl,
                    "to": new_lbl,
                    "hint_s": round(best_ov, 2),
                }
            )

    if relabels:
        bounds = [float(s["t1"]) for s in smap.sections[:-1]]
        ramp_s = RAMP_BEATS * 60.0 / max(float(tempo_bpm), 40.0)
        smap.chorus_env = ramped_steps(
            [1.0 if s.get("type") == "chorus" else 0.0 for s in smap.sections],
            bounds,
            n,
            sr,
            ramp_s,
        ).astype(np.float32)
        smap.quiet_env = ramped_steps(
            [1.0 if s.get("type") == "quiet" else 0.0 for s in smap.sections],
            bounds,
            n,
            sr,
            ramp_s,
        ).astype(np.float32)
        if isinstance(getattr(smap, "info", None), dict):
            smap.info["hint_relabels"] = relabels
        log.add({"stage": "section_hints", "plugin": None, "hints": hints, "relabels": relabels})


def _render_stage_mix(
    lead_base: np.ndarray,
    mask: np.ndarray,
    inst_work: np.ndarray,
    inst_unmasked: np.ndarray,
    sends_base: dict[str, np.ndarray],
    sr: int,
    plan: v9_dsp.SpacePlan,
    profile: V9Profile,
    stage: V9Stage,
    log: v8_chain.StageLog,
    *,
    rack: V9PluginRack,
    collector: PresetCollector | None = None,
    harmony_dry_stereo: np.ndarray | None = None,
    vocal_offset_delta_lu: float = 0.0,
    fixed_glue_compression_db: float | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, np.ndarray],
    dict[str, Any],
    dict[str, Any],
]:
    """Assemble and master one mix variant with Stage-2 distance lock & Vocal Bus glue."""
    from mix_automation.v9.slice_lab import post_assembly_distance_lock

    flags = AblationFlags.from_stage(stage)
    n = inst_work.shape[1]
    inst_used = inst_unmasked if flags.enable_unmask else inst_work
    sends_used = sends_base if flags.enable_space else {}

    vb0 = v8_chain.vocal_bus(lead_base, sends_used, n)
    if harmony_dry_stereo is not None and flags.enable_space:
        vb0 = vb0 + harmony_dry_stereo[:, :n].astype(np.float64)

    stage2_lock_info: dict[str, Any] = {"enabled": False}
    if (
        flags.enable_space
        and profile.post_assembly_lock_max_db > 0.05
        and float(profile.perceptual_closed_loop) < 0.5
    ):
        vb0_locked, lk = post_assembly_distance_lock(
            vb0.astype(np.float32),
            inst_used,
            lead_base,
            sr,
            max_trim_db=float(profile.post_assembly_lock_max_db),
        )
        vb0 = vb0_locked.astype(np.float64)
        stage2_lock_info = {"enabled": True, **lk}

    # Use fresh post-chain active mask when perceptual_closed_loop is ON (fixes +1.1 LU stale-mask drift)
    eval_mask = mask
    if float(profile.perceptual_closed_loop) >= 0.5:
        fresh_m = v8_dsp.active_mask(lead_base, sr)
        if int(np.count_nonzero(fresh_m)) >= 8:
            eval_mask = fresh_m

    vbus_clip_info: dict[str, Any] = {"enabled": False}
    if flags.enable_2mix_glue and rack.vocal_bus_clipper != "none" and profile.vocal_bus_clip_gr_db > 0.05:
        vb0_clipped, vbus_clip_info = v9_chain.v9_vocal_bus_clipper(
            vb0, eval_mask, sr, profile, rack, log, collector=collector
        )
        vb0 = vb0_clipped.astype(np.float64)

    vbus_glue_info: dict[str, Any] = {"enabled": False}
    if flags.enable_2mix_glue and rack.vocal_bus_glue != "none" and profile.vocal_bus_glue_gr_db > 0.05:
        vb0_glued, vbus_glue_info = v9_chain.v9_vocal_bus_glue(
            vb0, eval_mask, sr, profile, rack, log, collector=collector
        )
        vb0 = vb0_glued.astype(np.float64)

    use_acoustic_d = float(getattr(profile, "acoustic_density_mode", 0.0)) >= 0.5
    use_climax_anc = float(getattr(profile, "climax_anchored_balance", 0.0)) >= 0.5
    if float(profile.perceptual_closed_loop) >= 0.5:
        from mix_automation.v9.macro_polish import clean_post_chain_target_kvi_lu

        base_tgt_lu = clean_post_chain_target_kvi_lu(plan.density_01, acoustic_mode=use_acoustic_d)
    else:
        base_tgt_lu = float(plan.vocal_target_offset_lu)
    target_lu = base_tgt_lu + float(vocal_offset_delta_lu)
    gain_db, bal_info = v9_chain.solve_vocal_balance_gain_db(
        vb0,
        inst_used,
        sr,
        target_lu=target_lu,
        active_frame_mask=eval_mask,
        climax_anchored=use_climax_anc,
    )
    lin = 10.0 ** (gain_db / 20.0)
    lead_placed = (lead_base * lin).astype(np.float32)
    sends_placed = {k: (w * lin).astype(np.float32) for k, w in sends_used.items()}
    vb_placed = (vb0 * lin).astype(np.float64)

    mix_in = (inst_used.astype(np.float64) + vb_placed).astype(np.float32)
    master, mix_stats = v9_chain.v9_master_bus(
        mix_in,
        sr,
        profile,
        flags,
        log,
        rack=rack,
        collector=collector,
        fixed_glue_compression_db=fixed_glue_compression_db,
    )
    bal_after = v9_dsp.compute_competing_balance_db(vb_placed, inst_used, sr, eval_mask)
    return (
        master,
        lead_placed,
        inst_used,
        sends_placed,
        {
            **mix_stats,
            "vocal_bus_clipper": vbus_clip_info,
            "vocal_bus_glue": vbus_glue_info,
            "stage2_distance_lock": stage2_lock_info,
        },
        {**bal_info, "post_place": bal_after},
    )


def _capture_user_polish_eq(
    collector: PresetCollector,
    polish_cfg: dict[str, Any] | None,
    *,
    channel: str = v9_chain.CH_LEAD,
) -> None:
    """Capture the final user polish Persistent Q slot on a lead channel."""
    from mix_automation.dsp.vst3_adapter import set_vst3_param_strict
    from mix_automation.v9.s1_export import default_disabled_punch_eq

    pmap = get_plugin_map()
    plug, _ = v8_chain.load_stage_plugin(pmap["persistent_q"])
    if "output_gain" in plug.parameters:
        set_vst3_param_strict(plug, "output_gain", 0.0)
    cfg = (
        polish_cfg
        if (polish_cfg is not None and not ceq.is_flat(polish_cfg))
        else default_disabled_punch_eq()
    )
    ceq.write_to_plugin(plug, cfg)
    collector.capture_plugin(
        channel,
        "user_polish_eq",
        "persistent_q",
        plug,
        meta={"disabled_punch_preset": polish_cfg is None or ceq.is_flat(polish_cfg)},
    )


def _explicit_profile_keys(
    profile_json: Path | None, profile_overrides: dict[str, Any] | None
) -> dict[str, float]:
    """Return user-supplied profile overrides so density adaptation never overwrites them."""
    explicit: dict[str, float] = {}
    if profile_json is not None:
        raw = json.loads(Path(profile_json).read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            explicit.update({k: float(v) for k, v in raw.items()})
    if profile_overrides:
        explicit.update({k: float(v) for k, v in profile_overrides.items()})
    return explicit


def run_v9_automix_for_song(
    song_folder: Path,
    output_root: Path,
    profile_json: Path | None = None,
    profile_overrides: dict[str, Any] | None = None,
    plugin_rack: str = "ryo_default",
    plugins_json: Path | None = None,
    plugin_overrides: dict[str, str] | None = None,
    stage: str | V9Stage = V9Stage.STAGE3_FULL,
    ablation: bool = False,
    fast_comp: bool = False,
    export_s1: bool = False,
    s1_mode: str = "live",
    gen_harmonies: bool = False,
    voice: str = ceq.DEFAULT_VOICE,
    correction_eq_json: Path | None = None,
    inst_file: Path | None = None,
    stem_roles: dict[Path, str] | None = None,
    tempo_bpm_override: float | None = None,
    **_options: object,
) -> dict[str, Any]:
    """Run the deterministic v9.11.0 multi-plugin mixing engine on one song folder."""
    from mix_automation.pipeline import discover_song_assets

    t0 = time.time()
    song_folder = Path(song_folder)
    target_stage = V9Stage(stage) if isinstance(stage, str) else stage
    base_profile = load_v9_profile(profile_json, profile_overrides)
    explicit_keys = _explicit_profile_keys(profile_json, profile_overrides)
    polish_cfg = ceq.load(correction_eq_json) if correction_eq_json is not None else None

    role_map_by_stem = {Path(p).stem: str(r) for p, r in (stem_roles or {}).items()}
    prev_overrides = set_stem_role_overrides(role_map_by_stem)
    try:
        extra_stems = [Path(p) for p in stem_roles] if stem_roles else None
        assets = discover_song_assets(song_folder, inst_file=inst_file, extra_stems=extra_stems)
        stems = consolidate_vocal_stem_folder(list(assets["stems"]), target_sr=SR)
        lead_raw = np.asarray(stems.lead_mono, dtype=np.float32)
        inst_raw, _ = load_audio(Path(assets["inst"]), target_sr=SR, mono=False)
        inst_raw = np.asarray(inst_raw, dtype=np.float32)
        if inst_raw.ndim == 1:
            inst_raw = np.stack([inst_raw, inst_raw])
        n = inst_raw.shape[1]
        lead_raw = v8_chain.fit_len(lead_raw, n)

        slug = song_slug(song_folder.name)
        rack_dir_tag = plugin_rack.strip().lower() if plugin_rack else "ryo_default"
        out_dir = fresh_output_dir(Path(output_root) / f"{slug}_{V9_VERSION_TAG}_{rack_dir_tag}")
        out_dir.mkdir(parents=True, exist_ok=True)
        log = v8_chain.StageLog()
        collector = PresetCollector()

        with v8_chain.plugin_cache():
            if tempo_bpm_override is not None and float(tempo_bpm_override) > 0.0:
                tempo_bpm = float(tempo_bpm_override)
                n_beats = round((n / float(SR)) * tempo_bpm / 60.0)
                log.add(
                    {
                        "stage": "tempo",
                        "plugin": None,
                        "source": "explicit --bpm",
                        "tempo_bpm": round(tempo_bpm, 2),
                    }
                )
            else:
                tempo_bpm, n_beats = estimate_tempo_bpm(inst_raw, SR)

            from mix_automation.v9 import perceptual_controller as _v9_pc_init

            inst_work = v8_chain.prepare_inst(inst_raw, SR, log)
            backing_dyn = _v9_pc_init.measure_backing_dynamic_tightness(inst_work, SR)
            space_probe = v9_dsp.analyze_backing_space(
                inst_work,
                SR,
                tempo_bpm,
                profile=base_profile,
                backing_tightness_01=backing_dyn["tightness_01"],
            )
            use_dyn_tight = float(base_profile.perceptual_closed_loop) >= 0.5
            profile = adapt_profile_for_backing_density(
                base_profile,
                space_probe.density_01,
                backing_tightness_01=(backing_dyn["tightness_01"] if use_dyn_tight else None),
            )
            log.add({"stage": "backing_dynamic_tightness", "plugin": None, **backing_dyn})
            if explicit_keys:
                profile = validate_v9_profile(replace(profile, **explicit_keys))
            space_plan = v9_dsp.analyze_backing_space(
                inst_work,
                SR,
                tempo_bpm,
                profile=profile,
                backing_tightness_01=backing_dyn["tightness_01"],
            )
            log.add({"stage": "backing_space_analysis", "plugin": None, **space_plan.to_dict()})

            rack, rack_preset_resolved = resolve_v9_plugin_rack(
                plugin_rack,
                archetype=space_plan.archetype,
                json_path=plugins_json,
                overrides=plugin_overrides,
                fast_comp=fast_comp,
            )
            log.add(
                {
                    "stage": "plugin_rack_selection",
                    "plugin": None,
                    "preset": rack_preset_resolved,
                    "rack": rack.to_dict(),
                }
            )

            from mix_automation.v9 import lead_stems as v9_lead_stems

            ind_mains, _ind_skipped = v9_lead_stems.discover_individual_main_stems(
                list(assets["stems"]), SR, n
            )
            ind_pre_audios: list[np.ndarray] | None = None
            micro_inst_guide = inst_work if float(profile.climax_anchored_balance) >= 0.5 else None
            if len(ind_mains) >= 2:
                cleaned_ind, lead_clean, _ = v9_lead_stems.clean_individual_main_stems(
                    ind_mains, SR, log
                )
                smap = build_section_map(lead_clean, inst_work, SR, tempo_bpm)
                _apply_filename_section_hints(smap, ind_mains, tempo_bpm, SR, n, log)
                ind_pre_audios, lead_front, mask, micro_stats = (
                    v9_lead_stems.micro_level_individual_main_stems(
                        cleaned_ind, smap, SR, profile, log, inst_stereo=micro_inst_guide
                    )
                )
            else:
                lead_clean, _ = v9_chain.v9_lead_clean(lead_raw, SR, log)
                smap = build_section_map(lead_clean, inst_work, SR, tempo_bpm)
                lead_front, mask, micro_stats = v9_chain.v9_lead_micro_level(
                    lead_clean, smap, SR, profile, log, inst_stereo=micro_inst_guide
                )

            lead_base, eq_cfg, sec_rows, sec_bal_rows, sec_bundle = v9_chain.v9_lead_sculpt_and_comp(
                lead_front,
                mask,
                inst_work,
                smap,
                SR,
                tempo_bpm,
                profile,
                log,
                rack=rack,
                collector=collector,
                fast_comp=fast_comp,
                voice=voice,
                individual_main_stems=ind_mains if len(ind_mains) >= 2 else None,
                individual_pre_audios=ind_pre_audios,
                backing_density=space_plan.density_01,
                skip_phrase_rider=(float(profile.perceptual_closed_loop) >= 0.5),
            )

            from mix_automation.v9 import harmony as v9_harmony
            from mix_automation.v9 import macro_polish as v9_mp
            from mix_automation.v9 import perceptual_controller as v9_pc
            from mix_automation.v9 import perceptual_metrics as v9_pm
            from mix_automation.v9.slice_lab import add_shared_backing_room_glue

            use_cl = float(profile.perceptual_closed_loop) >= 0.5
            use_acoustic_d = float(profile.acoustic_density_mode) >= 0.5
            use_climax_anc = float(profile.climax_anchored_balance) >= 0.5
            v9_mp_tgt = (
                v9_mp.clean_post_chain_target_kvi_lu(space_plan.density_01, acoustic_mode=use_acoustic_d)
                if use_cl
                else float(space_plan.vocal_target_offset_lu)
            )
            lead_base_openloop = lead_base.copy()
            cl_report: dict[str, Any] = {"enabled": use_cl}

            # Phase-2A: Calm Two-Tier Distance Controller (replaces 3-stage pumping stack!)
            if use_cl:
                lead_dry_cur = sec_bundle.get("lead_dry_only", lead_base)
                lead_dry_stab, stab_pts, stab_info = v9_pc.calm_two_tier_distance_control(
                    lead_dry_cur,
                    inst_work,
                    sec_rows,
                    sec_bundle.get("role_faders_db", {}),
                    SR,
                    tempo_bpm=tempo_bpm,
                    quiet_bias_lu=float(profile.tier1_quiet_bias_lu),
                    verse_bias_lu=float(profile.tier1_verse_bias_lu),
                    prechorus_bias_lu=float(profile.tier1_prechorus_bias_lu),
                    max_total_swing_db=float(profile.max_total_auto_swing_db),
                )
                cl_report["distance_stabilizer"] = stab_info
                log.add({"stage": "v9_12_closed_loop_distance", "plugin": None, **stab_info})
                if stab_info.get("enabled"):
                    # Apply exact same calm curve to lead_base (dry + parallel comp) without ratio glitches
                    par_wet_cur = sec_bundle.get("par_comp_wet")
                    if par_wet_cur is not None:
                        ratio_env = np.where(
                            np.abs(lead_dry_cur) > 1e-5,
                            lead_dry_stab.astype(np.float64) / np.where(
                                np.abs(lead_dry_cur) > 1e-5, lead_dry_cur.astype(np.float64), 1.0
                            ),
                            1.0,
                        )
                        ratio_env = np.clip(ratio_env, 0.25, 2.0)
                        lead_base = (
                            lead_dry_stab.astype(np.float64)
                            + par_wet_cur.astype(np.float64) * ratio_env
                        ).astype(np.float32)
                    else:
                        lead_base = lead_dry_stab
                    sec_bundle["lead_dry_only"] = lead_dry_stab
                    sec_bundle["role_automation_s_db"] = stab_pts
                    sec_bundle["phrase_rider"] = stab_info

            # Phase-2B: Closed-loop post-chain Tonal & Glimpse Polish EQ (live Persistent Q!)
            effective_polish_cfg = polish_cfg
            if use_cl and ceq.is_flat(polish_cfg):
                _, cl_eq_cfg, eq_cl_info = v9_pc.solve_closed_loop_tonal_glimpse_eq(
                    lead_base,
                    inst_work,
                    SR,
                    backing_density=space_plan.density_01,
                    target_k_vi_lu=v9_mp_tgt,
                    max_lowmid_boost_db=float(profile.cl_eq_lowmid_max_boost_db),
                    max_air_shelf_db=float(profile.cl_air_shelf_max_db),
                    adaptive_dyn_guard=(float(profile.dyn_high_guard_adaptive) >= 0.5),
                    clean_subtractive=(float(profile.clean_subtractive_eq) >= 0.5),
                    voice=voice,
                )
                cl_report["tonal_glimpse_eq"] = eq_cl_info
                log.add({"stage": "v9_12_closed_loop_eq", "plugin": None, **eq_cl_info})
                if not ceq.is_flat(cl_eq_cfg):
                    effective_polish_cfg = cl_eq_cfg
                    ceq.save(cl_eq_cfg, out_dir / "v9_closed_loop_polish_eq.json", overwrite=True)

            if not ceq.is_flat(effective_polish_cfg):
                lead_base = v8_chain.correction_eq(lead_base, SR, effective_polish_cfg, log)
                if "lead_dry_only" in sec_bundle:
                    sec_bundle["lead_dry_only"] = v8_chain.correction_eq(
                        sec_bundle["lead_dry_only"], SR, effective_polish_cfg, v8_chain.StageLog()
                    )
            for rname in sec_bundle["active_roles"]:
                _capture_user_polish_eq(
                    collector, effective_polish_cfg, channel=v9_chain.ROLE_CHANNEL_NAMES[rname]
                )

            # Phase-2C: Instantaneous fine-bin harmonic collision Mid unmasking (sidechain soothe2 eq)
            pocket_max_db = min(2.2, float(profile.inst_unmask_max_db))
            inst_pocket_open = v9_dsp.formant_mid_intelligibility_pocket(
                inst_work,
                lead_base_openloop,
                SR,
                max_db=pocket_max_db,
                lo_hz=900.0,
                hi_hz=4400.0,
                chorus_env=smap.chorus_env,
                verse_scale=profile.inst_unmask_verse_scale,
            )
            if use_cl:
                inst_pocket, coll_stats = v9_pc.harmonic_collision_mid_unmask(
                    inst_work,
                    lead_base,
                    SR,
                    max_db=pocket_max_db,
                    chorus_env=smap.chorus_env,
                    verse_scale=profile.inst_unmask_verse_scale,
                )
                cl_report["harmonic_collision_unmask"] = coll_stats
                inst_unmasked = add_shared_backing_room_glue(inst_pocket, SR, level_db=-24.0)
                unmask_stats = {**coll_stats, "shared_room_level_db": -24.0}
            else:
                inst_unmasked = add_shared_backing_room_glue(inst_pocket_open, SR, level_db=-24.0)
                unmask_stats = {
                    "mode": "formant_mid_intelligibility_pocket (900-4400 Hz) + shared_room",
                    "max_db": round(pocket_max_db, 2),
                    "verse_scale": round(float(profile.inst_unmask_verse_scale), 2),
                    "shared_room_level_db": -24.0,
                }
            log.add(
                {
                    "stage": "inst_adaptive_mid_unmask",
                    "plugin": None,
                    "dsp": unmask_stats.get("mode", "v9.mid_unmask"),
                    **unmask_stats,
                }
            )

            lead_for_sends = sec_bundle.get("lead_dry_only", lead_base)
            aux_tracks, harmony_dry_sum, aux_summary = v9_harmony.process_recorded_aux_tracks(
                list(assets["stems"]), lead_raw, lead_for_sends, SR, log, collector=collector
            )
            if not aux_tracks and gen_harmonies:
                midi_out = out_dir / f"{slug}_{V9_VERSION_TAG}_Director_Harmony_Guide.mid"
                aux_tracks, harmony_dry_sum, aux_summary = (
                    v9_harmony.generate_and_process_auto_harmonies(
                        lead_clean,
                        lead_for_sends,
                        inst_work,
                        smap,
                        sec_bundle.get("role_envs"),
                        tempo_bpm,
                        SR,
                        midi_out,
                        log,
                        collector=collector,
                    )
                )
            extra_doubler_in = (
                sum(
                    (
                        t.doubler_send_stereo.astype(np.float64)
                        for t in aux_tracks
                        if t.doubler_send_stereo is not None
                    ),
                    np.zeros((2, n), dtype=np.float64),
                ).astype(np.float32)
                if aux_tracks
                else None
            )
            extra_room_in = (
                sum(
                    (t.room_send_stereo.astype(np.float64) for t in aux_tracks),
                    np.zeros((2, n), dtype=np.float64),
                ).astype(np.float32)
                if aux_tracks
                else None
            )
            extra_plate_in = (
                sum(
                    (t.plate_send_stereo.astype(np.float64) for t in aux_tracks),
                    np.zeros((2, n), dtype=np.float64),
                ).astype(np.float32)
                if aux_tracks
                else None
            )

            need_space = ablation or AblationFlags.from_stage(target_stage).enable_space
            space_auto_deltas: dict[str, list[list[float]]] = {}
            sends_base = (
                v9_chain.v9_build_sends(
                    lead_for_sends,
                    SR,
                    space_plan,
                    profile,
                    smap,
                    log,
                    rack=rack,
                    collector=collector,
                    role_envs=sec_bundle.get("role_envs"),
                    inst_stereo=inst_work,
                    extra_doubler_in=extra_doubler_in,
                    extra_room_in=extra_room_in,
                    extra_plate_in=extra_plate_in,
                    space_auto_out=space_auto_deltas,
                )
                if need_space
                else {}
            )

            sends_base_openloop = dict(sends_base)

            # Phase-2E: Post-assembly joint perceptual polish (1:1 live fader/send parity)
            polish_lvl_delta_lu = 0.0
            if use_cl and AblationFlags.from_stage(target_stage).enable_space:
                sends_base, polish_lvl_delta_lu, mp_info = v9_mp.solve_post_assembly_joint_polish(
                    lead_base,
                    sends_base,
                    inst_unmasked,
                    SR,
                    target_k_vi_lu=v9_mp_tgt,
                    backing_density=space_plan.density_01,
                    harmony_stereo=harmony_dry_sum if aux_tracks else None,
                    max_level_delta_db=(0.35 if use_acoustic_d else 0.45),
                    target_drr_ballad_db=float(profile.polish_drr_ballad_db),
                    target_drr_rock_db=float(profile.polish_drr_rock_db),
                    climax_anchored=use_climax_anc,
                )
                cl_report["post_assembly_joint_polish"] = mp_info
                log.add({"stage": "v9_13_post_assembly_joint_polish", "plugin": None, **mp_info})
                ch_by_send_mp = {
                    "doubler": v9_chain.CH_FX_DOUBLER,
                    "room": v9_chain.CH_FX_ROOM,
                    "plate": v9_chain.CH_FX_PLATE,
                    "delay": v9_chain.CH_FX_DELAY,
                }
                for sk, d_db in (mp_info.get("per_send_delta_db") or {}).items():
                    fx_ch = ch_by_send_mp.get(sk)
                    if fx_ch and abs(float(d_db)) > 0.02:
                        for ins in collector.inserts:
                            if ins.channel == fx_ch and "fx_fader_db" in ins.meta:
                                ins.meta["fx_fader_db"] = round(
                                    float(ins.meta["fx_fader_db"]) + float(d_db), 2
                                )

            master, lead_placed, inst_used, sends_placed, mix_stats, bal_stats = _render_stage_mix(
                lead_base,
                mask,
                inst_work,
                inst_unmasked,
                sends_base,
                SR,
                space_plan,
                profile,
                target_stage,
                log,
                rack=rack,
                collector=collector,
                harmony_dry_stereo=harmony_dry_sum if aux_tracks else None,
                vocal_offset_delta_lu=polish_lvl_delta_lu,
            )

            ablation_files: dict[str, str] = {}
            if ablation:
                ab_dir = out_dir / "ablation_listen"
                ab_dir.mkdir(parents=True, exist_ok=True)
                glue_thr = (
                    float(mix_stats["glue_compression_db"])
                    if mix_stats.get("glue_enabled") and rack.master_glue == "vca_compressor"
                    else None
                )
                if use_cl:
                    inst_open_full = add_shared_backing_room_glue(inst_pocket_open, SR, level_db=-24.0)
                    ab_log_ol = v8_chain.StageLog()
                    m_ol, *_ = _render_stage_mix(
                        lead_base_openloop,
                        mask,
                        inst_work,
                        inst_open_full,
                        sends_base_openloop,
                        SR,
                        space_plan,
                        profile,
                        V9Stage.STAGE3_FULL,
                        ab_log_ol,
                        rack=rack,
                        collector=None,
                        harmony_dry_stereo=harmony_dry_sum if aux_tracks else None,
                        fixed_glue_compression_db=glue_thr,
                    )
                    norm_ol = v9_dsp.normalize_lufs_for_listening(m_ol, SR, target_lufs=-14.0)
                    p_ol = ab_dir / f"{slug}_v9_11_openloop_-14LUFS.wav"
                    _write(p_ol, norm_ol, SR, "PCM_24")
                    ablation_files["v9_11_openloop"] = str(p_ol)
                variants: tuple[tuple[str, V9Stage, float], ...] = (
                    ("dry_stage0", V9Stage.STAGE0_CLEAN, 0.0),
                    ("blend_base", V9Stage.STAGE3_FULL, 0.0),
                    ("blend_tuck_-0.8dB", V9Stage.STAGE3_FULL, -0.8),
                    ("blend_front_+0.7dB", V9Stage.STAGE3_FULL, +0.7),
                )
                for tag_v, stg, delta_lu in variants:
                    if stg == target_stage and delta_lu == 0.0:
                        m_var = master
                    else:
                        ab_log = v8_chain.StageLog()
                        reuse = glue_thr if AblationFlags.from_stage(stg).enable_2mix_glue else None
                        m_var, *_ = _render_stage_mix(
                            lead_base,
                            mask,
                            inst_work,
                            inst_unmasked,
                            sends_base,
                            SR,
                            space_plan,
                            profile,
                            stg,
                            ab_log,
                            rack=rack,
                            collector=None,
                            harmony_dry_stereo=harmony_dry_sum if aux_tracks else None,
                            vocal_offset_delta_lu=delta_lu,
                            fixed_glue_compression_db=reuse,
                        )
                    norm = v9_dsp.normalize_lufs_for_listening(m_var, SR, target_lufs=-14.0)
                    p_ab = ab_dir / f"{slug}_{tag_v}_-14LUFS.wav"
                    _write(p_ab, norm, SR, "PCM_24")
                    ablation_files[tag_v] = str(p_ab)

        vb_final = v8_chain.vocal_bus(lead_placed, sends_placed, n)
        lin_bal_final = 10.0 ** (float(bal_stats.get("applied_gain_db", 0.0)) / 20.0)
        if aux_tracks and AblationFlags.from_stage(target_stage).enable_space:
            vb_final = vb_final + harmony_dry_sum[:, :n].astype(np.float64) * lin_bal_final
        mix_pre = inst_used.astype(np.float64) + vb_final
        bus_gain_db = float(mix_stats["master_lufs"] - v8_dsp.integrated_lufs(mix_pre, SR))
        vb_out = (vb_final * (10.0 ** (bus_gain_db / 20.0))).astype(np.float32)

        name = f"{slug}_{V9_VERSION_TAG}"
        master_path = out_dir / f"{name}_Master.wav"
        vb_path = out_dir / f"{name}_VocalBus.wav"
        _write(master_path, master, SR, "PCM_24")
        _write(vb_path, vb_out, SR, "FLOAT")
        _write(out_dir / "stems" / "lead_raw_backup.wav", lead_raw, SR, "FLOAT")
        _write(out_dir / "stems" / "lead_pre_chain.wav", lead_front, SR, "FLOAT")
        _write(out_dir / "stems" / "lead_dry.wav", lead_placed, SR, "FLOAT")
        _write(out_dir / "stems" / "inst_unmasked.wav", inst_used, SR, "FLOAT")
        _write(out_dir / "stems" / "inst_work.wav", inst_work, SR, "FLOAT")
        for k, w in sends_placed.items():
            _write(out_dir / "stems" / f"wet_{k}.wav", w, SR, "FLOAT")

        lead_stem_manifest: list[dict[str, Any]] = []
        export_pre_audios = sec_bundle.get("matched_pre_audios") or ind_pre_audios
        if len(ind_mains) >= 2 and export_pre_audios is not None and sec_bundle.get("multi_stem_lead"):
            stem_clips = sec_bundle.get("lead_stem_clips") or []
            for s_obj, s_pre in zip(ind_mains, export_pre_audios, strict=True):
                swav = out_dir / "stems" / f"lead_stem_{s_obj.index:02d}_pre.wav"
                _write(swav, s_pre, SR, "FLOAT")
                s_clips = [
                    {
                        "role": c.role,
                        "start_s": c.start_s,
                        "end_s": c.end_s,
                        "pre_trim_db": c.pre_trim_db,
                        "label": c.label,
                    }
                    for c in stem_clips
                    if c.stem_index == s_obj.index
                ]
                lead_stem_manifest.append(
                    {
                        "index": s_obj.index,
                        "tag": s_obj.tag,
                        "source_file": s_obj.source_file,
                        "pre_wav": str(swav),
                        "clips": s_clips,
                    }
                )
            (out_dir / "v9_lead_stems.json").write_text(
                json.dumps(
                    {"format": "v9_lead_stems/1", "stems": lead_stem_manifest},
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

        aux_manifest_entries: list[dict[str, Any]] = []
        if aux_tracks:
            for i_aux, at in enumerate(aux_tracks, start=1):
                aux_wav = out_dir / "stems" / f"aux_{i_aux:02d}_pre.wav"
                _write(aux_wav, at.pre_chain_mono, SR, "FLOAT")
                aux_manifest_entries.append(
                    {
                        "channel": at.channel_name,
                        "source_file": at.source_file,
                        "role": at.role,
                        "median_semitones": at.median_semitones,
                        "pan_lr": at.pan_lr,
                        "fader_db": at.fader_db,
                        "room_send_db": at.room_send_db,
                        "plate_send_db": at.plate_send_db,
                        "doubler_send_db": at.doubler_send_db,
                        "pre_wav": str(aux_wav),
                    }
                )
            (out_dir / "v9_aux_tracks.json").write_text(
                json.dumps(
                    {"format": "v9_aux_tracks/1", "tracks": aux_manifest_entries},
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            lin_bal = 10.0 ** (float(bal_stats.get("applied_gain_db", 0.0)) / 20.0)
            _write(
                out_dir / "stems" / "harmonies_dry_sum.wav",
                (harmony_dry_sum * lin_bal).astype(np.float32),
                SR,
                "FLOAT",
            )

        presets_dir = out_dir / "s1_presets"
        presets_manifest = collector.save_to_dir(presets_dir)

        eq_path = out_dir / "v9_backing_guided_eq.json"
        ceq.save(eq_cfg, eq_path, overwrite=True)
        for rname, r_eq in (sec_bundle.get("role_eq_cfgs") or {}).items():
            ceq.save(r_eq, out_dir / f"v9_eq_{rname}.json", overwrite=True)

        auto_path = out_dir / "v9_phrase_automation.json"
        auto_payload = {
            "format": "v9_phrase_automation/1",
            "tempo_bpm": round(tempo_bpm, 4),
            "role_faders_db": sec_bundle.get("role_faders_db", {}),
            "role_breakpoints_s_db": sec_bundle.get("role_automation_s_db", {}),
            "stats": sec_bundle.get("phrase_rider", {}),
        }
        auto_path.write_text(json.dumps(auto_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        if space_auto_deltas:
            space_auto_path = out_dir / "v9_space_automation.json"
            space_auto_path.write_text(
                json.dumps(
                    {
                        "format": "v9_space_automation/1",
                        "tempo_bpm": round(tempo_bpm, 4),
                        "channel_delta_s_db": space_auto_deltas,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

        metrics = v8_dsp.mix_metrics(vb_final, inst_used, master, SR)
        perceptual_audit = v9_pm.evaluate_mix_perceptual_suite(
            lead_placed,
            inst_used,
            SR,
            wet_stems=sends_placed,
            harmony_stereo=(
                (harmony_dry_sum[:, :n] * lin_bal_final).astype(np.float32) if aux_tracks else None
            ),
            master_wav=master_path,
            run_pretrained=False,
        )
        # v9.16.0 unified placement diagnostics (eliminates console vs audit split-brain)
        active_fm_final = v8_dsp.active_mask(lead_placed, SR)
        main_fm_final = v9_dsp.main_arrangement_frame_mask(active_fm_final, inst_used, SR)
        bal_main_dry = v9_dsp.compute_competing_balance_db(lead_placed, inst_used, SR, main_fm_final)
        metrics["k_vi_active_dry_lu"] = round(float(perceptual_audit.get("k_vi_lu", 0.0)), 3)
        metrics["k_vi_main_arrangement_lu"] = round(float(bal_main_dry["k_vi_lu"]), 3)
        metrics["voc_bus_minus_inst_lu"] = round(float(metrics.get("voc_minus_inst_lu", 0.0)), 3)
        report: dict[str, Any] = {
            **render_provenance(ENGINE_NAME, None),
            "version": V9_VERSION,
            "version_tag": V9_VERSION_TAG,
            "stage": target_stage.value,
            "fast_comp": fast_comp,
            "song": song_folder.name,
            "song_folder": str(song_folder),
            "inst_file": str(assets["inst"]),
            "vocal_sources": {
                "used": "lead_mono (consolidate_vocal_stem_folder)",
                "stem_roles_summary": stems.stem_roles_summary,
                "stems_superseded": [str(x) for x in assets.get("stems_superseded") or []],
                "skipped_waveform_duplicates": sorted(
                    set(_ind_skipped) | set(aux_summary.get("skipped_duplicates") or [])
                ),
            },
            "sr": SR,
            "tempo_bpm": round(tempo_bpm, 2),
            "n_beats": n_beats,
            "plugin_rack_preset": rack_preset_resolved,
            "plugin_rack": rack.to_dict(),
            "base_profile": base_profile.to_dict(),
            "profile": profile.to_dict(),
            "space_plan": space_plan.to_dict(),
            "micro_level": micro_stats,
            "sections": {
                "table": smap.table(),
                "drive": sec_rows,
                "balance": sec_bal_rows,
                "active_roles": sec_bundle.get("active_roles", []),
                "role_faders_db": sec_bundle.get("role_faders_db", {}),
                "par_comp": sec_bundle.get("par_comp", {}),
                **smap.info,
            },
            "phrase_rider": sec_bundle.get("phrase_rider", {}),
            "phrase_automation_json": str(auto_path),
            "aux_harmonies": aux_summary,
            "backing_guided_eq_json": str(eq_path),
            "s1_presets_manifest": str(presets_manifest),
            "inst_unmask": unmask_stats,
            "balance": bal_stats,
            "mix_bus": mix_stats,
            "metrics": metrics,
            "perceptual_closed_loop": cl_report,
            "perceptual_audit": perceptual_audit,
            "stages": log.stages,
            "outputs": {
                "master_wav": str(master_path),
                "vocal_bus_wav": str(vb_path),
                "stems_dir": str(out_dir / "stems"),
                "s1_presets_dir": str(presets_dir),
                "ablation_listen": ablation_files,
            },
            "elapsed_s": round(time.time() - t0, 1),
        }
        if stem_roles:
            report["stem_role_overrides"] = {str(p): r for p, r in stem_roles.items()}
        (out_dir / "mix_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )

        if export_s1:
            from mix_automation.v9.s1_export import export_v9_song

            s1_rep = export_v9_song(out_dir, correction_cfg=None, mode=s1_mode)
            report["studio_one_export"] = {
                "mode": s1_rep["mode"],
                "song": s1_rep["song"],
                "check_issues": s1_rep["check_issues"],
                "live_inserts_count": s1_rep.get("live_inserts_count", 0),
            }
            (out_dir / "mix_report.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False, default=_json_default),
                encoding="utf-8",
            )

        report["output_dir"] = str(out_dir)
        return report
    finally:
        set_stem_role_overrides(prev_overrides)
