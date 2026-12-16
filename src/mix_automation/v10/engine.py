"""v10 Orthogonal & Veto-Gated Auto-Mix Engine Orchestrator.

Pipeline (strictly reversible, isolated from v9):
  0. Asset Discovery & V5 Pre-Mix Input OOD Diagnostics (`diagnose_raw_inputs_ood`)
  1. Layer 0 Input Normalization (`preprocess_lead_takes_layer0`):
       - Label-independent continuous clip gain (+-24 dB, noise-floor clamped, break-guarded)
       - Raised-cosine breath attenuation (-8.5 dB) BEFORE compression
       - Unconditional per-take standalone tonal cleaning (<150Hz proximity & 650-2kHz boxiness)
  2. Stage 2 Orthogonal Lead Sculpt + 2-Stage Unity Comp + Sibilance-Only De-Esser + Safety Limiter
  3. Stage 3 Gentle Inst Mid-Pocket + Continuous 3-Layer Space (ER/Plate/Delay + closed-loop IACC)
     + Optional Recorded Harmonies Bus + Vocal Bus Glue + Canonical K-LUFS Placement
  4. Stage 4 Sparse 2-Plugin Master Bus (`vca_compressor` + `wave_breaker`)
  5. Independent 5-Axis Hard Veto Gate (`evaluate_v10_veto_gate`):
       - Evaluates exact in-mix VocalBus, Inst, and Master.
       - Allows at most ONE targeted, bounded orthogonal refinement if a single tonal/spatial axis
         drifts (NEVER broadband gain cheating!), then re-audits.
  6. Optional Editable 1:1 Studio One 5.5 `.song` Export (`export_v10_song`).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from mix_automation.io.audio_loader import (
    consolidate_vocal_stem_folder,
    load_audio,
    set_stem_role_overrides,
)
from mix_automation.v8 import chain as v8_chain
from mix_automation.v8 import dsp as v8_dsp
from mix_automation.v8.engine import (
    _json_default,
    estimate_tempo_bpm,
    fresh_output_dir,
    song_slug,
)
from mix_automation.v9 import lead_stems as v9_lead_stems
from mix_automation.v9.plugin_slots import PresetCollector
from mix_automation.v10.chain import (
    V10ChainConfig,
    run_v10_lead_chain,
    run_v10_master_bus,
    run_v10_space_and_vocal_bus,
)
from mix_automation.v10.preprocess import (
    Layer0Config,
    preprocess_lead_takes_layer0,
)
from mix_automation.v10.s1_export import export_v10_song
from mix_automation.v10.tone_space import (
    OrthogonalEQPlan,
    apply_inst_mid_pocket,
    design_continuous_space_plan,
    solve_orthogonal_vocal_eq,
)
from mix_automation.v10.veto_gate import (
    VetoThresholds,
    diagnose_raw_inputs_ood,
    evaluate_v10_veto_gate,
)

SR = 44100
V10_VERSION = "10.0.0"
V10_VERSION_TAG = "v10_0_0"


def _write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] != 2:
        arr = arr.T
    sf.write(str(path), arr, sr, subtype="PCM_24")


def _process_harmony_bus_light(stems: Any, n: int, sr: int, lead_rms_ref: float) -> np.ndarray | None:
    """Cleanly prepare recorded harmonies / doubles / octaves if present in song folder."""
    layers: list[np.ndarray] = []
    for attr, gain_db, pan in [
        ("harmonies_stereo_bus", -8.8, 0.0),
    ]:
        arr = getattr(stems, attr, None)
        if arr is None:
            continue
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 1:
            a = np.stack([a, a], axis=0)
        elif a.shape[0] != 2 and a.shape[1] == 2:
            a = a.T
        a = v8_chain.fit_len(a, n)
        if float(np.max(np.abs(a))) < 1e-5:
            continue
        a = v8_dsp.butter_filter(v8_dsp.butter_filter(a, sr, "highpass", 220.0), sr, "lowpass", 5800.0)
        # Subtle 3 kHz presence carve on harmonies so lead vocal stays clearly in front
        from scipy import signal as _sp_sig
        _w0 = 2.0 * np.pi * 3000.0 / float(sr)
        _a_lin = 10.0 ** (-1.8 / 40.0)
        _alpha = np.sin(_w0) / (2.0 * 1.0)
        _b = np.array([1.0 + _alpha * _a_lin, -2.0 * np.cos(_w0), 1.0 - _alpha * _a_lin], dtype=np.float64)
        _a_c = np.array([1.0 + _alpha / _a_lin, -2.0 * np.cos(_w0), 1.0 - _alpha / _a_lin], dtype=np.float64)
        a = _sp_sig.lfilter(_b / _a_c[0], _a_c / _a_c[0], a.astype(np.float64), axis=1).astype(np.float32)
        act = np.abs(a[0]) + np.abs(a[1]) > 1e-4
        if np.any(act):
            h_rms = float(np.sqrt(np.mean(a[:, act].astype(np.float64) ** 2) + 1e-12))
            target_rms = lead_rms_ref * (10.0 ** (gain_db / 20.0))
            a = a * np.float32(target_rms / max(h_rms, 1e-6))
        layers.append(a.astype(np.float32))
    if not layers:
        return None
    out = np.zeros((2, n), dtype=np.float64)
    for lay in layers:
        out += lay.astype(np.float64)
    return out.astype(np.float32)


def run_v10_automix_for_song(
    song_folder: Path | str,
    output_root: Path | str,
    *,
    fast_comp: bool = False,
    export_s1: bool = False,
    inst_file: Path | None = None,
    stem_roles: dict[Path, str] | None = None,
    tempo_bpm_override: float | None = None,
    layer0_cfg: Layer0Config | None = None,
    chain_cfg: V10ChainConfig | None = None,
    veto_thresholds: VetoThresholds | None = None,
) -> dict[str, Any]:
    """Run the complete v10 Orthogonal & Veto-Gated Auto-Mix pipeline on one song folder."""
    from mix_automation.pipeline import discover_song_assets

    t0 = time.time()
    song_folder = Path(song_folder)
    l0_cfg = layer0_cfg or Layer0Config()
    c_cfg = chain_cfg or V10ChainConfig(fast_comp=fast_comp)
    v_th = veto_thresholds or VetoThresholds()

    role_map_by_stem = {Path(p).stem: str(r) for p, r in (stem_roles or {}).items()}
    prev_overrides = set_stem_role_overrides(role_map_by_stem)
    try:
        extra_stems = [Path(p) for p in stem_roles] if stem_roles else None
        assets = discover_song_assets(song_folder, inst_file=inst_file, extra_stems=extra_stems)
        stems = consolidate_vocal_stem_folder(list(assets["stems"]), target_sr=SR)

        inst_raw, _ = load_audio(Path(assets["inst"]), target_sr=SR, mono=False)
        inst_raw = np.asarray(inst_raw, dtype=np.float32)
        if inst_raw.ndim == 1:
            inst_raw = np.stack([inst_raw, inst_raw], axis=0)
        n = inst_raw.shape[1]

        lead_raw_fallback = v8_chain.fit_len(np.asarray(stems.lead_mono, dtype=np.float32), n)
        ind_mains, _ = v9_lead_stems.discover_individual_main_stems(list(assets["stems"]), SR, n)
        if ind_mains:
            raw_takes: list[tuple[str, np.ndarray]] = [
                (m.tag, v8_chain.fit_len(np.asarray(m.raw_mono, dtype=np.float64), n))
                for m in ind_mains
            ]
        else:
            raw_takes = [("lead_main", lead_raw_fallback.astype(np.float64))]

        slug = song_slug(song_folder.name)
        mode_tag = "fast" if c_cfg.fast_comp else "full"
        out_dir = fresh_output_dir(Path(output_root) / f"{slug}_{V10_VERSION_TAG}_{mode_tag}")
        out_dir.mkdir(parents=True, exist_ok=True)
        stems_dir = out_dir / "stems"
        stems_dir.mkdir(parents=True, exist_ok=True)
        log = v8_chain.StageLog()

        with v8_chain.plugin_cache():
            if tempo_bpm_override is not None and float(tempo_bpm_override) > 0.0:
                tempo_bpm = float(tempo_bpm_override)
            else:
                tempo_bpm, _ = estimate_tempo_bpm(inst_raw, SR)

            inst_work = v8_chain.prepare_inst(inst_raw, SR, log)

            # V5 Pre-Mix Input OOD Diagnostics
            ood_warnings = diagnose_raw_inputs_ood(raw_takes, inst_work, SR)
            log.add({"stage": "v10_input_ood_diagnostic", "plugin": None, "warnings": ood_warnings})

            # Stage 1 (Layer 0): Label-independent, take-count-independent input normalization
            proc_takes, lead_l0_mono, l0_report = preprocess_lead_takes_layer0(
                raw_takes, inst_work, SR, cfg=l0_cfg,
            )
            lead_l0_mono = v8_chain.fit_len(lead_l0_mono.astype(np.float32), n)
            log.add({"stage": "v10_layer0_preprocess", "plugin": None, "take_count": len(raw_takes)})

            # Median singer f0 across normalized takes
            f0_vals = [
                t["tonal_clean"]["f0_median_hz"]
                for t in l0_report["takes"]
                if t["tonal_clean"].get("applied") and t["tonal_clean"].get("f0_median_hz")
            ]
            f0_med = float(np.median(f0_vals)) if f0_vals else 220.0

            # Gentle Mid-Only Backing Pocket (preserves L/R stereo width!)
            inst_pocket, pocket_rep = apply_inst_mid_pocket(inst_work, lead_l0_mono, SR, max_dip_db=1.6)
            log.add({"stage": "v10_inst_mid_pocket", "plugin": None, **pocket_rep})

            # Solve Orthogonal Full-Band Vocal EQ & Continuous 3-Layer Space Plan
            eq_plan = solve_orthogonal_vocal_eq(lead_l0_mono, inst_pocket, SR, f0_median_hz=f0_med)
            space_plan = design_continuous_space_plan(inst_pocket, SR, tempo_bpm)
            log.add({"stage": "v10_space_plan", "plugin": None, **space_plan.to_dict()})

            # Optional recorded harmonies bus
            lead_rms_ref = float(np.sqrt(np.mean(lead_l0_mono[np.abs(lead_l0_mono) > 1e-4].astype(np.float64) ** 2) + 1e-12))
            harmony_bus = _process_harmony_bus_light(stems, n, SR, lead_rms_ref)

            # Execute Stages 2 -> 3 -> 4 + Independent Hard Veto Gate (max 1 bounded orthogonal refinement)
            refinement_history: list[dict[str, Any]] = []
            for attempt in range(2):
                collector = PresetCollector()
                lead_dry, lead_stats = run_v10_lead_chain(
                    lead_l0_mono,
                    eq_plan,
                    SR,
                    c_cfg,
                    log,
                    collector,
                    inst_pocket_cf=inst_pocket,
                    f0_median_hz=f0_med,
                )
                vb_placed, sends, bus_stats = run_v10_space_and_vocal_bus(
                    lead_dry, inst_pocket, space_plan, SR, c_cfg, log, collector, harmony_bus_cf=harmony_bus,
                )
                pre_master_mix = (inst_pocket.astype(np.float64) + vb_placed.astype(np.float64)).astype(np.float32)
                master_audio, master_stats = run_v10_master_bus(pre_master_mix, SR, c_cfg, log, collector)

                # Independent 5-Axis Hard Veto Gate on EXACT in-mix scaled stems!
                g_work = 10.0 ** (float(master_stats["mix_work_gain_db"]) / 20.0)
                wet_fx_sum = np.zeros((2, n), dtype=np.float64)
                for w_arr in sends.values():
                    wet_fx_sum += w_arr[:, :n].astype(np.float64)
                veto_rep = evaluate_v10_veto_gate(
                    vb_placed * g_work,
                    inst_pocket * g_work,
                    SR,
                    master_audio=master_audio,
                    lead_dry_audio=np.stack([lead_dry, lead_dry], axis=0),
                    wet_fx_audio=wet_fx_sum.astype(np.float32),
                    control_reported_vi_lu=float(bus_stats["control_reported_vi_lu"]),
                    broadband_polish_gain_db=0.0,
                    thresholds=v_th,
                )
                veto_rep.input_ood_warnings = ood_warnings

                if veto_rep.passed or attempt == 1:
                    break

                # Targeted single-pass orthogonal refinement (NEVER cheats with broadband gain!)
                codes = {v.code for v in veto_rep.violations}
                tweaked = False
                new_eq = eq_plan
                if "brilliance_5k_12k_buried" in codes or "vocal_boxy_vs_brilliance_veil" in codes:
                    cap = float(eq_plan.diagnostics.get("max_hf_boost_db", 2.4))
                    new_air = float(np.clip(eq_plan.air_db + 0.7, 0.0, min(1.8, cap)))
                    new_eq = OrthogonalEQPlan(
                        hpf_hz=eq_plan.hpf_hz,
                        low_mud_hz=eq_plan.low_mud_hz,
                        low_mud_db=eq_plan.low_mud_db,
                        low_mud_q=eq_plan.low_mud_q,
                        boxy_hz=eq_plan.boxy_hz,
                        boxy_db=float(np.clip(eq_plan.boxy_db - 0.8, -5.0, 0.0)),
                        boxy_q=eq_plan.boxy_q,
                        presence_hz=eq_plan.presence_hz,
                        presence_db=float(np.clip(eq_plan.presence_db + 0.4, 0.0, 2.6)),
                        presence_q=eq_plan.presence_q,
                        air_hz=eq_plan.air_hz,
                        air_db=round(new_air, 2),
                        need_harmonic_air_sat=True,
                        harmonic_sat_amount=round(min(0.35, max(eq_plan.harmonic_sat_amount, 0.28)), 2),
                        diagnostics=eq_plan.diagnostics,
                    )
                    tweaked = True
                if "vocal_sub_low_boom" in codes or "vocal_low_mud_boom" in codes:
                    rumble_val = float(veto_rep.metrics.get("vocal_sub_rumble_rel_db", -120.0))
                    hpf_bump = 12.0 if ("vocal_sub_low_boom" in codes and rumble_val > -19.0) else 0.0
                    max_hpf_f0 = max(92.0, min(138.0, 0.72 * f0_med))
                    new_eq = OrthogonalEQPlan(
                        hpf_hz=round(min(max_hpf_f0, new_eq.hpf_hz + hpf_bump), 1),
                        low_mud_hz=new_eq.low_mud_hz,
                        low_mud_db=round(max(-5.0, new_eq.low_mud_db - 1.5), 2),
                        low_mud_q=new_eq.low_mud_q,
                        boxy_hz=new_eq.boxy_hz,
                        boxy_db=new_eq.boxy_db,
                        boxy_q=new_eq.boxy_q,
                        presence_hz=new_eq.presence_hz,
                        presence_db=new_eq.presence_db,
                        presence_q=new_eq.presence_q,
                        air_hz=new_eq.air_hz,
                        air_db=new_eq.air_db,
                        need_harmonic_air_sat=new_eq.need_harmonic_air_sat,
                        harmonic_sat_amount=new_eq.harmonic_sat_amount,
                        diagnostics=new_eq.diagnostics,
                    )
                    tweaked = True
                if not tweaked:
                    break
                eq_plan = new_eq
                refinement_history.append({"attempt": attempt + 1, "triggered_by": sorted(codes), "updated_eq": eq_plan.to_dict()})

        # Save outputs & captured native VST3 presets
        master_wav = out_dir / f"{slug}_{V10_VERSION_TAG}_Master.wav"
        vb_wav = out_dir / f"{slug}_{V10_VERSION_TAG}_VocalBus.wav"
        _write_wav(master_wav, master_audio, SR)
        _write_wav(vb_wav, vb_placed, SR)
        _write_wav(stems_dir / "lead_l0_mono.wav", lead_l0_mono, SR)
        _write_wav(stems_dir / "lead_dry.wav", lead_dry, SR)
        _write_wav(stems_dir / "lead_raw_backup.wav", lead_raw_fallback, SR)
        _write_wav(stems_dir / "inst_work.wav", inst_work, SR)
        _write_wav(stems_dir / "inst_pocket.wav", inst_pocket, SR)
        if harmony_bus is not None:
            _write_wav(stems_dir / "harmony_bus.wav", harmony_bus, SR)
        for k, arr in sends.items():
            _write_wav(stems_dir / f"wet_{k}.wav", arr, SR)
        for idx_t, (t_name, _) in enumerate(raw_takes, start=1):
            _write_wav(stems_dir / f"lead_stem_{idx_t:02d}_l0.wav", proc_takes[idx_t - 1], SR)

        presets_dir = out_dir / "s1_presets"
        collector.save_to_dir(presets_dir)

        report: dict[str, Any] = {
            "version": V10_VERSION,
            "song": song_folder.name,
            "sr": SR,
            "tempo_bpm": round(float(tempo_bpm), 2),
            "elapsed_s": round(time.time() - t0, 2),
            "output_dir": str(out_dir),
            "master_wav": str(master_wav),
            "vocal_bus_wav": str(vb_wav),
            "live_vst3_count": len(collector.inserts),
            "layer0": l0_report,
            "inst_pocket": pocket_rep,
            "eq_plan": eq_plan.to_dict(),
            "space_plan": space_plan.to_dict(),
            "lead_chain": lead_stats,
            "vocal_bus": {k: v for k, v in bus_stats.items() if k != "macro_rider_points"},
            "macro_rider_points_count": len(bus_stats.get("macro_rider_points") or []),
            "master": master_stats,
            "veto_gate": veto_rep.to_dict(),
            "refinements": refinement_history,
        }
        full_for_export = dict(report)
        full_for_export["vocal_bus"] = bus_stats
        (out_dir / "v10_report.json").write_text(json.dumps(full_for_export, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")

        if export_s1:
            s1_res = export_v10_song(out_dir)
            report["studio_one_export"] = s1_res
            full_for_export["studio_one_export"] = s1_res
            (out_dir / "v10_report.json").write_text(json.dumps(full_for_export, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")

        return report
    finally:
        set_stem_role_overrides(prev_overrides)
