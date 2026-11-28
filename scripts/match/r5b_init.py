"""R5b 1': starting knobs per song (docs/v8r_sections/spec_1prime.md 6 章 + coordinator decisions 2026-11-28).

    .venv\\Scripts\\python.exe scripts\\match\\r5b_init.py [songs...]

Base: the R5 render's mix_report.json "knobs" (data/outputs_v8r5/render/<slug>_v8; Fall in Love has no R5
result and starts from Eva's knobs). RComp attack / release = the R5 VCA attack 0.4 / release 0.85 converted
to ms with the measured VCA time constants (scripts/analysis/vca_time_constants.py, log-log interpolation);
ratio 4 (R5 VCA); CLA-76 mix (other) = R5 par_comp_mix, chorus extra 0, input default; new stage-B knobs 0.

Calibration (only here, never during the r5b search; Ryo: light compression over several stages), on the
song's whole-song front end with its SectionMap trim, through chain.tone_eq and the r5b compressors:
- RComp 1, then RComp 2 (make-up 0): threshold relative to the stage input so that the stage's GR is
  TARGET_GR_DB;
- RComp 2 make-up = GR1 + GR2 (the LA-2A then sees about the level it saw in R5);
- LA-2A Peak Reduction (other = chorus) so that its GR is TARGET_GR_DB, with CLA-76 in front at the init mix.

Writes data/processed/v8r_sections/<song>/init_r5b.json (knobs; a timestamped init_r5b_<time>.json when that
exists, run_match_fast.py --r5b takes the newest) and the matching *_derivation.json. Runs real plugins
(Waves loads ~25 s each): not next to a render or a matching run.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mix_automation.v8 import chain, dsp  # noqa: E402
from mix_automation.v8.engine import song_slug  # noqa: E402
from mix_automation.v8.knobs import KNOB_SPEC_MAP, V8Knobs, load_knobs  # noqa: E402
from mix_automation.v8.match import SONG_REFS, SR, _hash  # noqa: E402

R5_RENDER = ROOT / "data" / "outputs_v8r5" / "render"
OUT = ROOT / "data" / "processed" / "v8r_sections"
FALLBACK_SONG = "エバ"  # songs without an R5 result start from Eva (coordinator instruction 2026-11-28)
TARGET_GR_DB = 2.5  # per stage (coordinator decision 2026-11-28)
# Softube VCA attack / release parameter -> measured ms (scripts/analysis/vca_time_constants.py, 2026-11-28).
VCA_ATTACK_MS = ((0.25, 2.0), (0.4, 3.0), (1.0, 12.0), (2.0, 20.0), (4.0, 60.0))
VCA_RELEASE_MS = ((0.25, 50.0), (1.0, 104.0), (2.0, 136.0), (4.0, 212.0))


def vca_ms(value: float, table: tuple[tuple[float, float], ...]) -> float:
    """Log-log interpolation in a measured (parameter, ms) table, clamped at the ends."""
    xs, ys = np.log([p for p, _ in table]), np.log([m for _, m in table])
    return float(np.exp(np.interp(np.log(value), xs, ys)))


def _clip(name: str, v: float) -> float:
    s = KNOB_SPEC_MAP[name]
    return float(np.clip(v, s.lo, s.hi))


def _stage(rep: dict, name: str) -> dict:
    hits = [s for s in rep["stages"] if s["stage"] == name]
    if len(hits) != 1:
        raise ValueError(f"mix_report has {len(hits)} '{name}' stages")
    return hits[0]


def base_knobs(song: str) -> tuple[V8Knobs, dict]:
    src = song if (R5_RENDER / f"{song_slug(song)}_v8" / "mix_report.json").exists() else FALLBACK_SONG
    rp = R5_RENDER / f"{song_slug(src)}_v8" / "mix_report.json"
    rep = json.loads(rp.read_text(encoding="utf-8"))
    vca = _stage(rep, "lead_comp1_vca")
    par = {p: float(vca["params"].get(p, d)) for p, d in (("attack", 0.4), ("release", 0.85))}
    k = load_knobs(None, {**rep["knobs"],
                          "rcomp_attack": _clip("rcomp_attack", vca_ms(par["attack"], VCA_ATTACK_MS)),
                          "rcomp_release": _clip("rcomp_release", vca_ms(par["release"], VCA_RELEASE_MS)),
                          "rcomp_ratio": 4.0, "rcomp1_makeup_db": 0.0, "rcomp2_makeup_db": 0.0,
                          "cla76_mix_other": _clip("cla76_mix_other", float(rep["knobs"].get("par_comp_mix", 0.0))),
                          "cla76_chorus_extra": 0.0,
                          "la2a_gain": float(_stage(rep, "lead_comp2_la2a")["params"].get("gain", 35.0))})
    return k, {"source_song": src, "mix_report": str(rp), "vca_params": par}


def song_inputs(song: str):
    """(whole-song front end, its P.56 mask, inst_work, tempo) for `song` (front cached as SongMatch does)."""
    from mix_automation.io.audio_loader import consolidate_vocal_stem_folder, load_audio
    from mix_automation.pipeline import discover_song_assets
    from mix_automation.v8.engine import estimate_tempo_bpm

    assets = discover_song_assets(ROOT / "data" / "raw" / song)
    stems = consolidate_vocal_stem_folder(list(assets["stems"]), target_sr=SR)
    inst, _ = load_audio(Path(assets["inst"]), target_sr=SR, mono=False)
    inst = np.asarray(inst, np.float32)
    inst = np.stack([inst, inst]) if inst.ndim == 1 else inst
    lead = chain.fit_len(np.asarray(stems.lead_mono, np.float32), inst.shape[1])
    key = _hash("front_full", song, len(lead), float(np.sum(lead.astype(np.float64) ** 2)))
    p = OUT / song / f"front_full_{key}.npz"
    if p.exists():
        x = np.load(p)["x"]
    else:
        x, _ = chain.lead_front(lead, SR, chain.StageLog())
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, x=x)
    tempo, _ = estimate_tempo_bpm(inst, SR)
    return x, dsp.active_mask(x, SR), chain.prepare_inst(inst, SR, chain.StageLog()), tempo


def calibrate(song: str, k: V8Knobs) -> tuple[V8Knobs, dict]:
    from mix_automation.config.plugin_registry import get_plugin_map
    from mix_automation.dsp.vst3_adapter import set_vst3_param_strict
    from mix_automation.v8.sections import build_section_map

    x, mask, inst_work, tempo = song_inputs(song)
    smap = build_section_map(x, inst_work, SR, tempo)
    log = chain.StageLog()
    der: dict = {"tempo_bpm": round(tempo, 2)}
    with chain.plugin_cache():
        y = chain.tone_eq(x, mask, SR, k, log)
        y = (y * 10.0 ** (chain.fit_len(np.asarray(smap.trim_db, np.float64), len(y)) / 20.0)).astype(np.float32)
        plug, _ = chain.load_stage_plugin(get_plugin_map()["waves_rcomp"])
        grs = {}
        for st in (1, 2):
            for key, v in (("bypass", False), ("mix", 100.0), ("ratio", k.rcomp_ratio), ("attack", k.rcomp_attack),
                           ("release", k.rcomp_release), ("gain", 0.0), ("threshold", chain.RCOMP_NEUTRAL_THR_DB)):
                set_vst3_param_strict(plug, key, v)
            neutral = chain.run_plugin(plug, y, SR)
            act, _ = dsp.p56_threshold_db(y, SR)

            def render(rel: float, act=act) -> np.ndarray:
                set_vst3_param_strict(plug, "threshold", float(np.clip(act + rel, *chain.RCOMP_THR_RANGE_DB)))
                return chain.run_plugin(plug, y, SR)

            lo, hi = KNOB_SPEC_MAP[f"rcomp{st}_thr_rel_db"].lo, KNOB_SPEC_MAP[f"rcomp{st}_thr_rel_db"].hi
            cal = dsp.calibrate(render, lambda a, neutral=neutral: chain._static_gain_comp_gr(y, a, neutral, mask, SR),
                                TARGET_GR_DB, lo, hi, increasing=False)
            k = replace(k, **{f"rcomp{st}_thr_rel_db": float(cal.value)})
            grs[st] = float(cal.measured)
            der[f"rcomp{st}"] = {"thr_rel_db": round(cal.value, 2), "gr_db": round(cal.measured, 3),
                                 "converged": cal.converged, "input_active_db": round(act, 2)}
            y = cal.audio
        k = replace(k, rcomp2_makeup_db=_clip("rcomp2_makeup_db", grs[1] + grs[2]))
        der["rcomp2_makeup_db"] = round(k.rcomp2_makeup_db, 2)

        last: dict = {}

        def render_la(pr: float) -> np.ndarray:
            lg = chain.StageLog()
            out = chain._comp_r5b(x_eq, mask, SR, replace(k, la2a_peak_reduct_other=pr, la2a_peak_reduct_chorus=pr), lg, smap)
            last["gr"] = next(s for s in lg.stages if s["stage"] == "lead_comp2_la2a")["measured"]["gr_db"]
            last["all"] = {s["stage"]: s["measured"]["gr_db"] for s in lg.stages
                           if s["stage"] in ("lead_rcomp1", "lead_rcomp2", "lead_comp2_la2a")}
            return out

        x_eq = chain.tone_eq(x, mask, SR, k, chain.StageLog())
        # iters 8: the LA-2A GR rises steeply with Peak Reduction (R5 Eva: 43 -> 1.0 dB, 57 -> 3.9 dB, 90 -> 16 dB);
        # 4 Illinois steps (the default) stopped at 1.6 dB on Eva.
        cal = dsp.calibrate(render_la, lambda _a: last["gr"], TARGET_GR_DB, 0.0, 100.0, iters=8, increasing=True)
        pr = float(round(cal.value))
        k = replace(k, la2a_peak_reduct_other=pr, la2a_peak_reduct_chorus=pr)
        render_la(pr)
        der["la2a"] = {"peak_reduct": pr, "gr_db": last["gr"], "converged": cal.converged}
        der["gr_db_full_chain"] = last["all"]
    return k, der


def _new_path(d: Path, stem: str) -> Path:
    p = d / f"{stem}.json"
    return p if not p.exists() else d / f"{stem}_{time.strftime('%Y%m%d-%H%M%S')}.json"


def main(argv: list[str] | None = None) -> int:
    songs = (argv if argv is not None else sys.argv[1:]) or list(SONG_REFS)
    sys.stdout.reconfigure(encoding="utf-8")
    print("| song | from | RComp1 thr/GR | RComp2 thr/GR | makeup2 | LA-2A PR/GR | atk/rel ms | file |\n"
          "|---|---|---|---|---|---|---|---|")
    for s in songs:
        k0, info = base_knobs(s)
        k, der = calibrate(s, k0)
        load_knobs(None, k.to_dict())  # validate
        d = OUT / s
        p = _new_path(d, "init_r5b")
        p.write_text(json.dumps({**k.to_dict(), "delay_type": int(k.delay_type)}, indent=1, ensure_ascii=False) + "\n",
                     encoding="utf-8")
        p.with_name(p.stem + "_derivation.json").write_text(json.dumps(
            {"song": s, **info, "target_gr_db": TARGET_GR_DB, **der}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        r1, r2, la = der["rcomp1"], der["rcomp2"], der["la2a"]
        print(f"| {s} | {info['source_song']} | {r1['thr_rel_db']:+.1f}/{r1['gr_db']:.2f} | {r2['thr_rel_db']:+.1f}/{r2['gr_db']:.2f} "
              f"| {der['rcomp2_makeup_db']:.2f} | {la['peak_reduct']:.0f}/{la['gr_db']} | {k.rcomp_attack:.1f}/{k.rcomp_release:.0f} | {p.name} |",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
