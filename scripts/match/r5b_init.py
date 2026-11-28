"""R5b 1': starting knobs per song from the R5 result (docs/v8r_sections/spec_1prime.md 2 章 / 6 章).

    .venv\\Scripts\\python.exe scripts\\match\\r5b_init.py [songs...]

Source per song: the R5 render's mix_report.json (data/outputs_v8r5/render/<slug>_v8): its "knobs" block
(the knobs that render used; data/outputs_v8r5/knobs/<song>.json is compared and reported) and the
calibrated values of lead_comp1_vca / lead_comp2_la2a. Fall in Love has no R5 result: it starts from Eva's.

Conversion (R5 VCA + LA-2A -> R5b RCompressor x2 + CLA-76 parallel + LA-2A):
- rcomp1 = the R5 VCA: threshold relative to the VCA input's active level, where the input level is
  estimated as LEAD_WORK_LEVEL_DB + the subtractive EQ's measured level change (the pre-level stage moves
  phrases around their median, not the active level; approximation, no plugin is run); ratio 4; attack /
  release converted to ms through the measured VCA time constants (scripts/analysis/vca_time_constants.py,
  log-log interpolation); make-up 0.
- rcomp2: no R5 counterpart -> knob defaults (threshold at the active level, plugin default 16 / 160 ms).
- CLA-76 mix (other) = R5 par_comp_mix, chorus extra 0, CLA-76 input / attack / release = defaults.
- LA-2A Peak Reduction (other and chorus) = R5 calibrated value, gain = R5 (35).
- New r5b stage-B knobs (chorus doubler, chorus head, faders) = 0.
Compressors are calibrated only here; the r5b search sets them directly.

Writes data/processed/v8r_sections/<song>/init_r5b.json (knobs, loadable with load_knobs) and
init_r5b_derivation.json. An existing file with different content is not replaced (reported, exit 1).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mix_automation.v8.chain import LEAD_WORK_LEVEL_DB  # noqa: E402
from mix_automation.v8.engine import song_slug  # noqa: E402
from mix_automation.v8.knobs import KNOB_SPEC_MAP, load_knobs  # noqa: E402
from mix_automation.v8.match import SONG_REFS  # noqa: E402

R5_RENDER = ROOT / "data" / "outputs_v8r5" / "render"
R5_KNOBS = ROOT / "data" / "outputs_v8r5" / "knobs"
OUT = ROOT / "data" / "processed" / "v8r_sections"
FALLBACK_SONG = "エバ"  # songs without an R5 result start from Eva (coordinator instruction 2026-11-28)
# Softube VCA attack / release parameter -> measured ms (scripts/analysis/vca_time_constants.py, 2026-11-28).
VCA_ATTACK_MS = ((0.25, 2.0), (0.4, 3.0), (1.0, 12.0), (2.0, 20.0), (4.0, 60.0))
VCA_RELEASE_MS = ((0.25, 50.0), (1.0, 104.0), (2.0, 136.0), (4.0, 212.0))


def vca_ms(value: float, table: tuple[tuple[float, float], ...]) -> float:
    """Log-log interpolation in a measured (parameter, ms) table, clamped at the ends."""
    xs, ys = np.log([p for p, _ in table]), np.log([m for _, m in table])
    return float(np.exp(np.interp(np.log(value), xs, ys)))


def _stage(rep: dict, name: str) -> dict:
    hits = [s for s in rep["stages"] if s["stage"] == name]
    if len(hits) != 1:
        raise ValueError(f"mix_report has {len(hits)} '{name}' stages")
    return hits[0]


def _clip(name: str, v: float) -> float:
    s = KNOB_SPEC_MAP[name]
    return float(np.clip(v, s.lo, s.hi))


def init_for(song: str) -> tuple[dict, dict]:
    src = song if (R5_RENDER / f"{song_slug(song)}_v8" / "mix_report.json").exists() else FALLBACK_SONG
    rp = R5_RENDER / f"{song_slug(src)}_v8" / "mix_report.json"
    rep = json.loads(rp.read_text(encoding="utf-8"))
    k = dict(rep["knobs"])
    kj = R5_KNOBS / f"{src}.json"
    knobs_json_same = None
    if kj.exists():
        d = json.loads(kj.read_text(encoding="utf-8"))
        knobs_json_same = all(abs(float(d[n]) - float(k[n])) < 1e-9 for n in d if n in k)
    vca, la2a = _stage(rep, "lead_comp1_vca"), _stage(rep, "lead_comp2_la2a")
    eq = _stage(rep, "lead_subtractive_eq")
    vca_in = LEAD_WORK_LEVEL_DB + float(eq["measured"]["level_change_db"])
    vca_thr = float(vca["calibration"]["value"])
    vca_par = {p: float(vca["params"].get(p, d)) for p, d in (("attack", 0.4), ("release", 0.85))}
    out = {**k,
           "rcomp1_thr_rel_db": _clip("rcomp1_thr_rel_db", vca_thr - vca_in),
           "rcomp1_attack": _clip("rcomp1_attack", vca_ms(vca_par["attack"], VCA_ATTACK_MS)),
           "rcomp1_release": _clip("rcomp1_release", vca_ms(vca_par["release"], VCA_RELEASE_MS)),
           "rcomp_ratio": _clip("rcomp_ratio", 4.0),
           "cla76_mix_other": _clip("cla76_mix_other", float(k.get("par_comp_mix", 0.0))),
           "la2a_peak_reduct_other": _clip("la2a_peak_reduct_other", float(la2a["calibration"]["value"])),
           "la2a_peak_reduct_chorus": _clip("la2a_peak_reduct_chorus", float(la2a["calibration"]["value"])),
           "la2a_gain": _clip("la2a_gain", float(la2a["params"].get("gain", 35.0)))}
    load_knobs(None, out)  # validate
    der = {"song": song, "source_song": src, "mix_report": str(rp), "knobs_json": str(kj) if kj.exists() else None,
           "knobs_json_matches_report": knobs_json_same,
           "vca": {"calibrated_threshold_db": vca_thr, "input_active_db_est": round(vca_in, 3),
                   "attack_param": vca_par["attack"], "release_param": vca_par["release"],
                   "gr_db": vca["measured"]["gr_db"]},
           "la2a": {"calibrated_peak_reduct": la2a["calibration"]["value"], "gr_db": la2a["measured"]["gr_db"]},
           "derived": {n: round(out[n], 3) for n in ("rcomp1_thr_rel_db", "rcomp1_attack", "rcomp1_release",
                                                     "rcomp_ratio", "cla76_mix_other", "la2a_peak_reduct_other",
                                                     "la2a_gain")}}
    return out, der


def _write_new(path: Path, data: dict) -> bool:
    text = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return True
        print(f"  ! {path} exists with other content; not replaced")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
    songs = (argv if argv is not None else sys.argv[1:]) or list(SONG_REFS)
    sys.stdout.reconfigure(encoding="utf-8")
    ok = True
    print("| song | from | rcomp1 thr rel | rcomp1 atk/rel ms | cla76 mix | LA-2A PR | file |\n|---|---|---|---|---|---|---|")
    for s in songs:
        knobs, der = init_for(s)
        p = OUT / s / "init_r5b.json"
        ok &= _write_new(p, knobs) and _write_new(OUT / s / "init_r5b_derivation.json", der)
        d = der["derived"]
        print(f"| {s} | {der['source_song']} | {d['rcomp1_thr_rel_db']:+.2f} | {d['rcomp1_attack']:.1f}/{d['rcomp1_release']:.0f} "
              f"| {d['cla76_mix_other']:.3f} | {d['la2a_peak_reduct_other']:.1f} | {p} |")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
