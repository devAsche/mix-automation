"""Which fixed numbers in v11/planner.py matter? Move each one by +-25 % and see whether any song's plan changes audibly.

No render: plans are compared parameter by parameter. A change counts from 0.5 dB, 1/6 octave, or 15 % (times, ratios),
or when another plugin or stage is chosen. The five real songs all have a dense backing, so nine imaginary diagnoses
(sparse / warm / bright backing x dark / neutral / bright microphone) are planned as well: a number that does nothing for
the real songs may still decide a ballad.

    planner_constants.py [--list]
"""

from __future__ import annotations

import argparse
import ast
import sys
import types
from collections import Counter
from dataclasses import replace

import numpy as np
from common import ROOT, SONGS, save_json

SOURCE = ROOT / "src/mix_automation/v11/planner.py"
TRIVIAL = {0.0, 1.0, 2.0, 0.5, 10.0, 20.0, -1.0}  # as in tests/test_v11_2_constants_lint.py
AREA = {"space": "space", "comp_1": "compressors", "comp_2": "compressors", "bus_glue": "compressors", "target_output_micro_dyn_db": "compressors",
        "pre_eq": "EQ", "post_eq": "EQ", "saturation": "saturation", "pre_soothe": "resonance / sibilance", "post_deess": "resonance / sibilance",
        "target_mid_margin_db": "placement", "max_automation_db": "placement", "max_slew_db_per_s": "placement"}


def flat(plan) -> dict[str, float | str]:  # type: ignore[no-untyped-def]
    out: dict[str, float | str] = {}
    for s in (*plan.lead_stages, *plan.bus_stages, *plan.master_stages):
        out[f"{s.slot_id}.plugin"] = s.plugin_key
        for k, v in s.params.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[f"{s.slot_id}.{k}"] = float(v)
            elif isinstance(v, (list, tuple)):
                out |= {f"{s.slot_id}.{k}{i}.{kk}": float(vv) for i, b in enumerate(v) if isinstance(b, dict)
                        for kk, vv in b.items() if isinstance(vv, (int, float))}
            else:
                out[f"{s.slot_id}.{k}"] = str(v)
    out |= {f"space.{k}": float(v) if isinstance(v, (int, float)) else str(v) for k, v in vars(plan.space).items() if k not in ("rationale", "confidence_used")}
    return out | {k: float(getattr(plan, k)) for k in ("target_output_micro_dyn_db", "target_mid_margin_db", "max_automation_db", "max_slew_db_per_s")}


def changed(a: dict, b: dict) -> set[str]:
    out = set(a) ^ set(b)
    for k in set(a) & set(b):
        x, y = a[k], b[k]
        if isinstance(x, str) or isinstance(y, str):
            far = x != y
        elif "db" in k.split(".")[-1] or k.endswith("depth"):
            far = abs(x - y) >= 0.5
        elif "hz" in k:
            far = x > 0 and y > 0 and abs(np.log2(x / y)) >= 1 / 6
        else:
            far = abs(x - y) > 0.15 * max(abs(x), 1e-9)
        if far:
            out.add(k)
    return out


def imaginary(diag) -> dict[str, object]:  # type: ignore[no-untyped-def]
    """Nine made-up songs around a real diagnosis (values inside the ranges the analyzer reports)."""
    from mix_automation.v11.analyzer import compute_bidirectional_tonal_targets

    backings = {
        "sparse ballad": {"packing_density": 0.25, "spectral_tilt_db_per_oct": -6.0, "gap_ratio": 0.30, "backing_archetype": "sparse_acoustic",
                          "harmonic_grit": 0.25, "blind_rt60_s": 1.8, "space_confidence": 0.8, "diffuse_energy_ratio": 0.35, "brightness_centroid_hz": 1300.0},
        "warm band": {"packing_density": 0.50, "spectral_tilt_db_per_oct": -5.5, "gap_ratio": 0.15, "backing_archetype": "warm_band",
                      "harmonic_grit": 0.40, "blind_rt60_s": 1.2, "space_confidence": 0.5, "diffuse_energy_ratio": 0.25, "brightness_centroid_hz": 1600.0},
        "bright pop": {"packing_density": 0.80, "spectral_tilt_db_per_oct": -3.5, "gap_ratio": 0.05, "backing_archetype": "bright_pop_electronic",
                       "harmonic_grit": 0.60, "blind_rt60_s": 0.8, "space_confidence": 0.2, "diffuse_energy_ratio": 0.20, "brightness_centroid_hz": 2400.0},
    }
    voices = {
        "dark mic": ({"chest_prox": 6.0, "box_lowmid": 3.0, "presence": -4.0, "sibilance_harsh": -3.0, "air": -4.0},
                     {"mic_character": "dark_muffled", "micro_dyn_p90_p10_db": 9.0, "macro_swing_p95_p15_db": 14.0, "crest_db": 15.0, "syllable_rate_hz": 2.5}),
        "neutral mic": (dict.fromkeys(("chest_prox", "box_lowmid", "presence", "sibilance_harsh", "air"), 0.0),
                        {"mic_character": "neutral", "micro_dyn_p90_p10_db": 6.0, "macro_swing_p95_p15_db": 8.0, "crest_db": 11.5, "syllable_rate_hz": 4.0}),
        "bright mic": ({"chest_prox": -3.0, "box_lowmid": -2.0, "presence": 2.0, "sibilance_harsh": 4.0, "air": 3.0},
                       {"mic_character": "bright_harsh", "micro_dyn_p90_p10_db": 7.0, "macro_swing_p95_p15_db": 11.0, "crest_db": 13.0, "syllable_rate_hz": 6.0,
                        "fixed_resonance_peaks_hz": ((3000.0, 3.0),), "fixed_resonance_severity_db": 4.5}),
    }
    out = {}
    for bn, b in backings.items():
        for vn, (dev, v) in voices.items():
            back = replace(diag.backing, **b)
            voice = replace(diag.vocal, ltass_dev_db=diag.vocal.ltass_dev_db | dev, **v)
            tempo = 84.0 if bn == "sparse ballad" else diag.tempo_bpm
            out[f"{bn}, {vn}"] = replace(diag, backing=back, vocal=voice, tempo_bpm=tempo, tonal_target_delta_db=compute_bidirectional_tonal_targets(voice, back))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="print the numbers that matter in three or more songs")
    a = ap.parse_args()
    from mix_automation.v11.analyzer import diagnose_song
    from mix_automation.v11.engine import load_song_audio_pair, load_user_preferences
    from mix_automation.v11.models import V11FeatureFlags

    songs = {}
    for name, folder in SONGS.items():
        lead, inst, sr, _ = load_song_audio_pair(folder)
        diag = diagnose_song(lead, inst, sr, song_name=name)
        songs[name] = (diag, load_user_preferences(diag=diag)[0])
    real = list(songs)
    for name, diag in imaginary(songs["snow mile"][0]).items():
        songs[name] = (diag, load_user_preferences(diag=diag)[0])
    text = SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(text)

    def plans() -> dict[str, dict]:
        m = types.ModuleType("planner_probe")
        m.__package__ = "mix_automation.v11"
        sys.modules["planner_probe"] = m
        exec(compile(tree, str(SOURCE), "exec"), m.__dict__)  # noqa: S102 - our own source with one number moved
        return {k: flat(m.build_chain_plan(d, i, feature_flags=V11FeatureFlags.v11_2_m5(), ride_strength=1.0)) for k, (d, i) in songs.items()}

    base, rows = plans(), []
    numbers = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, (int, float))
               and not isinstance(n.value, bool) and float(n.value) not in TRIVIAL]
    for n in numbers:
        v0, hit = n.value, {}
        for f in (0.75, 1.25):
            n.value = round(v0 * f) if isinstance(v0, int) else v0 * f
            now = plans()
            for s in base:
                hit.setdefault(s, set()).update(changed(base[s], now[s]))
        n.value = v0
        params = sorted(set().union(*hit.values()))
        area = Counter(AREA.get(p.split(".")[0], "master") for p in params).most_common(1)
        rows.append({"line": n.lineno, "value": v0, "songs": sum(bool(hit[s]) for s in real), "imaginary": sum(bool(hit[s]) for s in hit if s not in real),
                     "area": area[0][0] if area else None, "changes": params})
    save_json("planner_constants.json", {"rows": rows})
    audible, wide = [r for r in rows if r["songs"]], [r for r in rows if r["songs"] >= 3]
    either = sum(bool(r["songs"] or r["imaginary"]) for r in rows)
    print(f"{len(rows)} fixed numbers; {len(audible)} change the plan of at least one of the {len(real)} real songs, {len(wide)} of three or more")
    print(f"with the {len(base) - len(real)} imaginary songs: {either} change at least one plan, {len(rows) - either} none")
    print("three or more, by area:", ", ".join(f"{k} {v}" for k, v in Counter(r["area"] for r in wide).most_common()))
    if a.list:
        lines = text.splitlines()
        for r in sorted(wide, key=lambda r: (r["area"], r["line"])):
            print(f"  {r['area']:22s} L{r['line']:<4d} {r['value']!s:>7}  {lines[r['line'] - 1].strip()[:90]}")


if __name__ == "__main__":
    main()
