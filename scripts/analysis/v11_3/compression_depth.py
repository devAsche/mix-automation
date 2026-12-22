"""Can the serial compressors get lighter once the words are ridden first? (docs/V11_3_PLAN.md 1.4)

Full-length renders of the real v11.2 chain, lead only, one plugin render at a time:

    A_base          v11.2-base: no ride, compressors as shipped
    B_M5            word ride 1.0 (won the 2026-12-22 blind test), compressors as shipped
    C_M5_light      word ride, compressors at about a third of the gain reduction
    D_phrase        word and phrase ride, compressors as shipped
    E_phrase_light  word and phrase ride, light compressors
    F_phrase_min    word and phrase ride, fast stage only

    compression_depth.py render <song> [--only A_base B_M5]     real VST3, about 100 s per version
    compression_depth.py report <song> [--model small]     evenness, attack, rest noise and lyric clarity at the same voice level
    compression_depth.py why <song>        which part of the deep version's envelope brings the clarity back
    compression_depth.py quiet <song>      prototype: lift only the quiet sung parts, after the chain
    compression_depth.py targets           did the second compressor ever reach its evenness target?
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import numpy as np
from common import (
    ROOT,
    SONGS,
    WORK,
    db,
    judged_intent,
    k_power,
    load_json,
    ramped,
    save_json,
    sung_mask,
    warm_pool,
)
from lyric_clarity import compare, fader_curve, reference, score, token_lines, used_segments

VERSIONS = {  # name: (word ride strength, phrase ride, compressors)
    "A_base": (0.0, False, "shipped"), "B_M5": (1.0, False, "shipped"), "C_M5_light": (1.0, False, "light"),
    "D_phrase": (1.0, True, "shipped"), "E_phrase_light": (1.0, True, "light"), "F_phrase_min": (1.0, True, "min"),
}
PHRASE_SHARE = 0.7  # share of each phrase's deviation from the song's typical phrase level that the prototype removes


def _two_level_ride(phrase: bool):  # type: ignore[no-untyped-def]
    """plan_syllable_ride, optionally with one extra gain per phrase (prototype)."""
    from mix_automation.v11_2 import constants as K
    from mix_automation.v11_2 import ride as ride_mod
    from mix_automation.v11_2.syllables import segment_syllables

    word_ride = ride_mod.plan_syllable_ride

    def plan(x: np.ndarray, sr: int, strength: float, syl_map=None):  # type: ignore[no-untyped-def]
        sm = syl_map or segment_syllables(np.asarray(x, dtype=np.float64), sr)
        p = word_ride(x, sr, strength, sm)
        if not phrase or p.times_s.size == 0:
            return p
        lv = ride_mod._syllable_levels_db(sm)
        syl = [s for s, v in zip(sm.syllables, lv, strict=True) if np.isfinite(v)]
        lv, ids = lv[np.isfinite(lv)], p.phrase_ids
        med = {q: float(np.median(lv[ids == q])) for q in np.unique(ids)}
        order = sorted(med, key=lambda q: med[q])
        sung = np.array([sum(s.end_s - s.onset_s for s, i in zip(syl, ids, strict=True) if i == q) for q in order])
        typical = med[order[int(np.searchsorted(np.cumsum(sung), 0.5 * sung.sum()))]]
        pts: list[tuple[float, float]] = []
        for q in np.unique(ids):
            want = PHRASE_SHARE * (typical - med[q])
            room = max(0.0, med[q] - sm.activity_threshold_db - K.SII_AUDIBILITY_RANGE_DB)  # keep the noise floor down
            g = min(want, room) if want > 0 else want
            own = [s for s, i in zip(syl, ids, strict=True) if i == q]
            pts += [(own[0].onset_s - 0.03, g), (own[-1].end_s + 0.05, g)]
        t0 = np.maximum.accumulate(np.array([a for a, _ in sorted(pts)]))
        g0 = np.array([b for _, b in sorted(pts)])
        grid = np.unique(np.concatenate([p.times_s, t0]))
        return replace(p, times_s=grid, gains_db=np.interp(grid, p.times_s, p.gains_db) + np.interp(grid, t0, g0))

    return plan


def _with_compressors(plan, mode: str):  # type: ignore[no-untyped-def]
    if mode == "shipped":
        return plan
    lead = []
    for s in plan.lead_stages:
        if s.role == "peak_catcher":
            s = replace(s, params=dict(s.params, target_gr_db=0.5 * float(s.params["target_gr_db"])))
        elif s.role == "output_dyn_leveler":
            if mode == "min":
                continue
            s = replace(s, params=dict(s.params, max_gr_db=2.5))
        lead.append(s)
    bus = [replace(s, params=dict(s.params, target_gr_db=1.0)) if s.role == "bus_glue_comp" else s for s in plan.bus_stages]
    return replace(plan, lead_stages=tuple(lead), bus_stages=tuple(bus))


def render(song: str, only: list[str] | None) -> None:
    from mix_automation.v11 import dsp_core
    from mix_automation.v11.analyzer import diagnose_song
    from mix_automation.v11.engine import load_song_audio_pair, load_user_preferences
    from mix_automation.v11.models import V11FeatureFlags
    from mix_automation.v11.planner import build_chain_plan

    root = WORK / "compression" / song
    root.mkdir(parents=True, exist_ok=True)
    lead, inst, sr, _ = load_song_audio_pair(SONGS[song])
    diag = diagnose_song(lead, inst, sr, song_name=song)
    intent, weights = judged_intent(song)
    if intent is None:
        intent, weights = load_user_preferences(diag=diag)
    pool, shipped_ride = warm_pool(), dsp_core.plan_syllable_ride
    for name, (strength, phrase, comps) in VERSIONS.items():
        if (only and name not in only) or (root / f"{name}.npz").exists():
            continue
        flags = V11FeatureFlags.v11_2_m5() if strength > 0 else V11FeatureFlags.v11_2_base()
        plan = _with_compressors(build_chain_plan(diag, intent, feature_flags=flags, ride_strength=strength or None), comps)
        dsp_core.plan_syllable_ride = _two_level_ride(phrase)
        t = time.perf_counter()
        try:
            r = dsp_core.execute_v11_chain(lead, inst, sr, diag, plan, cue_weights=weights, pool=pool)
        finally:
            dsp_core.plan_syllable_ride = shipped_ride
        keep = {"vocal_bus": r["vocal_bus"], "lead_dry": r["lead_dry"]}
        if name == "A_base":
            keep |= {"inst_final": r["inst_final"], "lead_chain_input": r["lead_chain_input"]}
        gr = {s["role"]: s["measured"]["gr_db"] for s in r["stage_log"] if isinstance(s.get("measured"), dict) and "gr_db" in s["measured"]}
        np.savez(root / f"{name}.npz", sr=sr, **{k: np.asarray(v, dtype=np.float32) for k, v in keep.items()})
        (root / f"{name}.json").write_text(json.dumps({"gain_reduction_db": gr, "seconds": round(time.perf_counter() - t, 1)}), encoding="utf-8")
        print(song, name, gr, f"{time.perf_counter() - t:.0f}s", flush=True)


class _Song:
    """The rendered versions of one song on the timebase of the raw take, all at the voice level of A_base."""

    def __init__(self, song: str, size: str = "large-v3") -> None:
        from mix_automation.v11_2.syllables import segment_syllables

        self.root, self.size = WORK / "compression" / song, size
        z = np.load(self.root / "A_base.npz")
        self.sr = int(z["sr"])
        self.raw, inst = z["lead_chain_input"].astype(np.float64), z["inst_final"].astype(np.float64)
        self.n = min(self.raw.size, inst.shape[1])
        self.raw, self.inst = self.raw[: self.n], inst[:, : self.n]
        self.syl = segment_syllables(self.raw, self.sr)
        self.sung = sung_mask(self.syl, self.n, self.sr)
        self.ref = reference(song)
        self.level = None
        self.base = self.version("A_base")[0]
        self.level = k_power(self.base, self.sr)[self.sung].mean()
        self.base_tokens, self.line = score(self.base + self.inst, self.sr, self.ref, size), token_lines(self.ref, size)
        self.curve = fader_curve(f"{song}/A_base", self.base, self.inst, self.sr, self.ref, size)

    def names(self) -> list[str]:
        return [v for v in VERSIONS if (self.root / f"{v}.npz").exists()]

    def version(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        from mix_automation.v11.analyzer import align_signal_lag, shift_aligned

        z = np.load(self.root / f"{name}.npz")
        v, dry = z["vocal_bus"].astype(np.float64)[:, : self.n], z["lead_dry"].astype(np.float64)[: self.n]
        lag = int(align_signal_lag(self.raw, dry, self.sr))
        return self.at_level(np.stack([shift_aligned(c, lag) for c in v])), shift_aligned(dry, lag)

    def at_level(self, v: np.ndarray) -> np.ndarray:
        return v if self.level is None else v * np.sqrt(self.level / k_power(v, self.sr)[self.sung].mean())

    def clarity(self, v: np.ndarray) -> dict[str, float]:
        return compare(score(self.at_level(v) + self.inst, self.sr, self.ref, self.size), self.base_tokens, self.curve, self.line)

    def nuclei(self):  # type: ignore[no-untyped-def]
        for s in self.syl.syllables:
            i, j = round(s.nucleus_start_s * self.sr), min(self.n, round(s.nucleus_end_s * self.sr))
            if j - i > 256:
                yield s, i, j


def report(song: str, size: str) -> None:
    s, store = _Song(song, size), f"compression_report_{size}.json"
    res = load_json(store)
    rest = np.ones(s.n, dtype=bool)
    for y in s.syl.syllables:
        rest[max(0, round((y.onset_s - 0.05) * s.sr)): min(s.n, round((y.end_s + 0.15) * s.sr))] = False
    raw_rest = db(np.mean(s.raw[rest] ** 2)) - db(np.mean(s.raw[s.sung] ** 2))
    print(f"\n{song} (Whisper {size}): fader dB against A_base at the same voice level")
    print(f"  {'':16s}{'gain red.':>10}{'word to word':>14}{'attack':>8}{'rests':>8}   clarity        share of the most affected 15 % of the words")
    for name in s.names():
        v, dry = s.version(name)
        pv = k_power(v, s.sr)
        words = np.array([float(db(pv[i:j].mean())) for _, i, j in s.nuclei()])
        att = []
        for y, i, j in s.nuclei():
            a, b = max(0, round((y.onset_s - 0.005) * s.sr)), round(y.attack_end_s * s.sr)
            if b - a > 64:
                att.append(float(db(np.mean(dry[a:b] ** 2)) - db(np.mean(dry[i:j] ** 2)) - db(np.mean(s.raw[a:b] ** 2)) + db(np.mean(s.raw[i:j] ** 2))))
        gr = sum(json.loads((s.root / f"{name}.json").read_text(encoding="utf-8"))["gain_reduction_db"].values())
        row = {"gain_reduction": gr, "word_to_word": float(np.abs(np.diff(words)).mean()), "attack_vs_raw": float(np.median(att)),
               "rest_rise": float(db(np.mean(dry[rest] ** 2)) - db(np.mean(dry[s.sung] ** 2)) - raw_rest)} | s.clarity(v)
        res.setdefault(song, {})[name] = row
        print(f"  {name:16s}{gr:10.1f}{row['word_to_word']:14.2f}{row['attack_vs_raw']:+8.1f}{row['rest_rise']:+8.1f}   "
              f"{row['clarity']:+5.2f} +- {row['se']:.2f}   {row['top15_share']:.0%}", flush=True)
    save_json(store, res)


def why(song: str) -> None:
    """Give the light version one part of the deep version's envelope at a time."""
    from scipy import signal

    s, res = _Song(song), load_json("compression_why.json")

    def envelope(x: np.ndarray) -> np.ndarray:
        n = round(0.010 * s.sr) | 1
        w = np.hanning(n + 2)[1:-1]
        return 10 * np.log10(np.maximum(signal.fftconvolve(np.mean(x**2, axis=0), w / w.sum(), mode="same"), 1e-10))

    light = s.version("C_M5_light")[0]
    g = np.clip(envelope(s.base) - envelope(light), -20, 20)
    word = np.zeros(s.n)
    for y, i, j in s.nuclei():
        word[max(0, round((y.onset_s - 0.005) * s.sr)): min(s.n, round(y.end_s * s.sr))] = g[i:j].mean()
    parts = {
        "light version": np.zeros(s.n),
        "+ level between words": ramped(word, s.sr, 20.0),
        "+ shape inside words": ramped(np.where(s.sung, g - word, 0.0), s.sr, 3.0),
        "+ everything outside the syllable map": ramped(np.where(s.sung, 0.0, g), s.sr, 10.0),
        "+ whole envelope": ramped(g, s.sr, 3.0),
    }
    print(f"\n{song}: clarity against the deep version (A_base)")
    for k, p in parts.items():
        c = s.clarity(light * 10 ** (p / 20))
        res.setdefault(song, {})[k] = c
        print(f"  {k:40s} {c['clarity']:+5.2f} +- {c['se']:.2f}", flush=True)
    save_json("compression_why.json", res)
    seen_as_silence(song, s)


def seen_as_silence(song: str, s: _Song) -> None:
    """Sung time inside the lyric lines that the syllable map (ride, metrics) does not cover, by loudness."""
    hop = round(0.02 * s.sr)
    m = s.n // hop
    level = db(k_power(s.raw, s.sr)[: m * hop].reshape(-1, hop).mean(axis=1))
    covered = s.sung[: m * hop].reshape(-1, hop).mean(axis=1) > 0.5
    lyric = np.zeros(m, dtype=bool)
    for line in used_segments(s.ref):
        for a, b, _w, _p in line["words"]:
            lyric[int(a / 0.02): int(b / 0.02)] = True
    voice = lyric & (level > np.median(level[lyric & covered]) - 25)
    q = np.percentile(level[voice], [25, 50, 75])
    groups = [level <= q[0], (level > q[0]) & (level <= q[1]), (level > q[1]) & (level <= q[2]), level > q[2]]
    share = ", ".join(f"{100 * np.mean(~covered[voice & k]):.0f}%" for k in groups)
    print(f"  sung time treated as silence, quietest to loudest quarter: {share}")


def quiet(song: str) -> None:
    """Raise only the sung parts below the typical level, by a share of the shortfall (at most 10 dB)."""
    from scipy import signal

    s, res = _Song(song), load_json("quiet_lift.json")
    lyric = np.zeros(s.n)
    for line in used_segments(s.ref):
        for a, b, _w, _p in line["words"]:
            lyric[max(0, round((a - 0.02) * s.sr)): min(s.n, round((b + 0.03) * s.sr))] = 1.0
    lyric = ramped(lyric, s.sr, 20.0)
    n = round(0.030 * s.sr) | 1
    w = np.hanning(n + 2)[1:-1]
    print(f"\n{song}: fader dB against A_base at the same voice level")
    for name in ("A_base", "B_M5", "C_M5_light", "E_phrase_light"):
        if name not in s.names():
            continue
        v = s.version(name)[0]
        level = 10 * np.log10(np.maximum(signal.fftconvolve(k_power(v, s.sr), w / w.sum(), mode="same"), 1e-12))
        short = np.median(level[s.sung]) - level
        for share in (0.0, 0.5, 0.8):
            lift = np.minimum(np.where((short > 0) & (short < 30), share * short, 0.0), 10.0)
            c = s.clarity(v * 10 ** (ramped(lift, s.sr, 25.0) * lyric / 20))
            res.setdefault(song, {})[f"{name}, lift {share:.0%}"] = c
            print(f"  {name:16s} lift {share:4.0%}   {c['clarity']:+5.2f} +- {c['se']:.2f}", flush=True)
    save_json("quiet_lift.json", res)


def targets() -> None:
    """Second compressor: how often did it reach the evenness it aims for, in every v11 render on disk?"""
    done = reached = capped = 0
    for p in (*(ROOT / "data/v11_ab_sessions").rglob("v11_report.json"), *(ROOT / "data/outputs_v11").rglob("v11_report.json")):
        rep = json.loads(p.read_text(encoding="utf-8"))
        cap = next((s["params"].get("max_gr_db", 99.0) for s in rep["plan"]["lead_stages"] if s["role"] == "output_dyn_leveler"), 99.0)
        for m in (s.get("measured") for s in rep["stage_log"]):
            if isinstance(m, dict) and "out_micro_dyn_db" in m:
                ok = m["out_micro_dyn_db"] <= m["target_micro_dyn_db"] + 0.1
                done, reached, capped = done + 1, reached + ok, capped + (not ok and m["gr_db"] >= 0.88 * cap)
    print(f"{done} renders: the target was reached in {reached}; {capped} stopped within 12 % of the fixed gain-reduction limit")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("render", "report", "why", "quiet", "targets"))
    ap.add_argument("songs", nargs="*", metavar="song", help=", ".join(SONGS))
    ap.add_argument("--only", nargs="*", choices=list(VERSIONS))
    ap.add_argument("--model", default="large-v3", choices=("large-v3", "small"), help="Whisper size for the report")
    a = ap.parse_args()
    if a.what == "targets":
        targets()
    for song in a.songs:
        if a.what == "render":
            render(song, a.only)
        elif a.what == "report":
            report(song, a.model)
        elif a.what != "targets":
            {"why": why, "quiet": quiet}[a.what](song)


if __name__ == "__main__":
    main()
