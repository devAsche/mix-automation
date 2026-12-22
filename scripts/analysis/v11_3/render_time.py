"""Where does the waiting time go? One judged 36 s slice, rendered cold and then twice more in the same process.

Also checks how exactly a used Persistent Q / PhoenixVerb instance repeats a freshly loaded one. Real VST3; run alone.

    render_time.py [song]
"""

from __future__ import annotations

import sys
import time
from collections import defaultdict

import numpy as np
from common import SONGS, judged_intent, ledger, warm_pool

SR = 44100


def _null_db(a: np.ndarray, b: np.ndarray, skip: int = 0) -> float:
    a, b = a[..., skip:].astype(np.float64), b[..., skip:].astype(np.float64)
    return float(20 * np.log10(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(a**2)) + 1e-12))


def slices(song: str) -> None:
    from mix_automation.v8 import chain as v8_chain
    from mix_automation.v9.plugin_slots import PresetCollector
    from mix_automation.v11 import dsp_core
    from mix_automation.v11.analyzer import diagnose_song
    from mix_automation.v11.engine import load_song_audio_pair
    from mix_automation.v11.models import V11FeatureFlags
    from mix_automation.v11.planner import build_chain_plan
    from mix_automation.v11_2.perceptual import measure_perceptual
    from mix_automation.v11_2.syllables import segment_syllables

    spent: dict[str, float] = defaultdict(float)
    load, run = v8_chain.load_stage_plugin, v8_chain.run_plugin

    def timed(kind: str, fn):  # type: ignore[no-untyped-def]
        def inner(*a, **k):  # type: ignore[no-untyped-def]
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                spent[kind] += time.perf_counter() - t

        return inner

    v8_chain.load_stage_plugin, v8_chain.run_plugin = timed("loading plugins", load), timed("plugins processing", run)
    t = time.perf_counter()
    lead, inst, sr, _ = load_song_audio_pair(SONGS[song])
    diag = diagnose_song(lead, inst, sr, song_name=song)
    print(f"reading and diagnosing the song: {time.perf_counter() - t:.0f} s")
    t0, t1 = next(r["slice_s"] for r in ledger() if r["song"] == song)
    lead, inst = lead[round(t0 * sr): round(t1 * sr)], inst[:, round(t0 * sr): round(t1 * sr)]
    plan = build_chain_plan(diag, judged_intent(song)[0], feature_flags=V11FeatureFlags.v11_2_m5(), ride_strength=1.0)
    pool, first = warm_pool(), None
    for name in ("cold", "2nd", "3rd"):
        spent.clear()
        t = time.perf_counter()
        r = dsp_core.execute_v11_chain(lead, inst, sr, diag, plan, pool=pool, collector=PresetCollector())
        total = time.perf_counter() - t
        rest = total - sum(spent.values())
        same = "" if first is None else f"   difference to the cold render {_null_db(first, r['master']):.0f} dB"
        first = r["master"] if first is None else first
        print(f"{name:5s} {total:5.0f} s = " + " + ".join(f"{k} {v:.0f}" for k, v in spent.items()) + f" + everything else {rest:.0f}{same}", flush=True)
    v8_chain.load_stage_plugin, v8_chain.run_plugin = load, run
    t = time.perf_counter()
    measure_perceptual(r["vocal_bus"], r["inst_final"], sr, raw_vocal=lead, syl_map=segment_syllables(lead, sr))
    print(f"the nine perceptual metrics of the same slice, in Python as they are: {time.perf_counter() - t:.1f} s")


def reuse() -> None:
    from mix_automation.config.plugin_registry import get_plugin_map
    from mix_automation.dsp.vst3_adapter import configure_early_room_phoenix
    from mix_automation.v8 import chain as v8_chain
    from mix_automation.v11 import dsp_core

    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(0, 0.02, SR * 12)).astype(np.float32)
    x -= np.convolve(x, np.ones(2001) / 2001, mode="same").astype(np.float32)
    spec = get_plugin_map()

    def fresh(key: str):  # type: ignore[no-untyped-def]
        return v8_chain.load_stage_plugin(spec[key])[0]

    eq_a = {"hpf_hz": 102.7, "bands": [{"freq_hz": 3009.0, "gain_db": -1.7, "q": 4.8}], "hpf_slope": 18.0}
    eq_b = {"hpf_hz": None, "bands": [{"freq_hz": 190.0, "gain_db": 0.7, "q": 1.1}, {"freq_hz": 2600.0, "gain_db": 0.7, "q": 1.0}]}
    t = time.perf_counter()
    p = fresh("persistent_q")
    dsp_core._configure_persistent_q_bands(p, **eq_b)
    slow = time.perf_counter() - t
    want, state = v8_chain.run_plugin(p, x, SR), p.raw_state
    used = fresh("persistent_q")
    dsp_core._configure_persistent_q_bands(used, **eq_a)
    v8_chain.run_plugin(used, x, SR)
    t = time.perf_counter()
    used.raw_state = state
    used(np.zeros((2, SR), dtype=np.float32), SR, reset=True)  # let the parameter smoothing settle
    fast = time.perf_counter() - t
    got = v8_chain.run_plugin(used, x, SR)
    print(f"Persistent Q: load and set {slow:.1f} s, hand over the state {fast:.2f} s; difference {_null_db(want, got):.0f} dB, after the first second {_null_db(want, got, SR):.0f} dB")
    st = np.stack([x, x])

    def room(plug, t60: float) -> np.ndarray:  # type: ignore[no-untyped-def]
        configure_early_room_phoenix(plug, size_m=8.0, rvb_time=t60, predelay_ms=9.0, damp_fc=3100.0)
        return v8_chain.run_plugin(plug, st, SR)

    q = fresh("phoenix_verb")
    factory = q.raw_state
    room(q, 0.33)
    q.raw_state = factory
    a, b, c = room(fresh("phoenix_verb"), 0.45), room(fresh("phoenix_verb"), 0.45), room(q, 0.45)
    print(f"PhoenixVerb: two fresh instances differ by {_null_db(a, b):.0f} dB, a reset one from a fresh one by {_null_db(a, c):.0f} dB")


if __name__ == "__main__":
    slices(sys.argv[1] if len(sys.argv) > 1 else "snow mile")
    reuse()
