"""M0 gate: do the v11.2 percept metrics explain the user's past blind judgments?

Scores every judged pair (data/v11_ab_sessions/<song>/round_NN, plus the 2026-12-19 v11.0 vs
v11.1 blind test in data/outputs_v11/verify_v11_1) with the v11.2 metrics and the legacy v11
distance cues, then counts how often the pre-registered "better" direction of each metric picks
the user's winner. Directions are fixed in PREREGISTERED before any data is read.

    .venv\\Scripts\\python.exe scripts\\analysis\\v11_2_blind_consistency.py [--songs "snow mile"] [--out <json>]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mix_automation.v11.engine import load_song_audio_pair
from mix_automation.v11_2.perceptual import measure_perceptual
from mix_automation.v11_2.syllables import segment_syllables

SESSIONS = ROOT / "data" / "v11_ab_sessions"
VERIFY = ROOT / "data" / "outputs_v11" / "verify_v11_1"
# User verdicts of the 2026-12-19 blind test (docs/HANDOVER_T3_CODE_V11.md section 4).
# The "new" audio actually played was new_v11_1_tuned (bit-identical to blind_eval/s*_*.wav).
BLIND_WINNER = {"snow mile": "legacy_v11_0", "エバ": "legacy_v11_0", "demon's shot": "new_v11_1_tuned"}
BLIND_PAIR = ("legacy_v11_0", "new_v11_1_tuned")

# metric -> +1 if higher should win, -1 if lower should win. Fixed before looking at results.
PREREGISTERED: dict[str, int] = {
    "a_cvar_db": +1,
    "a_spread_db": -1,
    "a_frac_below0": -1,
    "core_cvar_db": +1,
    "core_frac_below0": -1,
    "c_cvar_db": +1,
    "o_bb_db": -1,
    "o_hf_db": -1,
    "o_adapt_mu": -1,
    "h_db": -1,
    "x_db": -1,
    "s_db": -1,
    "n_db": -1,
    "t_delta_erb": -1,
    # exploratory, added AFTER inspecting the 2026-12-19 blind pair spectra (not pre-registered):
    "g_mean": +1,
    "g_cvar": +1,
    "gw_mean": +1,
    "gw_cvar": +1,
    "pl_median_db": +1,
    "pl_cvar_db": +1,
    # registered after the M4 / M4.1 blind tests (docs/V11_2_M4_BASE.md 5.6):
    "k_att_hf_db": +1,
    # legacy v11 cues (direction as used by v11's own composite score)
    "legacy_composite_distance_score": -1,
    "legacy_hf_forward_db": -1,
    "legacy_chain_onset_gain_bb_db": -1,
}


def _inst_gain_db(report: dict) -> float:
    for st in report.get("stage_log", []):
        if st.get("stage") == "gain_staging":
            return float(st["inst_in_gain_db"])
    raise KeyError("gain_staging not found in report")


def _score_candidate(cand_dir: Path, lead: np.ndarray, inst: np.ndarray, sr: int, syl_map) -> dict:
    report = json.loads((cand_dir / "v11_report.json").read_text(encoding="utf-8"))
    wav = next(cand_dir.glob("*_v11_vocal_bus.wav"))
    vb, sr_v = sf.read(str(wav), always_2d=True)
    assert sr_v == sr, (sr_v, sr)
    vb = vb.T
    n = min(vb.shape[1], lead.size, inst.shape[1])
    backing = inst[:, :n] * 10.0 ** (_inst_gain_db(report) / 20.0)
    m = measure_perceptual(vb[:, :n], backing, sr, raw_vocal=lead[:n], syl_map=syl_map).to_dict()
    dist = report.get("distance", {})
    for k in ("composite_distance_score", "hf_forward_db", "chain_onset_gain_bb_db", "mid_margin_db", "k_vi_lu"):
        if k in dist:
            m[f"legacy_{k}"] = float(dist[k])
    return m


def _pairs_for_song(song: str) -> list[dict]:
    pairs: list[dict] = []
    state_path = SESSIONS / song / "session_state.json"
    if state_path.exists():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        for h in st["history"]:
            rd = SESSIONS / song / f"round_{int(h['round_idx']):02d}"
            win = {"A": "cand_X", "B": "cand_Y"}.get(h["winner"])
            pairs.append({"song": song, "id": f"R{int(h['round_idx'])}", "a": rd / "cand_X", "b": rd / "cand_Y", "winner": win})
    if (VERIFY / song).exists():
        pairs.append(
            {
                "song": song,
                "id": "blind_v11.0_vs_v11.1",
                "a": VERIFY / song / BLIND_PAIR[0],
                "b": VERIFY / song / BLIND_PAIR[1],
                "winner": BLIND_WINNER.get(song),
            }
        )
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--songs", nargs="*", default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "outputs_v11" / "m0_consistency" / "m0_consistency.json")
    args = ap.parse_args()

    songs = args.songs or sorted(p.name for p in SESSIONS.iterdir() if p.is_dir())
    rows: list[dict] = []
    for song in songs:
        st = json.loads((SESSIONS / song / "session_state.json").read_text(encoding="utf-8"))
        t0 = time.perf_counter()
        lead_full, inst_full, sr, _ = load_song_audio_pair(Path(st["song_dir"]))
        i0, i1 = round(float(st["slice_start_s"]) * sr), round(float(st["slice_end_s"]) * sr)
        lead, inst = lead_full[i0:i1].astype(np.float64), inst_full[:, i0:i1].astype(np.float64)
        syl_map = segment_syllables(lead, sr)
        print(f"[{song}] slice {st['slice_start_s']}-{st['slice_end_s']}s, {len(syl_map.syllables)} syllables, load {time.perf_counter() - t0:.1f}s")
        for pr in _pairs_for_song(song):
            t1 = time.perf_counter()
            ma = _score_candidate(pr["a"], lead, inst, sr, syl_map)
            mb = _score_candidate(pr["b"], lead, inst, sr, syl_map)
            win_name = pr["winner"]
            winner = None
            if win_name is not None:
                winner = "a" if pr["a"].name == win_name else ("b" if pr["b"].name == win_name else None)
            rows.append({"song": song, "id": pr["id"], "a": str(pr["a"]), "b": str(pr["b"]), "winner": winner, "m_a": ma, "m_b": mb})
            print(f"  {pr['id']:<22} winner={winner or 'tie'}  lag={ma['lag_samples']}/{mb['lag_samples']}  ({time.perf_counter() - t1:.1f}s)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    decided = [r for r in rows if r["winner"] in ("a", "b")]
    print(f"\n{len(decided)} decided pairs ({len(rows) - len(decided)} ties excluded)")
    print(f"{'metric':<34}{'dir':>4}{'agree':>7}{'n':>4}   per pair (winner - loser)")
    for metric, sign in PREREGISTERED.items():
        agree = 0
        n = 0
        deltas: list[str] = []
        for r in decided:
            w, lo = (r["m_a"], r["m_b"]) if r["winner"] == "a" else (r["m_b"], r["m_a"])
            dw, dl = w.get(metric), lo.get(metric)
            if dw is None or dl is None or not (math.isfinite(dw) and math.isfinite(dl)):
                deltas.append("  nan")
                continue
            d = dw - dl
            deltas.append(f"{d:+5.2f}")
            if abs(d) < 1e-9:
                continue
            n += 1
            agree += int(np.sign(d) == sign)
        print(f"{metric:<34}{sign:>+4d}{agree:>7d}{n:>4d}   {' '.join(deltas)}")
    print("pairs: " + " | ".join(f"{r['song'][:6]}:{r['id']}" for r in decided))


if __name__ == "__main__":
    main()
