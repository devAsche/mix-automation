"""Does the syllable ride move the same way in an excerpt as in the whole song? M5 against the local ride of opus_v11_3.

For the judged excerpt and for a 36 s window every 11 s: share of the sung time in which the two gain curves are more than
1.5 dB apart. "inside" leaves out one bar at each cut, where a phrase cut in two has lost its neighbours. Also: how far the
gain a syllable really receives is from the gain planned for it. No plugins, no renders.

    ride_drift.py [song ...]
"""

from __future__ import annotations

import argparse

import numpy as np
from common import ROOT, sung_mask

HOLD_OUT = ("心做し", "ラブ&デストロイ")  # see README.md
JUDGED_S = {"snow mile": (184.0, 220.0), "エバ": (176.0, 212.0), "demon's shot": (75.0, 111.25)}
LEN_S, STEP_S, MIN_SYLLABLES = 36.0, 11.0, 40


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="*")
    a = ap.parse_args()
    from mix_automation.v8.engine import estimate_tempo_bpm
    from mix_automation.v11_2.intake import resolve_song_intake
    from mix_automation.v11_2.ride import (
        plan_local_syllable_ride,
        plan_syllable_ride,
        ride_curve_db,
    )
    from mix_automation.v11_2.syllables import segment_syllables, segment_syllables_local

    folders = sorted(p for p in (ROOT / "data/raw").iterdir() if p.is_dir())
    songs = a.songs or [p.name for p in folders if p.name not in (*HOLD_OUT, "automation_sample")]
    every: dict[str, list[float]] = {"M5": [], "local": [], "local inside": []}
    print(f"{'song':16s} {'excerpt':>14s} {'M5':>7s} {'local':>7s} {'inside':>7s}   syllables that get another gain than planned (> 0.5 dB)")
    for name in songs:
        b = resolve_song_intake(ROOT / "data/raw" / name, with_harmony=False)
        x, sr = b.lead_mono.astype(np.float64), b.sr
        tempo = float(estimate_tempo_bpm(b.inst_stereo, sr)[0])
        plans = {
            "M5": lambda y, r=sr: plan_syllable_ride(y, r, 1.0),
            "local": lambda y, r=sr, t=tempo: plan_local_syllable_ride(y, r, 1.0, t),
        }
        whole = {k: ride_curve_db(f(x), x.size, sr) for k, f in plans.items()}
        onsets = np.array([s.onset_s for s in segment_syllables_local(x, sr).syllables])
        starts = [s for s in np.arange(0.37, max(1.0, x.size / sr - LEN_S), STEP_S) if np.sum((onsets >= s) & (onsets < s + LEN_S)) >= MIN_SYLLABLES]
        windows = [(True, *JUDGED_S[name])] if name in JUDGED_S else []
        windows += [(False, s, s + LEN_S) for s in starts]
        rows: dict[str, list[float]] = {k: [] for k in every}
        for judged, t0, t1 in windows:
            i, j = round(t0 * sr), round(t1 * sr)
            cut = x[i:j]
            sung = sung_mask(segment_syllables_local(cut, sr), cut.size, sr)
            inside = sung.copy()
            bar = round(4.0 * 60.0 / tempo * sr)
            inside[:bar] = inside[-bar:] = False
            apart = {k: np.abs(whole[k][i:j] - ride_curve_db(f(cut), cut.size, sr)) > 1.5 for k, f in plans.items()}
            got = {"M5": np.mean(apart["M5"][sung]), "local": np.mean(apart["local"][sung]), "local inside": np.mean(apart["local"][inside])}
            if judged:
                wrong = []
                for k, f in plans.items():
                    p = f(cut)
                    syl = p.syllables or segment_syllables(cut, sr).syllables  # M5 keeps none in its plan
                    curve = ride_curve_db(p, cut.size, sr)
                    real = np.array([curve[round(s.nucleus_start_s * sr) : round(s.nucleus_end_s * sr) + 1].mean() for s in syl])
                    wrong.append(f"{k} {np.mean(np.abs(real - p.syllable_gains_db) > 0.5):.0%}")
                print(f"{name:16s} {'judged':>14s} {got['M5']:7.1%} {got['local']:7.1%} {got['local inside']:7.1%}   {', '.join(wrong)}")
            else:
                for k, v in got.items():
                    rows[k].append(float(v))
                    every[k].append(float(v))
        if starts:
            print(f"{name:16s} {f'{len(starts)} windows':>14s} " + " ".join(f"{np.median(rows[k]):7.1%}" for k in every) + "   (median)", flush=True)
    n = len(every["local"])
    if n:
        print(f"{n} windows with at most 2 %: " + ", ".join(f"{k} {np.mean(np.array(v) < 0.02):.0%}" for k, v in every.items()))


if __name__ == "__main__":
    main()
