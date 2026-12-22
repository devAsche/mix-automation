"""Is the full-length M5 the version that was judged? Compares the judged 36 s renders with the same seconds of the full render.

The word ride splits the take into phrases with a threshold learned from the audio it is given, and the chain calibrates itself
on that audio too, so a slice and a full song do not get the same settings.

    slice_vs_full.py [song ...]      needs compression_depth.py render <song> --only A_base B_M5
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import soundfile as sf
from common import (
    ROOT,
    WORK,
    db,
    inst_gain_db,
    k_power,
    ledger,
    sung_mask,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="*", default=["snow mile", "エバ"])
    a = ap.parse_args()
    from mix_automation.v11.analyzer import align_signal_lag, shift_aligned
    from mix_automation.v11_2.ride import plan_syllable_ride, ride_curve_db
    from mix_automation.v11_2.syllables import segment_syllables

    for song in a.songs:
        row = next(r for r in ledger() if r["song"] == song and r["id"].endswith("M5"))
        z = np.load(WORK / "compression" / song / "A_base.npz")
        sr, raw, inst = int(z["sr"]), z["lead_chain_input"].astype(np.float64), z["inst_final"].astype(np.float64)
        i, j = (round(t * sr) for t in row["slice_s"])
        cut = raw[i:j]
        syl = segment_syllables(cut, sr)
        full, part = plan_syllable_ride(raw, sr, 1.0), plan_syllable_ride(cut, sr, 1.0)
        sung = sung_mask(syl, cut.size, sr)
        d = (ride_curve_db(full, raw.size, sr)[i:j] - ride_curve_db(part, cut.size, sr))[sung]
        print(f"\n{song}: word ride, phrases found in the judged {row['slice_s'][1] - row['slice_s'][0]:.0f} s alone {part.stats['n_phrases']}, in the whole song {full.stats['n_phrases']}")
        print(f"  gain in the judged window, whole song against slice: sd {d.std():.1f} dB, more than 3 dB apart for {np.mean(np.abs(d - d.mean()) > 3):.0%} of the sung time")

        level: dict[tuple[str, str], np.ndarray] = {}
        for name, side, version in (("base", "a", "A_base"), ("M5", "b", "B_M5")):
            folder = ROOT / row[side]
            rep = json.loads((folder / "v11_report.json").read_text(encoding="utf-8"))
            judged = sf.read(next(folder.glob("*_v11_vocal_bus.wav")), always_2d=True)[0].T
            back = sf.read(folder / "s1_stems/Inst_Raw.wav", always_2d=True)[0].T * 10 ** (inst_gain_db(rep) / 20)
            n = min(judged.shape[1], back.shape[1], cut.size)
            whole = np.load(WORK / "compression" / song / f"{version}.npz")["vocal_bus"].astype(np.float64)[:, i:i + n]
            lag = int(align_signal_lag(whole.mean(axis=0), judged[:, :n].mean(axis=0), sr))
            judged = np.stack([shift_aligned(c, lag) for c in judged[:, :n]])
            vi = []
            for kind, v, b in (("judged", judged, back[:, :n]), ("whole", whole, inst[:, i:i + n])):
                p = k_power(v, sr)
                vi.append(float(db(p[sung[:n]].mean()) - db(k_power(b, sr)[sung[:n]].mean())))
                spans = [(round(s.nucleus_start_s * sr), round(s.nucleus_end_s * sr)) for s in syl.syllables]
                level[name, kind] = np.array([float(db(p[x:y].mean())) for x, y in spans if y - x > 256 and y < n])
            print(f"  {name:5s} voice minus backing in that window: judged {vi[0]:+.1f}, whole song {vi[1]:+.1f} dB")

        def spread(x: tuple[str, str], y: tuple[str, str], lv: dict = level) -> str:
            return f"{np.std(lv[x] - lv[y]):.2f} dB"

        print(f"  syllable levels after the compressors, sd of the difference: M5 against base as judged {spread(('M5', 'judged'), ('base', 'judged'))}; "
              f"M5 of the whole song against the judged M5 {spread(('M5', 'whole'), ('M5', 'judged'))}")


if __name__ == "__main__":
    main()
