"""Voice against backing in the M5 render: per kind of section, and syllable by syllable at 1-4 kHz.

    section_balance.py <song> ...      needs compression_depth.py render <song> --only A_base B_M5
"""

from __future__ import annotations

import argparse

import numpy as np
from common import SONGS, WORK, db, k_power, sung_mask


def kind(label: str) -> str | None:
    """Section type of a detector label such as 05_Chorus, 02_Verse_PreChorus or 06_Quiet_Bridge_Verse."""
    if "Quiet" in label:
        return "quiet"
    if "Verse" in label:
        return "verse"
    return "chorus" if "Chorus" in label else None


def sunken(raw: np.ndarray, v: np.ndarray, inst: np.ndarray, sr: int, syllables) -> tuple[float, float]:  # type: ignore[no-untyped-def]
    """(share of syllables below the backing at 1-4 kHz, share of the 15 % most sunken ones that were not sung quietly)."""
    from scipy import signal

    sos = signal.butter(4, [1000, 4000], btype="bandpass", fs=sr, output="sos")
    pv, pb, pr = signal.sosfiltfilt(sos, v) ** 2, signal.sosfiltfilt(sos, inst) ** 2, k_power(raw, sr)
    spans = [(round(s.nucleus_start_s * sr), min(raw.size, round(s.nucleus_end_s * sr))) for s in syllables]
    over = np.array([float(db(pv[i:j].mean()) - db(pb[i:j].mean())) for i, j in spans if j - i > 256])
    sung = np.array([float(db(pr[i:j].mean())) for i, j in spans if j - i > 256])
    worst = over <= np.percentile(over, 15)
    return float(np.mean(over < 0)), float(np.mean(sung[worst] >= np.median(sung)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="+", choices=list(SONGS))
    a = ap.parse_args()
    from mix_automation.dsp.vst3_optimizer import detect_song_sections
    from mix_automation.v11.analyzer import align_signal_lag, shift_aligned
    from mix_automation.v11_2.syllables import segment_syllables

    print(f"{'':20s}\t{'chorus':>9}{'verse':>9}{'quiet':>9}   voice minus backing, dB (verse and quiet: against the chorus)")
    lines = []
    for song in a.songs:
        root = WORK / "compression" / song
        z, m5 = np.load(root / "A_base.npz"), np.load(root / "B_M5.npz")
        sr, raw, inst, v = int(z["sr"]), z["lead_chain_input"].astype(np.float64), z["inst_final"].astype(np.float64), m5["vocal_bus"].astype(np.float64)
        n = min(raw.size, inst.shape[1], v.shape[1])
        syl = segment_syllables(raw[:n], sr)
        act = sung_mask(syl, n, sr)
        pv, pb = k_power(v[:, :n], sr), k_power(inst[:, :n], sr)
        acc: dict[str, list[float]] = {}
        for t0, t1, label in detect_song_sections(raw[:n].astype(np.float32), inst[:, :n].mean(axis=0).astype(np.float32), sr)[0]:
            i, j = round(t0 * sr), min(n, round(t1 * sr))
            sung = act[i:j]
            if (k := kind(label)) and sung.sum() > 2 * sr:
                s = acc.setdefault(k, [0.0, 0.0])
                s[0] += pv[i:j][sung].sum()
                s[1] += pb[i:j][sung].sum()
        vi = {k: float(db(x) - db(y)) for k, (x, y) in acc.items()}
        c = vi.get("chorus", float("nan"))
        print(f"{song:20s}\t{c:+9.1f}" + "".join(f"{vi[k] - c:+9.1f}" if k in vi else f"{'-':>9}" for k in ("verse", "quiet")))
        lag = int(align_signal_lag(raw[:n], m5["lead_dry"].astype(np.float64)[:n], sr))
        under, loud = sunken(raw[:n], shift_aligned(v[:, :n].mean(axis=0), lag), inst[:, :n].mean(axis=0), sr, syl.syllables)
        lines.append(f"{song:20s}\t{under:9.0%} of the syllables; of the 15 % most sunken ones {loud:.0%} were sung at or above the usual level")
    print("\nsyllables below the backing at 1-4 kHz")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
