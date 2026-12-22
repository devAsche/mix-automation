"""What does the engine actually load from each song folder? (no render)

Lists the chosen off-vocal, the lead and harmony stems, stems that are the same recording (e.g. a mono and a stereo export
of one part, which would be added twice), and leads that sing at the same time (an old and a new take, or a double).

    intake_audit.py [folder ...]      default: every folder in data/raw
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from common import ROOT

SAME_RECORDING = 0.95  # waveform correlation (best lag within 50 ms) of two exports of one recording
RATE = 8000


def _load(path: Path) -> np.ndarray:
    from mix_automation.io.audio_loader import load_audio

    x, _ = load_audio(path, target_sr=RATE, mono=True)
    return np.asarray(x, dtype=np.float64).reshape(-1)


def _waveform_match(a: np.ndarray, b: np.ndarray) -> float:
    n = min(a.size, b.size)
    size = 2 ** int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.fft.rfft(a[:n], size) * np.conj(np.fft.rfft(b[:n], size)), size)
    lag = RATE // 20
    return float(np.abs(np.concatenate([c[:lag], c[-lag:]])).max() / (np.linalg.norm(a[:n]) * np.linalg.norm(b[:n]) + 1e-12))


def _both_sing(a: np.ndarray, b: np.ndarray) -> float:
    """Share of the shorter part's singing time in which the other one sings too (0 if it sings for under 5 s)."""
    w = RATE // 20
    n = min(a.size, b.size) // w * w
    ea, eb = (np.sqrt((x[:n].reshape(-1, w) ** 2).mean(axis=1)) for x in (a, b))
    sa, sb = ea > 0.1 * np.percentile(ea, 99), eb > 0.1 * np.percentile(eb, 99)
    shorter = min(sa.sum(), sb.sum()) if min(ea.max(), eb.max()) > 3e-3 else 0
    return float(np.sum(sa & sb) / shorter) if shorter >= 5 * RATE // w else 0.0


def audit(folder: Path) -> None:
    from mix_automation.pipeline import discover_song_assets
    from mix_automation.v11.engine import load_song_audio_pair
    from mix_automation.v11_2.harmony import discover_harmony_lanes

    try:
        found = discover_song_assets(folder)
        lead, inst, sr, _ = load_song_audio_pair(folder)
        lanes = discover_harmony_lanes(folder, sr, lead.size, lead)
    except Exception as e:  # noqa: BLE001 - the point is to show which folders do not load
        print(f"\n{folder.name}\n   STOPS: {e}")
        return
    print(f"\n{folder.name}\n   off-vocal {Path(found['inst']).name[:60]} ({inst.shape[1] / sr:.0f} s), {len(found['stems'])} stems, {len(lanes)} harmony lanes")
    sources = [Path(x.source) for x in lanes]
    wav = {p: _load(p) for p in map(Path, found["stems"])}
    names = list(wav)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    twins = [(a, b) for a, b in pairs if _waveform_match(wav[a], wav[b]) > SAME_RECORDING]
    for a, b in twins:
        print(f"   same recording twice: {a.name[-36:]} = {b.name[-36:]}")
    leads = [p for p in names if p not in sources]
    over = [(a, b) for a, b in pairs if a in leads and b in leads and (a, b) not in twins and _both_sing(wav[a], wav[b]) > 0.5]
    for a, b in over[:3]:
        print(f"   two leads sing at the same time: {a.name[-30:]} / {b.name[-30:]}")
    if len(over) > 3:
        print(f"   ... and {len(over) - 3} more lead pairs")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="*", type=Path)
    a = ap.parse_args()
    raw = ROOT / "data" / "raw"
    for f in a.folders or sorted(d for d in raw.iterdir() if d.is_dir() and d.name != "automation_sample"):
        audit(f)


if __name__ == "__main__":
    main()
