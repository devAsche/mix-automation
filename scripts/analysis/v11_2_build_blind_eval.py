"""Build a blind A/B console (X/Y randomised per song) and seal metric predictions before listening.

    .venv\\Scripts\\python.exe scripts\\analysis\\v11_2_build_blind_eval.py \\
        --a-root data/outputs_v11/verify_v11_1 --a-tag legacy_v11_0 \\
        --b-root data/outputs_v11/verify_v11_2_m4 --b-tag v11_2_base \\
        --out data/outputs_v11/verify_v11_2_m4/blind_eval --title "v11.0 vs v11.2-base"

Writes s<i>_X.wav / s<i>_Y.wav, index.html (same console as the 2026-12-19 test), blind_key.json and
predictions_sealed.json (metric values + which side each pre-registered metric favours). Open the
console through a local HTTP server (the page fetches the WAVs).
"""

from __future__ import annotations

import argparse
import json
import secrets
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mix_automation.v11.engine import load_song_audio_pair
from mix_automation.v11_2.perceptual import measure_perceptual
from mix_automation.v11_2.syllables import segment_syllables

SONGS = ("snow mile", "エバ", "demon's shot")
TEMPLATE = ROOT / "data" / "outputs_v11" / "verify_v11_1" / "blind_eval" / "index.html"
# metric -> +1 higher favoured / -1 lower favoured (docs/V11_2_M0_METRICS.md)
FAVOURS = {
    "k_att_hf_db": +1,
    "g_mean": +1,
    "gw_cvar": +1,
    "pl_median_db": +1,
    "a_cvar_db": +1,
    "a_spread_db": -1,
    "c_cvar_db": +1,
    "o_bb_db": -1,
    "o_adapt_mu": -1,
    "x_db": -1,
}


def _metrics(cand_dir: Path, song: str, lead: np.ndarray, inst: np.ndarray, sr: int, syl) -> dict:
    rep = json.loads((cand_dir / "v11_report.json").read_text(encoding="utf-8"))
    g = next(s for s in rep["stage_log"] if s.get("stage") == "gain_staging")["inst_in_gain_db"]
    vb, _ = sf.read(str(cand_dir / f"{song}_v11_vocal_bus.wav"), always_2d=True)
    vb = vb.T
    n = min(vb.shape[1], lead.size, inst.shape[1])
    m = measure_perceptual(vb[:, :n], inst[:, :n] * 10 ** (g / 20.0), sr, raw_vocal=lead[:n], syl_map=syl).to_dict()
    m["k_vi_lu"] = rep["distance"].get("k_vi_lu")
    return {k: m[k] for k in (*FAVOURS, "k_vi_lu", "n_syllables")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-root", type=Path)
    ap.add_argument("--a-tag")
    ap.add_argument("--b-root", type=Path)
    ap.add_argument("--b-tag")
    ap.add_argument(
        "--pair",
        action="append",
        default=[],
        help='per-song pair "song|a_dir|b_dir" (repeatable; replaces the root/tag form)',
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", default="ブラインド聴き比べ")
    args = ap.parse_args()

    out = args.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; refusing to overwrite a blind set")
    out.mkdir(parents=True, exist_ok=True)
    key: dict[str, dict[str, str]] = {}
    sealed: dict[str, dict] = {}
    tracks = []
    if args.pair:
        pairs = [(sp[0], Path(sp[1]), Path(sp[2])) for sp in (x.split("|") for x in args.pair)]
    else:
        pairs = [(song, args.a_root / song / args.a_tag, args.b_root / song / args.b_tag) for song in SONGS]
    for i, (song, a_dir, b_dir) in enumerate(pairs, start=1):
        st = json.loads((ROOT / "data" / "v11_ab_sessions" / song / "session_state.json").read_text(encoding="utf-8"))
        swap = secrets.randbelow(2) == 1
        x_dir, y_dir = (b_dir, a_dir) if swap else (a_dir, b_dir)
        key[song] = {"X": str(x_dir), "Y": str(y_dir)}
        for side, d in (("X", x_dir), ("Y", y_dir)):
            shutil.copyfile(d / f"{song}_v11_listen_-14LUFS.wav", out / f"s{i}_{side}.wav")
        lead_full, inst_full, sr, _ = load_song_audio_pair(Path(st["song_dir"]))
        i0, i1 = round(float(st["slice_start_s"]) * sr), round(float(st["slice_end_s"]) * sr)
        lead, inst = lead_full[i0:i1].astype(np.float64), inst_full[:, i0:i1].astype(np.float64)
        syl = segment_syllables(lead, sr)
        mx, my = _metrics(x_dir, song, lead, inst, sr, syl), _metrics(y_dir, song, lead, inst, sr, syl)
        favoured = {k: ("X" if (mx[k] - my[k]) * sgn > 0 else "Y") for k, sgn in FAVOURS.items()}
        sealed[song] = {"X": mx, "Y": my, "favoured_by_metric": favoured}
        tracks.append(
            {
                "id": f"s{i}",
                "name": song,
                "span": f"{float(st['slice_start_s']):.1f}s - {float(st['slice_end_s']):.1f}s",
                "urlX": f"s{i}_X.wav",
                "urlY": f"s{i}_Y.wav",
            }
        )
        print(f"[{song}] ready")

    html = TEMPLATE.read_text(encoding="utf-8")
    n_songs = len(pairs)
    html = html.replace("v11.0 vs v11.1 ブラインド試聴コンソール（3 曲）", f"{args.title} ブラインド試聴コンソール（{n_songs} 曲）")
    html = html.replace("MIX Automation — 旧版 vs 新版 ブラインド聴き比べ（3 曲）", f"MIX Automation — {args.title} ブラインド聴き比べ（{n_songs} 曲）")
    html = html.replace("3 曲まとめ（このままチャットへ貼り付け可）", "まとめ（このままチャットへ貼り付け可）")
    start = html.index("const TRACKS = ")
    end = html.index(";", start)
    html = html[:start] + "const TRACKS = " + json.dumps(tracks, ensure_ascii=False) + html[end:]
    (out / "index.html").write_text(html, encoding="utf-8")
    (out / "blind_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "predictions_sealed.json").write_text(json.dumps(sealed, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"console: {out / 'index.html'}")


if __name__ == "__main__":
    main()
