"""Blind A/B console for harmony variants of one take (X/Y randomised per pair), predictions sealed first.

    .venv\\Scripts\\python.exe scripts\\analysis\\v11_2_build_harmony_blind.py \\
        --pair "staging|<a render dir>|<b render dir>" --pair "level|<a>|<b>" \\
        --prior "staging=<b render dir>" --out <empty dir> --title "..."

Each render dir is a v11 output with s1_stems/, *_v11_vocal_bus.wav and *_v11_harmony_bus.wav; the
lead / backing come from that render's own stems, so slice renders line up exactly. Sealed per
candidate: harmony level vs the lead, harmony width (mono fold-down loss, L/R correlation), lead
audibility against the backing alone and against backing + harmonies (monaural, so it cannot credit
spatial separation), plus the prior predicted winner of each pair.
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

from mix_automation.v8 import dsp as v8_dsp
from mix_automation.v11_2.harmony import mono_sum_loss_db
from mix_automation.v11_2.perceptual import measure_perceptual
from mix_automation.v11_2.syllables import segment_syllables

TEMPLATE = ROOT / "data" / "outputs_v11" / "verify_v11_1" / "blind_eval" / "index.html"


def _read(p: Path) -> tuple[np.ndarray, int]:
    x, sr = sf.read(str(p), dtype="float64", always_2d=True)
    return x.T, sr


def _lufs(st: np.ndarray, mask: np.ndarray, sr: int) -> float:
    kx = v8_dsp.k_weight(st, sr)
    return float(v8_dsp.lufs_ungated(float(np.sum(np.mean(kx[:, mask] ** 2, axis=1)))))


def _metrics(d: Path) -> dict:
    rep = json.loads((d / "v11_report.json").read_text(encoding="utf-8"))
    song = rep["song_name"]
    g = next(s for s in rep["stage_log"] if s.get("stage") == "gain_staging")["inst_in_gain_db"]
    lead, sr = _read(d / "s1_stems" / "Vocal_Lead_Staged.wav")
    lead = lead[0]
    inst, _ = _read(d / "s1_stems" / "Inst_Raw.wav")
    vb, _ = _read(d / f"{song}_v11_vocal_bus.wav")
    hb, _ = _read(d / f"{song}_v11_harmony_bus.wav")
    n = min(lead.size, inst.shape[1], vb.shape[1], hb.shape[1])
    lead, inst, vb, hb = lead[:n], inst[:, :n] * 10 ** (g / 20), vb[:, :n], hb[:, :n]
    sm = segment_syllables(lead, sr)
    m_b = measure_perceptual(vb, inst, sr, raw_vocal=lead, syl_map=sm, with_adaptation=False)
    m_bh = measure_perceptual(vb, inst + hb, sr, raw_vocal=lead, syl_map=sm, with_adaptation=False)
    rms = np.sqrt(np.convolve(np.mean(hb, axis=0) ** 2, np.ones(sr // 10) / (sr // 10), mode="same"))
    h_act = rms > np.percentile(rms, 99.5) * 10 ** (-30 / 20)
    return {
        "harm_minus_lead_lu": round(_lufs(hb, h_act, sr) - _lufs(vb, h_act, sr), 2),
        "harm_mono_loss_db": round(mono_sum_loss_db(hb[:, h_act]), 3),
        "harm_lr_corr": round(float(np.corrcoef(hb[0, h_act], hb[1, h_act])[0, 1]), 3),
        "lead_a_vs_backing_db": round(m_b.a_median_db, 2),
        "lead_a_vs_backing_harm_db": round(m_bh.a_median_db, 2),
        "lead_c_vs_backing_harm_db": round(m_bh.c_median_db, 2),
        "song": song,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", required=True, help='"label|a_dir|b_dir" (repeatable)')
    ap.add_argument("--prior", action="append", default=[], help='"label=<dir predicted to win>"')
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", default="ハモリ ブラインド聴き比べ")
    args = ap.parse_args()

    out = args.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; refusing to overwrite a blind set")
    out.mkdir(parents=True, exist_ok=True)
    priors = dict(p.split("=", 1) for p in args.prior)
    key: dict[str, dict[str, str]] = {}
    sealed: dict[str, dict] = {}
    tracks = []
    for i, (label, a_dir, b_dir) in enumerate((sp.split("|") for sp in args.pair), start=1):
        a, b = Path(a_dir), Path(b_dir)
        x_dir, y_dir = (b, a) if secrets.randbelow(2) == 1 else (a, b)
        key[label] = {"X": str(x_dir), "Y": str(y_dir)}
        mx, my = _metrics(x_dir), _metrics(y_dir)
        for side, d in (("X", x_dir), ("Y", y_dir)):
            shutil.copyfile(d / f"{mx['song']}_v11_listen_-14LUFS.wav", out / f"s{i}_{side}.wav")
        prior = priors.get(label)
        sealed[label] = {
            "X": mx,
            "Y": my,
            "prior_winner": None if prior is None else ("X" if Path(prior) == x_dir else "Y"),
            "lead_clarity_favours": "X" if mx["lead_a_vs_backing_harm_db"] > my["lead_a_vs_backing_harm_db"] else "Y",
        }
        tracks.append({"id": f"s{i}", "name": f"{mx['song']} — {label}", "span": "", "urlX": f"s{i}_X.wav", "urlY": f"s{i}_Y.wav"})
        print(f"[{label}] ready")

    html = TEMPLATE.read_text(encoding="utf-8")
    n_pairs = len(tracks)
    html = html.replace("v11.0 vs v11.1 ブラインド試聴コンソール（3 曲）", f"{args.title} ブラインド試聴コンソール（{n_pairs} 組）")
    html = html.replace("MIX Automation — 旧版 vs 新版 ブラインド聴き比べ（3 曲）", f"MIX Automation — {args.title}（{n_pairs} 組）")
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
