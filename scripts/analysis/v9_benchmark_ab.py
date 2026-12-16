"""v9.15.0 Fixed-Benchmark -14 LUFS Ear-First A/B Audition & Guardrail Harness.

Compares two v9 render directories (baseline vs candidate) for the same song:
  1. Exports loudness-matched (-14.0 LUFS) 15-second Chorus and Verse/Bridge WAV clips
     side-by-side (`A_baseline_*.wav` vs `B_candidate_*.wav`) for unbiased ear checks.
  2. Prints a compact Do-No-Regress guardrail audit (max fader/automation swing,
     kVI drift, DRR, Soothe2 convergence, early-vs-late chorus gap, Studio One issues).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

from mix_automation.v9 import dsp as v9_dsp


def _pick_section_span(report: dict[str, Any], roles: tuple[str, ...], dur_s: float = 15.0) -> tuple[float, float, str]:
    rows = (report.get("sections") or {}).get("drive") or []
    best = None
    for row in rows:
        rn = str(row.get("mix_role") or "")
        if rn not in roles:
            continue
        t0, t1 = float(row["t0"]), float(row["t1"])
        span = t1 - t0
        if best is None or span > best[0]:
            best = (span, t0, t1, str(row.get("label") or rn))
    if best is None:
        return 30.0, 30.0 + dur_s, "fallback"
    _, t0, t1, lbl = best
    start = t0 + max(0.0, 0.5 * ((t1 - t0) - dur_s))
    return round(start, 2), round(start + dur_s, 2), lbl


def _summarize_dir(d: Path) -> dict[str, Any]:
    rep = json.loads((d / "mix_report.json").read_text(encoding="utf-8"))
    pa = rep.get("perceptual_audit") or {}
    bal = rep.get("balance") or {}
    auto_p = d / "v9_phrase_automation.json"
    all_bp: list[float] = []
    if auto_p.exists():
        aj = json.loads(auto_p.read_text(encoding="utf-8"))
        for pts in (aj.get("role_breakpoints_s_db") or {}).values():
            all_bp.extend(float(v) for _, v in pts)
    soothe_stages = [s for s in rep.get("stages") or [] if s.get("key") == "soothe2"]
    soothe_ok = all(bool((s.get("calibration") or {}).get("converged")) for s in soothe_stages)
    s1 = rep.get("studio_one_export") or {}
    return {
        "version": rep.get("version"),
        "master_wav": Path(rep["outputs"]["master_wav"]),
        "kvi_target": bal.get("target_k_vi_lu"),
        "kvi_audit": pa.get("k_vi_lu"),
        "drr_db": (pa.get("spatial_integration") or {}).get("drr_db"),
        "dist_iqr_db": (pa.get("dynamics_articulation") or {}).get("distance_iqr_1s_db"),
        "lm_um_db": (pa.get("tonal_collision") or {}).get("lowmid_p50_excess_vs_uppermid_db"),
        "fader_min_db": round(min(all_bp), 2) if all_bp else None,
        "fader_max_db": round(max(all_bp), 2) if all_bp else None,
        "fader_span_db": round(max(all_bp) - min(all_bp), 2) if all_bp else None,
        "soothe_all_converged": soothe_ok,
        "s1_issues": len(s1.get("check_issues") or []),
        "report": rep,
    }


def _export_lufs_clip(wav_path: Path, t0: float, t1: float, out_path: Path, target_lufs: float = -14.0) -> None:
    y, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    s0 = max(0, round(t0 * sr))
    s1 = min(len(y), round(t1 * sr))
    seg = y[s0:s1].T
    norm = v9_dsp.normalize_lufs_for_listening(seg, sr, target_lufs=target_lufs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), norm.T, sr, subtype="PCM_24")


def main() -> None:
    ap = argparse.ArgumentParser(description="v9 -14 LUFS A/B benchmark audition & guardrail audit")
    ap.add_argument("--baseline", type=Path, required=True, help="Baseline v9 output directory")
    ap.add_argument("--candidate", type=Path, required=True, help="Candidate v9 output directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Directory for -14 LUFS A/B WAV clips")
    ap.add_argument("--clip-s", type=float, default=15.0, help="Clip duration in seconds")
    args = ap.parse_args()

    s_a = _summarize_dir(args.baseline)
    s_b = _summarize_dir(args.candidate)

    ch_t0, ch_t1, ch_lbl = _pick_section_span(s_b["report"], ("chorus",), dur_s=args.clip_s)
    vs_t0, vs_t1, vs_lbl = _pick_section_span(s_b["report"], ("verse", "prechorus"), dur_s=args.clip_s)

    for tag, t0, t1 in [("chorus", ch_t0, ch_t1), ("verse_bridge", vs_t0, vs_t1)]:
        _export_lufs_clip(s_a["master_wav"], t0, t1, args.out_dir / f"A_{s_a['version']}_{tag}_{int(t0)}s_-14LUFS.wav")
        _export_lufs_clip(s_b["master_wav"], t0, t1, args.out_dir / f"B_{s_b['version']}_{tag}_{int(t0)}s_-14LUFS.wav")

    print("=== v9 BENCHMARK A/B GUARDRAIL SUMMARY ===")
    for name, s in [("A_baseline ", s_a), ("B_candidate", s_b)]:
        print(
            f"  {name} ({s['version']}): kVI={s['kvi_audit']}/{s['kvi_target']} LU | "
            f"DRR={s['drr_db']} dB | DistIQR={s['dist_iqr_db']} dB | LM-UM={s['lm_um_db']} dB | "
            f"Auto=[{s['fader_min_db']}, {s['fader_max_db']}] (span {s['fader_span_db']} dB) | "
            f"SootheOK={s['soothe_all_converged']} | S1_issues={s['s1_issues']}"
        )
    print(f"  Exported -14 LUFS clips to: {args.out_dir}")
    print(f"    - chorus ({ch_lbl}): {ch_t0:.1f}-{ch_t1:.1f}s")
    print(f"    - verse_bridge ({vs_lbl}): {vs_t0:.1f}-{vs_t1:.1f}s")

    # Quick early-vs-late chorus 1.6-7.5 kHz spread check on candidate master
    y_b, sr = sf.read(str(s_b["master_wav"]), dtype="float32", always_2d=True)
    m_b = y_b.mean(axis=1)
    ch_rows = [r for r in (s_b["report"].get("sections") or {}).get("drive") or [] if r.get("mix_role") == "chorus"]
    if len(ch_rows) >= 2:
        vals = []
        for r in ch_rows:
            seg = m_b[int(float(r["t0"]) * sr) : int(float(r["t1"]) * sr)]
            if len(seg) < 4096:
                continue
            f, psd = signal.welch(seg, fs=sr, nperseg=4096)
            body = float(np.sum(psd[(f >= 200) & (f < 1600)])) + 1e-20
            hi = float(np.sum(psd[(f >= 1600) & (f < 7500)])) + 1e-20
            vals.append((str(r["label"]), round(10.0 * np.log10(hi / body), 2)))
        if len(vals) >= 2:
            print("  Candidate Master chorus (1.6-7.5k rel body):", vals)


if __name__ == "__main__":
    main()
