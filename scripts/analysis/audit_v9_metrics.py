r"""Read-only perceptual, physical, Audiobox Aesthetics & Fx-Encoder++ audit for v9 renders.

Scans rendered v9 output directories (zero modification to DSP or existing files), computes
upward-masking MUR, Glimpse Ratio, tonal balance percentiles, harmonic collision, band-wise
crest/LRA/articulation, IACC, DRR/C50, plus optional Meta Audiobox Aesthetics and Sony
Fx-Encoder++ similarity against the 44-song pro vocal manifold and Eva v9.8.0 anchor.

Usage:
    .venv\Scripts\python.exe scripts\analysis\audit_v9_metrics.py --pretrained
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mix_automation.v9 import fx_encoder_bridge as fx_bridge  # noqa: E402
from mix_automation.v9.perceptual_metrics import evaluate_mix_perceptual_suite  # noqa: E402

DEFAULT_SCAN_ROOTS: tuple[str, ...] = (
    "data/outputs_v9_12_2_check",
    "data/outputs_v9_12_1_check",
    "data/outputs_v9_12_check",
    "data/outputs_v9_11_check",
    "data/outputs_v9_10_check",
    "data/outputs_claude_katsuai",
    "data/outputs",
)


def _read_mono(path: Path) -> tuple[np.ndarray, int]:
    a, sr = sf.read(str(path), dtype="float32")
    if a.ndim == 2:
        a = a.mean(axis=1)
    return a.astype(np.float32), int(sr)


def _read_stereo(path: Path) -> tuple[np.ndarray, int]:
    a, sr = sf.read(str(path), dtype="float32", always_2d=True)
    a = a.T
    if a.shape[0] == 1:
        a = np.vstack([a, a])
    return a.astype(np.float32), int(sr)


def _discover_v9_reports(roots: list[Path], limit: int) -> list[Path]:
    found: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for rp in root.rglob("mix_report.json"):
            try:
                head = rp.read_text(encoding="utf-8")[:400]
            except OSError:
                continue
            if '"engine": "v9"' in head:
                found.append(rp)
    unique = sorted(set(found), key=lambda p: p.stat().st_mtime, reverse=True)
    return unique[:limit]


def _resolve_audio_path(rep: dict[str, Any], d: Path, key: str, glob_pat: str) -> Path | None:
    p_str = (rep.get("outputs") or {}).get(key)
    if p_str and Path(p_str).exists():
        return Path(p_str)
    cands = list(d.glob(glob_pat))
    return cands[0] if cands else None


def _audit_one_dir(rep_path: Path, *, run_audiobox: bool) -> dict[str, Any] | None:
    d = rep_path.parent
    stems = d / "stems"
    lead_p = stems / "lead_dry.wav"
    inst_p = stems / "inst_unmasked.wav"
    if not (lead_p.exists() and inst_p.exists()):
        return None

    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    lead, sr_l = _read_mono(lead_p)
    inst, sr_i = _read_stereo(inst_p)
    if sr_l != sr_i:
        return None

    wets: dict[str, np.ndarray] = {}
    for k in ("doubler", "room", "plate", "delay"):
        wp = stems / f"wet_{k}.wav"
        if wp.exists():
            wets[k], _ = _read_stereo(wp)

    harm_p = stems / "harmonies_dry_sum.wav"
    harm = _read_stereo(harm_p)[0] if harm_p.exists() else None

    master_p = _resolve_audio_path(rep, d, "master_wav", "*_Master.wav")
    vbus_p = _resolve_audio_path(rep, d, "vocal_bus_wav", "*_VocalBus.wav")

    suite = evaluate_mix_perceptual_suite(
        lead,
        inst,
        sr_l,
        wet_stems=wets,
        harmony_stereo=harm,
        master_wav=master_p,
        run_pretrained=run_audiobox,
    )
    sp = rep.get("space_plan") or {}
    rel_dir = str(d.relative_to(ROOT)) if d.is_relative_to(ROOT) else str(d)
    return {
        "dir": rel_dir,
        "song": str(rep.get("song", d.name)),
        "version": str(rep.get("version", "?")),
        "archetype": str(sp.get("archetype", "?")),
        "density_01": sp.get("density_01"),
        "master_lufs": (rep.get("metrics") or {}).get("master_lufs"),
        "master_wav": str(master_p) if master_p else None,
        "vocal_bus_wav": str(vbus_p) if vbus_p else None,
        "metrics": suite,
    }


def _attach_fx_encoder_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Run one batched `.venv_fxenc` GPU pass for renders + pro vocal stems + pro 2mix refs."""
    if not fx_bridge.fxenc_available():
        return {"available": False, "reason": "missing .venv_fxenc or fxenc_worker.py"}

    reqs: list[dict[str, Any]] = []
    pro_stems = fx_bridge.discover_pro_vocal_stems()
    pro_voc_keys: dict[str, str] = {}
    for p in pro_stems:
        lbl = f"{p.parent.name}/{p.stem}"
        k = f"pro_voc::{lbl}"
        pro_voc_keys[k] = lbl
        reqs.append({"key": k, "path": p})

    pro_masters = fx_bridge.discover_pro_master_refs()
    pro_mst_keys: dict[str, str] = {}
    for p in pro_masters:
        lbl = f"{p.parent.name}/{p.stem}"
        k = f"pro_mst::{lbl}"
        pro_mst_keys[k] = lbl
        reqs.append({"key": k, "path": p})

    eva_vb_key: str | None = None
    eva_ms_key: str | None = None
    for i, r in enumerate(rows):
        vb = r.get("vocal_bus_wav")
        ms = r.get("master_wav")
        if vb and Path(vb).exists():
            vk = f"row_vb::{i}"
            reqs.append({"key": vk, "path": Path(vb)})
            if r["song"] == "エバ" and r["version"] == "v9.8.0" and eva_vb_key is None:
                eva_vb_key = vk
        if ms and Path(ms).exists():
            mk = f"row_ms::{i}"
            reqs.append({"key": mk, "path": Path(ms)})
            if r["song"] == "エバ" and r["version"] == "v9.8.0" and eva_ms_key is None:
                eva_ms_key = mk

    eva_def_vb = ROOT / "data/outputs/エバ_v9_8_0_ryo_default/エバ_v9_8_0_VocalBus.wav"
    if eva_vb_key is None and eva_def_vb.exists():
        eva_vb_key = "anchor_eva_vb"
        reqs.append({"key": eva_vb_key, "path": eva_def_vb})
    eva_def_ms = ROOT / "data/outputs/エバ_v9_8_0_ryo_default/エバ_v9_8_0_Master.wav"
    if eva_ms_key is None and eva_def_ms.exists():
        eva_ms_key = "anchor_eva_ms"
        reqs.append({"key": eva_ms_key, "path": eva_def_ms})

    if not pro_stems and fx_bridge.DEFAULT_PRO_STEMS_DIR.exists():
        sample_files = [
            p.relative_to(fx_bridge.DEFAULT_PRO_STEMS_DIR).as_posix()
            for p in sorted(fx_bridge.DEFAULT_PRO_STEMS_DIR.rglob("*"))
            if p.is_file()
        ][:5]
        if sample_files:
            print(f"  [info] roformer_stems sample files: {sample_files}", flush=True)
    print(
        f"Running Fx-Encoder++ batch ({len(reqs)} items: "
        f"{len(pro_stems)} pro vocals, {len(pro_masters)} pro 2mixes)...",
        flush=True,
    )
    embs, meta = fx_bridge.extract_fx_embeddings_batch(reqs)
    if not meta.get("available"):
        return meta

    pro_voc_embs = {lbl: embs[k] for k, lbl in pro_voc_keys.items() if k in embs}
    pro_mst_embs = {lbl: embs[k] for k, lbl in pro_mst_keys.items() if k in embs}
    eva_vb = embs.get(eva_vb_key) if eva_vb_key else None
    eva_ms = embs.get(eva_ms_key) if eva_ms_key else None

    for i, r in enumerate(rows):
        vk = f"row_vb::{i}"
        mk = f"row_ms::{i}"
        fx_info: dict[str, Any] = {"available": False}
        if vk in embs or mk in embs:
            fx_info["available"] = True
            if vk in embs:
                fx_info["vocal_bus"] = fx_bridge.score_embedding_against_manifold(
                    embs[vk], pro_voc_embs, anchor_emb=eva_vb
                )
            if mk in embs:
                fx_info["master"] = fx_bridge.score_embedding_against_manifold(
                    embs[mk], pro_mst_embs, anchor_emb=eva_ms
                )
        r["metrics"]["fx_encoder_pp"] = fx_info
    return {
        **meta,
        "pro_stems_used": len(pro_voc_embs),
        "pro_masters_used": len(pro_mst_embs),
        "has_eva_anchor": eva_vb is not None,
    }


def _fmt4(v: Any) -> str:
    return f"{v:.4f}" if isinstance(v, (int, float)) else "-"


def _render_markdown_table(
    rows: list[dict[str, Any]],
    *,
    run_audiobox: bool,
    fx_meta: dict[str, Any] | None,
) -> str:
    lines = [
        "# v9 Perceptual & Physical Mix-Blend Audit",
        "",
        "| Song | Ver | Arch | kVI | MUR(int) | Glmp3 | GlmpHi | LM-UM(p50) | Coll | "
        "ArtSlope | DistIQR | EnvCorr | DRR | C50 | IACC_gap(M) | Dir |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        m = r["metrics"]
        mg = m["masking_glimpse"]
        tc = m["tonal_collision"]
        dy = m["dynamics_articulation"]
        sp = m["spatial_integration"]
        lines.append(
            f"| {r['song']} | {r['version']} | {r['archetype']} | "
            f"{m['k_vi_lu']:+.2f} | {mg['mur_intelligibility']:.3f} | "
            f"{mg['glimpse_ratio_3db_full']:.3f} | {mg['glimpse_ratio_3db_hi']:.3f} | "
            f"{tc['lowmid_p50_excess_vs_uppermid_db']:+.1f} | "
            f"{tc['harmonic_collision_index']:.3f} | "
            f"{dy['articulation_onset_slope_db']:.2f} | "
            f"{dy['distance_iqr_1s_db']:.2f} | "
            f"{dy['envelope_corr_500ms']:+.2f} | "
            f"{sp['drr_db']:.1f} | {sp['early_to_late_c50_db']:.1f} | "
            f"{sp['iacc_gap_mid']:+.3f} | `{r['dir']}` |"
        )

    if run_audiobox:
        ab_ok = [
            r for r in rows if (r["metrics"].get("audiobox_aesthetics") or {}).get("available")
        ]
        lines.extend(["", "## Pretrained: Meta Audiobox Aesthetics (-14 LUFS Matched)", ""])
        if ab_ok:
            lines.extend(
                [
                    "| Song | Ver | PQ | PC | CE | CU | Dir |",
                    "|---|---|---:|---:|---:|---:|---|",
                ]
            )
            for r in ab_ok:
                ab = r["metrics"]["audiobox_aesthetics"]
                lines.append(
                    f"| {r['song']} | {r['version']} | {ab.get('PQ', 0):.3f} | "
                    f"{ab.get('PC', 0):.3f} | {ab.get('CE', 0):.3f} | {ab.get('CU', 0):.3f} | "
                    f"`{r['dir']}` |"
                )
        else:
            reasons = sorted(
                {
                    str((r["metrics"].get("audiobox_aesthetics") or {}).get("reason", "unknown"))
                    for r in rows
                }
            )
            lines.append(f"- Unavailable: `{'; '.join(reasons)}`")

    if fx_meta is not None:
        n_pv = fx_meta.get("pro_stems_used", 0)
        n_pm = fx_meta.get("pro_masters_used", 0)
        lines.extend(
            [
                "",
                f"## Pretrained: Sony Fx-Encoder++ (RMS-Matched, "
                f"ProVocals={n_pv}, Pro2mix={n_pm})",
                "",
            ]
        )
        fx_ok = [r for r in rows if (r["metrics"].get("fx_encoder_pp") or {}).get("available")]
        if fx_ok:
            lines.extend(
                [
                    "| Song | Ver | VocPro5 | VocCent | VocEva98 | "
                    "MixPro5 | MixCent | Nearest Pro | Dir |",
                    "|---|---|---:|---:|---:|---:|---:|---|---|",
                ]
            )
            for r in fx_ok:
                fx = r["metrics"]["fx_encoder_pp"]
                vb = fx.get("vocal_bus") or {}
                ms = fx.get("master") or {}
                near_v = (vb.get("pro_nearest") or [{}])[0].get("ref")
                near_m = (ms.get("pro_nearest") or [{}])[0].get("ref")
                near = near_v or near_m or "-"
                lines.append(
                    f"| {r['song']} | {r['version']} | {_fmt4(vb.get('pro_top5_cos'))} | "
                    f"{_fmt4(vb.get('pro_centroid_cos'))} | {_fmt4(vb.get('eva_anchor_cos'))} | "
                    f"{_fmt4(ms.get('pro_top5_cos'))} | {_fmt4(ms.get('pro_centroid_cos'))} | "
                    f"`{near}` | `{r['dir']}` |"
                )
        else:
            lines.append(f"- Unavailable: `{fx_meta.get('reason', 'no VocalBus embeddings')}`")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--root",
        action="append",
        type=Path,
        default=None,
        help="Output folder(s) to scan (default: standard v9 output dirs)",
    )
    ap.add_argument("--limit", type=int, default=16, help="Max recent renders to audit")
    ap.add_argument(
        "--pretrained",
        action="store_true",
        help="Run both Meta Audiobox Aesthetics and Sony Fx-Encoder++ (if installed)",
    )
    ap.add_argument(
        "--fxenc",
        action="store_true",
        help="Run Sony Fx-Encoder++ batch scoring via `.venv_fxenc`",
    )
    ap.add_argument(
        "--out-md",
        type=Path,
        default=ROOT / "v9_perceptual_audit.md",
        help="Markdown report output path",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=ROOT / "v9_perceptual_audit.json",
        help="JSON report output path",
    )
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    roots = args.root if args.root else [ROOT / p for p in DEFAULT_SCAN_ROOTS]
    reports = _discover_v9_reports(roots, limit=args.limit)
    if not reports:
        print("No v9 mix_report.json files found under:", [str(r) for r in roots])
        return 1

    rows: list[dict[str, Any]] = []
    for rp in reports:
        print(f"Auditing {rp.parent.name} ...", flush=True)
        row = _audit_one_dir(rp, run_audiobox=args.pretrained)
        if row is not None:
            rows.append(row)

    fx_meta: dict[str, Any] | None = None
    if args.pretrained or args.fxenc:
        fx_meta = _attach_fx_encoder_scores(rows)

    md = _render_markdown_table(rows, run_audiobox=args.pretrained, fx_meta=fx_meta)
    args.out_md.write_text(md, encoding="utf-8")
    args.out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nAudited {len(rows)} v9 renders.")
    print(f"  Markdown: {args.out_md}")
    print(f"  JSON    : {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
