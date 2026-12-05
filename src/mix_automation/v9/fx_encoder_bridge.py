"""Main-venv bridge to Sony Fx-Encoder++ running inside `.venv_fxenc`.

Keeps the main Python 3.12 `.venv` untouched by invoking `scripts/analysis/fxenc_worker.py`
in `.venv_fxenc` via subprocess, caching 128-dim L2-normalized embeddings on disk by
`(resolved_path, size, mtime, text_query)` and scoring mixes/VocalBuses against:
  - Curated 44-song BS-RoFormer separated pro vocal stems (`data/processed/roformer_stems/`).
  - The user's approved Eva `v9.8.0` anchor (`data/outputs/エバ_v9_8_0_ryo_default/`).
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FXENC_PYTHON = ROOT / ".venv_fxenc" / "Scripts" / "python.exe"
DEFAULT_WORKER_SCRIPT = ROOT / "scripts" / "analysis" / "fxenc_worker.py"
DEFAULT_CACHE_PATH = ROOT / "data" / "processed" / "fxenc_cache.json"
DEFAULT_PRO_STEMS_DIR = ROOT / "data" / "processed" / "roformer_stems"


def _file_sig(path: Path, text_query: str | None = None) -> str:
    st = path.stat()
    q_tag = text_query or ""
    return f"rms16_v2|{path.resolve()}|{st.st_size}|{int(st.st_mtime)}|{q_tag}"


def _load_cache(cache_path: Path) -> dict[str, list[float]]:
    if not cache_path.exists():
        return {}
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_cache(cache_path: Path, cache: dict[str, list[float]]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")


def fxenc_available(fxenc_python: Path = DEFAULT_FXENC_PYTHON) -> bool:
    return Path(fxenc_python).exists() and DEFAULT_WORKER_SCRIPT.exists()


def extract_fx_embeddings_batch(
    requests: list[dict[str, Any]],
    *,
    fxenc_python: Path = DEFAULT_FXENC_PYTHON,
    worker_script: Path = DEFAULT_WORKER_SCRIPT,
    cache_path: Path = DEFAULT_CACHE_PATH,
    chunk_s: float = 10.0,
    max_chunks: int = 4,
    timeout_s: float = 600.0,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Extract 128-dim unit-norm Fx-Encoder++ embeddings for a batch of audio files.

    Each item in `requests` is `{"key": str, "path": Path | str, "text_query": str | None}`.
    Uses persistent disk caching so repeated audits run in milliseconds.
    """
    if not Path(fxenc_python).exists():
        return {}, {"available": False, "reason": f"missing_venv: {fxenc_python}"}
    if not Path(worker_script).exists():
        return {}, {"available": False, "reason": f"missing_worker: {worker_script}"}

    cache = _load_cache(cache_path)
    out: dict[str, np.ndarray] = {}
    todo: list[dict[str, Any]] = []
    sig_by_key: dict[str, str] = {}

    for req in requests:
        key = str(req["key"])
        p = Path(req["path"])
        q = req.get("text_query")
        if not p.exists():
            continue
        sig = _file_sig(p, str(q) if q else None)
        sig_by_key[key] = sig
        if sig in cache:
            arr = np.asarray(cache[sig], dtype=np.float64)
            nrm = float(np.linalg.norm(arr))
            if nrm > 1e-8:
                out[key] = arr / nrm
                continue
        todo.append({"key": key, "path": str(p.resolve()), "text_query": q})

    meta: dict[str, Any] = {
        "available": True,
        "cached_hits": len(out),
        "computed_now": len(todo),
    }
    if not todo:
        return out, meta

    with tempfile.TemporaryDirectory(prefix="fxenc_job_") as td:
        job_p = Path(td) / "job.json"
        res_p = Path(td) / "out.json"
        job_p.write_text(
            json.dumps(
                {"chunk_s": chunk_s, "max_chunks": max_chunks, "items": todo},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [str(fxenc_python), str(worker_script), str(job_p), str(res_p)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0 or not res_p.exists():
            err_msg = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()
            return out, {"available": False, "reason": f"worker_failed: {err_msg[:300]}"}

        payload = json.loads(res_p.read_text(encoding="utf-8"))
        meta["device"] = payload.get("device")
        meta["load_s"] = payload.get("load_s")
        meta["elapsed_s"] = payload.get("elapsed_s")
        for key, item_res in (payload.get("results") or {}).items():
            if not item_res.get("ok"):
                continue
            emb_list = item_res.get("embedding") or []
            arr = np.asarray(emb_list, dtype=np.float64)
            nrm = float(np.linalg.norm(arr))
            if nrm > 1e-8:
                arr = arr / nrm
                out[key] = arr
                if key in sig_by_key:
                    cache[sig_by_key[key]] = [round(float(x), 6) for x in arr.tolist()]

    _save_cache(cache_path, cache)
    return out, meta


DEFAULT_PRO_REFS_DIR = ROOT / "data" / "references"
AUDIO_EXTS = (".wav", ".flac", ".ogg", ".mp3", ".m4a", ".webm", ".opus")
_OFFVOCAL_TOKENS = (
    "offvocal",
    "off_vocal",
    "off vocal",
    "offvo",
    "instrumental",
    "no_vocals",
    "accompaniment",
    "karaoke",
    "オケ",
    "カラオケ",
)


def _is_offvocal_path(rel_posix_low: str) -> bool:
    if any(tok in rel_posix_low for tok in _OFFVOCAL_TOKENS):
        return True
    parts = rel_posix_low.replace("\\", "/").split("/")
    return any(pt in ("inst", "offvocal", "off_vocal", "backing", "stems") for pt in parts[:-1])


def discover_pro_vocal_stems(pro_stems_dir: Path = DEFAULT_PRO_STEMS_DIR) -> list[Path]:
    """Find separated pro vocal stems under `data/processed/roformer_stems`."""
    if not pro_stems_dir.exists():
        return []
    cands: list[Path] = []
    for p in sorted(pro_stems_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in AUDIO_EXTS:
            continue
        rel = p.relative_to(pro_stems_dir).as_posix().lower()
        if _is_offvocal_path(rel) or "inst" in p.stem.lower():
            continue
        if any(k in p.stem.lower() for k in ("vocal", "voc")):
            cands.append(p)
    return cands


def discover_pro_master_refs(refs_dir: Path = DEFAULT_PRO_REFS_DIR) -> list[Path]:
    """Find real pro 2mix vocal cover files under `data/references` (excluding offvocal dirs)."""
    if not refs_dir.exists():
        return []
    cands: list[Path] = []
    for p in sorted(refs_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in AUDIO_EXTS:
            continue
        rel = p.relative_to(refs_dir).as_posix().lower()
        if _is_offvocal_path(rel) or "inst" in p.stem.lower():
            continue
        cands.append(p)
    return cands


def score_embedding_against_manifold(
    query_emb: np.ndarray,
    pro_embeddings: dict[str, np.ndarray],
    *,
    anchor_emb: np.ndarray | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Score one 128-dim unit-norm FX embedding against the pro vocal manifold + Eva anchor."""
    q = np.asarray(query_emb, dtype=np.float64)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    out: dict[str, Any] = {}

    if pro_embeddings:
        names = sorted(pro_embeddings)
        mat = np.stack([pro_embeddings[k] for k in names], axis=0)
        sims = mat @ q
        k_eff = min(max(1, top_k), len(sims))
        order = np.argsort(sims)[::-1]
        top_idx = order[:k_eff]
        centroid = np.mean(mat, axis=0)
        centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
        out["pro_centroid_cos"] = round(float(np.dot(centroid, q)), 4)
        out["pro_top5_cos"] = round(float(np.mean(sims[top_idx])), 4)
        out["pro_max_cos"] = round(float(sims[top_idx[0]]), 4)
        out["pro_nearest"] = [
            {"ref": names[int(i)], "cos": round(float(sims[int(i)]), 4)} for i in top_idx[:3]
        ]
        out["pro_ref_count"] = len(names)

    if anchor_emb is not None:
        a = np.asarray(anchor_emb, dtype=np.float64)
        a = a / max(float(np.linalg.norm(a)), 1e-12)
        out["eva_anchor_cos"] = round(float(np.dot(a, q)), 4)

    return out
