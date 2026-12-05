r"""Standalone GPU worker executed inside `.venv_fxenc` to extract Fx-Encoder++ embeddings.

Uses the verified local compatibility recipe (sys.argv cleared before laion-clap import,
torch safe globals for numpy scalar/dtype, 44.1 kHz stereo input, model loaded once on GPU).
Selects up to N highest-energy 10-second chunks per file so silent intros never bias results.

Usage (called automatically by `mix_automation.v9.fx_encoder_bridge`):
    .venv_fxenc\Scripts\python.exe scripts\analysis\fxenc_worker.py <job.json> <out.json>
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
if len(sys.argv) < 3:
    print("usage: fxenc_worker.py <job.json> <out.json>", file=sys.stderr)
    raise SystemExit(2)

JOB_PATH = Path(sys.argv[1])
OUT_PATH = Path(sys.argv[2])
# laion-clap parses sys.argv on import -> clear before importing fxencoder_plusplus!
sys.argv = sys.argv[:1]

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from numpy.core.multiarray import scalar as _np_scalar  # noqa: E402
from scipy import signal  # noqa: E402

torch.serialization.add_safe_globals(
    [(_np_scalar, "numpy.core.multiarray.scalar"), np.dtype, type(np.dtype("float64"))]
)

from fxencoder_plusplus import load_model  # noqa: E402

TARGET_SR = 44100


def _find_ffmpeg() -> str:
    import shutil

    found = shutil.which("ffmpeg")
    if found:
        return found
    winget = Path(
        r"C:\Users\user\AppData\Local\Microsoft\WinGet\Packages"
        r"\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1.2-full_build\bin\ffmpeg.exe"
    )
    if winget.exists():
        return str(winget)
    raise FileNotFoundError("ffmpeg not found for non-WAV decoding")


def _load_stereo_44k(path: Path) -> np.ndarray:
    if path.suffix.lower() in (".wav", ".flac", ".ogg"):
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        arr = x.T
        if arr.shape[0] == 1:
            arr = np.vstack([arr, arr])
        elif arr.shape[0] > 2:
            arr = arr[:2]
        if int(sr) != TARGET_SR:
            gcd = int(np.gcd(int(sr), TARGET_SR))
            arr = signal.resample_poly(
                arr, TARGET_SR // gcd, int(sr) // gcd, axis=-1
            ).astype(np.float32)
        return arr.astype(np.float32, copy=False)

    import subprocess

    cmd = [
        _find_ffmpeg(),
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ar",
        str(TARGET_SR),
        "-ac",
        "2",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    return raw.reshape(-1, 2).T.astype(np.float32, copy=False)


def _select_active_chunks(
    stereo: np.ndarray,
    chunk_s: float = 10.0,
    max_chunks: int = 4,
) -> list[np.ndarray]:
    """Pick up to `max_chunks` non-overlapping highest-RMS windows (skips silent intros)."""
    n = stereo.shape[1]
    win = round(chunk_s * TARGET_SR)
    if n <= win:
        if n < TARGET_SR:
            padded = np.pad(stereo, ((0, 0), (0, max(0, TARGET_SR - n))))
            return [padded]
        return [stereo]

    step = max(win // 2, TARGET_SR)
    cands: list[tuple[float, int]] = []
    for s0 in range(0, n - win + 1, step):
        seg = stereo[:, s0 : s0 + win]
        rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2) + 1e-18))
        cands.append((rms, s0))
    cands.sort(key=lambda t: t[0], reverse=True)

    picked_starts: list[int] = []
    for _rms, s0 in cands:
        if len(picked_starts) >= max_chunks:
            break
        if all(abs(s0 - p) >= int(win * 0.75) for p in picked_starts):
            picked_starts.append(s0)
    picked_starts.sort()
    return [stereo[:, s0 : s0 + win] for s0 in picked_starts]


def _rms_match_chunk(chunk: np.ndarray, target_rms_db: float = -16.0) -> np.ndarray:
    """Loudness-match chunk RMS so FX similarity compares tone/space/dynamics, not master LUFS."""
    rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2) + 1e-18))
    cur_db = 20.0 * np.log10(rms + 1e-18)
    if cur_db < -60.0:
        return chunk
    g = 10.0 ** (float(np.clip(target_rms_db - cur_db, -18.0, 18.0)) / 20.0)
    y = chunk.astype(np.float64) * g
    pk = float(np.max(np.abs(y)))
    if pk > 0.95:
        y *= 0.95 / pk
    return y.astype(np.float32)


def _extract_embedding(
    model: object,
    device: str,
    stereo: np.ndarray,
    *,
    text_query: str | None = None,
    chunk_s: float = 10.0,
    max_chunks: int = 4,
    normalize_rms: bool = True,
) -> list[float]:
    chunks = _select_active_chunks(stereo, chunk_s=chunk_s, max_chunks=max_chunks)
    if normalize_rms:
        chunks = [_rms_match_chunk(c) for c in chunks]
    vecs: list[np.ndarray] = []
    with torch.no_grad():
        for ch in chunks:
            w = torch.from_numpy(ch.copy()).unsqueeze(0).to(device)
            if text_query:
                _mix_e, q_e = model.get_fx_embedding_by_text_query(  # type: ignore[attr-defined]
                    w, text_query
                )
                v = q_e.detach().float().cpu().numpy().reshape(-1)
            else:
                e = model.get_fx_embedding(w)  # type: ignore[attr-defined]
                v = e.detach().float().cpu().numpy().reshape(-1)
            norm = float(np.linalg.norm(v))
            if norm > 1e-8:
                vecs.append(v / norm)
    if not vecs:
        return [0.0] * 128
    mean_v = np.mean(np.stack(vecs, axis=0), axis=0)
    mean_norm = float(np.linalg.norm(mean_v))
    if mean_norm > 1e-8:
        mean_v = mean_v / mean_norm
    return [round(float(x), 6) for x in mean_v.tolist()]


def main() -> int:
    job = json.loads(JOB_PATH.read_text(encoding="utf-8"))
    items = job.get("items") or []
    chunk_s = float(job.get("chunk_s", 10.0))
    max_chunks = int(job.get("max_chunks", 4))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    t0 = time.time()
    model = load_model("default", device=device)
    model.eval()
    load_s = round(time.time() - t0, 2)

    results: dict[str, dict[str, object]] = {}
    for item in items:
        key = str(item["key"])
        p = Path(str(item["path"]))
        q = item.get("text_query")
        if not p.exists():
            results[key] = {"ok": False, "error": f"missing: {p}"}
            continue
        try:
            st = _load_stereo_44k(p)
            emb = _extract_embedding(
                model,
                device,
                st,
                text_query=str(q) if q else None,
                chunk_s=chunk_s,
                max_chunks=max_chunks,
            )
            results[key] = {"ok": True, "dim": len(emb), "embedding": emb}
        except Exception as exc:  # noqa: BLE001
            results[key] = {"ok": False, "error": str(exc)}

    payload = {
        "device": device,
        "load_s": load_s,
        "elapsed_s": round(time.time() - t0, 2),
        "results": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
