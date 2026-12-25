"""Song diagnosis kept on disk, so a second render of the same song skips the 36-41 s analysis.

The file name is a hash of the song name, sample rate, shapes, every audio sample and the source code of the
diagnosis, so changed audio or changed analysis code never meets an old result. Hashing a whole song takes about
0.1 s, so no part of it is left out: a retake of one word gives a new diagnosis.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from mix_automation.v11.models import (
    BackingDiagnosis,
    LowmidSnrDiagnosis,
    SongDiagnosis,
    VocalDiagnosis,
)

DIAG_CACHE_DIR = Path("data/cache/v11_diag")
DIAG_CACHE_VERSION = "v11.3-2"  # raise when the stored format changes
# Code that decides the diagnosis values
_DIAG_MODULES = (
    "mix_automation.v11.analyzer",
    "mix_automation.v11.models",
    "mix_automation.v11_2.constants",
    "mix_automation.v11_2.derive",
    "mix_automation.v11_2.resonance",
    "mix_automation.v11_2.perceptual",
    "mix_automation.v11_2.auditory",
    "mix_automation.v11_2.syllables",
    "mix_automation.v11_2.ride",
    "mix_automation.v11_2.tonal",
    "mix_automation.v11_2.space",
    "mix_automation.v8.dsp",
    "mix_automation.v8.engine",
)


def _code_digest() -> bytes:
    h = hashlib.sha256()
    for name in _DIAG_MODULES:
        h.update(Path(str(importlib.import_module(name).__file__)).read_bytes())
    return h.digest()


def diagnosis_key(lead_mono: np.ndarray, inst_stereo: np.ndarray, sr: int, song_name: str) -> str:
    h = hashlib.sha256(json.dumps([DIAG_CACHE_VERSION, song_name, int(sr)], ensure_ascii=False).encode())
    h.update(_code_digest())
    for a in (lead_mono, inst_stereo):
        c = np.ascontiguousarray(a)
        h.update(f"{c.dtype.str}{c.shape}".encode())
        h.update(memoryview(c).cast("B"))
    return h.hexdigest()


def _tuples(rows: list[list[float]]) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(r) for r in rows)


def diagnosis_to_json(diag: SongDiagnosis) -> str:
    return json.dumps(asdict(diag), ensure_ascii=False, indent=1, default=float)


def diagnosis_from_json(text: str) -> SongDiagnosis:
    d: dict[str, Any] = json.loads(text)
    voc = d.pop("vocal")
    for k in ("resonance_peaks_hz", "fixed_resonance_peaks_hz"):
        voc[k] = _tuples(voc[k])
    d["notes"] = tuple(d["notes"])
    if d["lowmid_snr"] is not None:
        d["lowmid_snr"] = LowmidSnrDiagnosis(**d["lowmid_snr"])
    return SongDiagnosis(vocal=VocalDiagnosis(**voc), backing=BackingDiagnosis(**d.pop("backing")), **d)


def diagnose_song_cached(
    diagnose: Callable[..., SongDiagnosis],
    lead_mono: np.ndarray,
    inst_stereo: np.ndarray,
    sr: int,
    song_name: str,
    cache_dir: Path | None = DIAG_CACHE_DIR,
) -> SongDiagnosis:
    """``diagnose(lead, inst, sr, song_name=...)``, or its stored result. ``cache_dir=None`` always diagnoses."""
    if cache_dir is None:
        return diagnose(lead_mono, inst_stereo, sr, song_name=song_name)
    path = Path(cache_dir) / f"{diagnosis_key(lead_mono, inst_stereo, sr, song_name)}.json"
    if path.exists():
        try:
            return diagnosis_from_json(path.read_text(encoding="utf-8"))
        except (ValueError, KeyError, TypeError):
            pass  # damaged file: diagnose again and overwrite it
    diag = diagnose(lead_mono, inst_stereo, sr, song_name=song_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(diagnosis_to_json(diag), encoding="utf-8")
    os.replace(tmp, path)
    return diag
