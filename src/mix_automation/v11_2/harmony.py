"""Harmony / double lanes (v11.2 switch ``harmony_lanes``).

Every vocal stem that is not the lead (doubles, interval harmonies, octaves, choirs) becomes its own
Studio One audio track routed to a Harmony Bus -> Main. A lane has only a fader and centre pan, no
inserts, so the Python render and the exported .song are the same graph. The fader puts the lane's
active loudness a fixed interval under the Lead as heard (A layer: HARMONY_REL_LEAD_DB,
OCTAVE_REL_LEAD_DB). Processing of the lanes themselves is left to a later milestone.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mix_automation.v11_2 import constants as K

OCTAVE_ROLES = frozenset({"sub_octave", "super_octave"})
STEM_NAME_SEPARATOR = " - "


@dataclass(frozen=True)
class HarmonyLane:
    name: str
    source: Path
    role: str
    audio: np.ndarray  # (N,) mono or (2, N) true stereo, raw level

    @property
    def stereo(self) -> bool:
        return self.audio.ndim == 2

    @property
    def rel_lead_db(self) -> float:
        return float(K.OCTAVE_REL_LEAD_DB if self.role in OCTAVE_ROLES else K.HARMONY_REL_LEAD_DB)

    def sliced(self, i0: int, i1: int) -> HarmonyLane:
        return HarmonyLane(self.name, self.source, self.role, self.audio[..., i0:i1])


def lane_display_name(stem: str) -> str:
    """'<song>(...) - harm+5' -> 'harm+5' (the part after the last ' - ' of the file stem)."""
    return stem.rsplit(STEM_NAME_SEPARATOR, 1)[-1].strip() or stem


def _fit_length(a: np.ndarray, n: int) -> np.ndarray:
    if a.shape[-1] >= n:
        return a[..., :n]
    pad = [(0, 0)] * (a.ndim - 1) + [(0, n - a.shape[-1])]
    return np.pad(a, pad)


def _is_true_stereo(st: np.ndarray) -> bool:
    """Two channels that do not null against each other (dual-mono exports are treated as mono)."""
    if st.shape[0] < 2:
        return False
    side = float(np.mean((st[0].astype(np.float64) - st[1]) ** 2))
    mid = float(np.mean((st[0].astype(np.float64) + st[1]) ** 2))
    return 10.0 * np.log10(max(side, K.EPS_POWER) / max(mid, K.EPS_POWER)) > K.NULL_MATCH_DB


def discover_harmony_lanes(song_dir: Path, sr: int, n: int, lead_mono: np.ndarray) -> list[HarmonyLane]:
    """All non-lead vocal stems of the song folder, at ``sr`` and length ``n`` (aligned with the lead)."""
    from mix_automation.io.audio_loader import (
        _classify_filename_role,
        _infer_role_by_pitch_offset,
        load_audio,
    )
    from mix_automation.pipeline import discover_song_assets

    lanes: list[HarmonyLane] = []
    for p in sorted(discover_song_assets(song_dir).get("stems") or []):
        role = _classify_filename_role(p.stem)
        if role == "main":
            continue
        st, _ = load_audio(p, target_sr=sr, mono=False)
        st = _fit_length(np.atleast_2d(st).astype(np.float32), n)
        if not np.any(st):
            continue
        mono = np.mean(st, axis=0, dtype=np.float32)
        role = role or _infer_role_by_pitch_offset(mono, lead_mono[:n], sr=sr)
        audio = st[:2] if _is_true_stereo(st) else mono
        lanes.append(HarmonyLane(lane_display_name(p.stem), p, role, audio))
    return lanes


def lane_fader_db(lead_heard_lufs: float, lane_lufs: float, rel_lead_db: float) -> tuple[float, bool]:
    """Fader that puts the lane ``rel_lead_db`` under the Lead; (gain, limited by the S1 fader maximum)."""
    want = lead_heard_lufs + rel_lead_db - lane_lufs
    return float(min(want, K.S1_FADER_MAX_DB)), bool(want > K.S1_FADER_MAX_DB)
