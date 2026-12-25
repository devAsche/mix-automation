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

    @property
    def track_name(self) -> str:
        """Studio One track / preset-channel name of the lane."""
        return f"Harm {self.name}"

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
    from mix_automation.io.audio_loader import _classify_filename_role
    from mix_automation.pipeline import discover_song_assets

    stems = discover_song_assets(song_dir).get("stems") or []
    return load_harmony_lanes([p for p in stems if _classify_filename_role(p.stem) != "main"], sr, n, lead_mono)


def load_harmony_lanes(paths: list[Path], sr: int, n: int, lead_mono: np.ndarray) -> list[HarmonyLane]:
    """The given vocal files as harmony lanes at ``sr`` and length ``n`` (silent files are left out)."""
    from mix_automation.io.audio_loader import (
        _classify_filename_role,
        _infer_role_by_pitch_offset,
        load_audio,
    )

    lanes: list[HarmonyLane] = []
    for p in sorted(paths):
        role = _classify_filename_role(p.stem)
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


# ---------------------------------------------------------------------------------------------
# Role staging (switch harmony_role_staging)
# ---------------------------------------------------------------------------------------------
# An octave below fuses with the lead's body: it stays at the centre with the lead. Every other
# voice (interval harmonies, octave above, doubles, choirs) is spread so the lead keeps the centre.
CENTER_ROLES = frozenset({"sub_octave"})
GROUP_CENTER = "center"
GROUP_WIDE = "wide"


def lane_group(role: str) -> str:
    return GROUP_CENTER if role in CENTER_ROLES else GROUP_WIDE


def lane_hpf_hz(mono: np.ndarray, sr: int) -> float:
    """HPF cutoff from the lane's own lowest notes (same JND rule as the lead); 0.0 = no F0 found."""
    from mix_automation.v11.analyzer import estimate_vocal_f0_track
    from mix_automation.v11_2.derive import hpf_cutoff_jnd

    f0 = estimate_vocal_f0_track(
        np.asarray(mono, dtype=np.float64),
        sr,
        fmin_hz=K.SINGING_F0_MIN_HZ,
        fmax_hz=K.SINGING_F0_MAX_HZ,
        yin_threshold=K.YIN_THRESHOLD,
        min_periodicity=K.YIN_MIN_PERIODICITY,
        win_s=K.YIN_WIN_S,
        hop_s=K.YIN_HOP_S,
    )
    return float(hpf_cutoff_jnd(np.asarray(f0, dtype=np.float64)))


def mono_sum_loss_db(st: np.ndarray) -> float:
    """Level change of a stereo image folded to mono: 10 log10(E[(L+R)^2] / (2 (E[L^2] + E[R^2]))).

    0 dB for a centred (fully correlated) image, -3 dB for fully decorrelated channels, < -3 dB for
    anti-phase content.
    """
    a = np.asarray(st, dtype=np.float64)
    num = float(np.mean((a[0] + a[1]) ** 2))
    den = 2.0 * float(np.mean(a[0] ** 2) + np.mean(a[1] ** 2))
    return 10.0 * float(np.log10(max(num, K.EPS_POWER) / max(den, K.EPS_POWER)))


def solve_level_for_loss(loss, budget_db: float, lo_db: float, hi_db: float) -> tuple[float, float]:  # type: ignore[no-untyped-def]
    """Common harmony gain (dB, in [lo_db, hi_db]) at which ``loss(gain)`` (rising with gain) reaches
    ``budget_db``. Returns (gain, loss at that gain); clamps to the bracket ends."""
    l_hi = loss(hi_db)
    if not np.isfinite(l_hi) or l_hi <= budget_db:
        return hi_db, l_hi
    l_lo = loss(lo_db)
    if l_lo >= budget_db:
        return lo_db, l_lo
    a, b, best = lo_db, hi_db, l_lo
    for _ in range(int(K.BISECTION_ITERS)):
        mid = 0.5 * (a + b)
        val = loss(mid)
        if val <= budget_db:
            a, best = mid, val
        else:
            b = mid
    return a, best


def solve_mono_safe_width(render, lo_db: float, hi_db: float) -> tuple[float, float]:  # type: ignore[no-untyped-def]
    """Widest widener level (dB, in [lo_db, hi_db]) whose mono fold-down loses at most 1 JND.

    ``render(level_db)`` returns the widened stereo calibration signal; its mono loss must fall
    monotonically with the level. Returns (level_db, mono loss at that level).
    """
    floor = -K.JND_LEVEL_DB
    loss_hi = mono_sum_loss_db(render(hi_db))
    if loss_hi >= floor:
        return hi_db, loss_hi
    loss_lo = mono_sum_loss_db(render(lo_db))
    if loss_lo < floor:
        return lo_db, loss_lo
    a, b, best = lo_db, hi_db, loss_lo
    for _ in range(int(K.WIDTH_CALIB_ITERS)):
        mid = 0.5 * (a + b)
        loss = mono_sum_loss_db(render(mid))
        if loss >= floor:
            a, best = mid, loss
        else:
            b = mid
    return a, best
