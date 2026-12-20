"""Harmony pitch check: key parsing, scale arithmetic, per-note verdicts, Praat correction."""

from __future__ import annotations

import numpy as np
import pytest

from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.harmony_pitch import (
    Key,
    NoteCheck,
    check_lane,
    correct_lane,
    lane_scale_steps,
    pitch_track_midi,
    scale_step,
    snap_to_scale,
)

SR = 44100


def test_key_parse() -> None:
    assert Key.parse("F# minor") == Key(6, "minor")
    assert Key.parse("Gb major") == Key(6, "major")
    assert Key.parse("f#m") == Key(6, "minor")
    assert Key.parse("C") == Key(0, "major")
    with pytest.raises(ValueError):
        Key.parse("H dur")


def test_scale_steps_follow_the_scale() -> None:
    c = Key(0, "major")
    assert scale_step(64, 4, c) == 71  # E -> B: perfect 5th
    assert scale_step(59, 4, c) == 65  # B -> F: diminished 5th inside C major
    assert scale_step(60, 2, c) == 64  # C -> E: major 3rd
    assert scale_step(62, 2, c) == 65  # D -> F: minor 3rd
    assert scale_step(60, -2, c) == 57  # C -> A below
    assert scale_step(60, 7, c) == 72
    fsm = Key(6, "minor")
    assert scale_step(61, 4, fsm) == 68  # C# -> G# in F# minor
    assert snap_to_scale(60.49, fsm) == 61  # C3+49c snaps to C# (C is not in F# minor)


def test_lane_names() -> None:
    assert lane_scale_steps("harm+5", "upper_harm") == 4
    assert lane_scale_steps("harm2+3", "upper_harm") == 2
    assert lane_scale_steps("hamo-3", "lower_harm") == -2
    assert lane_scale_steps("harm superoc", "super_octave") == 7
    assert lane_scale_steps("harm suboc", "sub_octave") == -7
    assert lane_scale_steps("hamo", "harmony") is None


def _track(segments: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """(times, midi) with each (midi, seconds) segment followed by a 50 ms unvoiced gap."""
    step = K.PITCH_STEP_S
    vals: list[float] = []
    for m, dur in segments:
        vals += [m] * round(dur / step) + [np.nan] * round(0.05 / step)
    arr = np.asarray(vals)
    return np.arange(arr.size) * step, arr


def test_verdicts_per_note() -> None:
    key = Key(0, "major")
    lead = [(60.0, 0.3), (62.0, 0.3), (64.0, 0.3), (65.0, 0.3)]  # C D E F
    harm = [(67.0, 0.3), (69.0, 0.3), (72.0, 0.3), (72.3, 0.3)]  # G A [C wrong: B expected] [C +30c]
    t, lm = _track(lead)
    _, hm = _track(harm)
    checks, steps = check_lane("harm+5", 4, t, hm, lm, key, np.asarray([0.0]))
    assert steps == 4
    assert [c.verdict for c in checks] == ["ok", "ok", "wrong_note", "out_of_tune"]
    assert checks[2].target == 71 and checks[2].correction_st == pytest.approx(-1.0)
    assert checks[3].correction_st == pytest.approx(-0.3)
    inferred, steps_inf = check_lane("hamo", None, t, hm, lm, key, np.asarray([0.0]))
    assert steps_inf == 4 and [c.verdict for c in inferred] == [c.verdict for c in checks]


def _tone(midi: float, dur: float) -> np.ndarray:
    f0 = 440.0 * 2 ** ((midi - 69) / 12)
    tt = np.arange(int(dur * SR)) / SR
    return sum(np.sin(2 * np.pi * h * f0 * tt) / h for h in range(1, 12)) * 0.1


def test_correction_moves_only_the_flagged_note() -> None:
    gap = np.zeros(int(0.2 * SR))
    x = np.concatenate([gap, _tone(57.0, 0.6), gap, _tone(58.0, 0.6), gap])  # A3, then A#3 sung by mistake
    a1 = (gap.size * 2 + int(0.6 * SR)) / SR
    bad = NoteCheck("harm", a1, a1 + 0.6, 2, 54.0, 54, 58.0, 57, -1.0, "wrong_note")
    y, n_fixed = correct_lane(x, SR, [bad])
    assert n_fixed == 1
    first = slice(0, int((a1 - 0.05) * SR))
    assert np.array_equal(y[first], x[first].astype(np.float32))  # untouched outside the fixed note
    t, m = pitch_track_midi(y, SR)
    core = (t > a1 + 0.15) & (t < a1 + 0.45)
    assert abs(float(np.nanmedian(m[core])) - 57.0) < 0.15
