"""v11.2 harmony lanes: discovery, roles, fader rule, preset."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np
import soundfile as sf

from mix_automation.v11.models import V11FeatureFlags
from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.harmony import (
    GROUP_CENTER,
    GROUP_WIDE,
    discover_harmony_lanes,
    lane_display_name,
    lane_fader_db,
    lane_group,
    mono_sum_loss_db,
    solve_level_for_loss,
    solve_mono_safe_width,
)
from mix_automation.v11_2.perceptual import audibility_loss_fn

SR = 44100


def _tone(f0: float, dur_s: float, start_s: float, total_s: float) -> np.ndarray:
    x = np.zeros(int(total_s * SR), dtype=np.float32)
    t = np.arange(int(dur_s * SR)) / SR
    i0 = int(start_s * SR)
    x[i0 : i0 + t.size] = 0.1 * np.sin(2 * np.pi * f0 * t)
    return x


def test_harmony_lanes_in_v11_2_base_only() -> None:
    assert V11FeatureFlags.v11_2_base().harmony_lanes
    assert V11FeatureFlags.v11_2_m5().harmony_lanes
    assert not V11FeatureFlags().harmony_lanes
    assert not V11FeatureFlags.legacy_v11_0().harmony_lanes


def test_lane_display_name() -> None:
    assert lane_display_name("demon's shot(開発用) - harm+5") == "harm+5"
    assert lane_display_name("hamo_up") == "hamo_up"


def test_lane_fader_rule_and_s1_limit() -> None:
    g, lim = lane_fader_db(-20.0, -30.0, K.HARMONY_REL_LEAD_DB)
    assert abs(g - (-20.0 + K.HARMONY_REL_LEAD_DB + 30.0)) < 1e-9 and not lim
    g, lim = lane_fader_db(-20.0, -60.0, K.OCTAVE_REL_LEAD_DB)
    assert g == K.S1_FADER_MAX_DB and lim


def test_discover_lanes_roles_and_alignment(tmp_path: Path) -> None:
    song = tmp_path / "song"
    song.mkdir()
    total = 3.0
    sf.write(song / "song - inst.wav", np.zeros((int(total * SR), 2), dtype=np.float32), SR)
    lead = _tone(220.0, 1.0, 0.5, total)
    sf.write(song / "song - main1.wav", lead, SR)
    sf.write(song / "song - harm+5.wav", _tone(330.0, 1.0, 0.5, total), SR)
    sf.write(song / "song - harm superoc.wav", _tone(440.0, 1.0, 0.5, total), SR)
    left = _tone(330.0, 1.0, 0.5, total)
    sf.write(song / "song - choir.wav", np.stack([left, 0.5 * left], axis=1), SR)
    sf.write(song / "song - harm2+5.wav", np.zeros(int(total * SR), dtype=np.float32), SR)  # silent: skipped

    lanes = discover_harmony_lanes(song, SR, lead.size - 100, lead)
    by_name = {ln.name: ln for ln in lanes}
    assert set(by_name) == {"harm+5", "harm superoc", "choir"}
    assert by_name["harm+5"].role == "upper_harm"
    assert by_name["harm superoc"].role == "super_octave"
    assert by_name["harm superoc"].rel_lead_db == K.OCTAVE_REL_LEAD_DB
    assert by_name["harm+5"].rel_lead_db == K.HARMONY_REL_LEAD_DB
    assert by_name["choir"].stereo and not by_name["harm+5"].stereo
    assert all(ln.audio.shape[-1] == lead.size - 100 for ln in lanes)
    sl = by_name["choir"].sliced(10, 110)
    assert sl.audio.shape == (2, 100)


def test_harmony_staging_and_level_budget_in_base_only() -> None:
    base = V11FeatureFlags.v11_2_base()
    assert base.harmony_role_staging and base.harmony_level_budget
    for old in (V11FeatureFlags(), V11FeatureFlags.legacy_v11_0()):
        assert not old.harmony_role_staging and not old.harmony_level_budget


def test_audibility_loss_rises_with_harmony_gain_and_solves_to_budget() -> None:
    from tests.test_v11_2_perceptual import _backing, _syllable_track

    v, _att = _syllable_track()
    b = _backing()
    harm = np.roll(v, SR // 50) * 0.5  # a correlated-in-spectrum 'harmony' slightly behind the lead
    loss = audibility_loss_fn(v, b, harm, SR, raw_vocal=v)
    vals = [loss(g) for g in (-30.0, -10.0, 0.0, 10.0)]
    assert vals[0] < 0.2 and all(a < b_ for a, b_ in pairwise(vals))
    g, at = solve_level_for_loss(loss, K.HARMONY_LEAD_LOSS_DB, *K.HARMONY_GAIN_SEARCH_DB)
    assert abs(at - K.HARMONY_LEAD_LOSS_DB) < 0.05
    assert loss(g + 1.0) > K.HARMONY_LEAD_LOSS_DB


def test_octave_below_stays_centre_others_spread() -> None:
    assert lane_group("sub_octave") == GROUP_CENTER
    for role in ("super_octave", "upper_harm", "lower_harm", "harmony", "double", "choir"):
        assert lane_group(role) == GROUP_WIDE


def test_mono_sum_loss() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal(SR)
    assert abs(mono_sum_loss_db(np.stack([x, x]))) < 1e-9
    assert abs(mono_sum_loss_db(np.stack([x, rng.standard_normal(SR)])) + 3.0) < 0.1
    assert mono_sum_loss_db(np.stack([x, -0.9 * x])) < -10.0


def test_width_is_widest_mono_safe_level() -> None:
    rng = np.random.default_rng(1)
    x, n1, n2 = (rng.standard_normal(SR // 2) for _ in range(3))

    def render(level_db: float) -> np.ndarray:
        g = 10 ** (level_db / 20)
        return np.stack([x + g * n1, x + g * n2])

    level, loss = solve_mono_safe_width(render, -48.0, 0.0)
    assert -48.0 < level < 0.0
    assert -K.JND_LEVEL_DB - 0.02 <= loss <= -K.JND_LEVEL_DB + 0.02
    assert mono_sum_loss_db(render(level + 1.0)) < -K.JND_LEVEL_DB  # any wider fails the fold-down
    level_hi, _ = solve_mono_safe_width(lambda _l: np.stack([x, x]), -48.0, 0.0)
    assert level_hi == 0.0
