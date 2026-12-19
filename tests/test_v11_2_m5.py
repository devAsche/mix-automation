"""v11.2 M5: pre-compression syllable ride."""

from __future__ import annotations

import numpy as np

from mix_automation.v11.models import V11FeatureFlags
from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.perceptual import measure_perceptual
from mix_automation.v11_2.ride import (
    apply_ride,
    phrase_gap_threshold_s,
    plan_syllable_ride,
    ride_curve_db,
)
from mix_automation.v11_2.syllables import segment_syllables

SR = 44100


def _track() -> tuple[np.ndarray, np.ndarray]:
    from tests.test_v11_2_perceptual import _backing, _syllable_track

    v, _att = _syllable_track()
    return v, _backing()


def test_m5_preset_adds_only_the_ride() -> None:
    base = V11FeatureFlags.v11_2_base().to_dict()
    m5 = V11FeatureFlags.v11_2_m5().to_dict()
    assert m5["syllable_ride"] and not base["syllable_ride"]
    assert {k: v for k, v in m5.items() if k != "syllable_ride"} == {k: v for k, v in base.items() if k != "syllable_ride"}


def test_phrase_gap_threshold_splits_rests_from_inner_gaps() -> None:
    gaps = np.concatenate([np.full(30, 0.03), np.full(6, 0.6)])
    thr = phrase_gap_threshold_s(gaps)
    assert 0.03 < thr < 0.6


def test_ride_lifts_weak_syllables_and_keeps_consonant_balance() -> None:
    v, b = _track()  # every 4th syllable is 8 dB weaker
    plan = plan_syllable_ride(v, SR, 1.0)
    assert plan.stats["n_syllables"] >= 20
    assert plan.stats["syllable_spread_after_db"] < plan.stats["syllable_spread_before_db"]
    assert float(np.max(plan.syllable_gains_db)) > 3.0
    ridden = apply_ride(v, SR, plan)
    sm = segment_syllables(v, SR)
    m0 = measure_perceptual(v, b, SR, raw_vocal=v, syl_map=sm, with_adaptation=False)
    m1 = measure_perceptual(ridden, b, SR, raw_vocal=v, syl_map=sm, with_adaptation=False)
    assert m1.a_cvar_db > m0.a_cvar_db + 1.0  # the buried words come up
    assert abs(m1.k_att_hf_db - m0.k_att_hf_db) < K.JND_LEVEL_DB  # uniform per-syllable gain: K unchanged


def test_ride_is_zero_in_rests_and_off_at_zero_strength() -> None:
    v, _b = _track()
    assert plan_syllable_ride(v, SR, 0.0).times_s.size == 0
    plan = plan_syllable_ride(v, SR, 1.0)
    curve = ride_curve_db(plan, v.size, SR)
    assert abs(curve[0]) < 1e-9 and abs(curve[-1]) < 1e-9
