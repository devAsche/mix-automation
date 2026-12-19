"""v11.2 M4 (base cleanup): presets, HPF derivation, fixed-resonance check, S1 compressor twin."""

from __future__ import annotations

import numpy as np
from scipy import signal

from mix_automation.v11.models import V11_2_FLAG_NAMES, V11_2_PLANNER_VERSION, V11FeatureFlags
from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.derive import butterworth_atten_db, hpf_cutoff_jnd, hpf_order
from mix_automation.v11_2.resonance import verify_fixed_resonances
from mix_automation.v11_2.twins import calibrate_duck_threshold, s1_compressor_gain_db

SR = 44100


def test_v11_2_base_preset_is_reversible() -> None:
    base = V11FeatureFlags.v11_2_base()
    assert base.is_v11_2
    assert not base.dynamic_onset_tamer  # the v11.1 HF onset tamer lost the blind test
    assert base.graph_first_parity and base.formant_aware_resonance and base.hpf_jnd_rule
    assert V11FeatureFlags.from_dict(base.to_dict()) == base
    assert not V11FeatureFlags().is_v11_2
    assert not V11FeatureFlags.legacy_v11_0().is_v11_2
    assert set(V11_2_FLAG_NAMES) <= set(base.to_dict())


def test_hpf_cutoff_keeps_lowest_notes_within_one_jnd() -> None:
    rng = np.random.default_rng(0)
    f0 = rng.uniform(150.0, 400.0, 2000)
    fc = hpf_cutoff_jnd(f0)
    low = f0[f0 <= np.percentile(f0, K.ROBUST_LOW_PERCENTILE)]
    n = hpf_order()
    assert float(np.mean(butterworth_atten_db(low, fc, n))) <= K.JND_LEVEL_DB + 1e-6
    assert float(np.mean(butterworth_atten_db(low, fc * 1.05, n))) > K.JND_LEVEL_DB
    assert 90.0 < fc < float(np.min(low))
    assert hpf_cutoff_jnd(np.zeros(0)) == 0.0


def _resonant_take(fixed: bool) -> np.ndarray:
    """Voiced bursts with a 1.2 kHz peak; with ``fixed`` the unvoiced /s/ bursts carry it too."""
    rng = np.random.default_rng(1)
    n = SR * 6
    t = np.arange(n) / SR
    x = np.zeros(n)
    peak = signal.butter(2, [1100.0, 1300.0], btype="bandpass", fs=SR, output="sos")
    hp = signal.butter(4, 4000.0, btype="high", fs=SR, output="sos")
    for k in range(12):
        i0 = int((0.2 + 0.48 * k) * SR)
        seg = slice(i0, i0 + int(0.3 * SR))
        tone = sum(np.sin(2 * np.pi * h * 180.0 * t[seg]) / h for h in range(1, 40))
        voiced = tone + 3.0 * signal.sosfilt(peak, tone)
        x[seg] += 0.1 * voiced
        j0 = i0 + int(0.32 * SR)
        fr = slice(j0, j0 + int(0.12 * SR))
        noise = rng.standard_normal(fr.stop - fr.start)
        fric = signal.sosfilt(hp, noise)
        if fixed:
            fric = fric + 0.6 * signal.sosfilt(peak, noise)
        x[fr] += 0.1 * fric
    return x + 1e-5 * rng.standard_normal(n)


def test_formant_peak_is_not_verified_but_fixed_peak_is() -> None:
    cands = ((1200.0, 4.0),)
    kept_formant, info = verify_fixed_resonances(_resonant_take(fixed=False), SR, cands)
    assert info["n_fricative_frames"] >= K.SIBILANT_MIN_FRAMES
    assert kept_formant == ()
    kept_fixed, _ = verify_fixed_resonances(_resonant_take(fixed=True), SR, cands)
    assert len(kept_fixed) == 1 and abs(kept_fixed[0][0] - 1200.0) < 1.0


def test_s1_compressor_twin_ducks_only_above_threshold_and_calibrates() -> None:
    n = SR * 2
    key = np.zeros(n)
    key[SR // 2 : SR] = 0.5 * np.sin(2 * np.pi * 220.0 * np.arange(SR // 2) / SR)
    g = s1_compressor_gain_db(key, SR, threshold_db=-12.0)
    assert float(np.max(g)) <= 0.0
    assert abs(float(np.mean(g[: SR // 2 - 100]))) < 1e-9  # silence: no ducking
    assert float(np.mean(g[SR // 2 + SR // 10 : SR])) < -1.0  # loud key: ducking
    active = np.abs(key) > 0.0
    thr = calibrate_duck_threshold(key, SR, active, 2.0)
    got = -float(np.mean(s1_compressor_gain_db(key, SR, threshold_db=thr)[active]))
    assert abs(got - 2.0) < 0.2


def test_planner_v11_2_base_drops_hf_onset_and_tags_version() -> None:
    from mix_automation.v11.analyzer import diagnose_song
    from mix_automation.v11.models import V11MacroIntent
    from mix_automation.v11.planner import build_chain_plan
    from tests.test_v11_core import _synth_backing, _synth_voice

    diag = diagnose_song(_synth_voice(SR), _synth_backing(SR), SR, song_name="m4", tempo_bpm=100.0)
    plan = build_chain_plan(diag, V11MacroIntent(), feature_flags=V11FeatureFlags.v11_2_base())
    assert plan.planner_version == V11_2_PLANNER_VERSION
    for st in plan.lead_stages:
        for d in st.params.get("dynamic_bands") or []:
            assert d.get("kind") != "hf_onset"
        if st.role == "post_comp_deesser":
            assert st.params.get("calibrate_to_excess") is True
        if st.role == "pre_surgical_eq" and diag.vocal.hpf_jnd_hz > 0.0:
            assert st.params["hpf_hz"] == round(diag.vocal.hpf_jnd_hz, 1)


def test_hf_reduction_reports_consonant_attack_loss() -> None:
    """The de-esser guard must see HF lost on consonant attacks, not only on voiced frames."""
    from mix_automation.v11_2.perceptual import hf_reduction_db, sibilance_frames
    from tests.test_v11_2_perceptual import _backing, _syllable_track

    v, att = _syllable_track()
    b = _backing()
    frames = sibilance_frames(v, b, SR)
    assert np.any(frames["attack"])
    sos = signal.butter(2, 3000.0, btype="high", fs=SR, output="sos")
    dulled = v.copy()
    dulled[att] -= (1.0 - 10 ** (-6.0 / 20.0)) * signal.sosfilt(sos, v)[att]  # -6 dB HF on attacks only
    _sib, voiced, attack = hf_reduction_db(v, dulled, SR, frames)
    assert attack > K.JND_LEVEL_DB
    assert not np.isfinite(voiced) or voiced < attack


def test_studio_one_pan_law_constant() -> None:
    """Studio One feeds a centred mono channel into a stereo bus at -3.01 dB per side (constant power)."""
    assert abs(10.0 ** (K.S1_MONO_TO_STEREO_PAN_DB / 20.0) - np.sqrt(0.5)) < 1e-4
