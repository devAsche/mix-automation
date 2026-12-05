"""Unit tests for v9.13.0 post-assembly joint polish & loudness-matched pretrained audit."""

from __future__ import annotations

import numpy as np

from mix_automation.v9 import macro_polish as mp
from mix_automation.v9 import perceptual_metrics as pm

SR = 44100


def _make_vocal(dur_s: float = 4.0, f0: float = 260.0) -> np.ndarray:
    t = np.arange(round(dur_s * SR)) / SR
    tone = sum(np.sin(2.0 * np.pi * f0 * k * t) / (k**1.1) for k in range(1, 14))
    env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 2.0 * t)
    return (0.12 * tone * env).astype(np.float32)


def test_post_assembly_joint_polish_tucks_dry_space_and_respects_bounds():
    rng = np.random.default_rng(707)
    n = 4 * SR
    lead = _make_vocal(4.0, f0=260.0)
    inst = rng.standard_normal((2, n)).astype(np.float32) * 0.06
    # Start too dry (high DRR)
    sends = {
        "room": rng.standard_normal((2, n)).astype(np.float32) * 0.008,
        "plate": rng.standard_normal((2, n)).astype(np.float32) * 0.006,
    }
    adj_sends, lvl_delta, info = mp.solve_post_assembly_joint_polish(
        lead,
        sends,
        inst,
        SR,
        target_k_vi_lu=0.70,
        backing_density=0.35,
    )
    assert info["enabled"] is True
    assert -0.65 <= lvl_delta <= 0.65
    assert info["after"]["drr_db"] < info["before"]["drr_db"] - 1.0
    assert adj_sends["room"].shape == sends["room"].shape


def test_loudness_match_stereo_equalizes_different_master_lufs():
    rng = np.random.default_rng(808)
    n = 3 * SR
    base = rng.standard_normal((2, n)).astype(np.float32) * 0.08
    hot = np.clip(base * 2.2, -0.95, 0.95).astype(np.float32)
    soft = (base * 0.45).astype(np.float32)

    m_hot = pm._loudness_match_stereo(hot, SR, target_lufs=-14.0)
    m_soft = pm._loudness_match_stereo(soft, SR, target_lufs=-14.0)
    r_hot = float(np.sqrt(np.mean(m_hot**2)))
    r_soft = float(np.sqrt(np.mean(m_soft**2)))
    assert abs(20.0 * np.log10((r_hot + 1e-12) / (r_soft + 1e-12))) < 0.6
