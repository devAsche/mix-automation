"""Unit tests for v10 active-excerpt calibration helper."""

from __future__ import annotations

import math

import numpy as np

from mix_automation.v10.chain import _extract_active_calib_excerpt

SR = 44100


def test_excerpt_passthrough_for_short_signal():
    x = np.sin(2.0 * math.pi * 440.0 * np.arange(int(20.0 * SR)) / SR).astype(np.float32)
    ex = _extract_active_calib_excerpt(x, SR, target_s=35.0)
    assert len(ex) == len(x)
    assert np.allclose(ex, x)


def test_excerpt_selects_active_segments_preserves_peak_and_stereo_shape():
    dur_s = 180.0
    n = int(dur_s * SR)
    t = np.arange(n, dtype=np.float64) / SR
    x = np.zeros(n, dtype=np.float64)
    # Active singing regions with silence gaps (intro/interlude/outro)
    for a, b, amp in [(15.0, 55.0, 0.12), (80.0, 125.0, 0.22), (140.0, 170.0, 0.18)]:
        s0, s1 = int(a * SR), int(b * SR)
        x[s0:s1] = amp * np.sin(2.0 * math.pi * 260.0 * t[s0:s1])
    # Inject a unique global peak inside a specific chunk (at 102.5s)
    peak_idx = int(102.5 * SR)
    x[peak_idx] = 0.85

    ex_mono = _extract_active_calib_excerpt(x.astype(np.float32), SR, target_s=35.0, seg_s=5.0)
    assert ex_mono.ndim == 1
    assert 30.0 * SR <= len(ex_mono) <= 36.0 * SR
    assert float(np.max(np.abs(ex_mono))) >= 0.84, "Global peak chunk must be preserved for limiter calibration"

    st = np.stack([x, 0.8 * x], axis=0).astype(np.float32)
    ex_st = _extract_active_calib_excerpt(st, SR, target_s=35.0, seg_s=5.0)
    assert ex_st.ndim == 2 and ex_st.shape[0] == 2
    assert ex_st.shape[1] == len(ex_mono)
    assert np.all(np.isfinite(ex_st))
