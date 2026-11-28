"""R5b 1' (spec_1prime.md 6 章): does a reused Waves instance render like a fresh load?

    .venv\\Scripts\\python.exe scripts\\analysis\\waves_reuse_check.py

For RCompressor and CLA-76 (WaveShell 14.12) the same 4 s vocal-like test signal A is rendered with
setting S1 by
  (a) a fresh load,
  (b) the same instance after rendering a different signal B with a different setting S2 and setting S1 again,
  (c) a second fresh load (load-to-load determinism),
through chain.run_plugin (reset=True, as every v8 stage). Prints the null (difference energy relative to
(a), dB) as a short table; "bit" = bit-identical.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import SR, print_table  # noqa: E402

SETTINGS = {
    "waves_rcomp": ({"threshold": -24.0, "ratio": 3.0, "attack": 16.0, "release": 160.0, "gain": 3.0},
                    {"threshold": -6.0, "ratio": 8.0, "attack": 1.0, "release": 2000.0, "gain": -6.0}),
    "waves_cla76": ({"input": -20.0, "attack": 3.0, "release": 4.0},
                    {"input": -2.0, "attack": 7.0, "release": 1.0}),
}


def test_signals() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    t = np.arange(4 * SR) / SR
    env = np.clip(np.sin(2 * np.pi * 0.7 * t), 0, None) ** 0.5
    a = sum(np.sin(2 * np.pi * 196 * k * t) / k for k in range(1, 10)) * env * 0.15
    b = rng.standard_normal(len(t)) * 0.3 * (t > 1.0)
    return a.astype(np.float32), b.astype(np.float32)


def _null_db(ref: np.ndarray, y: np.ndarray) -> str:
    if np.array_equal(ref, y):
        return "bit"
    return f"{10 * np.log10(np.sum((y - ref) ** 2) / (np.sum(ref ** 2) + 1e-30) + 1e-30):.1f}"


def main() -> int:
    from pedalboard import load_plugin

    from mix_automation.config.plugin_registry import get_plugin_map
    from mix_automation.dsp.vst3_adapter import set_vst3_param_strict
    from mix_automation.v8.chain import run_plugin

    a, b = test_signals()
    rows = []
    for key, (s1, s2) in SETTINGS.items():
        spec = get_plugin_map()[key]

        def load(spec=spec):
            return load_plugin(str(spec.loadable_path), plugin_name=spec.plugin_name)

        def render(plug, x, s):
            for k, v in s.items():
                set_vst3_param_strict(plug, k, v)
            return run_plugin(plug, x, SR)

        p = load()
        ya = render(p, a, s1)
        render(p, b, s2)
        yb = render(p, a, s1)
        yc = render(load(), a, s1)
        rows.append([spec.plugin_name, _null_db(ya, yb), _null_db(ya, yc)])
    print_table(["plugin", "reused after other signal+setting (dB)", "second fresh load (dB)"], rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
