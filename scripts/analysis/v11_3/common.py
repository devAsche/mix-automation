"""Shared pieces of the v11.3 evidence scripts (docs/V11_3_PLAN.md, appendix A).

Everything is written to data/processed/v11_3 (not committed); existing outputs and profiles are only read.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
WORK = Path(os.environ.get("V11_3_WORK", ROOT / "data" / "processed" / "v11_3"))  # the renders need several GB
LEDGER = ROOT / "docs" / "evaluations" / "ear_ledger.jsonl"
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)  # the engine reads profiles/ relative to the repository root

# The hold-out songs (心做し, ラブ&デストロイ) are only ever opened by intake_audit.py.
SONGS = {
    "snow mile": ROOT / "data/raw/snow mile",
    "エバ": ROOT / "data/raw/エバ",
    "Fall in Love": ROOT / "data/raw/Fall in Love",
    "シックスフィートアンダー": ROOT / "data/raw/シックスフィートアンダー",
    "demon retake": ROOT / "data/v11_inputs/20261219_retake/demon's shot",
}
# Renders use the macro intent and cue weights of the judged M5 render, where one exists.
JUDGED_AS = {"snow mile": "snow mile", "エバ": "エバ", "demon retake": "demon's shot"}


def ledger() -> list[dict]:
    return [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines() if line.strip()]


def vocal_pairs() -> list[dict]:
    """Judged pairs that differ in the lead vocal chain (the two harmony pairs are left out)."""
    return [r for r in ledger() if not r["id"].split("/")[-1].startswith("harmony")]


def load_json(name: str) -> dict:
    p = WORK / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def save_json(name: str, data: dict) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / name).write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def k_power(x: np.ndarray, sr: int) -> np.ndarray:
    """K-weighted instantaneous power, mean of the channels (2xN or N in, N out)."""
    from mix_automation.v8 import dsp as v8_dsp

    a = np.asarray(x, dtype=np.float64)
    a = np.stack([a, a]) if a.ndim == 1 else a
    return np.mean(np.asarray(v8_dsp.k_weight(a, sr)) ** 2, axis=0)


def db(p: np.ndarray | float) -> np.ndarray:
    return 10.0 * np.log10(np.asarray(p, dtype=np.float64) + 1e-14)


def inst_gain_db(report: dict) -> float:
    return next(float(s["inst_in_gain_db"]) for s in report["stage_log"] if s.get("stage") == "gain_staging")


def sung_mask(syl_map, n: int, sr: int) -> np.ndarray:  # type: ignore[no-untyped-def]
    m = np.zeros(n, dtype=bool)
    for s in syl_map.syllables:
        m[max(0, round(s.onset_s * sr)): min(n, round(s.end_s * sr))] = True
    return m


def ramped(env: np.ndarray, sr: int, ms: float) -> np.ndarray:
    """Smooth a gain or mask with a Hann window of ``ms``."""
    from scipy import signal

    n = max(3, round(ms / 1000 * sr)) | 1
    w = np.hanning(n + 2)[1:-1]
    return signal.fftconvolve(env, w / w.sum(), mode="same")


def judged_intent(song: str):  # type: ignore[no-untyped-def]
    """(intent, cue weights) of the judged M5 render of ``song``; (None, None) if the song was never judged."""
    from mix_automation.v11.models import DistanceCueWeights, V11MacroIntent

    p = ROOT / "data/outputs_v11/verify_v11_2_m4" / JUDGED_AS.get(song, "-") / "v11_2_m5_ride100/v11_report.json"
    if not p.exists():
        return None, None
    rep = json.loads(p.read_text(encoding="utf-8"))
    return V11MacroIntent.from_dict(rep["plan"]["macro_intent"]), DistanceCueWeights.from_dict(rep["distance"]["cue_weights"])


def warm_pool():  # type: ignore[no-untyped-def]
    """Plugin pool that keeps every instance alive. The three plugins v11 always reloads are put back to their
    factory state before each reuse (render_time.py measures how exact that is)."""
    from mix_automation.config.plugin_registry import get_plugin_map
    from mix_automation.v8 import chain as v8_chain
    from mix_automation.v11 import dsp_core

    class WarmPool(dsp_core.PluginPool):
        def __init__(self) -> None:
            super().__init__(enabled=True)
            self._kept: dict = {}

        def acquire(self, plugin_key: str):  # type: ignore[no-untyped-def]
            if plugin_key in self._kept:
                plug, rec, factory = self._kept[plugin_key]
                if plugin_key in dsp_core._NO_CACHE_KEYS:
                    plug.raw_state = factory
                return plug, dict(rec)
            plug, rec = v8_chain.load_stage_plugin(get_plugin_map()[plugin_key])
            self._kept[plugin_key] = (plug, dict(rec), plug.raw_state)
            return plug, dict(rec)

    return WarmPool()
