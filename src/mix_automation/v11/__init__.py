"""MIX Automation v11 — Ear-Grounded Dynamic-Chain Clean Core.

Architecture principles (see docs/V11_ARCHITECTURE_AND_CONTEXT.md):
1. Bidirectional tonal targets derived from human vocal physiology (LTASS) x backing ERB tilt.
2. Dynamic plugin & chain planning driven by acoustic diagnosis (1-3 comp stages, conditional
   saturation, conditional pre/post EQ, conditional de-esser — never a rigid fixed chain).
3. Vocal-first mixing discipline (backing ducking OFF by default; optional light finishing only).
4. Multi-cue perceived auditory distance model with learnable human-ear weights.
5. Diffuse-field backing space analysis + blind RT60 + confidence-weighted fallback.
6. Human-in-the-loop Preferential Bayesian Optimization (Pairwise GP) on fast A/B slices.
"""

from mix_automation.v11.models import (
    BackingDiagnosis,
    ChainPlan,
    DistanceCueWeights,
    DistanceTelemetry,
    PluginStageSpec,
    SongDiagnosis,
    SpacePlan,
    V11MacroIntent,
    V11RenderResult,
    VocalDiagnosis,
)

__all__ = [
    "BackingDiagnosis",
    "ChainPlan",
    "DistanceCueWeights",
    "DistanceTelemetry",
    "PluginStageSpec",
    "SongDiagnosis",
    "SpacePlan",
    "V11MacroIntent",
    "V11RenderResult",
    "VocalDiagnosis",
]
