"""v10 Orthogonal & Veto-Gated Auto-Mix Engine (reversible, strictly isolated from v9)."""

from mix_automation.v10.chain import V10ChainConfig
from mix_automation.v10.engine import V10_VERSION, run_v10_automix_for_song
from mix_automation.v10.preprocess import Layer0Config, preprocess_lead_takes_layer0
from mix_automation.v10.s1_export import export_v10_song
from mix_automation.v10.tone_space import (
    ContinuousSpacePlan,
    OrthogonalEQPlan,
    apply_inst_mid_pocket,
    design_continuous_space_plan,
    solve_orthogonal_vocal_eq,
)
from mix_automation.v10.veto_gate import (
    VetoReport,
    VetoThresholds,
    VetoViolation,
    diagnose_raw_inputs_ood,
    evaluate_v10_veto_gate,
)

__all__ = [
    "V10_VERSION",
    "ContinuousSpacePlan",
    "Layer0Config",
    "OrthogonalEQPlan",
    "V10ChainConfig",
    "VetoReport",
    "VetoThresholds",
    "VetoViolation",
    "apply_inst_mid_pocket",
    "design_continuous_space_plan",
    "diagnose_raw_inputs_ood",
    "evaluate_v10_veto_gate",
    "export_v10_song",
    "preprocess_lead_takes_layer0",
    "run_v10_automix_for_song",
    "solve_orthogonal_vocal_eq",
]
