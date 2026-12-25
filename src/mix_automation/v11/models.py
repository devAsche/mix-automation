"""Core data models for MIX Automation v11."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any

import numpy as np

# Version tags for planner logic and the space-send baseline calibration.
# space baseline v1 = before 2fb846b (Room/Plate send baseline raised by +2.0/+1.8 dB), v2 = after.
PLANNER_VERSION = "v11.1"
V11_2_PLANNER_VERSION = "v11.2-base"
V11_3_PLANNER_VERSION = "v11.3-dual"
SPACE_BASELINE_VERSION = 2
LEGACY_SPACE_BUMP_CUTOFF_ISO = "2026-12-18T21:24:00"

# Canonical 8-dimensional macro intent axis definitions: (name, low, high, default, label_ja)
MACRO_AXES: tuple[tuple[str, float, float, float, str], ...] = (
    ("depth_offset_db", -2.5, 2.0, 0.0, "奥行き・基準距離オフセット (dB)"),
    ("compression_tightness", -1.0, 1.0, 0.0, "コンプ内圧・密度"),
    ("tonal_warmth", -1.0, 1.0, 0.0, "声質の暖かさ (対オケ傾斜)"),
    ("presence_clarity", -1.0, 1.0, 0.0, "中域プレゼンスの芯"),
    ("saturation_drive", -1.0, 1.0, 0.0, "倍音サチュレーション傾向"),
    ("space_amount", -1.0, 1.0, 0.0, "空間の馴染み量"),
    ("space_brightness", -1.0, 1.0, 0.0, "空間の明るさ (対オケ拡散音場)"),
    ("distance_lock_strength", 0.0, 1.0, 0.65, "距離感ロック追従の強さ"),
)


@dataclass(frozen=True)
class V11MacroIntent:
    """8 interpretable continuous macro controls for human-in-the-loop optimization."""

    depth_offset_db: float = 0.0
    compression_tightness: float = 0.0
    tonal_warmth: float = 0.0
    presence_clarity: float = 0.0
    saturation_drive: float = 0.0
    space_amount: float = 0.0
    space_brightness: float = 0.0
    distance_lock_strength: float = 0.65

    def to_vector(self) -> np.ndarray:
        """Map to normalized [0, 1]^8 vector for Pairwise GP."""
        vals = []
        for name, lo, hi, _default, _lbl in MACRO_AXES:
            v = float(getattr(self, name))
            vals.append(float(np.clip((v - lo) / max(hi - lo, 1e-9), 0.0, 1.0)))
        return np.asarray(vals, dtype=np.float64)

    @classmethod
    def from_vector(cls, vec: np.ndarray) -> V11MacroIntent:
        """Construct from normalized [0, 1]^8 vector."""
        arr = np.asarray(vec, dtype=np.float64).ravel()
        if arr.size != len(MACRO_AXES):
            raise ValueError(f"Expected {len(MACRO_AXES)} macro dimensions, got {arr.size}")
        kwargs: dict[str, float] = {}
        for idx, (name, lo, hi, _default, _lbl) in enumerate(MACRO_AXES):
            u = float(np.clip(arr[idx], 0.0, 1.0))
            kwargs[name] = round(lo + u * (hi - lo), 4)
        return cls(**kwargs)

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> V11MacroIntent:
        kwargs = {}
        for name, lo, hi, default, _lbl in MACRO_AXES:
            val = float(data.get(name, default))
            kwargs[name] = float(np.clip(val, lo, hi))
        return cls(**kwargs)


# v11.3 switches (Opus plan / Carbon plan comparison). All off in every v11.0 - v11.2 preset.
V11_3_FLAG_NAMES: tuple[str, ...] = (
    "smart_intake",
    "non_destructive_ride_s1",
    "opus_local_ride",
    "carbon_backing_ride",
    "parallel_mid_sat",
    "parallel_mid_body",
    "light_serial_comp",
    "lowmid_snr_excess_eq",
    "space_diffuse_match_v2",
    "harmony_bus_polish",
)
# Switches whose processing is not written yet (none since stage 3). Turning one on changes nothing except that the
# render log and the CLI say so; a new switch is listed here until its processing lands.
V11_3_PENDING_FLAGS: tuple[str, ...] = ()

# Every switch added after v11.1 (all off in the dataclass default)
V11_2_FLAG_NAMES: tuple[str, ...] = (
    *V11_3_FLAG_NAMES,
    "harmony_level_budget",
    "harmony_role_staging",
    "harmony_lanes",
    "syllable_ride",
    "graph_first_parity",
    "formant_aware_resonance",
    "deesser_target_calibration",
    "mid_occupancy_v2",
    "hpf_jnd_rule",
)


@dataclass(frozen=True)
class V11FeatureFlags:
    """Reversible switches. Defaults = v11.1; `legacy_v11_0()` = v11.0; `v11_2_base()` = v11.2 M4.

    v11.2 M4 switches (all off by default, see docs/V11_2_M4_BASE.md):
      graph_first_parity: the Python render executes exactly the Studio One mixer graph it exports
        (no Python-only gains, full-band inline saturation, Persistent Q on FX returns, Studio One
        native sidechain-compressor ducking, automation pre-bus / placement on the Vocal Bus fader,
        master push through Wave Breaker drive).
      formant_aware_resonance: only resonances that also appear in fricative frames (fixed mic /
        room colour) are cut; sung formants are never notched; Soothe2 follows the verified severity.
      deesser_target_calibration: RX De-ess threshold calibrated on the take over its real range.
      mid_occupancy_v2: backing vocal-band occupancy measured above the bass region.
      hpf_jnd_rule: HPF cutoff from the singer's low F0 so the fundamental loses < 1 JND.
    v11.2 M5 switch:
      syllable_ride: pre-compression syllable ride toward the phrase median (strength = plan.ride_strength),
        printed into the Lead WAV of the .song with a muted unridden backup track.
    v11.2 harmony switch (part of v11_2_base; no effect on songs without harmony stems):
      harmony_lanes: every non-lead vocal stem becomes a fader-only track (centre pan, no inserts) on a
        Harmony Bus -> Main, placed under the Lead by a fixed interval. Before this the v11 engine dropped them.
      harmony_role_staging (needs harmony_lanes): per-lane HPF from the lane's own lowest notes; octave-below
        lanes on a Harmony Center bus, all other lanes on a Harmony Wide bus whose widener is as wide as a mono
        fold-down allows (<= 1 JND loss). Won the 2026-12-20 blind test. See docs/V11_2_HARMONY_LANES.md.
      harmony_level_budget (needs harmony_lanes): the common harmony level is the one at which the lead's
        vowel audibility drops by HARMONY_LEAD_LOSS_DB (the REL constants only balance the lanes).
    v11.3 switches (all off by default; the graph switches need graph_first_parity):
      smart_intake: off-vocal found by sound when its name does not say so, one copy of every recording, one
        coherent lead take (v11_2/intake.py).
      non_destructive_ride_s1: the pre-comp ride is the volume lane of a "Vocal Raw" track feeding a "Vocal Lead"
        bus instead of being printed into the WAV.
      parallel_mid_sat: the planned saturator leaves the lead inserts and runs band-limited on an "FX Mid Sat" channel.
      parallel_mid_body: "FX Mid Body" channel (band-pass, fast compressor, the planned saturator if any, low-pass).
      opus_local_ride (needs syllable_ride): the M5 ride decided from the audio around each syllable only, so an excerpt
        and the whole song get the same gains, with every syllable at the gain planned for it (v11_2/ride.py).
      lowmid_snr_excess_eq: low-mid cuts and presence lift from the voice against its own backing, above the singer's body
        floor, instead of the fixed 185 / 440 Hz rules (v11_2/tonal.py).
      space_diffuse_match_v2: send levels corrected for tail brightness, recorded room and depth; the lead's distance lane
        follows whole bars, takes the main arrangement as reference and has a soft limit (v11_2/space.py).
      carbon_backing_ride (needs syllable_ride, wins over opus_local_ride): the ride follows voice over backing in the
        intelligibility core, reaches murmured words and vowel tails, and leaves breaths and rests alone (v11_2/ride.py).
      light_serial_comp: wider micro-dynamics target and low gain-reduction ceilings on the lead inserts, a transparent
        leveller unless the song asks for the optical one, at most 1 dB of bus glue (planner.py).
      harmony_bus_polish (needs harmony_lanes): pocket EQ, compressor and de-esser on every harmony bus; the common
        harmony level moves from the lane faders to the bus faders.
    """

    f0_adaptive_hpf: bool = True
    dynamic_onset_tamer: bool = True
    dynamic_lowmid_tamer: bool = True
    onset_based_comp1_attack: bool = True
    space_anchor_version_align: bool = True
    graph_first_parity: bool = False
    formant_aware_resonance: bool = False
    deesser_target_calibration: bool = False
    mid_occupancy_v2: bool = False
    hpf_jnd_rule: bool = False
    syllable_ride: bool = False
    harmony_lanes: bool = False
    harmony_role_staging: bool = False
    harmony_level_budget: bool = False
    smart_intake: bool = False
    non_destructive_ride_s1: bool = False
    opus_local_ride: bool = False
    carbon_backing_ride: bool = False
    parallel_mid_sat: bool = False
    parallel_mid_body: bool = False
    light_serial_comp: bool = False
    lowmid_snr_excess_eq: bool = False
    space_diffuse_match_v2: bool = False
    harmony_bus_polish: bool = False

    @classmethod
    def legacy_v11_0(cls) -> V11FeatureFlags:
        return cls(**{f.name: False for f in fields(cls)})

    @classmethod
    def v11_2_base(cls) -> V11FeatureFlags:
        """v11.2 M4: v11.1 minus the HF onset tamer and F0 HPF clamp, plus the M4 switches.

        ``mid_occupancy_v2`` stays off: the corrected occupancy saturates the v11 0..1 mapping (measured
        and reported only until the low-mid logic moves to the X percept in M7).
        """
        return cls(
            f0_adaptive_hpf=False,
            dynamic_onset_tamer=False,
            dynamic_lowmid_tamer=True,
            onset_based_comp1_attack=True,
            space_anchor_version_align=True,
            graph_first_parity=True,
            formant_aware_resonance=True,
            deesser_target_calibration=True,
            mid_occupancy_v2=False,
            hpf_jnd_rule=True,
            harmony_lanes=True,
            harmony_role_staging=True,
            harmony_level_budget=True,
        )

    @classmethod
    def v11_2_m5(cls) -> V11FeatureFlags:
        """v11.2-base plus the M5 pre-compression syllable ride."""
        return replace(cls.v11_2_base(), syllable_ride=True)

    @property
    def is_v11_2(self) -> bool:
        return any(getattr(self, name) for name in V11_2_FLAG_NAMES)

    @property
    def is_v11_3(self) -> bool:
        return any(getattr(self, name) for name in V11_3_FLAG_NAMES)

    @property
    def pending(self) -> tuple[str, ...]:
        """Switches that are on although their processing does not exist yet."""
        return tuple(n for n in V11_3_FLAG_NAMES if n in V11_3_PENDING_FLAGS and getattr(self, n))

    @property
    def ignored_without_graph_first(self) -> tuple[str, ...]:
        """Graph switches that are on but have no effect because graph_first_parity is off."""
        if self.graph_first_parity:
            return ()
        names = ("non_destructive_ride_s1", "parallel_mid_sat", "parallel_mid_body")
        return tuple(n for n in names if getattr(self, n))

    def to_dict(self) -> dict[str, bool]:
        return {f.name: bool(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> V11FeatureFlags:
        defaults = cls()
        return cls(**{f.name: bool(data.get(f.name, getattr(defaults, f.name))) for f in fields(cls)})


def default_feature_flags() -> V11FeatureFlags:
    """Behaviour used when no flags are given: v11.2-base (M4.1), chosen in the 2026-12-19 blind tests.

    `V11FeatureFlags()` (the dataclass default) stays v11.1 so saved flag dicts keep their meaning.
    """
    return V11FeatureFlags.v11_2_base()


@dataclass(frozen=True)
class DistanceCueWeights:
    """Learnable perceptual weights for the 4 auditory distance cues.

    All weights are non-negative and normalized to sum to 1.0.
    Updated incrementally from user blind A/B preference feedback.
    """

    mid_margin: float = 0.40          # 300Hz-3.5kHz vowel-core masking margin above backing
    hf_forward: float = 0.25          # 3.5-9kHz consonant/transient protrusion above backing
    micro_instability: float = 0.20   # 100ms P90-P10 syllable-to-syllable depth wobble
    spatial_dryness: float = 0.15     # Direct-to-diffuse deviation from backing ambience

    def normalized(self) -> DistanceCueWeights:
        vals = np.maximum(
            np.asarray(
                [self.mid_margin, self.hf_forward, self.micro_instability, self.spatial_dryness],
                dtype=np.float64,
            ),
            0.02,
        )
        vals = vals / float(np.sum(vals))
        return DistanceCueWeights(
            mid_margin=round(float(vals[0]), 4),
            hf_forward=round(float(vals[1]), 4),
            micro_instability=round(float(vals[2]), 4),
            spatial_dryness=round(float(vals[3]), 4),
        )

    def to_dict(self) -> dict[str, float]:
        return asdict(self.normalized())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DistanceCueWeights:
        return cls(
            mid_margin=float(data.get("mid_margin", 0.40)),
            hf_forward=float(data.get("hf_forward", 0.25)),
            micro_instability=float(data.get("micro_instability", 0.20)),
            spatial_dryness=float(data.get("spatial_dryness", 0.15)),
        ).normalized()


@dataclass(frozen=True)
class VocalDiagnosis:
    """Objective acoustic diagnosis of the raw lead vocal take (mic + performance)."""

    active_ratio: float
    active_lufs: float
    crest_db: float                      # P99 - RMS on active frames
    micro_dyn_p90_p10_db: float          # 100ms short-term loudness spread
    macro_swing_p95_p15_db: float        # 1.0s phrase/section dynamic swing
    syllable_rate_hz: float              # Estimated onset/syllable speed (events/s)
    vowel_frame_ratio: float             # Fraction of active frames classified as vowel-core
    sibilant_frame_ratio: float          # Fraction of active frames classified as sibilant/fricative
    # Relative dB vs core_mid (750-2000 Hz = 0 dB) on VOWEL frames
    band_rel_db: dict[str, float]
    # Deviation from neutral human vocal physiological corridor (LTASS) in dB (+ = excess, - = deficient)
    ltass_dev_db: dict[str, float]
    sibilance_excess_db: float           # Sibilant-frame 5-9.5kHz peak excess over vowel core
    resonance_severity_db: float         # Max 1/6-oct narrowband peak prominence (180-4500 Hz)
    resonance_peaks_hz: tuple[tuple[float, float], ...]  # (freq_hz, prominence_db)
    mic_character: str                   # "dark_muffled" | "neutral" | "bright_harsh" | "boxy_roomy"
    harmonic_density: float              # 0..1 spectral richness / natural grit of the voice
    # --- Stage 1 measurement extensions (optional; defaults keep old construction / JSON compatible) ---
    f0_p5_hz: float = 0.0                # Lower 5th-percentile F0 on voiced vowel frames (0 = not measured)
    onset_ratio_hf_db: float = 0.0       # Median 2-8 kHz onset/vowel-body energy ratio (dB)
    onset_ratio_hf_p80_db: float = 0.0   # P80 of the same HF onset ratio (dB)
    onset_ratio_bb_db: float = 0.0       # Median K-weighted broadband onset/vowel-body ratio (dB)
    onset_ratio_bb_p80_db: float = 0.0   # P80 of the same broadband onset ratio (dB)
    # VOCAL_BANDS relative dB vs vowel-frame 300-3000 Hz summed power (= 0 dB)
    broadband_ref_band_rel_db: dict[str, float] = field(default_factory=dict)
    # --- v11.2 M4 extensions (optional; defaults keep old JSON compatible) ---
    f0_p10_hz: float = 0.0               # P10 F0 of voiced frames (0 = not measured)
    hpf_jnd_hz: float = 0.0              # HPF cutoff keeping the lowest notes within 1 JND (0 = not measured)
    fixed_resonance_peaks_hz: tuple[tuple[float, float], ...] = ()  # resonances also present in fricatives
    fixed_resonance_severity_db: float = 0.0


@dataclass(frozen=True)
class BackingDiagnosis:
    """Objective acoustic & diffuse-field spatial diagnosis of the stereo backing track."""

    integrated_lufs: float
    active_crest_db: float               # Crest on top-40% energetic frames
    micro_tightness_p90_p10_db: float    # 100ms spread on top-40% frames (smaller = tighter wall)
    packing_density: float               # 0..1 overall wall-of-sound density
    mid_occupancy: float                 # 0..1 vocal-band (400-3500 Hz) crowding
    spectral_tilt_db_per_oct: float      # Negative = warm/dark, less negative/positive = bright/crisp
    brightness_centroid_hz: float        # ERB-weighted spectral centroid
    backing_band_rel_db: dict[str, float]
    harmonic_grit: float                 # 0..1 distortion/synth-wall density
    # Diffuse-field space extraction (separated from panned dry instruments via L/R coherence)
    diffuse_energy_ratio: float          # 0..1 fraction of stereo energy that is low-coherence diffuse
    diffuse_brightness_hz: float         # Spectral centroid of the diffuse ambience alone
    diffuse_lpf_80pct_hz: float          # Frequency containing 80% of diffuse ambience energy
    diffuse_width_sm_db: float           # Side/Mid ratio of diffuse component
    blind_rt60_s: float                  # Ratnam blind RT60 estimate (clamped, NaN-safe)
    gap_ratio: float                     # Fraction of frames with rhythmic/pause decay openings
    space_confidence: float              # 0..1 trust in backing space measurement
    backing_archetype: str               # "sparse_acoustic" | "warm_band" | "dense_rock_wall" | "bright_pop_electronic"
    mid_occupancy_v2: float = -1.0       # v11.2: 400-3500 Hz share of 110 Hz+ power (-1 = not measured)


@dataclass(frozen=True)
class LowmidSnrDiagnosis:
    """Voice against backing on the sung vowels, per ERB band (v11_2/tonal.py). Independent of both levels."""

    n_syllables: int
    f0_p10_hz: float
    f_floor_hz: float                    # voice body floor: 2 * F0_p10 - ERB / 2; no cut reaches below it
    f_cross_hz: float                    # low-mid / intelligibility core
    f_sib_lo_hz: float                   # upper end of the core: where sibilants begin
    x_excess_db: float                   # how much more the low-mids stand over the backing than the core does
    x_persistent_db: float               # the part of it that most syllables have
    x_center_hz: float
    x_width_oct: float
    presence_pocket_hz: float            # least crowded backing band for a presence lift (0 = none)


@dataclass(frozen=True)
class SongDiagnosis:
    """Combined vocal + backing diagnosis used by the Dynamic Chain Planner."""

    song_name: str
    sr: int
    duration_s: float
    tempo_bpm: float
    vocal: VocalDiagnosis
    backing: BackingDiagnosis
    # Derived bidirectional tonal deltas (dB) requested to reconcile vocal physiology & backing tilt
    tonal_target_delta_db: dict[str, float]
    notes: tuple[str, ...] = ()
    # --- v11.3 extensions (used only by lowmid_snr_excess_eq / space_diffuse_match_v2) ---
    lowmid_snr: LowmidSnrDiagnosis | None = None  # None = not measured
    recorded_decay_db_per_s: float = 0.0          # release rate of the take, 60 / RT60 of its room (0 = not measured)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PluginStageSpec:
    """One dynamically chosen plugin slot in the planned vocal/bus/FX chain."""

    slot_id: str                         # e.g. "pre_eq", "comp_1", "comp_2", "sat", "post_eq", "deess"
    role: str                            # Functional role description
    plugin_key: str                      # Verified key in plugin_registry.py
    channel: str                         # Target Studio One channel ("Vocal_Lead", "Vocal_Bus", etc.)
    reason: str                          # Human-readable rationale why this plugin was chosen
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SpacePlan:
    """Dynamic spatial plan derived from backing diffuse-field analysis + lyric density."""

    room_plugin: str                     # "phoenix_verb" | "none"
    room_send_db: float
    room_decay_s: float
    room_predelay_ms: float
    room_hpf_hz: float
    room_lpf_hz: float
    plate_plugin: str                    # "exponential_r2" | "rev_plate_140" | "none"
    plate_send_db: float
    plate_decay_s: float
    plate_predelay_ms: float
    plate_hpf_hz: float
    plate_lpf_hz: float
    plate_duck_db: float
    delay_plugin: str                    # "waves_h_delay" | "khs_dual_delay" | "none"
    delay_send_db: float
    delay_lpf_hz: float
    delay_hpf_hz: float
    confidence_used: float
    rationale: str


@dataclass(frozen=True)
class ChainPlan:
    """Complete dynamically selected plugin chain and acoustic targets for a song."""

    song_name: str
    comp_stage_count: int                # 1, 2, or 3 dynamically selected
    saturation_enabled: bool
    pre_surgical_enabled: bool
    soothe_enabled: bool
    deesser_enabled: bool
    backing_ducking_enabled: bool        # OFF by default (vocal-first discipline)
    target_output_micro_dyn_db: float    # Target 100ms P90-P10 after compression chain
    target_mid_margin_db: float          # Target vowel-core mid margin vs backing
    max_automation_db: float             # Hard bound (<= 3.0 dB)
    max_slew_db_per_s: float             # Smoothness bound (<= 1.2 dB/s)
    lead_stages: tuple[PluginStageSpec, ...]
    bus_stages: tuple[PluginStageSpec, ...]
    master_stages: tuple[PluginStageSpec, ...]
    space: SpacePlan
    macro_intent: V11MacroIntent
    summary_lines: tuple[str, ...]
    planner_version: str = PLANNER_VERSION
    space_baseline_version: int = SPACE_BASELINE_VERSION
    feature_flags: V11FeatureFlags = field(default_factory=V11FeatureFlags)
    ride_strength: float = 0.0          # v11.2 M5: share of syllable deviation removed before the comps
    extra_params: dict[str, Any] = field(default_factory=dict)  # v11.3 recipe overrides, e.g. {"parallel_mid": {...}}
    parallel_mid_band_hz: tuple[float, float] | None = None     # v11.3 FX Mid Body edges from the singer (None: the default band)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DistanceTelemetry:
    """Measured multi-cue auditory distance metrics for a rendered mix."""

    mid_margin_db: float
    hf_forward_db: float
    micro_instability_db: float
    spatial_dryness_db: float
    composite_distance_score: float      # Lower = better aligned with target distance
    distance_stability_std_db: float     # Phrase-to-phrase distance wobble
    k_vi_lu: float                       # Reference K-weighted Vocal - Inst LU (diagnostic only)
    automation_min_db: float
    automation_max_db: float
    cue_weights: DistanceCueWeights
    # --- Stage 1 measurement extensions (optional; diagnostic only, not used by the score) ---
    onset_ratio_hf_db: float = 0.0       # Processed-dry median HF onset/body ratio (dB)
    onset_ratio_bb_db: float = 0.0       # Processed-dry median broadband onset/body ratio (dB)
    chain_onset_gain_hf_db: float = 0.0  # Processed - raw HF onset ratio (latency-aligned)
    chain_onset_gain_bb_db: float = 0.0  # Processed - raw broadband onset ratio (latency-aligned)
    wet_ratio_active_db: float = 0.0     # 10log10(E_wet / E_dry) on singing-active samples
    wet_ratio_gap_db: float = 0.0        # 10log10(E_wet_gap / E_dry_active) on rests / gaps
    spatial_dryness_direct_db: float = 0.0  # Direct-measured counterpart of spatial_dryness_db

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class V11RenderResult:
    """Outputs and diagnostics from a v11 render (slice or full song)."""

    song_name: str
    out_dir: str
    mix_wav: str
    vocal_bus_wav: str
    song_path: str | None
    diagnosis: SongDiagnosis
    plan: ChainPlan
    distance: DistanceTelemetry
    stage_log: list[dict[str, Any]]
    s1_issues: list[str]
    elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "song_name": self.song_name,
            "out_dir": self.out_dir,
            "mix_wav": self.mix_wav,
            "vocal_bus_wav": self.vocal_bus_wav,
            "song_path": self.song_path,
            "diagnosis": self.diagnosis.to_dict(),
            "plan": self.plan.to_dict(),
            "distance": self.distance.to_dict(),
            "stage_log": self.stage_log,
            "s1_issues": self.s1_issues,
            "elapsed_s": round(self.elapsed_s, 2),
        }
