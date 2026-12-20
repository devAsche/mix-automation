"""v11.2 numeric constant ledger (P / D / A / E layers).

Every numeric value used by ``mix_automation.v11_2`` signal code is defined here, once, with its
layer and its reason for existing (see docs/V11_2_ARCHITECTURE_DESIGN.md, chapter 6):

- **P** (physiology / physics / standards): fixed across songs and singers, cited.
- **D** (derived): never a fixed number. The ledger documents the derivation rule; the value is
  computed from the signal at run time by the function named in ``DERIVATIONS``.
- **A** (aesthetic coordinates theta): what physics cannot decide; learned from the user's ears.
- **E** (engineering resolution): frame sizes, tail fractions, convergence settings. A value may
  only be E when moving it by +/-50 % changes the measured percept *differences* between two
  renders by less than a JND (checked by ``tests/test_v11_2_perceptual.py``).

``tests/test_v11_2_constants_lint.py`` rejects numeric literals in any other v11_2 module, apart
from trivial mathematical constants (0, 1, 2, 0.5, 10, 20, -1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Layer = Literal["P", "D", "A", "E"]


@dataclass(frozen=True)
class LedgerEntry:
    name: str
    value: float | tuple[float, ...]
    layer: Layer
    unit: str
    rationale: str


LEDGER: dict[str, LedgerEntry] = {}


def _reg(name: str, value, layer: Layer, unit: str, rationale: str):  # type: ignore[no-untyped-def]
    if name in LEDGER:
        raise ValueError(f"duplicate ledger entry {name}")
    LEDGER[name] = LedgerEntry(name=name, value=value, layer=layer, unit=unit, rationale=rationale)
    return value


# ---------------------------------------------------------------------------------------------
# P layer: auditory physiology, psychoacoustic standards
# ---------------------------------------------------------------------------------------------
ERB_RATE_SCALE = _reg(
    "ERB_RATE_SCALE", 21.4, "P", "Cam", "ERB-number(f) = 21.4 log10(4.37 f/kHz + 1); Glasberg & Moore 1990"
)
ERB_FREQ_COEF_PER_KHZ = _reg(
    "ERB_FREQ_COEF_PER_KHZ", 4.37, "P", "1/kHz", "ERB(f) = 24.7 (4.37 f/kHz + 1); Glasberg & Moore 1990"
)
ERB_BW_AT_ZERO_HZ = _reg("ERB_BW_AT_ZERO_HZ", 24.7, "P", "Hz", "ERB(f) = 24.7 (4.37 f/kHz + 1); Glasberg & Moore 1990")
HZ_PER_KHZ = _reg("HZ_PER_KHZ", 1000.0, "P", "Hz/kHz", "unit conversion")

# ANSI S3.5-1997 (R2017), Table 3: one-third-octave band importance, average speech.
SII_THIRD_OCT_CENTERS_HZ = _reg(
    "SII_THIRD_OCT_CENTERS_HZ",
    (160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0,
     1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0),
    "P", "Hz", "ANSI S3.5-1997 Table 3 band centre frequencies",
)
SII_THIRD_OCT_IMPORTANCE = _reg(
    "SII_THIRD_OCT_IMPORTANCE",
    (0.0083, 0.0095, 0.0150, 0.0289, 0.0440, 0.0578, 0.0653, 0.0711, 0.0818,
     0.0844, 0.0882, 0.0898, 0.0868, 0.0844, 0.0771, 0.0527, 0.0364, 0.0185),
    "P", "-", "ANSI S3.5-1997 Table 3 band importance (average speech, sums to 1.0)",
)
THIRD_OCT_HALF_WIDTH_OCT = _reg(
    "THIRD_OCT_HALF_WIDTH_OCT", 1.0 / 6.0, "P", "oct", "one-third-octave band edges at fc * 2^(+/-1/6)"
)
SII_AUDIBILITY_RANGE_DB = _reg(
    "SII_AUDIBILITY_RANGE_DB", 15.0, "P", "dB",
    "SII band audibility is linear in SNR between -15 and +15 dB; ANSI S3.5-1997 eq. 20",
)
JND_LEVEL_DB = _reg("JND_LEVEL_DB", 0.5, "P", "dB", "broadband level difference limen (Jesteadt et al. 1977)")
JND_SPECTRAL_RIPPLE_DB = _reg(
    "JND_SPECTRAL_RIPPLE_DB", 1.0, "P", "dB", "narrow-band spectral ripple detection threshold (Green 1988)"
)
NULL_MATCH_DB = _reg("NULL_MATCH_DB", -120.0, "P", "dB", "bit-exact null criterion (24-bit noise floor -144 dB)")

# Dau, Pueschel & Kohlrausch 1996 (JASA 99): peripheral envelope stage + adaptation loops.
HAIRCELL_LPF_HZ = _reg(
    "HAIRCELL_LPF_HZ", 1000.0, "P", "Hz", "inner hair cell: half-wave rectification + 1 kHz lowpass (Dau 1996)"
)
ADAPT_LOOP_TAUS_S = _reg(
    "ADAPT_LOOP_TAUS_S", (0.005, 0.050, 0.129, 0.253, 0.500), "P", "s",
    "five divisive adaptation loops (Dau, Pueschel & Kohlrausch 1996)",
)
ADAPT_DYNAMIC_RANGE_DB = _reg(
    "ADAPT_DYNAMIC_RANGE_DB", 100.0, "P", "dB",
    "adaptation input floor 1e-5 relative to full scale (Dau 1996): 100 dB range",
)
GLIMPSE_LOCAL_SNR_DB = _reg(
    "GLIMPSE_LOCAL_SNR_DB", 3.0, "P", "dB",
    "a time-frequency cell is a glimpse when the target exceeds the masker by 3 dB (Cooke 2006, JASA 119)",
)
LOUDNESS_EXPONENT = _reg(
    "LOUDNESS_EXPONENT", 0.2, "P", "-",
    "compressive exponent of specific loudness vs excitation (Moore, Glasberg & Baer 1997, JAES 45)",
)
BUTTERWORTH_DB_PER_OCT_PER_ORDER = _reg(
    "BUTTERWORTH_DB_PER_OCT_PER_ORDER", 6.0, "P", "dB/oct", "asymptotic slope per filter order"
)
S1_MONO_TO_STEREO_PAN_DB = _reg(
    "S1_MONO_TO_STEREO_PAN_DB", -3.0103, "P", "dB",
    "Studio One 5.5 constant-power pan law: a centred mono channel feeds each side of a stereo bus / send at "
    "-3.01 dB (verified 2026-12-19: Studio One mixdown of demon's shot nulls best at -3.0 dB vocal offset)",
)
SECOND_HARMONIC = _reg("SECOND_HARMONIC", 2.0, "P", "-", "2nd harmonic of the sung fundamental")
S1_FADER_MAX_DB = _reg("S1_FADER_MAX_DB", 10.0, "P", "dB", "Studio One 5.5 channel fader maximum (+10 dB)")

# YIN F0 estimator (de Cheveigne & Kawahara 2002) as already validated in v11 (estimate_vocal_f0_p5).
SINGING_F0_MIN_HZ = _reg("SINGING_F0_MIN_HZ", 75.0, "P", "Hz", "lowest sung F0 considered (bass E2 ~ 82 Hz)")
SINGING_F0_MAX_HZ = _reg("SINGING_F0_MAX_HZ", 750.0, "P", "Hz", "highest sung F0 considered (soprano F#5)")

# ---------------------------------------------------------------------------------------------
# E layer: analysis resolution (must pass the +/-50 % sensitivity test)
# ---------------------------------------------------------------------------------------------
STFT_WIN_S = _reg("STFT_WIN_S", 0.0232, "E", "s", "1024 samples @ 44.1 kHz: resolves 1 ERB down to ~150 Hz")
STFT_HOP_S = _reg("STFT_HOP_S", 0.0058, "E", "s", "quarter-window hop; syllable nuclei span >= 10 hops")
ENV_WIN_S = _reg("ENV_WIN_S", 0.010, "E", "s", "time-domain band envelope window for syllable segmentation")
ENV_HOP_S = _reg("ENV_HOP_S", 0.005, "E", "s", "time-domain band envelope hop")
ERB_STEP = _reg("ERB_STEP", 1.0, "E", "Cam", "analysis band spacing on the ERB-number scale")
ANALYSIS_F_LO_HZ = _reg("ANALYSIS_F_LO_HZ", 80.0, "E", "Hz", "lowest analysed band edge (below the sung F0 range)")
ANALYSIS_F_HI_HZ = _reg("ANALYSIS_F_HI_HZ", 16000.0, "E", "Hz", "highest analysed band edge")
CVAR_ALPHA = _reg("CVAR_ALPHA", 0.15, "E", "-", "lower-tail fraction for CVaR of per-syllable audibility")
PLATEAU_DROP_DB = _reg(
    "PLATEAU_DROP_DB", 6.0, "E", "dB", "vowel nucleus = contiguous frames within this of the syllable maximum"
)
ONSET_PRE_S = _reg("ONSET_PRE_S", 0.005, "E", "s", "onset window starts this long before the detected onset")
ONSET_MIN_S = _reg("ONSET_MIN_S", 0.010, "E", "s", "minimum onset (consonant / attack) window length")
MIN_SYLLABLE_S = _reg("MIN_SYLLABLE_S", 0.060, "E", "s", "shorter onset-to-onset spans are not scored as syllables")
REST_GUARD_S = _reg("REST_GUARD_S", 0.150, "E", "s", "rest frames must be this far from any syllable span")
ADAPT_ENV_RATE_HZ = _reg(
    "ADAPT_ENV_RATE_HZ", 2000.0, "E", "Hz", "envelope sample rate for the adaptation loops (>= 2x hair-cell LPF)"
)
SII_CORE_FRACTION = _reg(
    "SII_CORE_FRACTION", 0.9, "E", "-",
    "intelligibility core = 1/3-oct bands whose importance >= this fraction of the maximum (-> ~0.9-3.5 kHz)",
)
YIN_THRESHOLD = _reg("YIN_THRESHOLD", 0.25, "E", "-", "YIN dip threshold (same as validated v11 estimator)")
YIN_MIN_PERIODICITY = _reg("YIN_MIN_PERIODICITY", 0.45, "E", "-", "1 - d'(tau) needed to accept a voiced frame")
YIN_WIN_S = _reg("YIN_WIN_S", 0.040, "E", "s", "YIN frame (>= 3 periods of the lowest F0)")
YIN_HOP_S = _reg("YIN_HOP_S", 0.020, "E", "s", "YIN hop")
ROBUST_LOW_PERCENTILE = _reg(
    "ROBUST_LOW_PERCENTILE", 10.0, "E", "%", "robust low end of a distribution (F0, envelope floor, centroid)"
)
PERCENT_SCALE = _reg("PERCENT_SCALE", 100.0, "P", "%", "percentile scale")
ROOM_DECAY_EVAL_S = _reg(
    "ROOM_DECAY_EVAL_S", (0.020, 0.150), "E", "s", "window after syllable offsets for the recorded-room decay fit"
)
SIBILANT_MIN_FRAMES = _reg("SIBILANT_MIN_FRAMES", 8.0, "E", "frames", "minimum sibilant frames for a sibilant estimate")
MIN_SCORED_SYLLABLES = _reg("MIN_SCORED_SYLLABLES", 4.0, "E", "-", "fewer scored syllables -> metrics are NaN")
MIN_SPREAD_FRAMES = _reg(
    "MIN_SPREAD_FRAMES", 3.0, "E", "frames", "minimum frames for a within-segment spread / slope statistic"
)
REPORT_DECIMALS = _reg("REPORT_DECIMALS", 3, "E", "-", "rounding of reported metric values")
EPS_POWER = _reg("EPS_POWER", 1e-20, "E", "-", "power floor inside log10 (far below 24-bit quantisation)")

# M4 (v11.2-base) resolution constants
RESONANCE_FFT_S = _reg("RESONANCE_FFT_S", 0.0464, "E", "s", "2048 @ 44.1 kHz, as the v11 resonance detector")
RESONANCE_GRID_PER_OCT = _reg("RESONANCE_GRID_PER_OCT", 12.0, "E", "1/oct", "log-frequency grid of the LTAS peak search")
RESONANCE_BASELINE_OCT = _reg(
    "RESONANCE_BASELINE_OCT", 0.58, "E", "oct", "rolling-median baseline width of the LTAS peak search (v11: 7 bins)"
)
BISECTION_ITERS = _reg("BISECTION_ITERS", 40.0, "E", "-", "bisection steps for monotone 1-D solves (2^-40 bracket)")
DUCK_CALIB_ITERS = _reg("DUCK_CALIB_ITERS", 14.0, "E", "-", "bisection steps of the duck-threshold calibration")
DUCK_THRESHOLD_SEARCH_DB = _reg(
    "DUCK_THRESHOLD_SEARCH_DB", (-60.0, 0.0), "E", "dBFS", "threshold bracket of the duck calibration (S1 Compressor range)"
)

WIDTH_CALIB_ITERS = _reg(
    "WIDTH_CALIB_ITERS", 12.0, "E", "-", "bisection steps of the harmony widener level (48 dB range -> 0.01 dB)"
)

# Harmony pitch check (v11_2/harmony_pitch.py)
PITCH_STEP_S = _reg("PITCH_STEP_S", 0.005, "E", "s", "Praat autocorrelation pitch time step")
NOTE_SPLIT_ST = _reg(
    "NOTE_SPLIT_ST", 0.75, "E", "st", "a new note starts when the pitch leaves the running note median by this much"
)
NOTE_SPLIT_HOLD_S = _reg("NOTE_SPLIT_HOLD_S", 0.030, "E", "s", "...and stays away this long (vibrato does not split)")
NOTE_MIN_S = _reg("NOTE_MIN_S", 0.080, "E", "s", "shorter voiced segments are not judged as notes")
NOTE_CORE_FRACTION = _reg(
    "NOTE_CORE_FRACTION", 0.6, "E", "-", "central share of a note used for its pitch (scoops / glides excluded)"
)
SEMITONES_PER_OCTAVE = _reg("SEMITONES_PER_OCTAVE", 12.0, "P", "st", "equal temperament")
CENTS_PER_SEMITONE = _reg("CENTS_PER_SEMITONE", 100.0, "P", "c", "cent definition")
SCALE_STEPS_PER_OCTAVE = _reg("SCALE_STEPS_PER_OCTAVE", 7.0, "P", "-", "heptatonic (diatonic) scale")
INTERVAL_TOL_CENTS = _reg(
    "INTERVAL_TOL_CENTS", 20.0, "P", "c",
    "mistuning of a sung harmony beyond ~ +/-20 cents is heard as out of tune (interval-tuning tolerance, "
    "Hall & Hess 1984; Vos 1982)",
)
KK_MAJOR_PROFILE = _reg(
    "KK_MAJOR_PROFILE", (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88), "P", "-",
    "Krumhansl & Kessler 1982 major key profile (tonic first)",
)
KK_MINOR_PROFILE = _reg(
    "KK_MINOR_PROFILE", (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17), "P", "-",
    "Krumhansl & Kessler 1982 minor key profile (tonic first)",
)
MAJOR_SCALE_ST = _reg("MAJOR_SCALE_ST", (0.0, 2.0, 4.0, 5.0, 7.0, 9.0, 11.0), "P", "st", "major (Ionian) scale")
MINOR_SCALE_ST = _reg("MINOR_SCALE_ST", (0.0, 2.0, 3.0, 5.0, 7.0, 8.0, 10.0), "P", "st", "natural minor (Aeolian) scale")
TRIAD_SIZE = _reg("TRIAD_SIZE", 3.0, "P", "pc", "a triad (the backing chord) has three pitch classes")
FIX_RAMP_S = _reg("FIX_RAMP_S", 0.015, "E", "s", "pitch-correction ratio and audio crossfade ramp at note edges")

ASHMAN_D_MIN = _reg(
    "ASHMAN_D_MIN", 2.0, "P", "-",
    "two groups are cleanly separated when Ashman's D = sqrt(2)|mu1-mu0|/sqrt(s0^2+s1^2) > 2 (Ashman et al. 1994)",
)

# ---------------------------------------------------------------------------------------------
# A layer: aesthetic coordinates theta and ear-approved legacy choices (learned / revisited later)
# ---------------------------------------------------------------------------------------------
HPF_SLOPE_DB_PER_OCT = _reg(
    "HPF_SLOPE_DB_PER_OCT", 18.0, "A", "dB/oct",
    "vocal HPF slope of every render the user judged in v11.0/v11.1; derive from rumble masking in M7",
)
RIDE_STRENGTH_DEFAULT = _reg(
    "RIDE_STRENGTH_DEFAULT", 0.5, "A", "-",
    "share of each syllable's deviation from its phrase median removed by the pre-comp ride (1 - rho); "
    "M5 tests 0 vs 1.0 first (high-contrast direction check)",
)
DUCK_RATIO = _reg(
    "DUCK_RATIO", 1.0 / (1.0 - 0.45), "A", "-",
    "reverb-return duck slope of the v11 renders the user approved (0.45 dB GR per dB over threshold)",
)
DUCK_ATTACK_S = _reg("DUCK_ATTACK_S", 0.012, "A", "s", "reverb duck attack of the approved v11 renders")
DUCK_RELEASE_S = _reg("DUCK_RELEASE_S", 0.160, "A", "s", "reverb duck release of the approved v11 renders")
DUCK_KNEE_DB = _reg("DUCK_KNEE_DB", 6.0, "A", "dB", "soft knee of the reverb duck (Studio One Compressor default)")
HARMONY_REL_LEAD_DB = _reg(
    "HARMONY_REL_LEAD_DB", -8.0, "A", "LU",
    "active loudness of an interval-harmony / double lane relative to the Lead as heard (the lead stays the "
    "dominant voice); provisional starting placement, not yet set by a blind test",
)
HARMONY_LEAD_LOSS_DB = _reg(
    "HARMONY_LEAD_LOSS_DB", 1.0, "A", "dB",
    "allowed drop of the lead's vowel audibility A when the harmonies join the backing (sets the common "
    "harmony level; the REL constants only balance the lanes). Blind test 2026-12-20 (demon's shot retake): "
    "1.1 dB drop preferred over 2.4 dB; provisional until bracketed",
)
HARMONY_GAIN_SEARCH_DB = _reg(
    "HARMONY_GAIN_SEARCH_DB", (-40.0, 20.0), "E", "dB", "bracket of the common harmony gain search"
)
OCTAVE_REL_LEAD_DB = _reg(
    "OCTAVE_REL_LEAD_DB", -12.0, "A", "LU",
    "active loudness of an octave lane relative to the Lead as heard: an octave fuses with the lead and "
    "recolours it, so it sits under an interval harmony; provisional, not yet set by a blind test",
)

# ---------------------------------------------------------------------------------------------
# D layer: derivation rules (values are computed at run time; documented here for the audit)
# ---------------------------------------------------------------------------------------------
DERIVATIONS: dict[str, str] = {
    "activity_threshold_db": "Otsu split of the frame-level (dB) histogram: silence/noise vs singing "
    "(perceptual.activity_threshold_db)",
    "sibilant_frames": "active frames whose power above the intelligibility-core upper edge exceeds the power "
    "below it (perceptual._sibilant_mask)",
    "f_floor_hz": "2 * F0_p10 - ERB(2 * F0_p10) / 2: lower edge of the 2nd-harmonic region, protected as the "
    "voice body (perceptual.voice_floor_hz)",
    "f_cross_hz / f_core_hi_hz": "edges of the 1/3-oct bands whose SII importance >= SII_CORE_FRACTION * max "
    "(auditory.sii_core_edges_hz)",
    "f_sib_lo_hz": "P10 of the ERB-number centroid of sibilant frames minus 1 ERB; falls back to f_core_hi_hz "
    "(perceptual.sibilant_low_edge_hz)",
    "hpf_cutoff_hz": "highest cutoff whose mean attenuation over the lowest ROBUST_LOW_PERCENTILE of sung F0 "
    "frames stays below JND_LEVEL_DB (derive.hpf_cutoff_jnd)",
    "fixed_resonances": "LTAS peaks of voiced frames that also stand out by >= JND_SPECTRAL_RIPPLE_DB in fricative "
    "frames (excited in front of the vocal tract, so formants cannot appear there) (resonance.verify_fixed_resonances)",
    "duck_threshold_db": "Studio One Compressor threshold whose twin reproduces the mean reverb duck of the approved "
    "v11 renders on singing samples (twins.calibrate_duck_threshold)",
    "syllable spans": "onset (v11 detector) to the next onset or to the activity gate; nucleus = contiguous "
    "frames within PLATEAU_DROP_DB of the syllable maximum (syllables.segment_syllables)",
    "harmony_lane_fader_db": "Lead active loudness as heard (Lead channel x automation x Vocal Bus fader) + "
    "HARMONY_REL_LEAD_DB / OCTAVE_REL_LEAD_DB - the lane's own active loudness after the pan law, capped at "
    "S1_FADER_MAX_DB (harmony.lane_fader_db)",
    "harmony_width_level_db": "widest doubler voice level on the Harmony Wide bus whose mono fold-down loses at "
    "most JND_LEVEL_DB (harmony.solve_mono_safe_width); octave-below lanes stay on the centre bus",
    "harmony_lane_hpf_hz": "hpf_cutoff_jnd on each lane's own F0 track (harmony.lane_hpf_hz)",
    "harmony_common_gain_db": "gain on all harmony faders at which the lead's vowel audibility A drops by "
    "HARMONY_LEAD_LOSS_DB when the harmony bus joins the backing (perceptual.audibility_loss_fn, "
    "harmony.solve_level_for_loss)",
}

TRIVIAL_LITERALS: frozenset[float] = frozenset({0.0, 1.0, 2.0, 0.5, 10.0, 20.0, -1.0})
