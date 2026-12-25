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
# v11.3 shared foundation: song intake (v11_2/intake.py)
# ---------------------------------------------------------------------------------------------
SONG_RATE_HZ = _reg("SONG_RATE_HZ", 44100, "E", "Hz", "working sample rate of the v11 engine and its Studio One songs")
INTAKE_RATE_HZ = _reg("INTAKE_RATE_HZ", 8000.0, "E", "Hz", "sample rate of the intake comparisons (speech band, fast FFT)")
INTAKE_FRAME_S = _reg("INTAKE_FRAME_S", 0.050, "E", "s", "frame of the intake level envelopes")
SAME_RECORDING_CORR = _reg(
    "SAME_RECORDING_CORR", 0.95, "E", "-",
    "two files are exports of one recording when their waveforms correlate above this at the best lag: copies measure "
    "0.99-1.00, two takes of one part 0.00-0.48 (all 8 local songs, 2026-12-25)",
)
SAME_RECORDING_MAX_LAG_S = _reg(
    "SAME_RECORDING_MAX_LAG_S", 0.050, "E", "s", "lag searched when comparing two exports (DAW latency / export offset)"
)
SAME_RECORDING_ENVELOPE_MIN = _reg(
    "SAME_RECORDING_ENVELOPE_MIN", 0.80, "E", "-",
    "cosine similarity of the level envelopes below which the waveform comparison is skipped (speed only: copies are ~1)",
)
LEAD_OVERLAP_MAX_RATIO = _reg(
    "LEAD_OVERLAP_MAX_RATIO", 0.50, "E", "-",
    "two lead files are takes of the same part when they sing together for more than this share of the shorter one "
    "(punch-ins of one comp overlap 0.00-0.03, repeated takes 0.80-1.00)",
)
INTAKE_SUNG_DROP_DB = _reg(
    "INTAKE_SUNG_DROP_DB", 20.0, "E", "dB", "a frame is sung when it is within this of the loudest frame of its file"
)
INTAKE_SILENT_PEAK_DB = _reg(
    "INTAKE_SILENT_PEAK_DB", -75.0, "E", "dBFS", "a stem whose peak stays below this is an empty export (as audio_loader)"
)
TAKE_MTIME_MARGIN_S = _reg(
    "TAKE_MTIME_MARGIN_S", 60.0, "E", "s",
    "a take counts as newer only when all its files were written at least this long after the other take's files "
    "(one DAW export writes its files within seconds)",
)
TAKE_UNCOVERED_WARN_S = _reg(
    "TAKE_UNCOVERED_WARN_S", 2.0, "E", "s",
    "warn when a dropped take sings this long where no kept lead sings (possible lost words)",
)
STEREO_MIN_SIDE_DB = _reg(
    "STEREO_MIN_SIDE_DB", -40.0, "E", "dB",
    "side/mid level above which a file is genuinely stereo: dithered dual-mono exports measure -84..-92 dB, "
    "the off-vocal without 'inst' in its name -8.6 dB",
)
INST_MIN_ACTIVE_RATIO = _reg(
    "INST_MIN_ACTIVE_RATIO", 0.5, "E", "-", "a backing track plays for at least this share of the song (vocal takes do not)"
)
INST_MIN_DURATION_RATIO = _reg(
    "INST_MIN_DURATION_RATIO", 0.8, "E", "-", "a backing track is at least this long relative to the longest file"
)

# v11.3 non-destructive ride on the Vocal Raw track (v11_2/ride.py)
RIDE_SIMPLIFY_TOL_DB = _reg(
    "RIDE_SIMPLIFY_TOL_DB", 0.08, "E", "dB", "largest change when removing redundant ride points (well under the 0.5 dB JND)"
)
ENV_POINT_MIN_DT_S = _reg(
    "ENV_POINT_MIN_DT_S", 0.002, "E", "s", "shortest ramp between two automation points (two points at one time are undefined)"
)
ENV_MAX_STEP_DB = _reg(
    "ENV_MAX_STEP_DB", 2.0, "E", "dB",
    "largest gain change between neighbouring points: keeps a ramp drawn straight in dB and one drawn straight in fader "
    "value within 0.06 dB of each other, so the render does not depend on how Studio One interpolates",
)
ENV_TIME_DECIMALS = _reg("ENV_TIME_DECIMALS", 6, "E", "-", "rounding of exported automation times (1 us)")
ENV_GAIN_DECIMALS = _reg("ENV_GAIN_DECIMALS", 4, "E", "-", "rounding of exported automation gains")

# v11.3 local syllable ride (opus_local_ride: syllables.segment_syllables_local, ride.plan_local_syllable_ride).
# Every statistic is taken within a fixed time around the syllable, so 36 s and the whole song give the same gains.
LOCAL_ENV_HOP_S = _reg(
    "LOCAL_ENV_HOP_S", 0.001, "E", "s",
    "grid of the local ride's level curves; the 5.8 / 11.6 ms STFT grids moved syllable borders with the start sample "
    "of an excerpt (3-14 % of sung time more than 1.5 dB apart; at 1 ms: 0.1-0.7 %)",
)
LOCAL_WIN_S = _reg(
    "LOCAL_WIN_S", 15.0, "E", "s", "half width of the window for the local loudness and noise floor (about a verse or chorus)"
)
LOCAL_STEP_S = _reg("LOCAL_STEP_S", 0.5, "E", "s", "spacing of the local percentiles (interpolated in between)")
LOCAL_STAT_HOP_S = _reg("LOCAL_STAT_HOP_S", 0.010, "E", "s", "frame spacing used inside the local percentiles (speed only)")
LOCAL_LOUD_PERCENTILE = _reg("LOCAL_LOUD_PERCENTILE", 95.0, "E", "%", "local loudness = this percentile of the level curve")
LOCAL_FLOOR_PERCENTILE = _reg(
    "LOCAL_FLOOR_PERCENTILE", 5.0, "E", "%", "local noise floor = this percentile of the level curve (digital silence left out)"
)
LOCAL_GATE_RANGE_DB = _reg(
    "LOCAL_GATE_RANGE_DB", 40.0, "E", "dB",
    "singing is searched down to this far under the local loudness: with it 92-99 % of the quietest quarter of the voiced "
    "frames lie inside a syllable on 6 local songs (M5: 68-98 %)",
)
LOCAL_GATE_MARGIN_DB = _reg("LOCAL_GATE_MARGIN_DB", 6.0, "E", "dB", "...but not closer than this to the local noise floor")
ONSET_BAND_HZ = _reg("ONSET_BAND_HZ", (280.0, 4500.0), "E", "Hz", "band of the onset novelty (the validated v11 onset detector)")
ONSET_ENV_WIN_S = _reg("ONSET_ENV_WIN_S", 0.0464, "E", "s", "window of the onset novelty (2048 @ 44.1 kHz, as the v11 detector)")
ONSET_LAG_S = _reg("ONSET_LAG_S", 0.0116, "E", "s", "rise time of the onset novelty (one hop of the v11 detector)")
ONSET_MIN_GAP_S = _reg("ONSET_MIN_GAP_S", 0.110, "E", "s", "shortest distance between two syllable onsets (as the v11 detector)")
MS_PER_S = _reg("MS_PER_S", 1000.0, "P", "ms/s", "unit conversion")
SECONDS_PER_MINUTE = _reg("SECONDS_PER_MINUTE", 60.0, "P", "s/min", "unit conversion (tempo in beats per minute)")
BEATS_PER_BAR = _reg("BEATS_PER_BAR", 4.0, "P", "beats", "4/4 time")
TEMPO_MIN_BPM = _reg("TEMPO_MIN_BPM", 55.0, "E", "bpm", "lower bound for tempo-derived times (as the v11 space planner)")
OPUS_MIN_BREATH_GAP_S = _reg(
    "OPUS_MIN_BREATH_GAP_S", 0.35, "E", "s",
    "a pause between sung syllables of at least this length is a rest: room for a breath, longer than a stop consonant "
    "or a geminate (up to about 0.25 s)",
)
OPUS_BREATH_BEATS = _reg("OPUS_BREATH_BEATS", 0.5, "E", "beats", "...or this many beats in slow songs, if that is longer")
OPUS_REF_SPAN_BARS = _reg(
    "OPUS_REF_SPAN_BARS", 2.0, "E", "bars",
    "whole width of the Hann-weighted median a syllable is compared with (half weight: one bar, the phrase length of the "
    "judged M5 renders). Whole phrases cut at their longest pause changed with the excerpt: about 40 % of 84 windows of 36 s "
    "missed the 2 % drift limit, against 17 % here (none without the bar next to each cut; scripts/analysis/v11_3/ride_drift.py)",
)
OPUS_RAMP_S = _reg(
    "OPUS_RAMP_S", 0.015, "E", "s", "gain change between two syllables: short enough to miss the vowels, long enough not to click"
)
OPUS_RELEASE_S = _reg("OPUS_RELEASE_S", 0.050, "E", "s", "return to 0 dB after the last syllable before a rest")
OPUS_MAX_RIDE_LIFT_DB = _reg(
    "OPUS_MAX_RIDE_LIFT_DB", 10.0 - 3.0103, "P", "dB",
    "S1_FADER_MAX_DB + S1_MONO_TO_STEREO_PAN_DB: the room a Studio One fader has left above the pan compensation, so the WAV "
    "needs no static offset. 87-98 % of the voiced syllables of 6 local songs deviate less than this",
)
OPUS_MAX_RIDE_CUT_DB = _reg(
    "OPUS_MAX_RIDE_CUT_DB", 10.0, "E", "dB",
    "largest cut: the loudest 1 % of the voiced syllables stand 6-11 dB above their surroundings (6 local songs)",
)
OPUS_SOFT_LIMIT_KNEE = _reg(
    "OPUS_SOFT_LIMIT_KNEE", 0.5, "E", "-", "ride gains are exact up to this share of their limit, then bend smoothly into it"
)

# v11.3 ride against the backing (carbon_backing_ride: ride.plan_backing_aware_ride)
CARBON_FRAME_S = _reg(
    "CARBON_FRAME_S", 0.005, "E", "s",
    "frame spacing inside the backing-aware ride; at 25 ms the gains moved with the start sample of an excerpt (2.4-8.1 % of the sung "
    "time more than 1.5 dB apart on 2 local songs)",
)
CARBON_POINT_S = _reg("CARBON_POINT_S", 0.025, "E", "s", "spacing of the ride's gain points; straight lines in between")
CARBON_FRAME_WIN_S = _reg("CARBON_FRAME_WIN_S", 0.050, "E", "s", "Hann window of the voice levels: at least 3 periods of the lowest F0")
CARBON_BACKING_WIN_S = _reg("CARBON_BACKING_WIN_S", 0.550, "E", "s", "Hann window of the backing level (~1 beat: tracks arrangement surges without pumping on single snare hits)")
CARBON_CORE_HZ = _reg(
    "CARBON_CORE_HZ", (800.0, 4000.0), "E", "Hz", "band in which voice and backing are compared: the intelligibility core (SII bands from 800 Hz)"
)
CARBON_BODY_HZ = _reg("CARBON_BODY_HZ", (140.0, 1200.0), "E", "Hz", "fundamental and first formant: present in sung and murmured words, weak in breaths")
CARBON_HISS_HZ = _reg("CARBON_HISS_HZ", (4500.0, 9500.0), "E", "Hz", "band where an inhale is as strong as in the body band")
CARBON_BROADBAND_HZ = _reg("CARBON_BROADBAND_HZ", (120.0, 9000.0), "E", "Hz", "band of the voice level compared with the noise floor")
CARBON_BODY_CORE_WEIGHT = _reg("CARBON_BODY_CORE_WEIGHT", 0.5, "E", "-", "weight of the core level next to the body level in the breath test")
CARBON_SPEECH_FLOOR_MARGIN_DB = _reg(
    "CARBON_SPEECH_FLOOR_MARGIN_DB", 5.0, "E", "dB", "a frame counts as voice from this far above the noise floor of the take"
)
CARBON_BREATH_TILT_MIN_DB = _reg(
    "CARBON_BREATH_TILT_MIN_DB", 6.0, "E", "dB",
    "voice has at least this much more body / core than hiss: 95 % of the sung nuclei of 3 local takes stand above 12 dB, "
    "the breaths mostly below 5 dB (2026-12-25)",
)
CARBON_GATE_RAMP_DB = _reg("CARBON_GATE_RAMP_DB", 4.0, "E", "dB", "range over which the two voice tests open (no switch at their border)")
CARBON_CONSONANT_FILL_S = _reg(
    "CARBON_CONSONANT_FILL_S", 0.150, "E", "s", "stops and hisses up to this length between voiced frames belong to the word; an inhale is longer"
)
CARBON_PHRASE_TAIL_S = _reg("CARBON_PHRASE_TAIL_S", 0.040, "E", "s", "a phrase stays open this long after its last syllable")
CARBON_REF_SPAN_BARS = _reg("CARBON_REF_SPAN_BARS", 2.0, "E", "bars", "whole width of the Hann-weighted reference median (as OPUS_REF_SPAN_BARS)")
CARBON_MIN_CORE_SNR_DB = _reg(
    "CARBON_MIN_CORE_SNR_DB", -1.0, "A", "dB",
    "voice over backing in the core below which a whole phrase counts as sunk (both staged at -18); starting point, not yet set by a blind test",
)
CARBON_MIN_CORE_SNR_SHARE = _reg("CARBON_MIN_CORE_SNR_SHARE", 0.3, "A", "-", "share of the way a sunk phrase is pulled up to it; starting point")
CARBON_BREAKDOWN_LIFT_SHARE = _reg(
    "CARBON_BREAKDOWN_LIFT_SHARE", 0.5, "A", "-", "share of a lift that is kept in a breakdown, where the voice is exposed; starting point"
)
CARBON_SMOOTH_S = _reg(
    "CARBON_SMOOTH_S", 0.110, "E", "s", "Hann window of the wanted gain: longer than a consonant attack (20-35 ms), shorter than a vowel tail (250-600 ms)"
)
CARBON_MAX_RIDE_LIFT_DB = _reg(
    "CARBON_MAX_RIDE_LIFT_DB", 9.0, "A", "dB", "largest lift; above 6.99 dB the rest moves into the Vocal Raw WAV (raw_track_trim_db); Carbon plan"
)
CARBON_MAX_RIDE_CUT_DB = _reg("CARBON_MAX_RIDE_CUT_DB", 5.0, "A", "dB", "largest cut; Carbon plan")
CARBON_RIDE_SLEW_DB_PER_S = _reg("CARBON_RIDE_SLEW_DB_PER_S", 85.0, "E", "dB/s", "steepest gain change: fast enough for 16th-note quiet words while click-free at rest edges")

# v11.3 lighter serial compression (planner.build_chain_plan, light_serial_comp). The ride and FX Mid Body carry the words, so the
# lead inserts only catch peaks and even out what is left. All from the Carbon plan, not yet set by a blind test.
LIGHT_COMP_MICRO_RELAX_DB = _reg("LIGHT_COMP_MICRO_RELAX_DB", 1.2, "A", "dB", "wider target of the output micro-dynamics")
LIGHT_COMP_MICRO_RANGE_DB = _reg("LIGHT_COMP_MICRO_RANGE_DB", (4.6, 8.5), "A", "dB", "bounds of that target")
LIGHT_COMP_PEAK_SCALE = _reg("LIGHT_COMP_PEAK_SCALE", 0.55, "A", "-", "share of the planned peak-catcher gain reduction that is kept")
LIGHT_COMP_PEAK_GR_RANGE_DB = _reg("LIGHT_COMP_PEAK_GR_RANGE_DB", (1.2, 2.8), "A", "dB", "bounds of the peak-catcher gain reduction")
LIGHT_COMP_PEAK_RATIO = _reg("LIGHT_COMP_PEAK_RATIO", (2.5, 3.0), "A", "-", "peak-catcher ratio with two / three stages")
LIGHT_COMP_PEAK_ATTACK_MS = _reg(
    "LIGHT_COMP_PEAK_ATTACK_MS", 2.0, "A", "ms", "slowest peak-catcher attack: shorter than a consonant attack, so onsets are not left standing out"
)
LIGHT_COMP_LEVELER_MAX_GR_DB = _reg(
    "LIGHT_COMP_LEVELER_MAX_GR_DB", (3.2, 3.8, 4.2), "A", "dB", "ceiling of the leveller's gain reduction with one / two / three stages"
)
LIGHT_COMP_GLUE_MAX_GR_DB = _reg("LIGHT_COMP_GLUE_MAX_GR_DB", 1.0, "A", "dB", "ceiling of the Vocal Bus glue")
LIGHT_COMP_THREE_STAGE_DENSITY = _reg(
    "LIGHT_COMP_THREE_STAGE_DENSITY", 0.62, "A", "-", "packing density from which a third stage is allowed (as v11), together with..."
)
LIGHT_COMP_THREE_STAGE_SWING_DB = _reg("LIGHT_COMP_THREE_STAGE_SWING_DB", 12.5, "A", "dB", "...this phrase-level swing (as v11)")
LIGHT_COMP_OPTO_DRIVE = _reg("LIGHT_COMP_OPTO_DRIVE", 0.25, "A", "-", "saturation taste from which the coloured optical leveller is chosen again")
LIGHT_COMP_OPTO_TILT = _reg(
    "LIGHT_COMP_OPTO_TILT", -4.9, "A", "dB/oct", "...or a backing at least this dark (the v11 LA-2A rule) that is not a rock wall or bright pop"
)

# v11.3 low-mid excess against the backing (v11_2/tonal.py, lowmid_snr_excess_eq)
FWHM_PER_SIGMA = _reg("FWHM_PER_SIGMA", 2.3548, "P", "-", "full width at half maximum of a Gaussian, 2 sqrt(2 ln 2)")
LOWMID_MIN_CENTER_HZ = _reg(
    "LOWMID_MIN_CENTER_HZ", 200.0, "E", "Hz", "no low-mid cut is centred lower, however deep the voice (the range below is chest weight)"
)
LOWMID_CENTER_OVER_FLOOR = _reg(
    "LOWMID_CENTER_OVER_FLOOR", 1.15, "E", "-", "a low-mid cut is centred at least this far (ratio) above the voice floor"
)
LOWMID_EDGE_OVER_FLOOR = _reg(
    "LOWMID_EDGE_OVER_FLOOR", 0.9, "E", "-", "lower half-gain edge of a low-mid cut, as a share of the voice floor: Q rises until it holds"
)
LOWMID_Q_RANGE = _reg(
    "LOWMID_Q_RANGE", (0.9, 2.2), "E", "-", "Q of the low-mid cut: at most the whole low-mid range, at least about two ERB (no notch)"
)
LOWMID_PERSISTENT_PERCENTILE = _reg(
    "LOWMID_PERSISTENT_PERCENTILE", 25.0, "E", "%", "persistent excess = what three quarters of the sung syllables reach"
)
LOWMID_STATIC_MIN_DB = _reg(
    "LOWMID_STATIC_MIN_DB", 2.5, "A", "dB",
    "persistent excess that earns a static cut before the compressors; starting point, not yet set by a blind test "
    "(6 local songs: 7.5 dB in one, 0-2.2 dB in five)",
)
LOWMID_STATIC_SHARE = _reg(
    "LOWMID_STATIC_SHARE", 0.35, "A", "-",
    "share of the persistent excess removed before the compressors, so that boom does not drive their detectors; starting point",
)
LOWMID_STATIC_MAX_DB = _reg("LOWMID_STATIC_MAX_DB", 3.5, "A", "dB", "largest static low-mid cut (as the v11 pre-EQ cuts)")
LOWMID_DYNAMIC_SHARE = _reg(
    "LOWMID_DYNAMIC_SHARE", 0.6, "A", "-", "share of the remaining excess the dynamic band takes from the boomiest fifth of the frames; starting point"
)
LOWMID_DYNAMIC_TARGET_DB = _reg(
    "LOWMID_DYNAMIC_TARGET_DB", (1.2, 3.2), "A", "dB",
    "smallest useful / largest attenuation target of the dynamic band; a smaller target means no band (about one ripple JND)",
)
LOWMID_DYNAMIC_HEADROOM_DB = _reg(
    "LOWMID_DYNAMIC_HEADROOM_DB", 1.3, "E", "dB", "dynamic range of the band above its mean target (single frames need more than the mean)"
)
PRESENCE_MIN_EXCESS_DB = _reg(
    "PRESENCE_MIN_EXCESS_DB", 3.0, "A", "dB",
    "low-mid excess from which the core counts as lagging behind and gets a lift; starting point, not yet set by a blind test",
)
PRESENCE_LIFT_DB = _reg("PRESENCE_LIFT_DB", (0.6, 1.8), "A", "dB", "smallest / largest presence lift; starting point")
PRESENCE_LIFT_PER_DB = _reg("PRESENCE_LIFT_PER_DB", 0.3, "A", "dB/dB", "lift per dB of excess above PRESENCE_MIN_EXCESS_DB; starting point")
PRESENCE_Q = _reg("PRESENCE_Q", 0.85, "A", "-", "Q of the presence lift: a tilt over the core, not a peak")
PRESENCE_POCKET_HZ = _reg(
    "PRESENCE_POCKET_HZ", (1600.0, 3600.0), "E", "Hz", "range searched for the backing's least crowded band (upper core, above the first formant)"
)
PRESENCE_MAX_SIBILANT_SHARE = _reg(
    "PRESENCE_MAX_SIBILANT_SHARE", 0.82, "E", "-", "the lift is centred no higher than this share of f_sib_lo_hz (about 1.5 ERB below it)"
)

# v11.3 space sends and section-following of the lead (v11_2/space.py, space_diffuse_match_v2)
RT60_DECAY_DB = _reg("RT60_DECAY_DB", 60.0, "P", "dB", "RT60 = time for a 60 dB decay, so decay rate = 60 / RT60 (ISO 3382)")
ROOM_RELEASE_RANGE_DB = _reg(
    "ROOM_RELEASE_RANGE_DB", (10.0, 30.0), "E", "dB", "part of a syllable's release used for the recorded room (below its nucleus)"
)
ROOM_RELEASE_MIN_S = _reg("ROOM_RELEASE_MIN_S", 0.200, "E", "s", "shortest pause after a syllable for judging its release")
ROOM_RELEASE_PERCENTILE = _reg(
    "ROOM_RELEASE_PERCENTILE", 75.0, "E", "%",
    "the fastest quarter of the releases shows the room, slower ones the singer (5 dry local takes: 292-1022 dB/s; "
    "with an RT60 = 0.6 s room added: 104-145)",
)
ROOM_BUDGET_RT60_S = _reg(
    "ROOM_BUDGET_RT60_S", (0.3, 0.8), "P", "s", "recorded RT60 of a treated booth (nothing deducted) / a bare living room (all of it)"
)
ROOM_BUDGET_MAX_DB = _reg(
    "ROOM_BUDGET_MAX_DB", 2.0, "A", "dB", "largest cut of the room and plate sends for a roomy take; starting point, not yet set by a blind test"
)
SPACE_REF_LPF_HZ = _reg("SPACE_REF_LPF_HZ", 5200.0, "A", "Hz", "plate low-pass at which the planned send levels are left alone; starting point")
SPACE_BRIGHT_COMP_DB_PER_OCT = _reg(
    "SPACE_BRIGHT_COMP_DB_PER_OCT", 1.15, "A", "dB/oct",
    "a brighter tail is heard as wetter at the same level (notes: warm snow mile and Eva slightly dry, bright demon's shot "
    "slightly wet); starting point",
)
SPACE_EARLY_LEAN_DB = _reg(
    "SPACE_EARLY_LEAN_DB", 0.8, "A", "dB", "extra early-reflection level for a tucked voice: distance without a longer tail; starting point"
)
SPACE_TUCK_FULL_DB = _reg("SPACE_TUCK_FULL_DB", 1.5, "A", "dB", "depth offset (behind neutral) that earns the whole early-reflection lean")
SPACE_MODERATE_DENSITY = _reg(
    "SPACE_MODERATE_DENSITY", (0.55, 0.25), "A", "-", "centre / half width of the moderate packing densities that also earn it"
)
DISTANCE_CORE_HZ = _reg(
    "DISTANCE_CORE_HZ", (350.0, 4000.0), "A", "Hz", "band in which voice and backing are compared for the lead's volume lane (no bass, no cymbals)"
)
DISTANCE_HOP_S = _reg("DISTANCE_HOP_S", 0.050, "E", "s", "spacing of the lead's volume lane (as v11)")
DISTANCE_WIN_S = _reg("DISTANCE_WIN_S", (1.2, 3.0), "E", "s", "bounds of the one-bar averaging window")
DISTANCE_MIN_SUNG_SHARE = _reg(
    "DISTANCE_MIN_SUNG_SHARE", 0.25, "E", "-", "a bar with less singing than this has no level of its own (the lane runs straight through it)"
)
DISTANCE_SLEW_DB_PER_BEAT = _reg("DISTANCE_SLEW_DB_PER_BEAT", 1.0, "A", "dB/beat", "fastest movement of the lane; starting point")
DISTANCE_FOLLOW_SCALE = _reg("DISTANCE_FOLLOW_SCALE", 0.70, "A", "-", "corrected share of a deviation at distance_lock_strength 1 (as v11)")
MAIN_ARRANGEMENT_PERCENTILE = _reg("MAIN_ARRANGEMENT_PERCENTILE", 75.0, "E", "%", "backing level of the main arrangement (chorus) while singing")
BREAKDOWN_DROP_DB = _reg("BREAKDOWN_DROP_DB", 8.0, "A", "dB", "a backing this far under the main arrangement is a breakdown; starting point")
BREAKDOWN_FADE_DB = _reg("BREAKDOWN_FADE_DB", 4.0, "E", "dB", "further drop over which the breakdown rule fades in (no switch at the border)")
BREAKDOWN_FOLLOW = _reg(
    "BREAKDOWN_FOLLOW", 0.8, "A", "-", "corrected share of a voice that stands out in a breakdown: it follows the quiet arrangement down; starting point"
)

# v11.3 parallel mid buses (v11_2/parallel.py)
PARALLEL_FADER_RANGE_DB = _reg(
    "PARALLEL_FADER_RANGE_DB", (-48.0, 10.0), "E", "dB", "search range of a parallel return fader (up to the S1 maximum)"
)
PARALLEL_WELCH_S = _reg("PARALLEL_WELCH_S", 0.0929, "E", "s", "4096 @ 44.1 kHz: resolves the 220 Hz band edge")
PARALLEL_GRID_PER_OCT = _reg("PARALLEL_GRID_PER_OCT", 24.0, "E", "1/oct", "log-frequency grid of the summed response")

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

PARALLEL_MID_BAND_HZ = _reg(
    "PARALLEL_MID_BAND_HZ", (220.0, 3500.0), "A", "Hz",
    "band allowed to distort / compress in parallel (GEMINI.md invariant 6: mid band only; the band of the v11 "
    "saturator the user approved)",
)
PARALLEL_SAT_RETURN_DB = _reg(
    "PARALLEL_SAT_RETURN_DB", -12.0, "A", "dB",
    "FX Mid Sat return relative to the lead's own mid band (in phase: about +2 dB in the band); starting point, "
    "not yet set by a blind test",
)
PARALLEL_SAT_DRIVE_SCALE = _reg(
    "PARALLEL_SAT_DRIVE_SCALE", 2.0, "A", "-",
    "drive of the parallel saturator relative to the planned inline amount, since only a -12 dB return is heard; "
    "starting point, not yet set by a blind test",
)
PARALLEL_BODY_RETURN_DB = _reg(
    "PARALLEL_BODY_RETURN_DB", -10.0, "A", "dB",
    "FX Mid Body return relative to the lead's own mid band; starting point, not yet set by a blind test",
)
PARALLEL_SAT_LPF_DB_PER_OCT = _reg(
    "PARALLEL_SAT_LPF_DB_PER_OCT", 12.0, "A", "dB/oct",
    "both low-passes of FX Mid Sat: keeps the highs out of the saturator; allows a return of about -13 dB on the local "
    "voices before the sum dips by 1 dB (2026-12-25)",
)
PARALLEL_BODY_LPF_DB_PER_OCT = _reg(
    "PARALLEL_BODY_LPF_DB_PER_OCT", 6.0, "A", "dB/oct",
    "both low-passes of FX Mid Body: the compressor lifts what leaks above the band on consonants, and 12 dB/oct filters "
    "return it phase-inverted (1.5-2.0 dB cut at 3-4 kHz for a -10 dB return on 3 local voices; 6 dB/oct: none there)",
)
PARALLEL_BODY_RATIO = _reg("PARALLEL_BODY_RATIO", 8.0, "A", "-", "ratio of the parallel body compressor (Carbon plan)")
PARALLEL_BODY_ATTACK_MS = _reg("PARALLEL_BODY_ATTACK_MS", 1.0, "A", "ms", "attack of the parallel body compressor (Carbon plan)")
PARALLEL_BODY_RELEASE_MS = _reg(
    "PARALLEL_BODY_RELEASE_MS", 75.0, "A", "ms", "release of the parallel body compressor (Carbon plan)"
)
PARALLEL_BODY_TARGET_GR_DB = _reg(
    "PARALLEL_BODY_TARGET_GR_DB", 10.0, "A", "dB", "gain reduction of the parallel body compressor on sung frames (Carbon plan)"
)
PARALLEL_BODY_LO_OVER_FLOOR = _reg(
    "PARALLEL_BODY_LO_OVER_FLOOR", 1.25, "A", "-", "FX Mid Body starts this far (ratio) above the singer's voice floor (Carbon plan)"
)
PARALLEL_BODY_LO_OVER_BOOM = _reg(
    "PARALLEL_BODY_LO_OVER_BOOM", 1.10, "A", "-", "...and this far above the centre of a low-mid excess, so the return adds no boom (Carbon plan)"
)
PARALLEL_BODY_BOOM_MIN_DB = _reg("PARALLEL_BODY_BOOM_MIN_DB", 2.5, "A", "dB", "low-mid excess from which that second rule counts (Carbon plan)")
PARALLEL_BODY_LO_RANGE_HZ = _reg("PARALLEL_BODY_LO_RANGE_HZ", (200.0, 520.0), "A", "Hz", "bounds of the lower edge (Carbon plan)")
PARALLEL_BODY_HI_RANGE_HZ = _reg(
    "PARALLEL_BODY_HI_RANGE_HZ", (2600.0, 4200.0), "A", "Hz", "bounds of the upper edge, PRESENCE_MAX_SIBILANT_SHARE of f_sib_lo_hz (Carbon plan)"
)

# v11.3 harmony bus inserts (dsp_core._polish_harmony_group, harmony_bus_polish); Carbon plan, not yet set by a blind test
HARMONY_POCKET_DB = _reg("HARMONY_POCKET_DB", -1.8, "A", "dB", "dip of the harmonies where the lead has its presence")
HARMONY_POCKET_Q = _reg("HARMONY_POCKET_Q", 1.1, "A", "-", "Q of that dip")
HARMONY_POCKET_DEFAULT_HZ = _reg("HARMONY_POCKET_DEFAULT_HZ", 2500.0, "A", "Hz", "its centre when the song has no measured presence pocket")
HARMONY_AIR_DB = _reg("HARMONY_AIR_DB", -1.5, "A", "dB", "high shelf: the lead keeps the air")
HARMONY_AIR_HZ = _reg("HARMONY_AIR_HZ", 7500.0, "A", "Hz", "its frequency")
HARMONY_AIR_Q = _reg("HARMONY_AIR_Q", 0.8, "A", "-", "its Q")
HARMONY_COMP_RATIO = _reg("HARMONY_COMP_RATIO", 3.5, "A", "-", "harmony bus compressor ratio")
HARMONY_COMP_ATTACK_MS = _reg("HARMONY_COMP_ATTACK_MS", 1.0, "A", "ms", "attack: consonants of the harmonies stay behind the lead's")
HARMONY_COMP_RELEASE_MS = _reg("HARMONY_COMP_RELEASE_MS", 85.0, "A", "ms", "release")
HARMONY_COMP_TARGET_GR_DB = _reg("HARMONY_COMP_TARGET_GR_DB", 3.2, "A", "dB", "gain reduction on sung frames")
HARMONY_DEESS_RESIDUAL_JND = _reg("HARMONY_DEESS_RESIDUAL_JND", 0.5, "A", "JND", "sibilant excess the harmonies may keep (the lead: 1 JND)")
HARMONY_DEESS_ATTACK_JND = _reg("HARMONY_DEESS_ATTACK_JND", 1.5, "A", "JND", "HF their consonant attacks may lose (the lead: 1 JND)")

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
    "local syllable spans": "peaks of the band level rise (>= JND_LEVEL_DB within ONSET_LAG_S) to the next onset, to the local "
    "gate, or to 2 * SII_AUDIBILITY_RANGE_DB under the syllable's own peak (syllables.segment_syllables_local)",
    "breath_gap_s": "max(OPUS_MIN_BREATH_GAP_S, OPUS_BREATH_BEATS beats) (ride.breath_gap_s)",
    "x_excess_db / x_center_hz": "SNR(voice / backing) of the ERB bands between f_floor_hz and f_cross_hz minus the SNR of the core, "
    "in the strongest connected region above JND_LEVEL_DB (tonal.measure_lowmid_snr)",
    "raw_track_trim_db": "static gain moved from the Vocal Raw fader lane into its WAV so that ride + pan compensation "
    "stays under S1_FADER_MAX_DB (ride.raw_track_trim_db)",
    "parallel_mid_band_hz": "FX Mid Body edges from the singer: above f_floor_hz and above a low-mid excess, below f_sib_lo_hz "
    "(parallel.singer_mid_band_hz)",
    "harmony_common_gain_db with harmony_bus_polish": "the same rule, but the gain is the fader of the harmony buses: their compressor "
    "keeps the level it was calibrated at, and the loss stays a function of one linear gain (dsp_core._render_harmony)",
    "parallel_fader_db": "return fader that puts the parallel band at its return level under the lead's own band, lowered "
    "until dry + return is nowhere more than JND_SPECTRAL_RIPPLE_DB under the dry lead in 1/3-octave bands "
    "(parallel.solve_return_fader)",
}

TRIVIAL_LITERALS: frozenset[float] = frozenset({0.0, 1.0, 2.0, 0.5, 10.0, 20.0, -1.0})
