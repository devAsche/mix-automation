"""Studio One 5.5 native `.envelopex` automation and live Sidechain Compressor XML/preset codec.

Byte-exact formats verified directly against PreSonus Studio One 5.5.2.86528 saves
(`data/raw/automation_sample/automation_sample.song`):
  - `.envelopex`: PreSonus UBJSON container `{i\\x06events[{i\\x05startD<f64be>i\\x05valueD<f64be>}...]}`
    with mixer volume mapping `value = 10**((gain_db - 10.0) / 20.0)` (`0.0 dB -> 0.316227766`,
    `+10.0 dB -> 1.0`).
  - Native Sidechain Compressor: PreSonus built-in `Compressor`
    (`cid="{54F19B72-352C-4AA5-A2AF-67F86F30D6BE}"`, `sideChainActive="1"`, `.fxpreset` XML)
    receiving post-fader sends on `{deviceData.uniqueID}/AudioInput01`.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence

import numpy as np

S1_NATIVE_COMP_CID = "{54F19B72-352C-4AA5-A2AF-67F86F30D6BE}"
S1_ENV_VOLUME_MAX_DB = 10.0
S1_ENV_MIN_DB = -96.0


def db_to_envelopex_value(gain_db: float) -> float:
    """Convert Studio One mixer fader gain (dB) to `.envelopex` normalized [0.0, 1.0] value."""
    if not math.isfinite(gain_db) or gain_db <= S1_ENV_MIN_DB:
        return 0.0
    val = 10.0 ** ((float(gain_db) - S1_ENV_VOLUME_MAX_DB) / 20.0)
    return float(min(1.0, max(0.0, val)))


def envelopex_value_to_db(value: float) -> float:
    """Inverse of `db_to_envelopex_value`: `.envelopex` [0.0, 1.0] value -> mixer fader gain (dB)."""
    if not math.isfinite(value) or value <= 1e-12:
        return S1_ENV_MIN_DB
    return float(20.0 * math.log10(float(value)) + S1_ENV_VOLUME_MAX_DB)


def encode_envelopex(points_beats_db: Sequence[tuple[float, float]]) -> bytes:
    """Encode `(beat, gain_db)` breakpoints into exact PreSonus Studio One `.envelopex` binary."""
    if not points_beats_db:
        return b"{i\x06events[]}"
    pts = sorted(
        ((max(0.0, float(b)), float(db)) for b, db in points_beats_db if math.isfinite(b)),
        key=lambda x: x[0],
    )
    chunks = [b"{i\x06events["]
    for beat, db in pts:
        val = db_to_envelopex_value(db)
        chunks.append(
            b"{i\x05startD"
            + struct.pack(">d", beat)
            + b"i\x05valueD"
            + struct.pack(">d", val)
            + b"}"
        )
    chunks.append(b"]}")
    return b"".join(chunks)


def decode_envelopex(data: bytes) -> list[tuple[float, float]]:
    """Decode a Studio One `.envelopex` volume lane into `[(beat, gain_db), ...]`."""
    prefix = b"events["
    idx = data.find(prefix)
    if idx < 0:
        raise ValueError("not a valid Studio One .envelopex payload (missing events[)")
    pos = idx + len(prefix)
    out: list[tuple[float, float]] = []
    rec_start = b"{i\x05startD"
    rec_mid = b"i\x05valueD"
    while pos < len(data):
        if data[pos : pos + 2] == b"]}":
            break
        if data[pos : pos + len(rec_start)] != rec_start:
            raise ValueError(f"unexpected .envelopex token at byte {pos}: {data[pos : pos + 16]!r}")
        pos += len(rec_start)
        (beat,) = struct.unpack(">d", data[pos : pos + 8])
        pos += 8
        if data[pos : pos + len(rec_mid)] != rec_mid:
            raise ValueError(f"expected valueD at byte {pos}")
        pos += len(rec_mid)
        (val,) = struct.unpack(">d", data[pos : pos + 8])
        pos += 8
        if data[pos : pos + 1] != b"}":
            raise ValueError(f"expected closing brace at byte {pos}")
        pos += 1
        out.append((float(beat), envelopex_value_to_db(val)))
    return out


def _rdp_indices(times: np.ndarray, vals: np.ndarray, tol: float) -> list[int]:
    """Iterative Ramer-Douglas-Peucker polyline simplification over (time, value_db)."""
    n = len(times)
    if n <= 2:
        return list(range(n))
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        t0, t1 = float(times[i0]), float(times[i1])
        v0, v1 = float(vals[i0]), float(vals[i1])
        dt = max(t1 - t0, 1e-12)
        seg_t = times[i0 + 1 : i1]
        interp = v0 + (v1 - v0) * ((seg_t - t0) / dt)
        errs = np.abs(vals[i0 + 1 : i1] - interp)
        k_rel = int(np.argmax(errs))
        if float(errs[k_rel]) > tol:
            k = i0 + 1 + k_rel
            keep[k] = True
            stack.append((i0, k))
            stack.append((k, i1))
    return [int(i) for i in np.flatnonzero(keep)]


def simplify_automation_points(
    times_s: np.ndarray,
    gains_db: np.ndarray,
    *,
    tol_db: float = 0.14,
    min_dt_s: float = 0.08,
    max_points: int = 850,
) -> list[tuple[float, float]]:
    """Simplify a dense gain curve into clean, human-editable `(time_s, gain_db)` breakpoints."""
    t = np.asarray(times_s, dtype=np.float64)
    g = np.asarray(gains_db, dtype=np.float64)
    if len(t) == 0:
        return []
    if len(t) == 1:
        return [(float(t[0]), float(g[0]))]

    tol = max(0.02, float(tol_db))
    idx = _rdp_indices(t, g, tol)
    # If too many points remain, relax tolerance smoothly until compact & editable
    while len(idx) > max_points and tol < 1.2:
        tol *= 1.25
        idx = _rdp_indices(t, g, tol)

    # Enforce minimum spacing between consecutive points (always keeping first and last)
    pruned: list[int] = [idx[0]]
    for k in idx[1:-1]:
        if float(t[k] - t[pruned[-1]]) >= min_dt_s:
            pruned.append(k)
    if idx[-1] != pruned[-1]:
        pruned.append(idx[-1])
    return [(round(float(t[k]), 4), round(float(g[k]), 3)) for k in pruned]


def eval_piecewise_linear_db(
    sample_times_s: np.ndarray,
    points_s_db: Sequence[tuple[float, float]],
    default_db: float = 0.0,
) -> np.ndarray:
    """Evaluate exact piecewise-linear automation curve (1:1 with Studio One playback)."""
    if not points_s_db:
        return np.full(len(sample_times_s), float(default_db), dtype=np.float64)
    pts = sorted(points_s_db, key=lambda x: x[0])
    pt_t = np.array([p[0] for p in pts], dtype=np.float64)
    pt_v = np.array([p[1] for p in pts], dtype=np.float64)
    return np.interp(sample_times_s, pt_t, pt_v, left=pt_v[0], right=pt_v[-1])


def render_s1_native_compressor_fxpreset(
    *,
    threshold_db: float = -26.0,
    ratio: float = 8.0,
    attack_ms: float = 6.0,
    release_ms: float = 140.0,
    knee_db: float = 6.0,
    lookahead: bool = True,
    sc_low_hz: float = 20.0,
    sc_high_hz: float = 16000.0,
) -> bytes:
    """Generate exact PreSonus Studio One 5.5 native `Compressor.fxpreset` XML bytes."""
    inv_ratio = float(np.clip(1.0 / max(float(ratio), 1.0), 0.05, 1.0))
    thr = float(np.clip(threshold_db, -48.0, 0.0))
    atk_s = float(np.clip(attack_ms / 1000.0, 0.0001, 0.5))
    rel_s = float(np.clip(release_ms / 1000.0, 0.01, 2.0))
    knee = float(np.clip(knee_db, 0.0, 20.0))
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<AudioEffectPreset cid="{S1_NATIVE_COMP_CID}" version="1" algorithmVersion="0">\n'
        f'\t<Attributes x:id="ParameterData" linked="1" lookAhead="{int(lookahead)}" '
        f'resetmin="0" mix="1" ratio="{inv_ratio:.6g}" threshold="{thr:.4g}"\n'
        f'\t            knee="{knee:.4g}" auto="0" gain="0" ingain="1" autospeed="0" '
        f'attack="{atk_s:.6g}"\n'
        f'\t            release="{rel_s:.6g}" adaptive="0" internalsidechain="0" '
        f'sidechainlisten="0"\n'
        f'\t            sidechainfreqlow="{float(sc_low_hz):.4g}" '
        f'sidechainfreqhigh="{float(sc_high_hz):.4g}" swapfreqs="0"/>\n'
        "</AudioEffectPreset>\n"
    )
    return ("\ufeff" + xml).replace("\n", "\r\n").encode("utf-8")


def render_s1_native_sc_comp_slot_xml(
    slot_index: int,
    fx_uid: str,
    dev_uid: str,
    preset_path: str,
) -> str:
    """Render exact Studio One 5.5 native `Compressor` insert XML with `sideChainActive="1"`."""
    return (
        f'\t\t\t\t\t<Attributes sideChainActive="1" name="FX{slot_index:02d}">\n'
        f'\t\t\t\t\t\t<UID x:id="uniqueID" uid="{fx_uid}"/>\n'
        f'\t\t\t\t\t\t<UID x:id="deviceClassID" uid="{S1_NATIVE_COMP_CID}"/>\n'
        f'\t\t\t\t\t\t<Attributes x:id="deviceData" name="Compressor">\n'
        f'\t\t\t\t\t\t\t<UID x:id="uniqueID" uid="{dev_uid}"/>\n'
        f"\t\t\t\t\t\t</Attributes>\n"
        f'\t\t\t\t\t\t<Attributes x:id="ghostData" presetType="fxpreset">\n'
        f'\t\t\t\t\t\t\t<Attributes x:id="classInfo" classID="{S1_NATIVE_COMP_CID}" '
        f'name="Compressor" category="AudioEffect" subCategory="(Native)/Dynamics"/>\n'
        f'\t\t\t\t\t\t\t<Attributes x:id="IO">\n'
        f'\t\t\t\t\t\t\t\t<List x:id="audioInputs">\n'
        f'\t\t\t\t\t\t\t\t\t<PortDescription flags="3" subType="3" label="Input"/>\n'
        f'\t\t\t\t\t\t\t\t\t<PortDescription type="1" flags="1" subType="3" label="SC"/>\n'
        f"\t\t\t\t\t\t\t\t</List>\n"
        f'\t\t\t\t\t\t\t\t<List x:id="audioOutputs">\n'
        f'\t\t\t\t\t\t\t\t\t<PortDescription flags="3" subType="3" label="Output"/>\n'
        f"\t\t\t\t\t\t\t\t</List>\n"
        f"\t\t\t\t\t\t\t</Attributes>\n"
        f"\t\t\t\t\t\t</Attributes>\n"
        f'\t\t\t\t\t\t<Attributes x:id="Automation" mode="0"/>\n'
        f'\t\t\t\t\t\t<Attributes x:id="Presets" pname="default" dirty="0"/>\n'
        f'\t\t\t\t\t\t<String x:id="presetPath" text="{preset_path}"/>\n'
        f"\t\t\t\t\t</Attributes>"
    )
