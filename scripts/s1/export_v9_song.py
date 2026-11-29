"""Export a Studio One 5.5 .song from a v9 engine output directory.

    .venv\Scripts\python.exe scripts\s1\export_v9_song.py <v9_dir> [--tag v9]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mix_automation.v8 import correction_eq as ceq  # noqa: E402
from mix_automation.v9.s1_export import EXPORT_TAG, export_v9_song  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("v9_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument(
        "--correction-eq",
        type=Path,
        default=None,
        help="Optional Persistent Q JSON for Vocal Lead",
    )
    ap.add_argument(
        "--tag",
        default=EXPORT_TAG,
        help="song name suffix: <slug>_<tag>.song (default %(default)s)",
    )
    ap.add_argument(
        "--mode",
        choices=("live", "stems"),
        default="live",
        help="Studio One export mode: live (full VST3 chain + FX buses) or stems (default %(default)s)",
    )
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = ceq.load(a.correction_eq) if a.correction_eq else None
    rep = export_v9_song(a.v9_dir, a.out, cfg, tag=a.tag, mode=a.mode)
    print(f"mode: {rep['mode']}")
    print(f"song: {rep['song']}")
    print(f"orig: {rep['song_orig']}")
    if rep.get("lead_inserts"):
        print("lead inserts: " + " -> ".join(rep["lead_inserts"]))
    if rep.get("fx_channels"):
        print("fx channels: " + ", ".join(f"{k} ({' -> '.join(v)})" for k, v in rep["fx_channels"].items()))
    ins = ", ".join(rep["master_inserts"])
    print(f"master inserts: {ins} (omitted: {len(rep['omitted'])})")
    print("check: " + ("OK" if not rep["check_issues"] else "; ".join(rep["check_issues"])))
    return 0 if not rep["check_issues"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
