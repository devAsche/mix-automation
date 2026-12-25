"""Strictly serial full-track dual-recipe runner (Opus v11.3 vs Carbon v11.3).

Spawns one clean Python subprocess per song (preventing cross-song C++ VST3 state drift while
sharing one warm PluginPool + cached SongDiagnosis across the two recipes of that song),
verifies 0 Studio One `.song` issues on every render, and builds the blind listening console.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DUAL_ROOT = ROOT / "data" / "outputs_v11" / "dual_v11_3"
RECIPES = ("opus_v11_3", "carbon_v11_3")

SONG_DIRS: tuple[tuple[str, Path], ...] = (
    ("snow mile", ROOT / "data" / "raw" / "snow mile"),
    ("エバ", ROOT / "data" / "raw" / "エバ"),
    ("demon's shot", ROOT / "data" / "outputs_v11" / "harmony_check_20261220_strict" / "input_fixed" / "demon's shot"),
    ("Fall in Love", ROOT / "data" / "raw" / "Fall in Love"),
)


def _render_one_song_worker(song_label: str, song_dir: Path) -> None:
    from mix_automation.v11.dsp_core import PluginPool
    from mix_automation.v11.engine import run_v11_song
    from mix_automation.v11_2.recipes import load_recipe

    pool = PluginPool(enabled=True, fast_pq_reuse=True)
    for r_name in RECIPES:
        out_dir = DUAL_ROOT / r_name / song_label
        if (out_dir / "v11_report.json").is_file():
            print(f"  [cached] {song_label} / {r_name} already rendered", flush=True)
            continue
        spec = load_recipe(r_name)
        t0 = time.perf_counter()
        print(f"  [start]  {song_label} / {r_name} (full-length + S1 .song)...", flush=True)
        res = run_v11_song(
            song_dir,
            out_dir,
            slice_mode=False,
            export_s1=True,
            pool=pool,
            feature_flags=spec.feature_flags,
            ride_strength=spec.ride_strength,
            extra_params=spec.extra_params,
            recipe_name=spec.name,
        )
        dt = time.perf_counter() - t0
        if res.s1_issues:
            raise RuntimeError(f"S1 export issues on {song_label}/{r_name}: {res.s1_issues}")
        print(
            f"  [done]   {song_label} / {r_name} in {dt:.1f}s | "
            f"k_vi={res.distance.k_vi_lu:+.2f} LU | mid_margin={res.distance.mid_margin_db:+.2f} dB | "
            f"onset_bb={res.distance.chain_onset_gain_bb_db:+.2f} dB | S1 issues={len(res.s1_issues)}",
            flush=True,
        )


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        _render_one_song_worker(sys.argv[2], Path(sys.argv[3]))
        return

    t_all = time.perf_counter()
    for idx, (label, s_dir) in enumerate(SONG_DIRS, start=1):
        print(f"\n=== [{idx}/{len(SONG_DIRS)}] Song: {label} ({s_dir}) ===", flush=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", label, str(s_dir)]
        proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
        if proc.returncode != 0:
            raise SystemExit(f"Worker failed on {label} with exit code {proc.returncode}")

    print("\n=== Building Blind Head-to-Head Console ===", flush=True)
    from v11_3_build_dual_blind import build_console

    html = build_console(DUAL_ROOT)
    print(f"All 4 full-length songs x 2 recipes complete in {time.perf_counter() - t_all:.1f}s -> {html}", flush=True)


if __name__ == "__main__":
    main()
