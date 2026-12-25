"""v2 Command-line interface for MIX Automation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import soundfile as sf
import typer
from rich.console import Console
from rich.table import Table

from mix_automation.analysis.relative_profile import compute_section_relative_profile
from mix_automation.config.plugin_registry import audit_installed_plugins, get_plugin_map
from mix_automation.io.studio_one import extract_vst3_processor_cid, inspect_studio_one_song

app = typer.Typer(help="v2 Reference-grade automated vocal mixing & Studio One 5 session engine.")
console = Console()

PROJECT_ROOT = Path(r"C:\MIX_automation")
STUDIO_ONE_EXE = Path(r"C:\Program Files\PreSonus\Studio One 5\Studio One.exe")
DEFAULT_TEMPLATE_SONG = PROJECT_ROOT / "data" / "templates" / "test20261124" / "test20261124.song"
DEFAULT_PROFILES_JSON = PROJECT_ROOT / "profiles" / "pro_target_profiles.json"
ENGINES = ("v7", "v8", "v9")


@app.command()
def doctor() -> None:
    """Verify local Studio One 5 installation and registered VST3 plugins."""
    s1_status = "[green]FOUND[/green]" if STUDIO_ONE_EXE.exists() else "[red]MISSING[/red]"
    console.print(f"\n[bold]Studio One 5 Executable:[/bold] {STUDIO_ONE_EXE} ({s1_status})\n")

    table = Table(title="Registered VST3 Mixing Chain Audit (v2)")
    table.add_column("Key", style="cyan", no_wrap=True)
    table.add_column("Role", style="magenta")
    table.add_column("Plugin Name")
    table.add_column("Status", justify="center")
    table.add_column("CID (moduleinfo)", justify="center")

    found_count = 0
    results = audit_installed_plugins()
    for spec, exists in results:
        if exists:
            found_count += 1
        cid = extract_vst3_processor_cid(spec.path) if exists else None
        status_str = "[green]OK[/green]" if exists else "[red]MISSING[/red]"
        cid_str = cid[:8] + "…" if cid else "-"
        table.add_row(spec.key, spec.role.value, spec.name, status_str, cid_str)

    console.print(table)
    console.print(
        f"\n[bold]Verified {found_count} / {len(results)} registered VST3 modules.[/bold]\n"
    )


@app.command("inspect-plugin")
def inspect_plugin(plugin_key: str) -> None:
    """Load a registered VST3 plugin via Pedalboard and dump its controllable parameters."""
    from pedalboard import load_plugin

    plugin_map = get_plugin_map()
    if plugin_key not in plugin_map:
        console.print(f"[red]Unknown plugin key: {plugin_key}[/red]")
        raise typer.Exit(code=1)

    spec = plugin_map[plugin_key]
    if not spec.exists:
        console.print(f"[red]Plugin file not found on disk: {spec.path}[/red]")
        raise typer.Exit(code=1)

    console.print(f"Loading [bold]{spec.name}[/bold] ({spec.loadable_path}) ...")
    plugin = load_plugin(str(spec.loadable_path))
    raw_len = len(plugin.raw_state)
    console.print(f"Loaded successfully. Raw VST3 binary state size: [cyan]{raw_len} bytes[/cyan]")

    table = Table(title=f"Exposed Parameters — {spec.name}")
    table.add_column("Parameter Name", style="cyan")
    table.add_column("Current Value", style="green")
    table.add_column("Range / Valid Values")

    for name, param in plugin.parameters.items():
        val = getattr(plugin, name, None)
        valid = getattr(param, "valid_values", None)
        range_info = str(valid[:5]) if valid else str(getattr(param, "range", ""))
        table.add_row(name, str(val), range_info)

    console.print(table)


@app.command("build-references")
def build_references(
    references_dir: Path = typer.Option(PROJECT_ROOT / "data" / "references", help="References root"),
    inbox_dir: Path = typer.Option(PROJECT_ROOT / "youtube_references", help="Optional muse inbox root to quality-gate & include"),
    cache_dir: Path = typer.Option(PROJECT_ROOT / "data" / "processed" / "roformer_stems", help="BS-RoFormer stem cache"),
    out_json: Path = typer.Option(DEFAULT_PROFILES_JSON, help="Output target profiles JSON"),
) -> None:
    """Separate all curated + quality-gated inbox pro reference tracks on GPU via BS-RoFormer and build target profiles."""
    from mix_automation.analysis.reference_extractor import build_all_reference_profiles

    extra_roots = [inbox_dir] if inbox_dir.exists() else None
    res = build_all_reference_profiles(references_dir, cache_dir, out_json, extra_inbox_roots=extra_roots)
    console.print(f"[green]Built psychoacoustic target profiles from {res['num_reference_songs']} songs -> {out_json}[/green]")


@app.command("mix")
def mix_song(
    song_folder: Path = typer.Argument(..., exists=True, help="Raw song folder containing stems/ (or flat WAVs) and off-vocal"),
    style: str = typer.Option(
        "auto",
        "--style",
        "-s",
        help="Target style: auto (44-song acoustic k-NN) | consensus | azusagawa | toy | saburou | aokiyo | aoru | hoshirubesho | nanadakiima | sou",
    ),
    taste: str = typer.Option(
        "azusagawa",
        "--taste",
        help="Preferred MIXer aesthetic blended onto acoustic k-NN (pass 'none' for pure 44-song k-NN)",
    ),
    taste_weight: float = typer.Option(
        0.25,
        "--taste-weight",
        help="Blend ratio (0.0-0.85) for --taste when enabled",
    ),
    auto_pitch: bool = typer.Option(
        False,
        "--auto-pitch",
        help="Force smooth Praat PitchTier micro-tuning even if stem appears Melodyne-edited",
    ),
    auto_align: bool = typer.Option(
        False,
        "--auto-align",
        help="Opt-in safe phrase timing slip alignment on untuned raw vocals (OFF by default to protect groove)",
    ),
    enable_nectar_mix: bool = typer.Option(
        False,
        "--enable-nectar-mix",
        help="Force mixing synthetic Nectar 3 harmonies into 2mix even when user recorded real harmonies",
    ),
    template_song: Path = typer.Option(DEFAULT_TEMPLATE_SONG, "--template", "-t", help="Base Studio One 5 .song"),
    profiles_json: Path = typer.Option(DEFAULT_PROFILES_JSON, "--profiles", "-p", help="Target profiles JSON"),
    output_root: Path = typer.Option(PROJECT_ROOT / "data" / "outputs", "--out-dir", "-o", help="Output directory"),
    engine: str = typer.Option(
        "v7",
        "--engine",
        help="Mixing engine: v7 (default) | v8 (R3-R5b) | v9 (deterministic guardrail-bounded)",
    ),
    export_debug_stems: bool = typer.Option(
        False,
        "--export-debug-stems",
        help="v7: also write lead dry / wet returns / harmony bus / aux layers to <out>/debug_stems (analysis only; audio unchanged)",
    ),
    v8_knobs: Annotated[
        Path | None,
        typer.Option("--v8-knobs", help="v8: JSON file overriding knob values (names/ranges: mix_automation/v8/knobs.py)"),
    ] = None,
    voice: Annotated[
        str,
        typer.Option("--voice", help="v8/v9: singer identifier (profiles/correction_eq/<voice>.json)"),
    ] = "ryo",
    correction_eq: Annotated[
        Path | None,
        typer.Option("--correction-eq", help="v8/v9: correction EQ JSON file; missing/flat = skipped"),
    ] = None,
    r5b: Annotated[
        bool,
        typer.Option("--r5b", help="v8: R5b 1' chain (section map: trim / direct compressor knobs / chorus "
                                   "parallel comp and doubler / chorus head / faders; docs/v8r_sections/spec_1prime.md)"),
    ] = False,
    no_auto_correction_eq: Annotated[
        bool,
        typer.Option("--no-auto-correction-eq",
                     help="v8: when no explicit / per-song index / <voice>.json correction EQ exists, stay flat "
                          "instead of deriving one from the lead (v8.auto_eq)"),
    ] = False,
    v9_stage: Annotated[
        str,
        typer.Option(
            "--v9-stage",
            help="v9: stage0_clean | stage1_unmask | stage2_glue | stage3_full (default)",
        ),
    ] = "stage3_full",
    v9_ablation: Annotated[
        bool,
        typer.Option(
            "--v9-ablation",
            help="v9: also write all 4 progressive stages (-14 LUFS) to ablation_listen/",
        ),
    ] = False,
    v9_fast_comp: Annotated[
        bool,
        typer.Option(
            "--v9-fast-comp",
            help="v9: use Softube VCA instead of Waves RComp/CLA-76 for faster testing",
        ),
    ] = False,
    v9_export_s1: Annotated[
        bool,
        typer.Option(
            "--v9-export-s1",
            help="v9: also export an editable Studio One 5.5 .song",
        ),
    ] = False,
    v9_profile: Annotated[
        Path | None,
        typer.Option(
            "--v9-profile",
            help="v9: optional JSON overriding guardrail-checked V9Profile values",
        ),
    ] = None,
    v9_rack: Annotated[
        str,
        typer.Option(
            "--v9-rack",
            help="v9: plugin rack preset: ryo_default | auto | clean_c1 | ballad_silky | rock_punch | fast_vca",
        ),
    ] = "ryo_default",
    v9_plugins_json: Annotated[
        Path | None,
        typer.Option(
            "--v9-plugins-json",
            help="v9: optional JSON mapping role -> plugin_key (see `mix-auto list-v9-plugins`)",
        ),
    ] = None,
    v9_plugin: Annotated[
        list[str] | None,
        typer.Option(
            "--v9-plugin",
            help="v9: repeatable role=plugin_key override (e.g. --v9-plugin body_comp=waves_cla3a)",
        ),
    ] = None,
    v9_s1_mode: Annotated[
        str,
        typer.Option(
            "--v9-s1-mode",
            help="v9: Studio One export mode: live (full VST3 inserts + FX sends, default) | stems",
        ),
    ] = "live",
    v9_gen_harmonies: Annotated[
        bool,
        typer.Option(
            "--v9-gen-harmonies",
            help="v9: synthesize chord-safe Nectar 3 harmonies & clean HPF sub-octave into Harmony Bus when song has no recorded harmonies",
        ),
    ] = False,
    inst: Annotated[
        Path | None,
        typer.Option(
            "--inst",
            help="v9: off-vocal / instrumental file to use (skips auto-detection; for names without inst/offvocal/オケ)",
        ),
    ] = None,
    bpm: Annotated[
        float | None,
        typer.Option("--bpm", help="v9: song tempo in BPM (skips beat-tracking estimation; e.g. from the DAW project)"),
    ] = None,
    stem: Annotated[
        list[str] | None,
        typer.Option(
            "--stem",
            help="v9: repeatable ROLE=PATH vocal stem with an explicit role (main | double | harmony | upper_harm | "
                 "lower_harm | sub_octave | super_octave | choir); adds files outside the song folder or overrides "
                 "the filename-based role",
        ),
    ] = None,
) -> None:
    """Run full v6 ultra-precision automated vocal mixing (Stages ①-④) and generate true 1:1 Studio One 5 .song + Master WAV."""
    engine = engine.strip().lower()
    if engine not in ENGINES:
        console.print(f"[red]Unknown --engine '{engine}'. Choose one of: {', '.join(ENGINES)}[/red]")
        raise typer.Exit(code=2)
    if (inst is not None or stem or bpm is not None) and engine != "v9":
        console.print("[red]--inst / --stem / --bpm are only supported with --engine v9.[/red]")
        raise typer.Exit(code=2)
    stem_roles: dict[Path, str] = {}
    for item in stem or []:
        role, sep, path_s = item.partition("=")
        if not sep or not path_s.strip():
            console.print(f"[red]--stem expects ROLE=PATH, got {item!r}[/red]")
            raise typer.Exit(code=2)
        stem_roles[Path(path_s.strip())] = role.strip()

    if engine == "v9":
        from mix_automation.v9 import parse_role_overrides, run_v9_automix_for_song

        v9_report = run_v9_automix_for_song(
            song_folder=song_folder,
            output_root=output_root,
            profile_json=v9_profile,
            plugin_rack=v9_rack,
            plugins_json=v9_plugins_json,
            plugin_overrides=parse_role_overrides(v9_plugin),
            stage=v9_stage,
            ablation=v9_ablation,
            fast_comp=v9_fast_comp,
            export_s1=v9_export_s1,
            s1_mode=v9_s1_mode,
            gen_harmonies=v9_gen_harmonies,
            voice=voice,
            correction_eq_json=correction_eq,
            inst_file=inst,
            stem_roles=stem_roles or None,
            tempo_bpm_override=bpm,
        )
        m = v9_report["metrics"]
        sp = v9_report["space_plan"]
        console.print(f"\n[bold green]v9 ({v9_report['stage']}) Auto-MIX Complete![/bold green]")
        console.print(f"  Output dir : [cyan]{v9_report['output_dir']}[/cyan]")
        console.print(f"  Plugin rack: [yellow]{v9_report.get('plugin_rack_preset')}[/yellow]")
        console.print(
            f"  Metrics    : voc-inst {m['voc_minus_inst_lu']} LU | "
            f"side/mid {m['vocal_side_mid_db']} dB | "
            f"master {m['master_lufs']} LUFS | tempo {v9_report['tempo_bpm']} BPM"
        )
        console.print(
            f"  Space plan : [magenta]{sp['archetype']}[/magenta] "
            f"(density={sp['density_01']}, plate={sp['plate_send_db']} dB / "
            f"{sp['plate_decay_s']} s, duck={sp['fx_duck_db']} dB)"
        )
        if v9_report.get("studio_one_export"):
            s1 = v9_report["studio_one_export"]
            console.print(
                f"  Studio One : [cyan]{s1['song']}[/cyan] "
                f"(mode={s1.get('mode')}, live_inserts={s1.get('live_inserts_count')}, "
                f"issues={len(s1['check_issues'])})"
            )
        return

    if engine == "v8":
        from mix_automation.v8 import run_v8_automix_for_song

        v8_report = run_v8_automix_for_song(
            song_folder=song_folder,
            output_root=output_root,
            knobs_json=v8_knobs,
            voice=voice,
            correction_eq_json=correction_eq,
            auto_correction_eq=not no_auto_correction_eq,
            r5b=r5b,
        )
        m = v8_report["metrics"]
        console.print("\n[bold green]v8 (R3) Auto-MIX Complete![/bold green]")
        console.print(f"  Output dir : [cyan]{v8_report['output_dir']}[/cyan]")
        console.print(
            f"  Metrics    : voc-inst {m['voc_minus_inst_lu']} LU | side/mid {m['vocal_side_mid_db']} dB | "
            f"master {m['master_lufs']} LUFS | tempo {v8_report['tempo_bpm']} BPM"
        )
        return

    from mix_automation.pipeline import run_full_automix_for_song

    report = run_full_automix_for_song(
        song_folder=song_folder,
        template_song_path=template_song,
        profiles_json_path=profiles_json,
        output_root=output_root,
        style=style,
        force_auto_pitch=auto_pitch,
        enable_auto_align=auto_align,
        taste_style=taste,
        taste_weight=taste_weight,
        enable_nectar_in_mix=enable_nectar_mix,
        export_debug_stems=export_debug_stems,
    )
    console.print("\n[bold green]v7 Auto-MIX Complete![/bold green]")
    console.print(f"  Archetype & Target   : [magenta]{report['optimized_chain_params']['archetype_chain']} -> {report['resolved_target_profile']}[/magenta]")
    console.print(f"  Studio One 5 Session : [cyan]{report['studio_one_song']}[/cyan] ({len(report.get('studio_one_injected_presets', []))} native VST3 presets)")
    console.print(f"  Mastered 2mix WAV    : [cyan]{report['master_wav']}[/cyan]")
    console.print(f"  Processed Vocal Bus  : [cyan]{report['vocal_bus_wav']}[/cyan]")
    if report.get("director_midi_guide"):
        console.print(f"  Director MIDI Guide  : [cyan]{report['director_midi_guide']}[/cyan]\n")


@app.command("propagate-anchor")
def propagate_anchor(
    song_path: Path = typer.Argument(..., exists=True, help="User-adjusted Studio One 5 .song file"),
    anchor_index: int = typer.Option(0, "--anchor", "-a", help="0-based section index tweaked by the user"),
) -> None:
    """Propagate user's manual tweak on one anchor section across all sections in a Studio One 5 .song."""
    from mix_automation.pipeline import repropagate_anchor_in_song

    out_song = repropagate_anchor_in_song(song_path, anchor_event_index=anchor_index)
    console.print(f"[green]Propagated anchor balance across all sections -> {out_song}[/green]")


@app.command("analyze-pair")
def analyze_pair(
    vocal_path: Path = typer.Argument(..., exists=True, help="Vocal stem WAV/FLAC"),
    inst_path: Path = typer.Argument(..., exists=True, help="Instrumental (off-vocal) WAV/FLAC"),
    output_json: Path | None = typer.Option(None, "--out", "-o", help="Optional JSON output path"),
) -> None:
    """Compute the v2 song-invariant relative vocal-to-instrumental acoustic profile."""
    vocal, sr_v = sf.read(str(vocal_path), always_2d=True)
    inst, sr_i = sf.read(str(inst_path), always_2d=True)
    if sr_v != sr_i:
        console.print(f"[red]Sample rate mismatch: vocal={sr_v}Hz vs instrumental={sr_i}Hz.[/red]")
        raise typer.Exit(code=1)

    profile = compute_section_relative_profile(vocal.T, inst.T, sr=sr_v)
    formatted = json.dumps(profile.to_dict(), indent=2, ensure_ascii=False)
    console.print_json(formatted)
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(formatted, encoding="utf-8")


@app.command("inspect-song")
def inspect_song_cmd(
    song_path: Path = typer.Argument(..., exists=True, help="Studio One 5 .song file"),
) -> None:
    """Inspect XML structure, preset chunks, and media layout inside a Studio One 5 .song file."""
    summary = inspect_studio_one_song(song_path)
    console.print(f"\n[bold]Song Archive:[/bold] {summary.song_path}")
    console.print(f"[cyan]XML/XStream entries ({len(summary.xml_entries)}):[/cyan] {summary.xml_entries}")
    console.print(f"[magenta]Preset entries ({len(summary.preset_entries)}):[/magenta] {summary.preset_entries}")
    console.print(f"[green]Media entries ({len(summary.media_entries)}):[/green] {summary.media_entries}")
    console.print(f"[yellow]Detected Devices:[/yellow] {summary.detected_plugin_names}\n")


@app.command("learn-preferences")
def learn_preferences(
    auto_song: Path = typer.Argument(..., exists=True, help="Auto-generated Studio One 5 .song file"),
    user_song: Path = typer.Argument(..., exists=True, help="User-adjusted Studio One 5 .song file"),
    offsets: Path = typer.Option(
        DEFAULT_PROFILES_JSON.parent / "user_preference_offsets.json",
        "--offsets",
        "-o",
        help="Path to save/update bounded EMA user_preference_offsets.json",
    ),
    alpha: float = typer.Option(0.35, "--alpha", help="EMA learning rate (0.05-1.0)"),
) -> None:
    """Learn persistent user mixing preference offsets from DAW tweaks between auto & user .song files."""
    from mix_automation.analysis.preference_learner import update_user_preference_offsets

    record = update_user_preference_offsets(
        auto_song_path=auto_song,
        user_song_path=user_song,
        offsets_json_path=offsets,
        alpha=alpha,
    )

    table = Table(title=f"Learned User Preference Offsets (Sessions: {record['num_sessions']}, alpha={record['alpha']})")
    table.add_column("Target Dimension", style="cyan")
    table.add_column("EMA Offset (dB)", justify="right", style="green")
    table.add_column("Last Session Delta (dB)", justify="right", style="magenta")

    last_d = record.get("last_session", {}).get("extracted_deltas", {})
    last_sends = last_d.get("send_deltas_db", {})
    last_pq = last_d.get("persistent_q_mix_band_deltas_db", {})

    table.add_row(
        "Vocal Level (K-LUFS V/I)",
        f"{record['k_lufs_vi_offset_db']:+.3f}",
        f"{last_d.get('mainvocal_fader_delta_db', 0.0) + last_d.get('main_bus_fader_delta_db', 0.0) + last_d.get('mean_clip_gain_delta_db', 0.0):+.3f}",
    )
    table.add_row(
        "Spatial Wet-Tail",
        f"{record['wet_tail_offset_db']:+.3f}",
        f"{last_sends.get('plate_reverb', 0.0):+.3f} (Plate)",
    )
    table.add_row(
        "Harmony / Width (Side-Mid)",
        f"{record['vocal_side_mid_offset_db']:+.3f}",
        f"{last_d.get('harmvocal_fader_delta_db', 0.0):+.3f} (Harm)",
    )
    for band_name, val in record.get("intrinsic_band_offsets_db", {}).items():
        table.add_row(
            f"EQ Band: {band_name}",
            f"{val:+.3f}",
            f"{last_pq.get(band_name, 0.0):+.3f}",
        )

    console.print(table)
    console.print(f"[green]Updated preference offsets -> {offsets}[/green]\n")


@app.command("scan-references")
def scan_references(
    inbox: Path = typer.Option(
        PROJECT_ROOT / "youtube_references",
        "--inbox",
        "-i",
        help="Candidate reference inbox root (containing artist/song folders)",
    ),
) -> None:
    """Scan youtube_references inbox and enforce all 4 acoustic/alignment quality gates."""
    from mix_automation.analysis.reference_extractor import scan_youtube_references_inbox

    summary = scan_youtube_references_inbox(inbox_root=inbox)

    table = Table(title=f"Reference Inbox Quality Gate Audit — {inbox}")
    table.add_column("Candidate", style="cyan")
    table.add_column("Cover ID", style="dim")
    table.add_column("Archetype", style="magenta")
    table.add_column("Key Shift", justify="center")
    table.add_column("Paired Calib", justify="center")
    table.add_column("Gate", justify="center")
    table.add_column("Rejection Reasons")

    for cand in summary.get("candidates", []):
        gate_str = "[green]PASS[/green]" if cand["passed"] else "[red]FAIL[/red]"
        ks_str = f"{cand['key_shift_semitones']:+d}st" if cand["key_shifted"] else "0st"
        calib_str = "[green]YES[/green]" if cand["paired_calibration_eligible"] else "[yellow]NO[/yellow]"
        reasons = "; ".join(cand.get("rejection_reasons", [])) or "-"
        table.add_row(
            f"{cand['group']}/{cand['slug']}",
            str(cand.get("cover_id") or "-"),
            str(cand.get("backing_archetype", "-")),
            ks_str,
            calib_str,
            gate_str,
            reasons,
        )

    console.print(table)
    console.print(
        f"[bold]Evaluated {summary['total_candidates']} candidates: "
        f"[green]{summary['passed_count']} passed[/green], "
        f"[red]{summary['rejected_count']} rejected[/red], "
        f"key-shifted={summary['key_shifted_count']}, "
        f"paired-calib-eligible={summary['paired_calibration_eligible_count']}[/bold]\n"
    )


@app.command("benchmark-ab")
def benchmark_ab(
    outputs_dir: Path = typer.Option(
        PROJECT_ROOT / "data" / "outputs",
        "--outputs-dir",
        help="Completed AutoMIX outputs root",
    ),
    out_dir: Path = typer.Option(
        PROJECT_ROOT / "docs" / "reports" / "ab_blind_test",
        "--out-dir",
        help="Destination folder for -14 LUFS clips & interactive A/B console HTML",
    ),
) -> None:
    """Extract loudness-normalized (-14 LUFS) A/B listening clips, run Do-Not-Regress checks & build HTML console."""
    from mix_automation.analysis.ab_harness import (
        extract_loudness_normalized_ab_clips,
        generate_ab_blind_console_html,
    )

    summary = extract_loudness_normalized_ab_clips(
        outputs_root=outputs_dir,
        out_ab_dir=out_dir,
        raw_root=PROJECT_ROOT / "data" / "raw",
    )
    html_path = generate_ab_blind_console_html(summary, out_dir / "index.html")

    table = Table(title="Do-Not-Regress Multi-Song Acoustic & Studio One 5 Audit")
    table.add_column("Song / Run", style="cyan")
    table.add_column("K-LUFS Err", justify="center")
    table.add_column("No Scoop", justify="center")
    table.add_column("No Muffling", justify="center")
    table.add_column("No HF Sizzle", justify="center")
    table.add_column("S1 Sync+Presets", justify="center")
    table.add_column("Overall", justify="center")

    def _badge(ok: bool, detail: str) -> str:
        return f"[green]PASS[/green] ({detail})" if ok else f"[red]FAIL[/red] ({detail})"

    for s in summary.get("songs", []):
        hc = s.get("health_checks", {})
        hm = s.get("health_metrics", {})
        overall = "[green]PASS[/green]" if s.get("all_health_checks_passed") else "[red]FAIL[/red]"
        table.add_row(
            s["run_id"],
            _badge(bool(hc.get("klufs_error_db")), f"{hm.get('klufs_abs_error_db', 0.0):.2f}dB"),
            _badge(bool(hc.get("no_lower_mid_scoop")), f"{hm.get('achieved_body_warmth', 0.0):.1f}"),
            _badge(bool(hc.get("no_vocal_muffling", True)), f"sib={hm.get('achieved_sibilance', 0.0):.1f}"),
            _badge(bool(hc.get("no_hf_sizzle")), f"{hm.get('achieved_air_sheen', 0.0):.1f}dB"),
            _badge(bool(hc.get("studio_one_zero_juce_leak")), f"leak={hm.get('juce_leak_count', '?')},sync={hm.get('song_sync_locked', '?')}"),
            overall,
        )

    console.print(table)
    console.print(
        f"[bold]Audited {summary['songs_evaluated']} songs — "
        f"Passed: {summary['songs_passed']} / {summary['songs_evaluated']}[/bold]"
    )
    console.print(f"[cyan]Interactive Blind A/B Console -> {html_path}[/cyan]\n")


@app.command("list-v9-plugins")
def list_v9_plugins() -> None:
    """List selectable v9 plugin roles, available VST3 choices, and built-in song racks."""
    from mix_automation.v9.plugin_slots import ROLE_CHOICES, V9_RACK_PRESETS

    pmap = get_plugin_map()
    tbl = Table(title="v9 Multi-Plugin Role Slots")
    tbl.add_column("Role", style="cyan", no_wrap=True)
    tbl.add_column("Default", style="green")
    tbl.add_column("Selectable Plugins")

    default_rack = V9_RACK_PRESETS["ryo_default"].to_dict()
    for role, choices in ROLE_CHOICES.items():
        labels = []
        for k in choices:
            if k in ("none", "dsp_delay"):
                labels.append(k)
            elif k in pmap:
                mark = "OK" if pmap[k].exists else "MISSING"
                labels.append(f"{k} [{mark}]")
            else:
                labels.append(k)
        tbl.add_row(role, default_rack[role], ", ".join(labels))
    console.print(tbl)

    rtbl = Table(title="v9 Built-in Song Rack Presets (--v9-rack)")
    rtbl.add_column("Preset", style="yellow", no_wrap=True)
    rtbl.add_column("Levelling / Parallel / Body / Color / De-ess / Reverb / Delay")
    for name, rack in V9_RACK_PRESETS.items():
        rtbl.add_row(
            name,
            f"{rack.level_comp1}+{rack.level_comp2} | {rack.parallel_comp} | {rack.body_comp} | "
            f"{rack.color_eq} | {rack.deesser} | {rack.main_reverb} | {rack.delay}",
        )
    console.print(rtbl)


def _v11_feature_flags(
    legacy_v11: bool,
    no_f0_hpf: bool,
    no_dyn_onset: bool,
    no_dyn_lowmid: bool,
    v11_2_base: bool = False,
    v11_1: bool = False,
    no_harmony_lanes: bool = False,
    no_harmony_staging: bool = False,
    base=None,
):
    """Build V11FeatureFlags from reversible CLI switches (default = v11.2-base; --v11-1 / --legacy-v11 go back)."""
    from dataclasses import replace

    from mix_automation.v11.models import V11FeatureFlags, default_feature_flags

    if sum((bool(v11_2_base), bool(legacy_v11), bool(v11_1))) > 1:
        raise typer.BadParameter("--v11-2-base, --v11-1 and --legacy-v11 are mutually exclusive")
    if legacy_v11:
        flags = V11FeatureFlags.legacy_v11_0()
    elif base is not None:
        flags = base
    elif v11_1:
        flags = V11FeatureFlags()
    else:
        flags = default_feature_flags()
    overrides: dict[str, bool] = {}
    if no_f0_hpf:
        overrides["f0_adaptive_hpf"] = False
    if no_dyn_onset:
        overrides["dynamic_onset_tamer"] = False
    if no_dyn_lowmid:
        overrides["dynamic_lowmid_tamer"] = False
    if no_harmony_lanes:
        overrides["harmony_lanes"] = False
    if no_harmony_staging:
        overrides["harmony_role_staging"] = False
        overrides["harmony_level_budget"] = False
    return replace(flags, **overrides) if overrides else flags


def _v11_recipe(recipe: str | None, *presets: bool):
    """Load --recipe; it names a complete version, so it excludes the preset switches."""
    if recipe is None:
        return None
    from mix_automation.v11_2.recipes import load_recipe

    if any(presets):
        raise typer.BadParameter("--recipe cannot be combined with --v11-2-base, --v11-1 or --legacy-v11")
    try:
        spec = load_recipe(recipe)
    except (ValueError, FileNotFoundError) as e:
        raise typer.BadParameter(str(e)) from e
    console.print(f"[bold]recipe:[/bold] {spec.name} - {spec.description}")
    if spec.feature_flags.pending:
        console.print(f"[yellow]Not implemented yet, no effect: {', '.join(spec.feature_flags.pending)}[/yellow]")
    return spec


@app.command("harmony-check")
def harmony_check(
    song_dir: Annotated[Path, typer.Argument(help="Song folder with the lead, harmony and off-vocal stems.")],
    out_dir: Annotated[Path, typer.Option("--out-dir", help="Where report.md / notes.csv / harmony_guide.mid go.")],
    key: Annotated[str | None, typer.Option("--key", help='Song key, e.g. "F# minor" (default: from the off-vocal).')] = None,
    song: Annotated[Path | None, typer.Option("--song", help="Studio One .song: tempo for bar:beat + a marker copy.")] = None,
    bpm: Annotated[float | None, typer.Option("--bpm", help="Tempo when no --song is given.")] = None,
    fix: Annotated[bool, typer.Option("--fix", help="Also write pitch-corrected harmonies + a render-ready input folder.")] = False,
    lead: Annotated[Path | None, typer.Option("--lead", help="Lead to judge against (e.g. the Melodyne-corrected export).")] = None,
    follow_chords: Annotated[
        bool, typer.Option("--follow-backing-chords", help="Swap scale degrees to the off-vocal's borrowed chords.")
    ] = False,
) -> None:
    """Per-note check that each harmony is its named scale interval from the lead (+3/+5/-3/octave)."""
    from mix_automation.v11.harmony_check import run_harmony_check

    res = run_harmony_check(
        song_dir, out_dir, key_text=key, song_path=song, bpm=bpm, fix=fix, lead_path=lead,
        follow_backing_chords=follow_chords,
    )
    console.print(f"[bold]key:[/bold] {res.key.name} ({res.key_source})")
    for name, li in res.lanes.items():
        console.print(
            f"  {name}: {li['scale_steps']:+d} steps ({li['steps_from']}), notes {li['notes']}, "
            f"off scale {li['off_scale']}, other interval {li['wrong_interval']}, out of tune {li['out_of_tune']}, "
            f"lead unclear {li['lead_unclear']}"
        )
    console.print(f"report: {res.report_md}")
    if res.marker_song:
        console.print(f"markers: {res.marker_song}")
    if res.fixed_input_dir:
        console.print(f"fixed input: {res.fixed_input_dir}")


def _print_intake_warnings(report: dict) -> None:
    from rich.markup import escape

    for w in report["warnings"]:
        console.print(f"[yellow]intake:[/yellow] {escape(w)}")


@app.command("v11-diagnose")
def v11_diagnose(
    song_dir: Path = typer.Argument(..., help="Song directory containing main vocal and off-vocal stems."),
    out_md: Path | None = typer.Option(None, "--out-md", help="Optional path to save diagnosis & chain plan Markdown."),
    legacy_v11: bool = typer.Option(False, "--legacy-v11", help="v11.0 behaviour (all v11.1 / v11.2 switches off)."),
    no_f0_hpf: bool = typer.Option(False, "--no-f0-hpf", help="Disable F0-adaptive HPF."),
    no_dyn_onset: bool = typer.Option(False, "--no-dyn-onset", help="Disable dynamic onset tamer."),
    no_dyn_lowmid: bool = typer.Option(False, "--no-dyn-lowmid", help="Disable dynamic low-mid tamer."),
    v11_2_base: bool = typer.Option(False, "--v11-2-base", help="v11.2-base preset (the default since 2026-12-19)."),
    v11_1: bool = typer.Option(False, "--v11-1", help="Previous default: v11.1 behaviour."),
    recipe: Annotated[
        str | None,
        typer.Option("--recipe", help="Render a saved version: a name from recipes/ (e.g. v11_2_m5) or a .toml path."),
    ] = None,
) -> None:
    """Run v11 acoustic + diffuse-field diagnosis and display dynamic plugin selection plan (no VST load)."""
    from mix_automation.v11.analyzer import diagnose_song
    from mix_automation.v11.engine import load_user_preferences
    from mix_automation.v11.planner import build_chain_plan, format_plan_markdown
    from mix_automation.v11_2.cache import diagnose_song_cached
    from mix_automation.v11_2.intake import resolve_song_intake

    spec = _v11_recipe(recipe, legacy_v11, v11_2_base, v11_1)
    flags = _v11_feature_flags(
        legacy_v11, no_f0_hpf, no_dyn_onset, no_dyn_lowmid, v11_2_base, v11_1, base=spec and spec.feature_flags
    )
    song = resolve_song_intake(song_dir, smart=flags.smart_intake, with_harmony=False)
    _print_intake_warnings(song.intake_report)
    diag = diagnose_song_cached(diagnose_song, song.lead_mono, song.inst_stereo, song.sr, song.song_name)
    intent, _w = load_user_preferences(diag=diag, feature_flags=flags)
    plan = build_chain_plan(
        diag,
        intent,
        feature_flags=flags,
        ride_strength=spec.ride_strength if spec else None,
        extra_params=spec.extra_params if spec else None,
    )
    md = format_plan_markdown(diag, plan)
    console.print(md)
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
        console.print(f"[green]Saved diagnosis report -> {out_md}[/green]")


@app.command("v11-mix")
def v11_mix(
    song_dir: Path = typer.Argument(..., help="Song directory containing vocal and off-vocal stems."),
    out_dir: Path = typer.Option(Path("data/outputs_v11"), "--out-dir", help="Output root directory."),
    slice_mode: bool = typer.Option(False, "--slice", help="Render fast representative 36s slice instead of full song."),
    slice_start: float | None = typer.Option(None, "--slice-start", help="Optional start time in seconds for slice mode."),
    slice_dur: float = typer.Option(36.0, "--slice-dur", help="Slice duration in seconds."),
    backing_ducking: bool = typer.Option(False, "--backing-ducking", help="Enable light (<=1dB) collision backing polish (OFF by default)."),
    no_s1: bool = typer.Option(False, "--no-s1", help="Skip Studio One 5.5 .song export."),
    legacy_v11: bool = typer.Option(False, "--legacy-v11", help="v11.0 behaviour (all v11.1 / v11.2 switches off)."),
    no_f0_hpf: bool = typer.Option(False, "--no-f0-hpf", help="Disable F0-adaptive HPF."),
    no_dyn_onset: bool = typer.Option(False, "--no-dyn-onset", help="Disable dynamic onset tamer."),
    no_dyn_lowmid: bool = typer.Option(False, "--no-dyn-lowmid", help="Disable dynamic low-mid tamer."),
    v11_2_base: bool = typer.Option(False, "--v11-2-base", help="v11.2-base preset (the default since 2026-12-19)."),
    v11_1: bool = typer.Option(False, "--v11-1", help="Previous default: v11.1 behaviour."),
    no_harmony_lanes: bool = typer.Option(
        False, "--no-harmony-lanes", help="Drop non-lead vocal stems (behaviour before 2026-12-19)."
    ),
    no_harmony_staging: bool = typer.Option(
        False,
        "--no-harmony-staging",
        help="Harmony lanes as plain faders on one bus at fixed levels (before the 2026-12-20 blind test).",
    ),
    recipe: Annotated[
        str | None,
        typer.Option("--recipe", help="Render a saved version: a name from recipes/ (e.g. v11_2_m5) or a .toml path."),
    ] = None,
) -> None:
    """Run MIX Automation v11 Dynamic Clean Core render + Studio One 5.5 live export."""
    from mix_automation.v11.engine import run_v11_song

    spec = _v11_recipe(recipe, legacy_v11, v11_2_base, v11_1)
    # A recipe gets its own folder, so versions of one song never overwrite each other
    root = out_dir / spec.name if spec else out_dir
    target_out = root / (f"{song_dir.name}_slice" if slice_mode else song_dir.name)
    res = run_v11_song(
        song_dir,
        target_out,
        enable_backing_ducking=backing_ducking,
        slice_mode=slice_mode,
        slice_start_s=slice_start,
        slice_dur_s=slice_dur,
        export_s1=not no_s1,
        feature_flags=_v11_feature_flags(
            legacy_v11, no_f0_hpf, no_dyn_onset, no_dyn_lowmid, v11_2_base, v11_1, no_harmony_lanes,
            no_harmony_staging, base=spec and spec.feature_flags,
        ),
        ride_strength=spec.ride_strength if spec else None,
        extra_params=spec.extra_params if spec else None,
        recipe_name=spec.name if spec else None,
    )
    for entry in res.stage_log:
        if entry.get("stage") == "smart_intake":
            _print_intake_warnings(entry["intake_report"])
    console.print(f"[bold green]v11 complete in {res.elapsed_s:.1f}s -> {res.out_dir}[/bold green]")
    console.print(f"  Comp stages: {res.plan.comp_stage_count} | Saturation: {res.plan.saturation_enabled} | S1 issues: {len(res.s1_issues)}")
    console.print(f"  Distance telemetry: {res.distance.to_dict()}")
    if res.song_path:
        console.print(f"  Studio One .song -> {res.song_path}")


@app.command("v11-ab-start")
def v11_ab_start(
    song_dir: Path = typer.Argument(..., help="Song directory to run blind A/B preference optimization on."),
    session_dir: Path = typer.Option(Path("data/v11_ab_sessions"), "--session-dir", help="Session root directory."),
    slice_dur: float = typer.Option(36.0, "--slice-dur", help="Representative slice duration (seconds)."),
    slice_start: float | None = typer.Option(None, "--slice-start", help="Optional slice start time (seconds)."),
) -> None:
    """Generate the next blind X/Y (-14 LUFS) listening pair and synchronized HTML console."""
    from mix_automation.v11.preference_bo import start_or_advance_ab_round

    sdir = session_dir / song_dir.name
    info = start_or_advance_ab_round(song_dir, sdir, slice_dur_s=slice_dur, slice_start_s=slice_start)
    console.print(f"[bold cyan]v11 Blind A/B Round {info['round_idx']} ready ({info['elapsed_s']:.1f}s)[/bold cyan]")
    console.print(f"  Open console -> {info['html_path']}")


@app.command("v11-ab-record")
def v11_ab_record(
    session_dir: Path = typer.Argument(..., help="Session directory created by v11-ab-start."),
    winner: str = typer.Option(..., "--winner", help="Blind winner: X, Y, or tie."),
    reasons: str = typer.Option("", "--reasons", help="Comma-separated reason tags."),
    memo: str = typer.Option("", "--memo", help="Optional free-form ear memo."),
    next_round: bool = typer.Option(False, "--next", help="Immediately generate the next blind A/B round."),
) -> None:
    """Record a blind A/B judgment, update Pairwise GP & distance weights, and optionally render next pair."""
    import json as _json

    from mix_automation.v11.preference_bo import record_ab_judgment, start_or_advance_ab_round

    r_list = [x.strip() for x in reasons.split(",") if x.strip()]
    out = record_ab_judgment(session_dir, winner, reasons=r_list, memo=memo)
    console.print(f"[bold green]Recorded Round {out['rounds_completed']} -> updated {out['pref_path']}[/bold green]")
    console.print(f"  Best macro intent: {out['best_intent']}")
    console.print(f"  Distance cue weights: {out['distance_cue_weights']}")
    if next_round:
        st = _json.loads((session_dir / "session_state.json").read_text(encoding="utf-8"))
        nxt = start_or_advance_ab_round(Path(st["song_dir"]), session_dir)
        console.print(f"[bold cyan]Next Round {nxt['round_idx']} ready ({nxt['elapsed_s']:.1f}s) -> {nxt['html_path']}[/bold cyan]")


if __name__ == "__main__":
    app()
