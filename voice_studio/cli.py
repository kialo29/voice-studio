"""
Unified `voice-studio` Command-Line Interface.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

import soundfile as sf
from rich.console import Console
from rich.table import Table

from voice_studio.cloud_farm import compute_balanced_shards, dispatch_cloud_render
from voice_studio.drive_inbox import process_drive_inbox_once
from voice_studio.engines.cloner_engine import CLONES_DIR, register_voice_clone
from voice_studio.engines.kokoro_engine import SAMPLE_RATE, TRAINED_VOICES_DIR, load_voice_presets
from voice_studio.gdrive_sync import upload_to_gdrive
from voice_studio.mastering import master_audio_file, slugify_filename
from voice_studio.normalizer import BookPlan, _make_segment, load_lexicon, normalize_spoken_text, parse_document
from voice_studio.pipeline import (
    VoiceRouter,
    merge_rendered_shards,
    produce_audiobook,
    render_shard_segments,
    synthesize_segment_audio,
)
from voice_studio.trainer.dataset_curator import (
    HIFI_STUDIO_SPEAKERS,
    curate_hifi_rest_samples,
    curate_local_audio_dir,
)
from voice_studio.trainer.kokoro_fitter import fit_kokoro_voice_to_studio_clips
from voice_studio.yt_bridge import sync_yt_studio_project

console = Console()


def cmd_voices(_args: argparse.Namespace) -> None:
    catalog = load_voice_presets()

    t1 = Table(title="Studio Blended & Trained Voice Presets (presets/voices.json)")
    t1.add_column("Preset Name", style="bold cyan")
    t1.add_column("Formula / .pt Pack", style="yellow")
    t1.add_column("Speed", justify="right")
    t1.add_column("Best For")
    for name, meta in catalog.get("presets", {}).items():
        t1.add_row(name, meta["formula"], f"{meta.get('speed', 1.0):.2f}x", meta.get("description", ""))
    console.print(t1)

    trained_pts = sorted(TRAINED_VOICES_DIR.glob("*.pt")) if TRAINED_VOICES_DIR.exists() else []
    if trained_pts:
        t_tr = Table(title="Trained Studio .pt Voicepacks (use preset name or --voice trained:<name>)")
        t_tr.add_column("Voicepack", style="bold bright_green")
        t_tr.add_column("Reference Studio Narrator")
        t_tr.add_column("F0 Pitch", justify="right")
        t_tr.add_column("Speed", justify="right")
        t_tr.add_column("Manifold Gain", justify="right")
        for pt in trained_pts:
            meta_p = pt.with_name(f"{pt.stem}.meta.json")
            ref_spk, f0_str, spd_str, gain_str = "Custom", "—", "1.00x", "—"
            if meta_p.exists():
                m = json.loads(meta_p.read_text(encoding="utf-8"))
                ref_spk = m.get("reference_speaker", "Custom")
                spd_str = f"{m.get('calibrated_speed', 1.0):.2f}x"
                met = m.get("metrics", {})
                if met.get("fitted_f0_median_hz"):
                    f0_str = f"{met['fitted_f0_median_hz']} Hz"
                if met.get("perceptual_distance_reduction_pct") is not None:
                    gain_str = f"{met['perceptual_distance_reduction_pct']:+.1f}%"
            t_tr.add_row(f"trained:{pt.stem}", ref_spk, f0_str, spd_str, gain_str)
        console.print(t_tr)

    t2 = Table(title="Featured Kokoro-82M Base Voices (combine any with e.g. bm_george:0.65+bm_fable:0.35)")
    t2.add_column("Voice ID", style="bold green")
    t2.add_column("Accent / Gender")
    t2.add_column("Notes")
    for v in catalog.get("featured_base_voices", []):
        t2.add_row(v["id"], v["accent"], v["notes"])
    console.print(t2)

    clones = sorted(CLONES_DIR.glob("*.wav")) if CLONES_DIR.exists() else []
    if clones:
        t3 = Table(title="Registered Zero-Shot Voice Clones (use with --voice clone:<name>)")
        t3.add_column("Clone Spec", style="bold magenta")
        t3.add_column("Prompt File")
        for c in clones:
            t3.add_row(f"clone:{c.stem}", str(c))
        console.print(t3)


def cmd_speak(args: argparse.Namespace) -> None:
    raw_text = args.text if args.text else Path(args.input_file).read_text(encoding="utf-8")
    lexicon = load_lexicon()
    norm_text = normalize_spoken_text(raw_text, lexicon=lexicon, clean_academic=not args.raw)

    router = VoiceRouter()
    res_timings = []
    try:
        if args.timestamps_json:
            res = router.synthesize_chunk(
                norm_text,
                voice_spec=args.voice,
                speed=args.speed,
                use_cache=not args.no_cache,
                need_timings=True,
            )
            pcm, sr = res.audio, res.sample_rate
            res_timings = res.word_timings
        else:
            seg = _make_segment("narrator", norm_text, para_pause_ms=1220)
            pcm = synthesize_segment_audio(router=router, seg=seg, narrator_voice=args.voice, speed=args.speed)
            sr = SAMPLE_RATE
    finally:
        router.close()

    out_path = Path(args.out).resolve()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = Path(tmp.name)
    sf.write(str(tmp_wav), pcm, sr)
    dur_sec = master_audio_file(tmp_wav, out_path, bitrate="160k", apply_mastering=not args.no_master)
    tmp_wav.unlink(missing_ok=True)

    if args.timestamps_json:
        raw_dur = len(pcm) / sr if len(pcm) else dur_sec
        scale = (dur_sec / raw_dur) if raw_dur > 0 else 1.0
        ts_payload = [
            {"text": w.text, "startSec": round(w.startSec * scale, 3), "endSec": round(w.endSec * scale, 3)}
            for w in res_timings
        ]
        Path(args.timestamps_json).write_text(json.dumps(ts_payload, indent=2) + "\n", encoding="utf-8")

    console.print(f"[bold green]✓ Generated[/] {out_path} ({dur_sec:.2f}s) using [cyan]{args.voice}[/]")
    if args.gdrive:
        gd = upload_to_gdrive(out_path, folder_name=args.gdrive_folder)
        console.print(f"[bold blue]☁ Uploaded to Google Drive:[/] {gd['url']}")


def cmd_audition(args: argparse.Namespace) -> None:
    sample_text = (
        args.text
        or "In the autumn of 1536, forty thousand northern rebels halted at the River Don — "
        "convinced a royal promise was worth *more* than a march on London."
    )
    voices = [v.strip() for v in args.voices.split(",") if v.strip()]
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    lexicon = load_lexicon()
    norm_text = normalize_spoken_text(sample_text, lexicon=lexicon, clean_academic=False)
    seg = _make_segment("narrator", norm_text, para_pause_ms=1220)
    router = VoiceRouter()
    results = []
    try:
        for v in voices:
            pcm = synthesize_segment_audio(router=router, seg=seg, narrator_voice=v)
            safe_v = slugify_filename(v)
            raw_wav = out_dir / f"_tmp_{safe_v}.wav"
            out_mp3 = out_dir / f"audition_{safe_v}.mp3"
            sf.write(str(raw_wav), pcm, SAMPLE_RATE)
            dur = master_audio_file(raw_wav, out_mp3, bitrate="160k", apply_mastering=True)
            raw_wav.unlink(missing_ok=True)
            results.append({"voice": v, "file": str(out_mp3), "duration_sec": round(dur, 2)})
            console.print(f"  [green]✓[/] [bold cyan]{v:22s}[/] → {out_mp3.name} ({dur:.2f}s)")
    finally:
        router.close()

    (out_dir / "audition_manifest.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def cmd_clone(args: argparse.Namespace) -> None:
    if args.clone_action == "register":
        saved = register_voice_clone(args.name, Path(args.sample), max_sec=args.max_sec)
        if getattr(args, "ref_text", None):
            saved.with_suffix(".txt").write_text(args.ref_text.strip() + "\n", encoding="utf-8")
        console.print(
            f"[bold green]✓ Registered voice clone[/] [magenta]clone:{saved.stem}[/] → {saved}\n"
            f"  • Fast CPU (110M Nano)        : [cyan]voice-studio speak --voice clone:{saved.stem} -t \"...\" -o out.mp3[/]\n"
            f"  • Studio HD (500M Full)       : [cyan]voice-studio speak --voice clone_hd:{saved.stem} -t \"...\" -o out.mp3[/]\n"
            f"  • Accent Flow-Match (F5-TTS)  : [cyan]voice-studio speak --voice f5:{saved.stem} -t \"...\" -o out.mp3[/]"
        )
    elif args.clone_action == "speak":
        if getattr(args, "f5", False):
            prefix = "f5"
        elif getattr(args, "hd", False):
            prefix = "clone_hd"
        else:
            prefix = "clone"
        if args.voice.startswith(("clone:", "clone_hd:", "f5:")):
            spec = args.voice
        else:
            spec = f"{prefix}:{args.voice}"
        ns = argparse.Namespace(
            text=args.text,
            input_file=args.input_file,
            voice=spec,
            speed=None,
            out=args.out,
            raw=False,
            no_cache=False,
            no_master=False,
            timestamps_json=None,
            gdrive=args.gdrive,
            gdrive_folder="Voice Studio Audiobooks",
        )
        cmd_speak(ns)


def _parse_chapter_selection(raw: Optional[str]) -> Optional[List[int]]:
    if not raw:
        return None
    indices: List[int] = []
    for part in raw.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            indices.extend(range(int(a), int(b) + 1))
        elif part:
            indices.append(int(part))
    return sorted(set(indices))


def cmd_audiobook(args: argparse.Namespace) -> None:
    src_paths = [Path(p).resolve() for p in args.inputs]
    plan = parse_document(
        source_paths=src_paths,
        title=args.title,
        author=args.author or "Voice Studio",
        clean_academic=not args.verbatim,
    )
    only_chs = _parse_chapter_selection(args.chapters)
    quote_v = None if args.quote_voice in ("none", "same", "") else args.quote_voice

    out_dir = Path(args.out_dir).resolve() if args.out_dir else (Path("output") / slugify_filename(plan.title)).resolve()
    cover_p = Path(args.cover).resolve() if args.cover else None

    total_words = sum(ch.word_count for ch in plan.chapters if (only_chs is None or ch.index in only_chs))
    console.print(
        f"[bold]Book:[/] {plan.title}  |  [bold]Chapters:[/] {len(only_chs or plan.chapters)}  |  "
        f"[bold]Words:[/] {total_words:,}  |  [bold]Narrator:[/] [cyan]{args.voice}[/]"
        + (f"  |  [bold]Quotes:[/] [magenta]{quote_v}[/]" if quote_v else "")
    )

    summary = produce_audiobook(
        plan=plan,
        out_dir=out_dir,
        narrator_voice=args.voice,
        quote_voice=quote_v,
        speed=args.speed,
        cover_png=cover_p,
        bitrate=args.bitrate,
        only_chapters=only_chs,
    )
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    mins = summary["duration_sec"] / 60.0
    console.print(
        f"\n[bold green]✓ Mastered Audiobook Ready![/] ({mins:.1f} mins across {summary['chapters_count']} chapters)\n"
        f"  • M4B Audiobook : [bold]{summary['m4b_path']}[/]\n"
        f"  • Chapter MP3s  : {summary['chapters_dir']}"
    )

    if args.gdrive:
        gd = upload_to_gdrive(Path(summary["m4b_path"]), folder_name=args.gdrive_folder)
        summary["gdrive"] = gd
        (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        console.print(f"  • [bold blue]Google Drive[/]  : {gd['url']} (Folder: {gd['folder_url']})")


def cmd_cloud_render(args: argparse.Namespace) -> None:
    src_paths = [Path(p).resolve() for p in args.inputs]
    plan = parse_document(
        source_paths=src_paths,
        title=args.title,
        author=args.author or "Voice Studio",
        clean_academic=not args.verbatim,
    )
    only_chs = _parse_chapter_selection(args.chapters)
    if only_chs:
        plan.chapters = [ch for ch in plan.chapters if ch.index in only_chs]
        for idx, ch in enumerate(plan.chapters, start=1):
            ch.index = idx

    quote_v = None if args.quote_voice in ("none", "same", "") else args.quote_voice
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (Path("output") / slugify_filename(plan.title)).resolve()

    res = dispatch_cloud_render(
        plan=plan,
        out_dir=out_dir,
        repo=args.repo,
        narrator_voice=args.voice,
        quote_voice=quote_v,
        speed=args.speed,
        shards=args.shards,
        bitrate=args.bitrate,
    )
    console.print(f"\n[bold green]✓ Cloud Audiobook Downloaded![/] → [bold]{res['m4b_path']}[/]")
    if args.gdrive and res.get("m4b_path") and Path(res["m4b_path"]).exists():
        gd = upload_to_gdrive(Path(res["m4b_path"]), folder_name=args.gdrive_folder)
        console.print(f"  • [bold blue]Google Drive[/] : {gd['url']}")


def cmd_yt_sync(args: argparse.Namespace) -> None:
    res = sync_yt_studio_project(
        project_json_path=Path(args.project_json),
        voice_spec=args.voice,
        speed=args.speed,
        pad_sec=args.pad,
        only_scene=args.only_scene,
    )
    console.print(
        f"[bold green]✓ Synced {res['scenes_synced']}/{res['total_scenes']} yt-studio scenes[/] "
        f"with mastered MP3s + exact wordTimings → {res['project_json']}"
    )


def cmd_train_kokoro(args: argparse.Namespace) -> None:
    if args.list_speakers:
        t = Table(title="Curated 44.1 kHz Studio Audiobook Narrators (MikhailT/hifi-tts)")
        t.add_column("Speaker Key", style="bold cyan")
        t.add_column("ID", justify="right")
        t.add_column("Name", style="bold")
        t.add_column("Accent / Gender")
        t.add_column("Mode")
        t.add_column("Notes")
        for k, meta in HIFI_STUDIO_SPEAKERS.items():
            mode = "CPU + Colab GPU" if meta["config"] == "clean" else "Colab GPU Stream"
            t.add_row(k, meta["speaker_id"], meta["name"], meta["accent"], mode, meta["notes"])
        console.print(t)
        return

    if not args.name:
        raise SystemExit("Error: --name <voice-name> is required when training a .pt voicepack.")

    if args.audio_dir:
        console.print(f"[bold cyan]1/2 Curating local studio recordings from[/] {args.audio_dir} ...")
        clips = curate_local_audio_dir(
            audio_dir=Path(args.audio_dir),
            speaker_name=args.name,
            lang=args.lang or "a",
            max_clips=args.clips,
        )
    else:
        spk = args.hifi_speaker or "phil_benson_uk"
        console.print(
            f"[bold cyan]1/2 Fetching & quality-filtering 44.1 kHz HiFi-TTS studio takes for[/] [bold]{spk}[/] ..."
        )
        clips = curate_hifi_rest_samples(speaker=spk, max_clips=args.clips)

    if not clips:
        raise SystemExit("No studio clips passed the acoustic quality filter (SNR >= 20dB, 3-14s).")

    avg_snr = sum(c.snr_db for c in clips) / len(clips)
    console.print(
        f"  [green]✓ Curated {len(clips)} studio utterances[/] "
        f"(mean SNR {avg_snr:.1f} dB, speaker: {clips[0].speaker_name})"
    )
    console.print(
        f"[bold cyan]2/2 Fitting decoupled Timbre + Prosody SVD manifold (.pt tensor)[/] "
        f"({args.steps} CPU evals) ..."
    )
    summary = fit_kokoro_voice_to_studio_clips(
        voice_name=args.name,
        clips=clips,
        lang=args.lang,
        gender_hint=args.gender,
        optimization_steps=args.steps,
        register_preset=not args.no_register,
    )
    met = summary["metrics"]
    console.print(
        f"\n[bold green]✓ Trained Kokoro Voicepack Saved![/] → [bold]{summary['pt_path']}[/]\n"
        f"  • Reference Narrator : {summary['reference_speaker']} ({summary['clips_used']} paired studio clips)\n"
        f"  • Pitch Calibration  : Human {met['human_f0_median_hz']} Hz → Trained {met['fitted_f0_median_hz']} Hz "
        f"(IQR {met['fitted_f0_iqr_semitones']} st)\n"
        f"  • Calibrated Cadence : {summary['calibrated_speed']:.2f}x\n"
        f"  • Manifold Fit Gain  : [bold bright_green]{met['perceptual_distance_reduction_pct']:+.1f}%[/] closer "
        f"than best single voice ({met['baseline_best_single_voice']})\n"
        f"  • Ready to use via   : [cyan]voice-studio audiobook book.epub --voice {args.name}[/]"
    )

    if args.audition_out:
        sample_txt = (
            args.audition_text
            or "In the quiet warmth of a winter evening, nothing rivals a human voice that knows "
            "precisely *where* to breathe — and when to let a thought settle."
        )
        ns = argparse.Namespace(
            text=sample_txt,
            input_file=None,
            voice=args.name if not args.no_register else f"trained:{args.name}",
            speed=None,
            out=args.audition_out,
            raw=False,
            no_cache=True,
            no_master=False,
            timestamps_json=None,
            gdrive=args.gdrive,
            gdrive_folder="Voice Studio Audiobooks",
        )
        cmd_speak(ns)


def cmd_shard_plan(args: argparse.Namespace) -> None:
    plan = BookPlan.from_dict(json.loads(Path(args.plan).read_text(encoding="utf-8")))
    shards = compute_balanced_shards(plan, max_shards=args.max_shards)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    matrix_entries = []
    for sh in shards:
        sid = sh["shard_id"]
        (out_dir / f"shard_{sid}.json").write_text(json.dumps(sh, indent=2), encoding="utf-8")
        matrix_entries.append({"shard_id": sid, "count": sh["count"]})
    (out_dir / "matrix.json").write_text(json.dumps({"include": matrix_entries}), encoding="utf-8")
    console.print(f"Planned {len(shards)} balanced shards.")


def cmd_shard_worker(args: argparse.Namespace) -> None:
    plan = BookPlan.from_dict(json.loads(Path(args.plan).read_text(encoding="utf-8")))
    spec = json.loads(Path(args.shard_spec).read_text(encoding="utf-8"))
    assignments = [(int(pair[0]), int(pair[1])) for pair in spec["items"]]
    quote_v = None if args.quote_voice in ("none", "same", "", None) else args.quote_voice
    n = render_shard_segments(
        plan=plan,
        assignments=assignments,
        shard_out_dir=Path(args.out_dir),
        narrator_voice=args.voice,
        quote_voice=quote_v,
        speed=args.speed,
    )
    console.print(f"Rendered {n} segments for shard {spec['shard_id']}.")


def cmd_shard_merge(args: argparse.Namespace) -> None:
    plan = BookPlan.from_dict(json.loads(Path(args.plan).read_text(encoding="utf-8")))
    out_dir = Path(args.out_dir)
    summary = merge_rendered_shards(
        plan=plan,
        segments_dir=Path(args.segments_dir),
        out_dir=out_dir,
        bitrate=args.bitrate,
    )
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    console.print(f"Merged & mastered M4B: {summary['m4b_path']} ({summary['duration_sec']}s)")


def cmd_ui(args: argparse.Namespace) -> None:
    from voice_studio.webapp.server import run_web_studio

    run_web_studio(host=args.host, port=args.port)


def cmd_watch_inbox(args: argparse.Namespace) -> None:
    res = process_drive_inbox_once(
        default_voice=args.voice,
        quote_voice=None if args.quote_voice in ("none", "same", "") else args.quote_voice,
        cloud_threshold_words=args.cloud_threshold_words,
    )
    folders = res["folders"]
    console.print(
        f"[bold green]✓ Drive Inbox Check Complete[/] — Processed [bold]{res['processed_count']}[/] new file(s)\n"
        f"  • Inbox Folder     : {folders['inbox_url']}\n"
        f"  • Completed Folder : {folders['completed_url']}"
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="voice-studio",
        description="Zero-subscription AI Voice & Audiobook Studio (Web UI + Kokoro-82M Mixer + Studio Trainer + CPU Cloner + M4B + Cloud Farm)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # ui
    p_ui = sub.add_parser("ui", help="Launch the point-and-click Web Studio interface")
    p_ui.add_argument("--host", default="0.0.0.0", help="Bind host (default 0.0.0.0)")
    p_ui.add_argument("--port", type=int, default=8765, help="Bind port (default 8765)")
    p_ui.set_defaults(func=cmd_ui)

    # watch-inbox
    p_inb = sub.add_parser(
        "watch-inbox",
        help="Process '1. Inbox — Drop Text or Books Here' on Google Drive into mastered .m4b + .mp3 audiobooks",
    )
    p_inb.add_argument("-v", "--voice", default="hifi-british-phil", help="Default narrator voice if filename has no [tag]")
    p_inb.add_argument("--quote-voice", default="archival-chronicler", help="Blockquote voice ('none' for single voice)")
    p_inb.add_argument(
        "--cloud-threshold-words",
        type=int,
        default=3500,
        help="Automatically use 16-runner GitHub Actions cloud farm for books >= N words (default 3500)",
    )
    p_inb.add_argument("--json-out", default=None, help="Optional path to write JSON summary")
    p_inb.set_defaults(func=cmd_watch_inbox)

    # voices
    p_voices = sub.add_parser("voices", help="List curated presets, studio-trained .pt packs, base voices, and clones")
    p_voices.set_defaults(func=cmd_voices)

    # train-kokoro
    p_trk = sub.add_parser(
        "train-kokoro",
        help="Train a custom (510, 1, 256) .pt Kokoro voicepack on CPU from real studio audiobook narrators",
    )
    p_trk.add_argument("--name", default=None, help="Output preset/voicepack name (e.g. 'studio-british-phil')")
    p_trk.add_argument(
        "--hifi-speaker",
        default="phil_benson_uk",
        help="Curated HiFi-TTS studio speaker key (phil_benson_uk, john_van_stan_us, cori_samuel_warm)",
    )
    p_trk.add_argument("--audio-dir", default=None, help="Optional path to custom local WAV+transcript directory")
    p_trk.add_argument("--list-speakers", action="store_true", help="List built-in 44.1 kHz HiFi-TTS studio narrators")
    p_trk.add_argument("--clips", type=int, default=6, help="Number of studio reference clips to curate (default 6)")
    p_trk.add_argument("--steps", type=int, default=24, help="Manifold optimization evaluations on CPU (default 24)")
    p_trk.add_argument("--lang", default=None, help="Optional language override ('a' US English, 'b' UK English)")
    p_trk.add_argument("--gender", default=None, help="Optional gender hint ('male' or 'female')")
    p_trk.add_argument("--no-register", action="store_true", help="Do not add trained voice to presets/voices.json")
    p_trk.add_argument("--audition-out", default=None, help="Optional MP3 path to synthesize an immediate sample")
    p_trk.add_argument("--audition-text", default=None, help="Optional custom text for --audition-out")
    p_trk.add_argument("--gdrive", action="store_true", help="Upload --audition-out MP3 to Google Drive")
    p_trk.set_defaults(func=cmd_train_kokoro)

    # speak
    p_speak = sub.add_parser("speak", help="Synthesize text or a file into mastered audio (+ optional word timestamps)")
    grp = p_speak.add_mutually_exclusive_group(required=True)
    grp.add_argument("-t", "--text", help="Inline text to synthesize")
    grp.add_argument("-i", "--input-file", help="Path to text/markdown file")
    p_speak.add_argument("-v", "--voice", default="oxford-narrator", help="Preset, trained:<name>, blend, or clone:<name>")
    p_speak.add_argument("--speed", type=float, default=None, help="Optional speaking speed override (e.g. 0.95)")
    p_speak.add_argument("-o", "--out", default="output/speech.mp3", help="Output audio path (.mp3, .wav, .m4a)")
    p_speak.add_argument("--timestamps-json", default=None, help="Optional path to save exact word-level timestamps JSON")
    p_speak.add_argument("--raw", action="store_true", help="Skip academic citation cleanup")
    p_speak.add_argument("--no-cache", action="store_true", help="Bypass chunk disk cache")
    p_speak.add_argument("--no-master", action="store_true", help="Skip broadcast EQ & -18 LUFS mastering")
    p_speak.add_argument("--gdrive", action="store_true", help="Upload output directly to Google Drive")
    p_speak.add_argument("--gdrive-folder", default="Voice Studio Audiobooks", help="Target Google Drive folder name")
    p_speak.set_defaults(func=cmd_speak)

    # audition
    p_aud = sub.add_parser("audition", help="Generate side-by-side sample MP3s across multiple voices or custom blends")
    p_aud.add_argument(
        "--voices",
        default="oxford-narrator,archival-chronicler,warm-storyteller,atlantic-essayist,bbc-presenter",
        help="Comma-separated voice specs or blend formulas",
    )
    p_aud.add_argument("-t", "--text", default=None, help="Custom sample sentence to audition")
    p_aud.add_argument("-o", "--out-dir", default="output/auditions", help="Directory to write sample MP3s")
    p_aud.set_defaults(func=cmd_audition)

    # clone
    p_clone = sub.add_parser("clone", help="Register a 5-12s WAV voice sample or speak with zero-shot CPU cloning")
    c_sub = p_clone.add_subparsers(dest="clone_action", required=True)
    c_reg = c_sub.add_parser("register", help="Clean and register a reference audio sample under voices/clones/<name>.wav")
    c_reg.add_argument("name", help="Short identifier for the cloned voice (e.g. 'narrator-custom')")
    c_reg.add_argument("sample", help="Path to 5-15s clean speech WAV/MP3/M4A file")
    c_reg.add_argument("--max-sec", type=float, default=12.0, help="Max reference clip length in seconds (default 12s)")
    c_reg.add_argument("--ref-text", default=None, help="Optional transcript of the reference clip (used by F5-TTS accent cloner)")
    c_spk = c_sub.add_parser("speak", help="Synthesize speech using a registered clone or WAV path")
    c_spk.add_argument("voice", help="Registered clone name or path to reference WAV")
    c_grp = c_spk.add_mutually_exclusive_group(required=True)
    c_grp.add_argument("-t", "--text", help="Text to synthesize")
    c_grp.add_argument("-i", "--input-file", help="Path to input text file")
    c_spk.add_argument("-o", "--out", default="output/cloned_speech.mp3", help="Output file (.mp3 or .wav)")
    c_spk.add_argument("--hd", action="store_true", help="Use full 500M ChatterboxTTS (cfg_weight=0.65) for crisp studio fidelity")
    c_spk.add_argument("--f5", action="store_true", help="Use 335M F5-TTS Flow-Matching DiT for exact regional accent preservation")
    c_spk.add_argument("--gdrive", action="store_true", help="Upload output to Google Drive")
    p_clone.set_defaults(func=cmd_clone)

    # audiobook
    p_book = sub.add_parser("audiobook", help="Compile .md, .epub, .pdf, or .txt into a mastered multi-voice .m4b audiobook")
    p_book.add_argument("inputs", nargs="+", help="One or more input files (.md, .epub, .pdf, .txt)")
    p_book.add_argument("-v", "--voice", default="oxford-narrator", help="Main narrator voice preset, blend, or clone:<name>")
    p_book.add_argument(
        "--quote-voice",
        default="archival-chronicler",
        help="Distinct voice for blockquotes / primary sources ('none' to keep same as narrator)",
    )
    p_book.add_argument("--title", default=None, help="Override audiobook title")
    p_book.add_argument("--author", default=None, help="Audiobook author metadata")
    p_book.add_argument("--chapters", default=None, help="Optional chapter filter e.g. '1,2' or '1-3'")
    p_book.add_argument("--speed", type=float, default=None, help="Optional global speed override")
    p_book.add_argument("--cover", default=None, help="Optional custom square PNG/JPG cover image")
    p_book.add_argument("--bitrate", default="96k", help="AAC M4B audio bitrate (default 96k)")
    p_book.add_argument("--verbatim", action="store_true", help="Keep academic parenthetical citations & provenance notes")
    p_book.add_argument("-o", "--out-dir", default=None, help="Output directory (defaults to output/<book-slug>)")
    p_book.add_argument("--gdrive", action="store_true", help="Upload finished .m4b audiobook to Google Drive")
    p_book.add_argument("--gdrive-folder", default="Voice Studio Audiobooks", help="Target Google Drive folder name")
    p_book.set_defaults(func=cmd_audiobook)

    # cloud-render
    p_cloud = sub.add_parser(
        "cloud-render",
        help="Render a full multi-hour book in ~5 mins for $0 across 16 parallel GitHub Actions CPU runners",
    )
    p_cloud.add_argument("inputs", nargs="+", help="One or more input files (.md, .epub, .pdf, .txt)")
    p_cloud.add_argument("-v", "--voice", default="oxford-narrator", help="Main narrator voice")
    p_cloud.add_argument("--quote-voice", default="archival-chronicler", help="Blockquote voice ('none' for single voice)")
    p_cloud.add_argument("--title", default=None, help="Override audiobook title")
    p_cloud.add_argument("--author", default=None, help="Audiobook author metadata")
    p_cloud.add_argument("--chapters", default=None, help="Optional chapter filter e.g. '1-5'")
    p_cloud.add_argument("--speed", type=float, default=None, help="Optional global speed override")
    p_cloud.add_argument("--shards", type=int, default=16, help="Parallel GitHub Actions runners (default 16)")
    p_cloud.add_argument("--bitrate", default="96k", help="M4B AAC bitrate (default 96k)")
    p_cloud.add_argument("--repo", default="kialo29/voice-studio", help="GitHub worker repository")
    p_cloud.add_argument("--verbatim", action="store_true", help="Keep academic parenthetical citations")
    p_cloud.add_argument("-o", "--out-dir", default=None, help="Output directory")
    p_cloud.add_argument("--gdrive", action="store_true", help="Upload finished .m4b audiobook to Google Drive")
    p_cloud.add_argument("--gdrive-folder", default="Voice Studio Audiobooks", help="Target Google Drive folder name")
    p_cloud.set_defaults(func=cmd_cloud_render)

    # yt-sync
    p_yt = sub.add_parser("yt-sync", help="Generate mastered scene MP3s + exact wordTimings for a yt-studio project.json")
    p_yt.add_argument("project_json", help="Path to yt-studio projects/<channel>/<slug>/project.json")
    p_yt.add_argument("-v", "--voice", default="atlantic-essayist", help="Voice preset or blend formula")
    p_yt.add_argument("--speed", type=float, default=None, help="Optional speaking speed override")
    p_yt.add_argument("--pad", type=float, default=0.45, help="Post-speech scene breath padding in seconds (default 0.45)")
    p_yt.add_argument("--only-scene", default=None, help="Optional single scene ID to regenerate")
    p_yt.set_defaults(func=cmd_yt_sync)

    # Internal CI shard commands
    p_sp = sub.add_parser("shard-plan", help=argparse.SUPPRESS)
    p_sp.add_argument("--plan", required=True)
    p_sp.add_argument("--max-shards", type=int, default=16)
    p_sp.add_argument("--out-dir", required=True)
    p_sp.set_defaults(func=cmd_shard_plan)

    p_sw = sub.add_parser("shard-worker", help=argparse.SUPPRESS)
    p_sw.add_argument("--plan", required=True)
    p_sw.add_argument("--shard-spec", required=True)
    p_sw.add_argument("--out-dir", required=True)
    p_sw.add_argument("--voice", default="oxford-narrator")
    p_sw.add_argument("--quote-voice", default="archival-chronicler")
    p_sw.add_argument("--speed", type=float, default=None)
    p_sw.set_defaults(func=cmd_shard_worker)

    p_sm = sub.add_parser("shard-merge", help=argparse.SUPPRESS)
    p_sm.add_argument("--plan", required=True)
    p_sm.add_argument("--segments-dir", required=True)
    p_sm.add_argument("--out-dir", required=True)
    p_sm.add_argument("--bitrate", default="96k")
    p_sm.set_defaults(func=cmd_shard_merge)

    return p


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
