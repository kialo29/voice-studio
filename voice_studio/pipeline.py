"""
End-to-End Multi-Voice Audiobook & Audio Production Pipeline (v2 Natural Cadence Edition).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from voice_studio.engines.cloner_engine import ClonerEngine
from voice_studio.engines.f5_engine import F5Engine
from voice_studio.engines.kokoro_engine import SAMPLE_RATE, KokoroEngine, SynthResult, resolve_voice_spec
from voice_studio.mastering import (
    ChapterAudioMeta,
    compile_m4b_audiobook,
    generate_audiobook_cover,
    master_audio_file,
    silence_samples,
    slugify_filename,
)
from voice_studio.normalizer import BookPlan, Chapter, Segment

console = Console()


class VoiceRouter:
    """Routes any segment cleanly across Kokoro-82M (including blends), Chatterbox, and F5-TTS Flow-Matching."""

    def __init__(self, device: Optional[str] = None, cache_dir: Optional[Path] = None):
        self._kokoro: Optional[KokoroEngine] = None
        self._cloner: Optional[ClonerEngine] = None
        self._f5: Optional[F5Engine] = None
        self.device = device
        self.cache_dir = cache_dir

    @property
    def kokoro(self) -> KokoroEngine:
        if self._kokoro is None:
            self._kokoro = KokoroEngine(device=self.device, cache_dir=self.cache_dir)
        return self._kokoro

    @property
    def cloner(self) -> ClonerEngine:
        if self._cloner is None:
            self._cloner = ClonerEngine(cache_dir=self.cache_dir)
        return self._cloner

    @property
    def f5(self) -> F5Engine:
        if self._f5 is None:
            self._f5 = F5Engine(cache_dir=self.cache_dir)
        return self._f5

    def synthesize_chunk(
        self,
        text: str,
        voice_spec: str,
        speed: Optional[float] = None,
        use_cache: bool = True,
        need_timings: bool = False,
    ) -> SynthResult:
        engine_type, target, _, _ = resolve_voice_spec(voice_spec, override_speed=speed)
        if engine_type == "f5":
            return self.f5.synthesize(text=text, clone_target=target, speed=speed, use_cache=use_cache)
        if engine_type == "clone_hd":
            return self.cloner.synthesize(text=text, clone_target=target, use_cache=use_cache, mode="hd")
        if engine_type == "clone":
            return self.cloner.synthesize(text=text, clone_target=target, use_cache=use_cache, mode="turbo")
        return self.kokoro.synthesize(
            text=text,
            voice_spec=voice_spec,
            speed=speed,
            use_cache=use_cache,
            need_timings=need_timings,
        )

    def close(self) -> None:
        if self._cloner is not None:
            self._cloner.close()
        if self._f5 is not None:
            self._f5.close()


def select_segment_voice(
    seg: Segment,
    narrator_voice: str,
    quote_voice: Optional[str] = None,
    heading_voice: Optional[str] = None,
) -> str:
    if seg.voice_override:
        return seg.voice_override
    if seg.role == "quote" and quote_voice:
        return quote_voice
    if seg.role in ("heading", "subheading") and heading_voice:
        return heading_voice
    return narrator_voice


def synthesize_segment_audio(
    router: VoiceRouter,
    seg: Segment,
    narrator_voice: str,
    quote_voice: Optional[str] = None,
    heading_voice: Optional[str] = None,
    speed: Optional[float] = None,
) -> np.ndarray:
    """
    Synthesizes all breath groups in `seg` with human tempo rubato and joins intra-paragraph
    clauses/sentences with empirically calibrated human pauses.
    """
    chosen_voice = select_segment_voice(seg, narrator_voice, quote_voice=quote_voice, heading_voice=heading_voice)
    _, _, _, base_speed = resolve_voice_spec(chosen_voice, override_speed=speed)
    parts: List[np.ndarray] = []
    chunks = seg.chunks or [seg.text]
    pauses = seg.chunk_pauses_ms if len(seg.chunk_pauses_ms) == len(chunks) else [740] * len(chunks)
    mults = seg.chunk_speeds_mult if len(seg.chunk_speeds_mult) == len(chunks) else [1.0] * len(chunks)

    for i, chunk_txt in enumerate(chunks):
        chunk_speed = round(base_speed * float(mults[i]), 3)
        res = router.synthesize_chunk(chunk_txt, voice_spec=chosen_voice, speed=chunk_speed, use_cache=True)
        parts.append(res.audio)
        if i < len(chunks) - 1:
            parts.append(silence_samples(pauses[i]))

    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def assemble_chapter_pcm(
    chapter: Chapter,
    seg_wavs: Dict[Tuple[int, int], Path],
) -> np.ndarray:
    """
    Stitches edge-trimmed per-segment WAVs for one chapter with exact Audible/BBC human cadence
    and subtle -66 dBFS continuous studio room tone (zero 2.5s voids, zero clipped transitions).
    """
    pieces: List[np.ndarray] = [silence_samples(420)]
    prev_role: Optional[str] = None

    for s_idx, seg in enumerate(chapter.segments):
        wav_file = seg_wavs[(chapter.index, s_idx)]
        audio, _ = sf.read(str(wav_file), dtype="float32")

        # Gentle 180ms speaker-handoff breath before entering a primary-source blockquote
        if prev_role is not None and prev_role != seg.role and seg.role == "quote":
            pieces.append(silence_samples(180))

        pieces.append(audio)
        pieces.append(silence_samples(seg.pause_after_ms))
        prev_role = seg.role

    pieces.append(silence_samples(800))
    return np.concatenate(pieces)


def produce_audiobook(
    plan: BookPlan,
    out_dir: Path,
    narrator_voice: str = "oxford-narrator",
    quote_voice: Optional[str] = "archival-chronicler",
    speed: Optional[float] = None,
    cover_png: Optional[Path] = None,
    bitrate: str = "96k",
    only_chapters: Optional[List[int]] = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    chapters_dir = out_dir / "chapters"
    seg_work_dir = out_dir / ".segments"
    chapters_dir.mkdir(parents=True, exist_ok=True)
    seg_work_dir.mkdir(parents=True, exist_ok=True)

    selected_chapters = [
        ch for ch in plan.chapters if (only_chapters is None or ch.index in only_chapters)
    ]
    if not selected_chapters:
        raise ValueError("No chapters matched selection.")

    total_chunks = sum(len(s.chunks) or 1 for ch in selected_chapters for s in ch.segments)
    router = VoiceRouter()
    seg_wavs: Dict[Tuple[int, int], Path] = {}

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total} sentences"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(f"Synthesizing '{plan.title}'", total=total_chunks)
            for ch in selected_chapters:
                for s_idx, seg in enumerate(ch.segments):
                    seg_wav = seg_work_dir / f"ch{ch.index:03d}_s{s_idx:04d}.wav"
                    pcm = synthesize_segment_audio(
                        router=router,
                        seg=seg,
                        narrator_voice=narrator_voice,
                        quote_voice=quote_voice,
                        speed=speed,
                    )
                    sf.write(str(seg_wav), pcm, SAMPLE_RATE)
                    seg_wavs[(ch.index, s_idx)] = seg_wav
                    progress.advance(task, advance=len(seg.chunks) or 1)
    finally:
        router.close()

    chapters_meta: List[ChapterAudioMeta] = []
    for ch in selected_chapters:
        ch_slug = slugify_filename(ch.title)
        raw_ch_wav = seg_work_dir / f"chapter_{ch.index:02d}_raw.wav"
        out_ch_mp3 = chapters_dir / f"{ch.index:02d}_{ch_slug}.mp3"

        ch_pcm = assemble_chapter_pcm(ch, seg_wavs)
        sf.write(str(raw_ch_wav), ch_pcm, SAMPLE_RATE)
        dur_sec = master_audio_file(raw_ch_wav, out_ch_mp3, bitrate="128k", apply_mastering=True)
        raw_ch_wav.unlink(missing_ok=True)

        chapters_meta.append(
            ChapterAudioMeta(
                index=ch.index,
                title=ch.title,
                wav_path=raw_ch_wav,
                mp3_path=out_ch_mp3,
                duration_ms=int(round(dur_sec * 1000)),
            )
        )

    final_cover = cover_png
    if final_cover is None or not final_cover.exists():
        final_cover = out_dir / "cover.png"
        generate_audiobook_cover(title=plan.title, author=plan.author, out_png=final_cover)

    book_slug = slugify_filename(plan.title, max_len=60)
    out_m4b = out_dir / f"{book_slug}.m4b"
    _, total_dur_sec = compile_m4b_audiobook(
        chapters_meta=chapters_meta,
        out_m4b=out_m4b,
        title=plan.title,
        author=plan.author,
        cover_png=final_cover,
        bitrate=bitrate,
    )

    for p in seg_work_dir.glob("*.wav"):
        p.unlink(missing_ok=True)
    try:
        seg_work_dir.rmdir()
    except OSError:
        pass

    return {
        "title": plan.title,
        "author": plan.author,
        "m4b_path": str(out_m4b),
        "cover_path": str(final_cover),
        "chapters_dir": str(chapters_dir),
        "chapter_files": [str(c.mp3_path) for c in chapters_meta],
        "duration_sec": round(total_dur_sec, 2),
        "chapters_count": len(chapters_meta),
    }


def render_shard_segments(
    plan: BookPlan,
    assignments: List[Tuple[int, int]],
    shard_out_dir: Path,
    narrator_voice: str = "oxford-narrator",
    quote_voice: Optional[str] = "archival-chronicler",
    speed: Optional[float] = None,
) -> int:
    shard_out_dir.mkdir(parents=True, exist_ok=True)
    ch_lookup = {ch.index: ch for ch in plan.chapters}
    router = VoiceRouter()
    rendered = 0
    try:
        for ch_idx, s_idx in assignments:
            ch = ch_lookup[ch_idx]
            seg = ch.segments[s_idx]
            out_wav = shard_out_dir / f"ch{ch_idx:03d}_s{s_idx:04d}.wav"
            pcm = synthesize_segment_audio(
                router=router,
                seg=seg,
                narrator_voice=narrator_voice,
                quote_voice=quote_voice,
                speed=speed,
            )
            sf.write(str(out_wav), pcm, SAMPLE_RATE)
            rendered += 1
    finally:
        router.close()
    return rendered


def merge_rendered_shards(
    plan: BookPlan,
    segments_dir: Path,
    out_dir: Path,
    bitrate: str = "96k",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    chapters_dir = out_dir / "chapters"
    chapters_dir.mkdir(parents=True, exist_ok=True)

    seg_wavs: Dict[Tuple[int, int], Path] = {}
    for ch in plan.chapters:
        for s_idx, _ in enumerate(ch.segments):
            candidate = segments_dir / f"ch{ch.index:03d}_s{s_idx:04d}.wav"
            if not candidate.exists():
                raise FileNotFoundError(f"Missing shard segment WAV: {candidate}")
            seg_wavs[(ch.index, s_idx)] = candidate

    chapters_meta: List[ChapterAudioMeta] = []
    for ch in plan.chapters:
        ch_slug = slugify_filename(ch.title)
        raw_ch_wav = out_dir / f"_tmp_ch_{ch.index:02d}.wav"
        out_ch_mp3 = chapters_dir / f"{ch.index:02d}_{ch_slug}.mp3"

        ch_pcm = assemble_chapter_pcm(ch, seg_wavs)
        sf.write(str(raw_ch_wav), ch_pcm, SAMPLE_RATE)
        dur_sec = master_audio_file(raw_ch_wav, out_ch_mp3, bitrate="128k", apply_mastering=True)
        raw_ch_wav.unlink(missing_ok=True)

        chapters_meta.append(
            ChapterAudioMeta(
                index=ch.index,
                title=ch.title,
                wav_path=raw_ch_wav,
                mp3_path=out_ch_mp3,
                duration_ms=int(round(dur_sec * 1000)),
            )
        )

    cover_path = out_dir / "cover.png"
    generate_audiobook_cover(title=plan.title, author=plan.author, out_png=cover_path)
    book_slug = slugify_filename(plan.title, max_len=60)
    out_m4b = out_dir / f"{book_slug}.m4b"

    _, total_dur_sec = compile_m4b_audiobook(
        chapters_meta=chapters_meta,
        out_m4b=out_m4b,
        title=plan.title,
        author=plan.author,
        cover_png=cover_path,
        bitrate=bitrate,
    )

    return {
        "title": plan.title,
        "author": plan.author,
        "m4b_path": str(out_m4b),
        "cover_path": str(cover_path),
        "chapters_dir": str(chapters_dir),
        "chapter_files": [str(c.mp3_path) for c in chapters_meta],
        "duration_ms_total": sum(c.duration_ms for c in chapters_meta),
        "duration_sec": round(total_dur_sec, 2),
        "chapters_count": len(chapters_meta),
    }
