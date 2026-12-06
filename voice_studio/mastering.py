"""
Broadcast Audiobook Mastering, Silence Trimming, Intra-Sentence Pause Tamer,
Room-Tone Generator & Chaptered M4B Compiler.
"""
from __future__ import annotations

import math
import re
import subprocess
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf
from mutagen.mp4 import MP4, MP4Cover
from PIL import Image, ImageDraw, ImageFont

SAMPLE_RATE = 24000

MASTERING_AF = (
    "highpass=f=70,"
    "equalizer=f=180:t=q:w=1.2:g=1.2,"
    "equalizer=f=3800:t=q:w=1.5:g=0.8,"
    "loudnorm=I=-18:TP=-3.0:LRA=9"
)

_ROOM_RNG = np.random.default_rng(42)


@dataclass
class ChapterAudioMeta:
    index: int
    title: str
    wav_path: Path
    mp3_path: Path
    duration_ms: int


def silence_samples(
    duration_ms: int,
    sample_rate: int = SAMPLE_RATE,
    room_tone_db: float = -66.0,
) -> np.ndarray:
    """
    Generates natural studio room-air pause samples instead of harsh -inf dBFS digital mute,
    keeping headphone listening continuous and organic across sentences.
    """
    n = max(0, int(round(sample_rate * (duration_ms / 1000.0))))
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    amp = float(10.0 ** (room_tone_db / 20.0))
    # Gentle 1-pole low-passed warm air noise (~400 Hz rolloff)
    white = _ROOM_RNG.standard_normal(n).astype(np.float32)
    out = np.empty(n, dtype=np.float32)
    alpha = 0.08
    acc = 0.0
    for idx in range(n):
        acc = (1.0 - alpha) * acc + alpha * float(white[idx])
        out[idx] = acc
    rms = float(np.sqrt(np.mean(out * out)) + 1e-9)
    out = (out / rms) * amp
    return soft_fade_edges(out, fade_ms=6, sample_rate=sample_rate)


def trim_utterance_edges(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    threshold_db: float = -43.0,
    pad_start_ms: int = 18,
    pad_end_ms: int = 34,
) -> Tuple[np.ndarray, float]:
    """
    Trims arbitrary neural-TTS leading & trailing silence down to exact natural onset/release pads.
    Returns `(trimmed_audio, trimmed_leading_seconds)` so word timestamps stay millisecond-accurate.
    """
    if len(audio) == 0:
        return audio, 0.0

    win = max(64, int(sample_rate * 0.010))  # 10ms energy window
    thresh = float(10.0 ** (threshold_db / 20.0))
    sq = audio * audio
    kernel = np.ones(win, dtype=np.float32) / float(win)
    env = np.sqrt(np.convolve(sq, kernel, mode="same"))

    active = np.flatnonzero(env > thresh)
    if len(active) == 0:
        return audio, 0.0

    pad_s = int(sample_rate * (pad_start_ms / 1000.0))
    pad_e = int(sample_rate * (pad_end_ms / 1000.0))
    start_idx = max(0, int(active[0]) - pad_s)
    end_idx = min(len(audio), int(active[-1]) + pad_e)

    trimmed = soft_fade_edges(audio[start_idx:end_idx], fade_ms=6, sample_rate=sample_rate)
    return trimmed, start_idx / float(sample_rate)


PUNCT_CHARS = frozenset(",;:—.?!…\"”’)")


def remove_unpunctuated_phantom_pauses(
    audio: np.ndarray,
    unpunctuated_boundaries_sec: List[Tuple[float, float]],
    sample_rate: int = SAMPLE_RATE,
    threshold_db: float = -41.0,
    max_unpunct_gap_ms: int = 55,
) -> np.ndarray:
    """
    Surgically eliminates neural TTS 'phantom pauses' (>65ms silent gaps inserted mid-phrase
    between two words that have ZERO punctuation between them, e.g. 'executions | per' or
    'overturns | that legend'), while leaving 100% of genuine comma/clause pauses untouched!
    """
    if len(audio) == 0 or not unpunctuated_boundaries_sec:
        return audio

    win = max(48, int(sample_rate * 0.008))
    thresh = float(10.0 ** (threshold_db / 20.0))
    env = np.sqrt(np.convolve(audio * audio, np.ones(win, dtype=np.float32) / float(win), mode="same"))

    max_keep = int(sample_rate * (max_unpunct_gap_ms / 1000.0))
    xfade = int(sample_rate * 0.008)  # 8ms smooth cosine crossfade

    # Collect non-overlapping sample intervals [cut_left, cut_right] to excise
    cuts: List[Tuple[int, int]] = []
    n = len(audio)

    for w_start_sec, w_end_sec in unpunctuated_boundaries_sec:
        # Search in the tail of word A + space before word B
        s_idx = max(win, int((w_end_sec - 0.36) * sample_rate))
        e_idx = min(n - win, int((w_end_sec + 0.06) * sample_rate))
        if e_idx <= s_idx + max_keep + 2 * xfade:
            continue
        # Never cut earlier than halfway through word A
        min_safe = max(win, int(((w_start_sec + w_end_sec) * 0.5) * sample_rate))
        s_idx = max(s_idx, min_safe)
        if e_idx <= s_idx + max_keep + 2 * xfade:
            continue

        sub_silent = env[s_idx:e_idx] <= thresh
        # Find longest silent run inside [s_idx, e_idx]
        best_len = 0
        best_run = None
        idx = 0
        sub_n = len(sub_silent)
        while idx < sub_n:
            if not sub_silent[idx]:
                idx += 1
                continue
            r0 = idx
            while idx < sub_n and sub_silent[idx]:
                idx += 1
            r1 = idx
            if (r1 - r0) > best_len:
                best_len = r1 - r0
                best_run = (s_idx + r0, s_idx + r1)

        if best_run and best_len > (max_keep + 2 * xfade):
            r_start, r_end = best_run
            if not cuts or r_start > cuts[-1][1] + win:
                cuts.append((r_start, r_end))

    if not cuts:
        return audio

    pieces: List[np.ndarray] = []
    cursor = 0
    keep_half = max_keep // 2
    fade_out = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, xfade, dtype=np.float32)))
    fade_in = 1.0 - fade_out

    for r_start, r_end in cuts:
        left_end = r_start + keep_half + xfade
        right_start = r_end - keep_half - xfade
        if right_start <= left_end:
            continue
        pieces.append(audio[cursor : left_end - xfade])
        blended = audio[left_end - xfade : left_end] * fade_out + audio[right_start : right_start + xfade] * fade_in
        pieces.append(blended)
        cursor = right_start + xfade

    pieces.append(audio[cursor:])
    return np.concatenate(pieces)


def tame_internal_pauses(
    audio: np.ndarray,
    text: str,
    sample_rate: int = SAMPLE_RATE,
    threshold_db: float = -44.0,
) -> np.ndarray:
    """
    Gentle safety ceiling on extreme internal glitches (>360ms on commas, >450ms on dashes)
    while preserving natural 260-350ms human clause pauses measured in real audiobooks.
    """
    if len(audio) < int(sample_rate * 0.5):
        return audio

    has_heavy_break = any(sym in text for sym in ("—", ";", ":", "…", "..."))
    max_gap_ms = 420 if has_heavy_break else 340
    max_gap = int(sample_rate * (max_gap_ms / 1000.0))
    xfade = int(sample_rate * 0.010)

    win = max(64, int(sample_rate * 0.010))
    thresh = float(10.0 ** (threshold_db / 20.0))
    env = np.sqrt(np.convolve(audio * audio, np.ones(win, dtype=np.float32) / float(win), mode="same"))
    is_silent = env <= thresh

    pieces: List[np.ndarray] = []
    n = len(audio)
    cursor = 0
    i = 0
    while i < n:
        if not is_silent[i]:
            i += 1
            continue
        run_start = i
        while i < n and is_silent[i]:
            i += 1
        run_end = i
        run_len = run_end - run_start

        if run_start > win and run_end < (n - win) and run_len > (max_gap + 2 * xfade):
            keep_half = max_gap // 2
            left_end = run_start + keep_half + xfade
            right_start = run_end - keep_half - xfade
            pieces.append(audio[cursor : left_end - xfade])
            fade_out = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, xfade, dtype=np.float32)))
            fade_in = 1.0 - fade_out
            blended = audio[left_end - xfade : left_end] * fade_out + audio[right_start : right_start + xfade] * fade_in
            pieces.append(blended)
            cursor = right_start + xfade

    if not pieces:
        return audio
    pieces.append(audio[cursor:])
    return np.concatenate(pieces)


def resample_if_needed(audio: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32)
    from scipy.signal import resample_poly

    g = math.gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    return resample_poly(audio, up, down).astype(np.float32)


def soft_fade_edges(audio: np.ndarray, fade_ms: int = 8, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    n_fade = min(int(sample_rate * fade_ms / 1000.0), len(audio) // 4)
    if n_fade <= 1:
        return audio
    out = audio.copy()
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, n_fade, dtype=np.float32)))
    out[:n_fade] *= ramp
    out[-n_fade:] *= ramp[::-1]
    return out


def master_audio_file(
    in_wav: Path,
    out_path: Path,
    bitrate: str = "128k",
    apply_mastering: bool = True,
) -> float:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(in_wav)]
    if apply_mastering:
        cmd += ["-af", MASTERING_AF]
    ext = out_path.suffix.lower()
    if ext == ".mp3":
        cmd += ["-ar", "44100", "-ac", "1", "-c:a", "libmp3lame", "-b:a", bitrate]
    elif ext in (".m4a", ".m4b"):
        cmd += ["-ar", "44100", "-ac", "1", "-c:a", "aac", "-b:a", bitrate]
    else:
        cmd += ["-ar", str(SAMPLE_RATE), "-ac", "1"]
    cmd.append(str(out_path))
    subprocess.run(cmd, check=True)
    return probe_duration_sec(out_path)


def probe_duration_sec(audio_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ],
        text=True,
    ).strip()
    return float(out)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size=size)
    return ImageFont.load_default()


def generate_audiobook_cover(
    title: str,
    author: str,
    out_png: Path,
    subtitle: str = "UNABRIDGED AUDIOBOOK EDITION",
) -> Path:
    size = 1400
    img = Image.new("RGB", (size, size), (18, 24, 38))
    draw = ImageDraw.Draw(img)

    for y in range(size):
        t = y / size
        r = int(16 + 14 * t)
        g = int(23 + 18 * t)
        b = int(38 + 26 * t)
        draw.line([(0, y), (size, y)], fill=(r, g, b))

    gold = (206, 169, 104)
    muted = (158, 170, 190)
    cream = (244, 240, 232)
    draw.rectangle([68, 68, size - 68, size - 68], outline=gold, width=4)
    draw.rectangle([86, 86, size - 86, size - 86], outline=(110, 92, 62), width=2)

    font_kicker = _load_font(30, bold=True)
    font_title = _load_font(76, bold=True)
    font_author = _load_font(42, bold=False)

    draw.text((size // 2, 175), subtitle.upper(), fill=gold, font=font_kicker, anchor="mm")
    draw.line([(size // 2 - 180, 215), (size // 2 + 180, 215)], fill=gold, width=2)

    wrapped = textwrap.wrap(title.strip(), width=20)[:6]
    line_h = 96
    start_y = size // 2 - ((len(wrapped) - 1) * line_h) // 2 - 30
    for idx, ln in enumerate(wrapped):
        draw.text((size // 2, start_y + idx * line_h), ln, fill=cream, font=font_title, anchor="mm")

    draw.line([(size // 2 - 120, size - 255), (size // 2 + 120, size - 255)], fill=gold, width=2)
    author_label = (author or "Voice Studio").strip()
    draw.text((size // 2, size - 190), author_label, fill=muted, font=font_author, anchor="mm")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_png), format="PNG")
    return out_png


def _escape_ffmetadata(val: str) -> str:
    return (
        val.replace("\\", "\\\\")
        .replace("=", "\\=")
        .replace(";", "\\;")
        .replace("#", "\\#")
        .replace("\n", " ")
    )


def compile_m4b_audiobook(
    chapters_meta: List[ChapterAudioMeta],
    out_m4b: Path,
    title: str,
    author: str = "Voice Studio",
    cover_png: Optional[Path] = None,
    bitrate: str = "96k",
) -> Tuple[Path, float]:
    out_m4b.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="voice_studio_m4b_") as tmpdir:
        tmp = Path(tmpdir)
        concat_txt = tmp / "concat.txt"
        meta_txt = tmp / "ffmetadata.txt"

        concat_lines: List[str] = []
        meta_lines: List[str] = [
            ";FFMETADATA1",
            f"title={_escape_ffmetadata(title)}",
            f"album={_escape_ffmetadata(title)}",
            f"artist={_escape_ffmetadata(author)}",
            f"album_artist={_escape_ffmetadata(author)}",
            "genre=Audiobook",
            "",
        ]

        cursor_ms = 0
        for ch in chapters_meta:
            safe_path = str(ch.mp3_path.resolve()).replace("'", "'\\''")
            concat_lines.append(f"file '{safe_path}'")
            start_ms = cursor_ms
            end_ms = cursor_ms + max(1000, ch.duration_ms)
            meta_lines.extend(
                [
                    "[CHAPTER]",
                    "TIMEBASE=1/1000",
                    f"START={start_ms}",
                    f"END={end_ms}",
                    f"title={_escape_ffmetadata(ch.title)}",
                    "",
                ]
            )
            cursor_ms = end_ms

        concat_txt.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
        meta_txt.write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_txt),
            "-i",
            str(meta_txt),
            "-map_metadata",
            "1",
            "-map_chapters",
            "1",
            "-vn",
            "-ar",
            "44100",
            "-ac",
            "1",
            "-c:a",
            "aac",
            "-b:a",
            bitrate,
            "-movflags",
            "+faststart",
            str(out_m4b),
        ]
        subprocess.run(cmd, check=True)

    mp4 = MP4(str(out_m4b))
    mp4["\xa9nam"] = [title]
    mp4["\xa9alb"] = [title]
    mp4["\xa9ART"] = [author]
    mp4["\xa9gen"] = ["Audiobook"]
    mp4["stik"] = [2]
    if cover_png and cover_png.exists():
        mp4["covr"] = [MP4Cover(cover_png.read_bytes(), imageformat=MP4Cover.FORMAT_PNG)]
    mp4.save()

    total_sec = probe_duration_sec(out_m4b)
    return out_m4b, total_sec


def slugify_filename(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (s[:max_len].strip("-")) or "chapter"
