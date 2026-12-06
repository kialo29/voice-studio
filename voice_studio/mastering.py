"""
Broadcast Audiobook Mastering, Cover Art Generator & Chaptered M4B Compiler.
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

# Studio mastering filter chain:
# - 70 Hz highpass removes sub-bass rumble
# - +1.2 dB @ 180 Hz adds warm chest resonance
# - +0.8 dB @ 3.8 kHz adds crisp articulation clarity
# - EBU R128 / Audible ACX loudness target (-18 LUFS, -3.0 dBTP, LRA 9)
MASTERING_AF = (
    "highpass=f=70,"
    "equalizer=f=180:t=q:w=1.2:g=1.2,"
    "equalizer=f=3800:t=q:w=1.5:g=0.8,"
    "loudnorm=I=-18:TP=-3.0:LRA=9"
)


@dataclass
class ChapterAudioMeta:
    index: int
    title: str
    wav_path: Path
    mp3_path: Path
    duration_ms: int


def silence_samples(duration_ms: int, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    n = max(0, int(round(sample_rate * (duration_ms / 1000.0))))
    return np.zeros(n, dtype=np.float32)


def resample_if_needed(audio: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32)
    from scipy.signal import resample_poly

    g = math.gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    return resample_poly(audio, up, down).astype(np.float32)


def soft_fade_edges(audio: np.ndarray, fade_ms: int = 8, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Applies tiny 8ms cosine edge fades on chunks to eliminate zero-crossing clicks."""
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
    """Masters a WAV into MP3/WAV/M4A via FFmpeg and returns exact output duration in seconds."""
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
    """Creates a clean 1400x1400 classic publisher-style square audiobook cover."""
    size = 1400
    img = Image.new("RGB", (size, size), (18, 24, 38))
    draw = ImageDraw.Draw(img)

    # Subtle vertical gradient
    for y in range(size):
        t = y / size
        r = int(16 + 14 * t)
        g = int(23 + 18 * t)
        b = int(38 + 26 * t)
        draw.line([(0, y), (size, y)], fill=(r, g, b))

    # Classic double-rule gold frame
    gold = (206, 169, 104)
    muted = (158, 170, 190)
    cream = (244, 240, 232)
    draw.rectangle([68, 68, size - 68, size - 68], outline=gold, width=4)
    draw.rectangle([86, 86, size - 86, size - 86], outline=(110, 92, 62), width=2)

    font_kicker = _load_font(30, bold=True)
    font_title = _load_font(76, bold=True)
    font_author = _load_font(42, bold=False)

    # Top kicker
    draw.text((size // 2, 175), subtitle.upper(), fill=gold, font=font_kicker, anchor="mm")
    draw.line([(size // 2 - 180, 215), (size // 2 + 180, 215)], fill=gold, width=2)

    # Wrapped Book Title
    wrapped = textwrap.wrap(title.strip(), width=20)[:6]
    line_h = 96
    start_y = size // 2 - ((len(wrapped) - 1) * line_h) // 2 - 30
    for idx, ln in enumerate(wrapped):
        draw.text((size // 2, start_y + idx * line_h), ln, fill=cream, font=font_title, anchor="mm")

    # Bottom Author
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
    """
    Concatenates mastered chapter audio into a single chaptered .m4b audiobook
    with clickable chapter markers, embedded cover art, and Apple Books tags.
    """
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

    # Embed square cover art + Apple Books 'Audiobook' media kind (stik = 2)
    mp4 = MP4(str(out_m4b))
    mp4["\xa9nam"] = [title]
    mp4["\xa9alb"] = [title]
    mp4["\xa9ART"] = [author]
    mp4["\xa9gen"] = ["Audiobook"]
    mp4["stik"] = [2]  # 2 = Audiobook in iTunes / Apple Books / BookPlayer
    if cover_png and cover_png.exists():
        mp4["covr"] = [MP4Cover(cover_png.read_bytes(), imageformat=MP4Cover.FORMAT_PNG)]
    mp4.save()

    total_sec = probe_duration_sec(out_m4b)
    return out_m4b, total_sec


def slugify_filename(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (s[:max_len].strip("-")) or "chapter"
