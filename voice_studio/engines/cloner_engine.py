"""
Zero-Shot CPU Voice Cloning Engine Wrapper.

Manages named voice clones under `voices/clones/<name>.wav` and communicates with
the isolated `.venv-cloner` Chatterbox-Nano worker process, resampling cleanly to 24 kHz.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from voice_studio.engines.kokoro_engine import SAMPLE_RATE, SynthResult
from voice_studio.linguistics import strip_markup_for_plain_cloner
from voice_studio.mastering import resample_if_needed, tame_internal_pauses, trim_utterance_edges

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
CLONES_DIR = ROOT_DIR / "voices" / "clones"
CLONER_PYTHON = ROOT_DIR / ".venv-cloner" / "bin" / "python"
WORKER_SCRIPT = ROOT_DIR / "scripts" / "cloner_worker.py"


def resolve_clone_prompt_wav(target: str) -> Path:
    """Resolves either a saved clone name ('ben') or direct audio path ('/path/to/clip.wav')."""
    direct = Path(target).expanduser()
    if direct.exists():
        return direct.resolve()
    named = CLONES_DIR / f"{target}.wav"
    if named.exists():
        return named.resolve()
    raise FileNotFoundError(
        f"Voice clone prompt '{target}' not found at '{direct}' or '{named}'. "
        f"Register one first with: voice-studio clone register <name> <sample_audio>"
    )


def register_voice_clone(name: str, source_audio: Path, max_sec: float = 12.0) -> Path:
    """
    Cleans, mono-converts, trims (5-12s sweet spot), and normalizes a reference audio sample
    into `voices/clones/<name>.wav` ready for zero-shot CPU cloning.
    """
    CLONES_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "-" for c in name.strip().lower()).strip("-")
    out_wav = CLONES_DIR / f"{safe_name}.wav"
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source_audio),
        "-t",
        str(max_sec),
        "-ac",
        "1",
        "-ar",
        "24000",
        "-af",
        "highpass=f=75,loudnorm=I=-18:TP=-2.0:LRA=9",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True)
    return out_wav


class ClonerEngine:
    """Warm subprocess client for Chatterbox-Nano zero-shot CPU voice cloning."""

    def __init__(self, cache_dir: Optional[Path] = None):
        self.cache_dir = cache_dir if cache_dir is not None else (ROOT_DIR / ".cache" / "chunks")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._proc: Optional[subprocess.Popen] = None

    @staticmethod
    def _read_json_msg(stdout) -> dict:
        while True:
            line = stdout.readline()
            if not line:
                raise RuntimeError("Cloner worker exited unexpectedly.")
            s = line.strip()
            if s.startswith("VS_JSON:"):
                return json.loads(s[len("VS_JSON:") :])

    def _ensure_worker(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        if not CLONER_PYTHON.exists():
            setup_sh = ROOT_DIR / "scripts" / "setup.sh"
            subprocess.run(["bash", str(setup_sh), "--cloner-only"], check=True)

        self._proc = subprocess.Popen(
            [str(CLONER_PYTHON), str(WORKER_SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
        )
        assert self._proc.stdout is not None
        info = self._read_json_msg(self._proc.stdout)
        if info.get("status") != "ready":
            raise RuntimeError(f"Unexpected cloner worker handshake: {info}")
        return self._proc

    def synthesize(
        self,
        text: str,
        clone_target: str,
        use_cache: bool = True,
        mode: str = "turbo",
    ) -> SynthResult:
        clean_text = strip_markup_for_plain_cloner(text)
        prompt_wav = resolve_clone_prompt_wav(clone_target)
        prompt_stat = f"{prompt_wav.name}:{prompt_wav.stat().st_size}:{int(prompt_wav.stat().st_mtime)}"
        cache_key = hashlib.sha256(f"clone-{mode}-v2|{prompt_stat}|{clean_text}".encode("utf-8")).hexdigest()[:24]
        wav_cache = self.cache_dir / f"{cache_key}.wav"

        if use_cache and wav_cache.exists():
            audio, sr = sf.read(str(wav_cache), dtype="float32")
            audio_24k = resample_if_needed(audio, sr, SAMPLE_RATE)
            return SynthResult(audio=audio_24k, sample_rate=SAMPLE_RATE, word_timings=[])

        proc = self._ensure_worker()
        assert proc.stdin is not None and proc.stdout is not None
        raw_out = self.cache_dir / f"{cache_key}.raw.wav"
        proc.stdin.write(
            json.dumps(
                {
                    "cmd": "synth",
                    "mode": mode,
                    "text": clean_text,
                    "prompt_wav": str(prompt_wav),
                    "out_wav": str(raw_out),
                }
            )
            + "\n"
        )
        proc.stdin.flush()

        resp = self._read_json_msg(proc.stdout)
        if resp.get("status") != "ok":
            raise RuntimeError(f"Voice cloning error: {resp.get('error')}")

        audio, sr = sf.read(str(raw_out), dtype="float32")
        raw_out.unlink(missing_ok=True)
        audio_24k = resample_if_needed(audio, sr, SAMPLE_RATE)
        audio_24k, _ = trim_utterance_edges(audio_24k, sample_rate=SAMPLE_RATE)
        audio_24k = tame_internal_pauses(audio_24k, text=clean_text, sample_rate=SAMPLE_RATE)
        if use_cache:
            sf.write(str(wav_cache), audio_24k, SAMPLE_RATE)
        return SynthResult(audio=audio_24k, sample_rate=SAMPLE_RATE, word_timings=[])

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=3)
            except Exception:
                self._proc.kill()
        self._proc = None
