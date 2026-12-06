"""
Frontier Accent-Preserving Flow-Matching Cloner Wrapper (`F5-TTS` 335M DiT + `Vocos 24kHz`).

Preserves regional accents (Irish, Scottish, UK regional, Australian, US) and subtle prosodic
cadence from a 5–12s reference WAV + optional `.txt` sidecar transcript (`voices/clones/<name>.txt`).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Optional

import soundfile as sf

from voice_studio.engines.cloner_engine import CLONES_DIR, ROOT_DIR, resolve_clone_prompt_wav
from voice_studio.engines.kokoro_engine import SAMPLE_RATE, SynthResult
from voice_studio.linguistics import strip_markup_for_plain_cloner
from voice_studio.mastering import resample_if_needed, tame_internal_pauses, trim_utterance_edges

F5_PYTHON = ROOT_DIR / ".venv-f5" / "bin" / "python"
F5_WORKER = ROOT_DIR / "scripts" / "f5_worker.py"


def resolve_clone_ref_text(prompt_wav: Path, explicit_ref_text: Optional[str] = None) -> str:
    """Loads paired reference transcript from explicit string or `<prompt_wav>.txt` sidecar if present."""
    if explicit_ref_text and explicit_ref_text.strip():
        return explicit_ref_text.strip()
    sidecar = prompt_wav.with_suffix(".txt")
    if sidecar.exists():
        return sidecar.read_text(encoding="utf-8").strip()
    alt_sidecar = CLONES_DIR / f"{prompt_wav.stem}.txt"
    if alt_sidecar.exists():
        return alt_sidecar.read_text(encoding="utf-8").strip()
    return ""


class F5Engine:
    """Warm subprocess client for `F5-TTS` zero-shot Flow-Matching voice cloning."""

    def __init__(self, cache_dir: Optional[Path] = None):
        self.cache_dir = cache_dir if cache_dir is not None else (ROOT_DIR / ".cache" / "chunks")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._proc: Optional[subprocess.Popen] = None

    @staticmethod
    def _read_json_msg(stdout) -> dict:
        while True:
            line = stdout.readline()
            if not line:
                raise RuntimeError("F5-TTS worker exited unexpectedly.")
            s = line.strip()
            if s.startswith("VS_JSON:"):
                return json.loads(s[len("VS_JSON:") :])

    def _ensure_worker(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        if not F5_PYTHON.exists():
            raise RuntimeError(
                f"F5-TTS virtualenv not found at {F5_PYTHON}. "
                "Create `.venv-f5` with `pip install f5-tts vocos soundfile`."
            )
        self._proc = subprocess.Popen(
            [str(F5_PYTHON), str(F5_WORKER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
        )
        assert self._proc.stdout is not None
        info = self._read_json_msg(self._proc.stdout)
        if info.get("status") != "ready":
            raise RuntimeError(f"Unexpected F5-TTS worker handshake: {info}")
        return self._proc

    def synthesize(
        self,
        text: str,
        clone_target: str,
        speed: Optional[float] = None,
        ref_text: Optional[str] = None,
        use_cache: bool = True,
    ) -> SynthResult:
        clean_text = strip_markup_for_plain_cloner(text)
        prompt_wav = resolve_clone_prompt_wav(clone_target)
        resolved_ref = resolve_clone_ref_text(prompt_wav, explicit_ref_text=ref_text)
        eff_speed = float(speed) if speed is not None else 1.0

        prompt_stat = f"{prompt_wav.name}:{prompt_wav.stat().st_size}:{int(prompt_wav.stat().st_mtime)}"
        cache_key = hashlib.sha256(
            f"f5-v1|{prompt_stat}|{resolved_ref}|{eff_speed:.2f}|{clean_text}".encode("utf-8")
        ).hexdigest()[:24]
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
                    "text": clean_text,
                    "prompt_wav": str(prompt_wav),
                    "ref_text": resolved_ref,
                    "speed": eff_speed,
                    "out_wav": str(raw_out),
                }
            )
            + "\n"
        )
        proc.stdin.flush()

        resp = self._read_json_msg(proc.stdout)
        if resp.get("status") != "ok":
            raise RuntimeError(f"F5-TTS cloning error: {resp.get('error')}")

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
