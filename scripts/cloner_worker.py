#!/usr/bin/env python3
"""
Persistent JSONL subprocess worker running inside `.venv-cloner` for zero-shot CPU voice cloning.
Redirects library prints to stderr so stdout stays a pure JSONL IPC channel.
"""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

# Redirect default Python print() calls from third-party libraries to stderr
_protocol_out = sys.stdout
sys.stdout = sys.stderr

import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from chatterbox.tts_turbo import ChatterboxTurboTTS  # noqa: E402


def _emit(payload: dict) -> None:
    _protocol_out.write("VS_JSON:" + json.dumps(payload) + "\n")
    _protocol_out.flush()


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with contextlib.redirect_stdout(sys.stderr):
        try:
            model = ChatterboxTurboTTS.from_pretrained(device=device, nano=True)
        except TypeError:
            model = ChatterboxTurboTTS.from_pretrained(device=device)

    _emit({"status": "ready", "sr": int(model.sr), "device": device})

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "quit":
            break
        try:
            text = req["text"]
            prompt_wav = req["prompt_wav"]
            out_wav = req["out_wav"]
            with contextlib.redirect_stdout(sys.stderr):
                wav = model.generate(text, audio_prompt_path=prompt_wav)
            arr = wav.squeeze().detach().cpu().numpy()
            Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
            sf.write(out_wav, arr, int(model.sr))
            _emit(
                {
                    "status": "ok",
                    "out_wav": out_wav,
                    "sr": int(model.sr),
                    "duration_sec": round(len(arr) / float(model.sr), 3),
                }
            )
        except Exception as exc:
            _emit({"status": "error", "error": str(exc)})


if __name__ == "__main__":
    main()
