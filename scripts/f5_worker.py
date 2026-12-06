#!/usr/bin/env python3
"""
Warm isolated worker process for `F5-TTS` Flow-Matching Zero-Shot Voice Cloning (`.venv-f5`).

Applies a clean `soundfile`-backed `torchaudio.load` shim so `torchaudio>=2.10` never requires
`torchcodec` / `libnvrtc`, and supports both CUDA (Colab / GPU) and CPU inference (`nfe_step=16` default).
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import soundfile as sf
import torch
import torchaudio

# Bypass torchaudio>=2.10 torchcodec/libnvrtc requirement cleanly via libsndfile
torchaudio.load = lambda p, *a, **kw: (  # type: ignore[assignment]
    torch.from_numpy(sf.read(str(p), dtype="float32", always_2d=True)[0].T),
    sf.info(str(p)).samplerate,
)

from f5_tts.api import F5TTS  # noqa: E402


def _emit(payload: dict) -> None:
    sys.stdout.write(f"VS_JSON:{json.dumps(payload)}\n")
    sys.stdout.flush()


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = F5TTS(device=device)
    _emit({"status": "ready", "device": device, "engine": "f5-tts"})

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "quit":
                _emit({"status": "bye"})
                return
            if cmd != "synth":
                _emit({"status": "error", "error": f"Unknown command: {cmd}"})
                continue

            prompt_wav = Path(req["prompt_wav"])
            ref_text = req.get("ref_text", "")
            gen_text = req["text"]
            out_wav = Path(req["out_wav"])
            nfe_step = int(req.get("nfe_step", 24 if device == "cuda" else 16))
            speed = float(req.get("speed", 1.0))

            model.infer(
                ref_file=str(prompt_wav),
                ref_text=ref_text,
                gen_text=gen_text,
                file_wave=str(out_wav),
                nfe_step=nfe_step,
                speed=speed,
                remove_silence=False,
            )
            _emit({"status": "ok", "out_wav": str(out_wav)})
        except Exception as exc:
            _emit({"status": "error", "error": f"{exc}\n{traceback.format_exc()[-1500:]}"})


if __name__ == "__main__":
    main()
