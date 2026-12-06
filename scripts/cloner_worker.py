#!/usr/bin/env python3
"""
Persistent JSONL subprocess worker running inside `.venv-cloner` for zero-shot CPU/GPU voice cloning.
Supports two tiers on demand:
  - `mode="turbo"` (110M `ChatterboxTurboTTS(nano=True)` — ~10x faster CPU drafts)
  - `mode="hd"`    (500M `ChatterboxTTS` with `cfg_weight=0.65` — studio accent & timbre adherence)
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


def _emit(payload: dict) -> None:
    _protocol_out.write("VS_JSON:" + json.dumps(payload) + "\n")
    _protocol_out.flush()


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models: dict = {}

    def _get_model(mode: str):
        if mode not in models:
            with contextlib.redirect_stdout(sys.stderr):
                if mode == "hd":
                    from chatterbox.tts import ChatterboxTTS

                    models[mode] = ChatterboxTTS.from_pretrained(device=device)
                else:
                    from chatterbox.tts_turbo import ChatterboxTurboTTS

                    try:
                        models[mode] = ChatterboxTurboTTS.from_pretrained(device=device, nano=True)
                    except TypeError:
                        models[mode] = ChatterboxTurboTTS.from_pretrained(device=device)
        return models[mode]

    _emit({"status": "ready", "sr": 24000, "device": device})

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
            mode = req.get("mode", "turbo")
            cfg_weight = float(req.get("cfg_weight", 0.65))
            exaggeration = float(req.get("exaggeration", 0.45))
            temperature = float(req.get("temperature", 0.72))

            model = _get_model(mode)
            with contextlib.redirect_stdout(sys.stderr):
                if mode == "hd":
                    wav = model.generate(
                        text,
                        audio_prompt_path=prompt_wav,
                        cfg_weight=cfg_weight,
                        exaggeration=exaggeration,
                        temperature=temperature,
                    )
                else:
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
