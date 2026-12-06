"""
Kokoro-82M Synthesis Engine + Arbitrary Vector Voice Mixer + Exact Word Timestamps.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from kokoro import KPipeline

SAMPLE_RATE = 24000
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
PRESETS_FILE = ROOT_DIR / "presets" / "voices.json"


@dataclass
class WordTiming:
    text: str
    startSec: float
    endSec: float


@dataclass
class SynthResult:
    audio: np.ndarray
    sample_rate: int
    word_timings: List[WordTiming]


def load_voice_presets() -> dict:
    if PRESETS_FILE.exists():
        return json.loads(PRESETS_FILE.read_text(encoding="utf-8"))
    return {"presets": {}, "featured_base_voices": []}


def resolve_voice_spec(voice_spec: str, override_speed: Optional[float] = None) -> Tuple[str, str, str, float]:
    """
    Resolves a preset name, raw Kokoro ID, blend formula, or clone spec into:
    (engine, formula_or_path, lang_code, speed)

    Examples:
      "oxford-narrator" -> ("kokoro", "bm_george:0.65+bm_fable:0.35", "b", 0.95)
      "af_heart" -> ("kokoro", "af_heart:1.0", "a", 1.0)
      "bm_george:0.7+am_adam:0.3" -> ("kokoro", "bm_george:0.7+am_adam:0.3", "b", 1.0)
      "clone:voices/clones/ben.wav" -> ("clone", "voices/clones/ben.wav", "en", 1.0)
    """
    spec = voice_spec.strip()
    if spec.startswith("clone:"):
        target = spec[len("clone:") :].strip()
        return ("clone", target, "en", override_speed or 1.0)

    catalog = load_voice_presets()
    presets = catalog.get("presets", {})
    if spec in presets:
        p = presets[spec]
        engine = p.get("engine", "kokoro")
        formula = p["formula"]
        lang = p.get("lang", "a")
        speed = override_speed if override_speed is not None else float(p.get("speed", 1.0))
        return (engine, formula, lang, speed)

    # Parse raw voice or blend formula e.g. "bm_george:0.65+bm_fable:0.35" or "af_heart"
    parts = [pt.strip() for pt in re.split(r"[+,]", spec) if pt.strip()]
    first_id = parts[0].split(":")[0].strip()
    # Kokoro voice prefix: 'a' = US English, 'b' = UK English, 'e' = es, 'f' = fr, etc.
    lang = first_id[0] if len(first_id) >= 3 and first_id[1] in ("f", "m") else "a"
    speed = override_speed if override_speed is not None else 1.0
    return ("kokoro", spec, lang, speed)


def merge_punctuation_timings(raw_words: List[WordTiming]) -> List[WordTiming]:
    """Merges standalone punctuation tokens onto adjacent words for clean captions."""
    merged: List[WordTiming] = []
    join_next_hyphen = False

    for w in raw_words:
        token = w.text.strip()
        if not token:
            continue
        if token == "-" and merged:
            merged[-1].text += "-"
            merged[-1].endSec = max(merged[-1].endSec, w.endSec)
            join_next_hyphen = True
            continue
        if join_next_hyphen and merged:
            merged[-1].text += token
            merged[-1].endSec = max(merged[-1].endSec, w.endSec)
            join_next_hyphen = False
            continue
        if re.fullmatch(r"[.,!?;:'\"’”)\]]+", token) and merged:
            merged[-1].text += token
            merged[-1].endSec = max(merged[-1].endSec, w.endSec)
            continue
        if re.fullmatch(r"['\"‘“(]+", token):
            continue
        merged.append(WordTiming(text=token, startSec=round(w.startSec, 3), endSec=round(w.endSec, 3)))
    return merged


class KokoroEngine:
    """In-memory cached Kokoro-82M engine supporting voice blending, disk chunk cache, and word timings."""

    def __init__(self, device: Optional[str] = None, cache_dir: Optional[Path] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cache_dir = cache_dir if cache_dir is not None else (ROOT_DIR / ".cache" / "chunks")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._pipelines: Dict[str, KPipeline] = {}
        self._shared_model = None
        self._voice_tensors: Dict[str, torch.FloatTensor] = {}

    def _get_pipeline(self, lang_code: str) -> KPipeline:
        if lang_code not in self._pipelines:
            if self._shared_model is None:
                pipe = KPipeline(lang_code=lang_code, repo_id="hexgrad/Kokoro-82M", device=self.device)
                self._shared_model = pipe.model
            else:
                pipe = KPipeline(lang_code=lang_code, repo_id="hexgrad/Kokoro-82M", model=self._shared_model, device=self.device)
            self._pipelines[lang_code] = pipe
        return self._pipelines[lang_code]

    def build_voice_tensor(self, formula: str, lang_code: str = "a") -> torch.FloatTensor:
        """Computes normalized weighted blend across 1 or more Kokoro voice embeddings."""
        if formula in self._voice_tensors:
            return self._voice_tensors[formula]

        pipe = self._get_pipeline(lang_code)
        entries = [e.strip() for e in re.split(r"[+,]", formula) if e.strip()]
        parsed: List[Tuple[str, float]] = []
        for entry in entries:
            if ":" in entry:
                vid, wt_str = entry.split(":", 1)
                parsed.append((vid.strip(), float(wt_str)))
            else:
                parsed.append((entry.strip(), 1.0))

        total_w = sum(w for _, w in parsed) or 1.0
        blended: Optional[torch.FloatTensor] = None
        for vid, w in parsed:
            norm_w = w / total_w
            v_tensor = pipe.load_single_voice(vid)
            blended = (v_tensor * norm_w) if blended is None else (blended + v_tensor * norm_w)

        assert blended is not None
        self._voice_tensors[formula] = blended
        return blended

    def synthesize(
        self,
        text: str,
        voice_spec: str = "oxford-narrator",
        speed: Optional[float] = None,
        use_cache: bool = True,
        need_timings: bool = False,
    ) -> SynthResult:
        engine, formula, lang_code, eff_speed = resolve_voice_spec(voice_spec, override_speed=speed)
        if engine != "kokoro":
            raise ValueError(f"KokoroEngine received non-kokoro voice_spec: {voice_spec}")

        cache_key = hashlib.sha256(f"kokoro|{formula}|{lang_code}|{eff_speed:.3f}|{text}".encode("utf-8")).hexdigest()[:24]
        wav_cache = self.cache_dir / f"{cache_key}.wav"
        ts_cache = self.cache_dir / f"{cache_key}.words.json"

        if use_cache and wav_cache.exists() and (not need_timings or ts_cache.exists()):
            audio, sr = sf.read(str(wav_cache), dtype="float32")
            words: List[WordTiming] = []
            if need_timings and ts_cache.exists():
                raw = json.loads(ts_cache.read_text(encoding="utf-8"))
                words = [WordTiming(**w) for w in raw]
            return SynthResult(audio=audio, sample_rate=sr, word_timings=words)

        pipe = self._get_pipeline(lang_code)
        voice_tensor = self.build_voice_tensor(formula, lang_code=lang_code)

        audio_parts: List[np.ndarray] = []
        raw_timings: List[WordTiming] = []
        offset_sec = 0.0

        for res in pipe(text, voice=voice_tensor, speed=eff_speed, split_pattern=r"\n+"):
            if res.audio is None:
                continue
            seg_np = res.audio.detach().cpu().numpy().astype(np.float32)
            seg_dur = len(seg_np) / SAMPLE_RATE
            audio_parts.append(seg_np)

            if res.tokens:
                for tok in res.tokens:
                    if tok.text and tok.start_ts is not None and tok.end_ts is not None:
                        raw_timings.append(
                            WordTiming(
                                text=tok.text,
                                startSec=offset_sec + float(tok.start_ts),
                                endSec=offset_sec + float(tok.end_ts),
                            )
                        )
            offset_sec += seg_dur

        full_audio = np.concatenate(audio_parts) if audio_parts else np.zeros(int(SAMPLE_RATE * 0.1), dtype=np.float32)
        merged_words = merge_punctuation_timings(raw_timings)

        if use_cache:
            sf.write(str(wav_cache), full_audio, SAMPLE_RATE)
            ts_cache.write_text(
                json.dumps([{"text": w.text, "startSec": w.startSec, "endSec": w.endSec} for w in merged_words]),
                encoding="utf-8",
            )

        return SynthResult(audio=full_audio, sample_rate=SAMPLE_RATE, word_timings=merged_words)
