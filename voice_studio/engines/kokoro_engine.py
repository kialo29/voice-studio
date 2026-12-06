"""
Kokoro-82M Synthesis Engine (v2 Human Prosody Edition):
  - Patches upstream Misaki G2P dictionary bugs (`read` VBP, `St` Saint)
  - Enforces warm narrative style-vector floor (`style_idx >= 75`) on short utterances & headings
  - Trims arbitrary neural edge padding & tames excessive mid-sentence comma stalls
  - Supports multi-voice vector blending, SHA-256 disk caching, and exact word-level timestamps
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

from voice_studio.linguistics import patch_misaki_lexicon
from voice_studio.mastering import (
    PUNCT_CHARS,
    remove_unpunctuated_phantom_pauses,
    tame_internal_pauses,
    trim_utterance_edges,
)

SAMPLE_RATE = 24000
MIN_NARRATIVE_STYLE_IDX = 75
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
PRESETS_FILE = ROOT_DIR / "presets" / "voices.json"
TRAINED_VOICES_DIR = ROOT_DIR / "voices" / "trained"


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


def parse_weighted_voice_entry(entry: str) -> Tuple[str, float]:
    """Parses `voice_id_or_path[:weight]` safely even when `trained:<name>` contains a colon."""
    entry = entry.strip()
    if ":" in entry:
        lhs, rhs = entry.rsplit(":", 1)
        try:
            wt = float(rhs)
            if lhs.strip():
                return lhs.strip(), wt
        except ValueError:
            pass
    return entry, 1.0


def resolve_kokoro_token(token: str) -> Tuple[str, Optional[str], Optional[float]]:
    """
    Resolves `trained:<name>`, relative/absolute `.pt` paths, or standard Kokoro IDs (`bm_george`)
    into `(loadable_id_or_abs_pt, lang_hint, speed_hint)`.
    """
    tok = token.strip()
    pt_candidate: Optional[Path] = None
    if tok.startswith("trained:"):
        stem = tok[len("trained:") :].strip()
        if stem.endswith(".pt"):
            stem = stem[:-3]
        pt_candidate = TRAINED_VOICES_DIR / f"{stem}.pt"
    elif tok.endswith(".pt"):
        p = Path(tok)
        pt_candidate = p if p.exists() else (ROOT_DIR / tok)

    if pt_candidate is not None:
        resolved_pt = pt_candidate.resolve()
        meta_file = resolved_pt.with_name(f"{resolved_pt.stem}.meta.json")
        lang_hint: Optional[str] = None
        speed_hint: Optional[float] = None
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                lang_hint = meta.get("lang")
                if meta.get("calibrated_speed") is not None:
                    speed_hint = float(meta["calibrated_speed"])
            except Exception:
                pass
        if lang_hint is None:
            stem_l = resolved_pt.stem.lower()
            if len(stem_l) >= 3 and stem_l[:2] in ("af", "am", "bf", "bm") and stem_l[2] == "_":
                lang_hint = stem_l[0]
        return str(resolved_pt), lang_hint, speed_hint

    lang = tok[0] if len(tok) >= 3 and tok[1] in ("f", "m") and tok[2] == "_" else None
    return tok, lang, None


def resolve_voice_spec(voice_spec: str, override_speed: Optional[float] = None) -> Tuple[str, str, str, float]:
    spec = voice_spec.strip()
    if spec.startswith("f5:"):
        target = spec[len("f5:") :].strip()
        return ("f5", target, "en", override_speed or 1.0)
    if spec.startswith("clone_hd:"):
        target = spec[len("clone_hd:") :].strip()
        return ("clone_hd", target, "en", override_speed or 1.0)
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

    parts = [pt.strip() for pt in re.split(r"[+,]", spec) if pt.strip()]
    first_tok, _ = parse_weighted_voice_entry(parts[0])
    _, lang_hint, speed_hint = resolve_kokoro_token(first_tok)
    lang = lang_hint or "a"
    default_spd = speed_hint if (len(parts) == 1 and speed_hint is not None) else 1.0
    speed = override_speed if override_speed is not None else default_spd
    return ("kokoro", spec, lang, speed)


def merge_punctuation_timings(raw_words: List[WordTiming]) -> List[WordTiming]:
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
    """In-memory cached Kokoro-82M engine with prosody floor, lexicon fixes, and pause trimming."""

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
                pipe = KPipeline(
                    lang_code=lang_code,
                    repo_id="hexgrad/Kokoro-82M",
                    model=self._shared_model,
                    device=self.device,
                )
            patch_misaki_lexicon(pipe.g2p)
            self._pipelines[lang_code] = pipe
        return self._pipelines[lang_code]

    def build_voice_tensor(self, formula: str, lang_code: str = "a") -> torch.FloatTensor:
        if formula in self._voice_tensors:
            return self._voice_tensors[formula]

        pipe = self._get_pipeline(lang_code)
        entries = [e.strip() for e in re.split(r"[+,]", formula) if e.strip()]
        parsed: List[Tuple[str, float]] = []
        for entry in entries:
            tok, wt = parse_weighted_voice_entry(entry)
            resolved_id_or_pt, _, _ = resolve_kokoro_token(tok)
            parsed.append((resolved_id_or_pt, wt))

        total_w = sum(w for _, w in parsed) or 1.0
        blended: Optional[torch.FloatTensor] = None
        for vid, w in parsed:
            norm_w = w / total_w
            v_tensor = pipe.load_single_voice(vid)
            blended = (v_tensor * norm_w) if blended is None else (blended + v_tensor * norm_w)

        assert blended is not None
        self._voice_tensors[formula] = blended.to(self.device)
        return self._voice_tensors[formula]

    def _infer_clause(
        self,
        pipe: KPipeline,
        clause_text: str,
        voice_tensor: torch.FloatTensor,
        eff_speed: float,
        excise_phantom_gaps: bool = True,
    ) -> Tuple[List[np.ndarray], List[WordTiming]]:
        audio_parts: List[np.ndarray] = []
        raw_timings: List[WordTiming] = []
        offset_sec = 0.0

        if pipe.lang_code in ("a", "b"):
            _, tokens = pipe.g2p(clause_text)
            for _gs, ps, tks in pipe.en_tokenize(tokens):
                if not ps:
                    continue
                if len(ps) > 510:
                    ps = ps[:510]
                style_idx = min(len(voice_tensor) - 1, max(len(ps) - 1, MIN_NARRATIVE_STYLE_IDX))
                output = pipe.model(ps, voice_tensor[style_idx], eff_speed, return_output=True)
                if output is None or output.audio is None:
                    continue
                if output.pred_dur is not None:
                    KPipeline.join_timestamps(tks, output.pred_dur)
                seg_np = output.audio.detach().cpu().numpy().astype(np.float32)

                if excise_phantom_gaps and len(tks) > 1:
                    unpunct: List[Tuple[float, float]] = []
                    for i_tk in range(len(tks) - 1):
                        cur_tk, nxt_tk = tks[i_tk], tks[i_tk + 1]
                        if cur_tk.start_ts is None or cur_tk.end_ts is None:
                            continue
                        has_p = (
                            any(c in PUNCT_CHARS for c in (cur_tk.phonemes or ""))
                            or any(c in PUNCT_CHARS for c in (nxt_tk.phonemes or ""))
                            or any(c in PUNCT_CHARS for c in (cur_tk.text or ""))
                            or any(c in PUNCT_CHARS for c in (nxt_tk.text or ""))
                        )
                        if not has_p:
                            unpunct.append((float(cur_tk.start_ts), float(cur_tk.end_ts)))
                    if unpunct:
                        seg_np = remove_unpunctuated_phantom_pauses(
                            seg_np, unpunctuated_boundaries_sec=unpunct, sample_rate=SAMPLE_RATE
                        )

                audio_parts.append(seg_np)
                for tok in tks:
                    if tok.text and tok.start_ts is not None and tok.end_ts is not None:
                        raw_timings.append(
                            WordTiming(
                                text=tok.text,
                                startSec=offset_sec + float(tok.start_ts),
                                endSec=offset_sec + float(tok.end_ts),
                            )
                        )
                offset_sec += len(seg_np) / SAMPLE_RATE
        else:
            for res in pipe(clause_text, voice=voice_tensor, speed=eff_speed, split_pattern=r"\n+"):
                if res.audio is None:
                    continue
                seg_np = res.audio.detach().cpu().numpy().astype(np.float32)
                audio_parts.append(seg_np)
                offset_sec += len(seg_np) / SAMPLE_RATE

        return audio_parts, raw_timings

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

        mode_tag = "timed" if need_timings else "flow"
        pt_sig_parts: List[str] = []
        for e in re.split(r"[+,]", formula):
            if not e.strip():
                continue
            tok, _ = parse_weighted_voice_entry(e)
            resolved_tok, _, _ = resolve_kokoro_token(tok)
            if resolved_tok.endswith(".pt") and Path(resolved_tok).exists():
                pt_sig_parts.append(f"{resolved_tok}:{Path(resolved_tok).stat().st_mtime_ns}")
        pt_sig = "|".join(pt_sig_parts)
        cache_key = hashlib.sha256(
            f"kokoro-v3|{mode_tag}|{formula}|{pt_sig}|{lang_code}|{eff_speed:.3f}|{text}".encode("utf-8")
        ).hexdigest()[:24]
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

        audio_parts, raw_timings = self._infer_clause(
            pipe, text, voice_tensor, eff_speed, excise_phantom_gaps=(not need_timings)
        )
        full_audio = (
            np.concatenate(audio_parts)
            if audio_parts
            else np.zeros(int(SAMPLE_RATE * 0.08), dtype=np.float32)
        )

        # Trim arbitrary leading/trailing model padding so stitched pauses are exact
        trimmed_audio, lead_trimmed_sec = trim_utterance_edges(full_audio, sample_rate=SAMPLE_RATE)
        max_dur = len(trimmed_audio) / float(SAMPLE_RATE)

        adjusted_timings: List[WordTiming] = []
        for w in raw_timings:
            s_t = max(0.0, w.startSec - lead_trimmed_sec)
            e_t = min(max_dur, max(s_t + 0.01, w.endSec - lead_trimmed_sec))
            adjusted_timings.append(WordTiming(text=w.text, startSec=s_t, endSec=e_t))

        merged_words = merge_punctuation_timings(adjusted_timings)

        # Smooth out any robotic >160ms mid-sentence comma stalls on flowing speech
        if not need_timings:
            trimmed_audio = tame_internal_pauses(trimmed_audio, text=text, sample_rate=SAMPLE_RATE)

        if use_cache:
            sf.write(str(wav_cache), trimmed_audio, SAMPLE_RATE)
            ts_cache.write_text(
                json.dumps([{"text": w.text, "startSec": w.startSec, "endSec": w.endSec} for w in merged_words]),
                encoding="utf-8",
            )

        return SynthResult(audio=trimmed_audio, sample_rate=SAMPLE_RATE, word_timings=merged_words)
