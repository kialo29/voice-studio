"""
Studio Audiobook Dataset Curator & Acoustic Quality Filter (`voice_studio.trainer.dataset_curator`).

Supports:
  1. Instant lightweight CPU sampling of 44.1 kHz studio human narrators from `MikhailT/hifi-tts`
     via the Hugging Face Datasets Server REST API (downloads only the selected crisp FLAC clips,
     not the full 30 GB archive).
  2. Full multi-hour streaming curation via `datasets.load_dataset(..., streaming=True)` for
     Google Colab GPU LoRA fine-tuning (`Orpheus-3B` + `SNAC 24kHz`).
  3. Local / Google Drive custom folder curation (`.wav`/`.flac`/`.mp3` + `.txt` sidecars or `metadata.csv`).
"""
from __future__ import annotations

import csv
import io
import json
import re
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from voice_studio.mastering import trim_utterance_edges

HF_ROWS_ENDPOINT = "https://datasets-server.huggingface.co/rows"

# Verified 44.1 kHz LibriVox studio narrators in `MikhailT/hifi-tts`
# Note: `clean` subset narrators (6097, 9017, 92) were selected by NVIDIA for >40 dB studio SNR
# and have deterministic slice offsets in `clean/test` (300 rows) and `clean/dev` (150 rows).
HIFI_STUDIO_SPEAKERS: Dict[str, dict] = {
    "phil_benson_uk": {
        "speaker_id": "6097",
        "name": "Phil Benson",
        "config": "clean",
        "lang": "b",
        "gender": "male",
        "accent": "UK Male (RP Studio)",
        "test_range": (0, 100),
        "dev_range": (0, 50),
        "notes": "Rich, measured British RP academic & classic literature narrator (~30h studio clean)",
    },
    "john_van_stan_us": {
        "speaker_id": "9017",
        "name": "John Van Stan",
        "config": "clean",
        "lang": "a",
        "gender": "male",
        "accent": "US Male (Studio)",
        "test_range": (100, 200),
        "dev_range": (50, 100),
        "notes": "Authoritative, warm American non-fiction & adventure narrator (~31h studio clean)",
    },
    "cori_samuel_warm": {
        "speaker_id": "92",
        "name": "Cori Samuel",
        "config": "clean",
        "lang": "b",
        "gender": "female",
        "accent": "UK/Commonwealth Female (Studio)",
        "test_range": (200, 300),
        "dev_range": (100, 150),
        "notes": "Intimate, articulate female literary storyteller (~27h studio clean)",
    },
    "helen_taylor_uk": {
        "speaker_id": "9136",
        "name": "Helen Taylor",
        "config": "other",
        "lang": "b",
        "gender": "female",
        "accent": "UK Female",
        "test_range": None,
        "dev_range": None,
        "notes": "Expressive British dramatic & classic fiction narrator (Colab GPU streaming)",
    },
    "tony_oliva_us": {
        "speaker_id": "6671",
        "name": "Tony Oliva",
        "config": "other",
        "lang": "a",
        "gender": "male",
        "accent": "US Male",
        "test_range": None,
        "dev_range": None,
        "notes": "Deep, steady American baritone narrator (Colab GPU streaming)",
    },
    "mike_pelton_us": {
        "speaker_id": "6670",
        "name": "Mike Pelton",
        "config": "other",
        "lang": "a",
        "gender": "male",
        "accent": "US Male",
        "test_range": None,
        "dev_range": None,
        "notes": "Conversational American storyteller (Colab GPU streaming)",
    },
    "maria_kasper_us": {
        "speaker_id": "8051",
        "name": "Maria Kasper",
        "config": "other",
        "lang": "a",
        "gender": "female",
        "accent": "US Female",
        "test_range": None,
        "dev_range": None,
        "notes": "Clear, poised American narrative non-fiction reader (Colab GPU streaming)",
    },
}


@dataclass
class ClipQualityReport:
    passed: bool
    reason: str
    duration_sec: float
    speech_duration_sec: float
    snr_db: float
    rms_db: float
    peak: float
    words_per_sec: float
    word_count: int


@dataclass
class CuratedClip:
    clip_id: str
    speaker_id: str
    speaker_name: str
    lang: str
    wav_path: str
    sample_rate: int
    duration_sec: float
    snr_db: float
    words_per_sec: float
    transcript: str


def resolve_hifi_speaker(speaker_key_or_id: str) -> Tuple[str, dict]:
    key = speaker_key_or_id.strip().lower()
    if key in HIFI_STUDIO_SPEAKERS:
        return key, HIFI_STUDIO_SPEAKERS[key]
    for k, meta in HIFI_STUDIO_SPEAKERS.items():
        if meta["speaker_id"] == key or meta["name"].lower().replace(" ", "_") == key:
            return k, meta
    raise ValueError(
        f"Unknown HiFi-TTS studio speaker '{speaker_key_or_id}'. "
        f"Available keys: {', '.join(HIFI_STUDIO_SPEAKERS.keys())} "
        f"(or IDs: {', '.join(m['speaker_id'] for m in HIFI_STUDIO_SPEAKERS.values())})"
    )


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = audio.astype(np.float32)
    if orig_sr == target_sr:
        return audio
    gcd = int(np.gcd(orig_sr, target_sr))
    up = target_sr // gcd
    down = orig_sr // gcd
    return resample_poly(audio, up, down).astype(np.float32)


def clean_transcript_text(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    return cleaned


def assess_clip_quality(
    audio: np.ndarray,
    sr: int,
    transcript: str,
    min_dur: float = 3.2,
    max_dur: float = 14.5,
    min_snr_db: float = 20.0,
    min_wps: float = 1.75,
    max_wps: float = 4.40,
    min_words: int = 6,
) -> ClipQualityReport:
    """
    Screens candidate audiobook utterances for clean studio acoustics and natural human pacing:
      - Rejects clipped takes, noisy room floors (<20 dB SNR), tiny 1-word fragments, and
        transcript-audio mismatches (abnormal words/sec).
    """
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = audio.astype(np.float32)

    dur = len(audio) / float(max(sr, 1))
    txt = clean_transcript_text(transcript)
    words = re.findall(r"[A-Za-z0-9']+", txt)
    n_words = len(words)

    if dur < min_dur:
        return ClipQualityReport(False, f"too_short ({dur:.2f}s < {min_dur:.2f}s)", dur, dur, 0.0, -90.0, 0.0, 0.0, n_words)
    if dur > max_dur:
        return ClipQualityReport(False, f"too_long ({dur:.2f}s > {max_dur:.2f}s)", dur, dur, 0.0, -90.0, 0.0, 0.0, n_words)
    if n_words < min_words:
        return ClipQualityReport(False, f"too_few_words ({n_words} < {min_words})", dur, dur, 0.0, -90.0, 0.0, 0.0, n_words)

    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0.997:
        return ClipQualityReport(False, f"clipping_detected (peak={peak:.4f})", dur, dur, 0.0, 0.0, peak, 0.0, n_words)
    if peak < 0.02:
        return ClipQualityReport(False, f"near_silent (peak={peak:.4f})", dur, dur, 0.0, -80.0, peak, 0.0, n_words)

    trimmed, _ = trim_utterance_edges(audio, sample_rate=sr)
    speech_dur = max(0.25, len(trimmed) / float(sr))

    rms = float(np.sqrt(np.mean(trimmed * trimmed) + 1e-12))
    rms_db = float(20.0 * np.log10(rms + 1e-9))
    if rms_db < -38.0:
        return ClipQualityReport(False, f"low_rms ({rms_db:.1f} dBFS)", dur, speech_dur, 0.0, rms_db, peak, 0.0, n_words)

    # Frame-level SNR: 90th-percentile voiced RMS vs 8th-percentile quiet-breath floor
    frame_len = max(1, int(sr * 0.025))
    hop = max(1, int(sr * 0.010))
    if len(audio) >= frame_len * 4:
        n_frames = 1 + (len(audio) - frame_len) // hop
        frame_rms = np.empty(n_frames, dtype=np.float32)
        for i in range(n_frames):
            seg = audio[i * hop : i * hop + frame_len]
            frame_rms[i] = np.sqrt(np.mean(seg * seg) + 1e-12)
        p_sig = float(np.percentile(frame_rms, 90))
        p_noise = float(np.percentile(frame_rms, 8))
        snr_db = float(20.0 * np.log10((p_sig + 1e-7) / (p_noise + 1e-7)))
    else:
        snr_db = 25.0

    if snr_db < min_snr_db:
        return ClipQualityReport(
            False, f"low_snr ({snr_db:.1f} dB < {min_snr_db:.1f} dB)", dur, speech_dur, snr_db, rms_db, peak, 0.0, n_words
        )

    wps = n_words / speech_dur
    if wps < min_wps or wps > max_wps:
        return ClipQualityReport(
            False,
            f"abnormal_speaking_rate ({wps:.2f} wps outside [{min_wps:.2f}, {max_wps:.2f}])",
            dur,
            speech_dur,
            snr_db,
            rms_db,
            peak,
            wps,
            n_words,
        )

    return ClipQualityReport(
        passed=True,
        reason="ok",
        duration_sec=round(dur, 3),
        speech_duration_sec=round(speech_dur, 3),
        snr_db=round(snr_db, 2),
        rms_db=round(rms_db, 2),
        peak=round(peak, 4),
        words_per_sec=round(wps, 3),
        word_count=n_words,
    )


def _fetch_hf_rows(dataset: str, config: str, split: str, offset: int, length: int, timeout: int = 20) -> List[dict]:
    params = urllib.parse.urlencode(
        {
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": offset,
            "length": length,
        }
    )
    url = f"{HF_ROWS_ENDPOINT}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "voice-studio/1.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return [item["row"] for item in payload.get("rows", [])]


def curate_hifi_rest_samples(
    speaker: str = "phil_benson_uk",
    out_dir: Optional[Path] = None,
    max_clips: int = 10,
    target_sr: int = 24000,
    min_dur: float = 3.8,
    max_dur: float = 12.5,
) -> List[CuratedClip]:
    """
    Fetches and quality-filters clean 44.1 kHz studio human audiobook takes from `MikhailT/hifi-tts`
    over HTTPS (zero multi-GB Parquet downloads required on CPU), resampling cleanly to `target_sr`.
    """
    spk_key, meta = resolve_hifi_speaker(speaker)
    if meta["config"] != "clean" or meta["test_range"] is None:
        raise ValueError(
            f"Speaker '{spk_key}' ({meta['name']}) is in HiFi-TTS '{meta['config']}' split, which is not "
            f"indexed for single-row REST sampling. Use one of the 3 clean studio narrators on CPU "
            f"(phil_benson_uk, john_van_stan_us, cori_samuel_warm) or run the Colab GPU notebook for streaming."
        )

    dest = (out_dir or (Path("voices") / "datasets" / spk_key)).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    manifest_file = dest / "manifest.json"

    # Reuse cached curated clips if already downloaded and sufficient
    if manifest_file.exists():
        existing_raw = json.loads(manifest_file.read_text(encoding="utf-8"))
        existing = [CuratedClip(**c) for c in existing_raw if Path(c["wav_path"]).exists()]
        if len(existing) >= max_clips:
            return existing[:max_clips]

    slices: List[Tuple[str, int, int]] = []
    t_start, t_end = meta["test_range"]
    slices.append(("test", t_start, t_end - t_start))
    if meta["dev_range"] is not None:
        d_start, d_end = meta["dev_range"]
        slices.append(("dev", d_start, d_end - d_start))

    curated: List[CuratedClip] = []
    clip_counter = 0

    for split_name, start_off, total_len in slices:
        if len(curated) >= max_clips:
            break
        step = 50
        for off in range(start_off, start_off + total_len, step):
            if len(curated) >= max_clips:
                break
            batch_len = min(step, start_off + total_len - off)
            rows = _fetch_hf_rows("MikhailT/hifi-tts", "clean", split_name, off, batch_len)
            for r_idx, row in enumerate(rows):
                if len(curated) >= max_clips:
                    break
                if str(row.get("speaker")) != meta["speaker_id"]:
                    continue
                dur_hint = float(row.get("duration") or 0.0)
                if dur_hint < min_dur or dur_hint > max_dur:
                    continue
                transcript = clean_transcript_text(
                    row.get("text_no_preprocessing") or row.get("text") or ""
                )
                # Prefer declarative/expressive prose sentences with proper punctuation
                if len(transcript.split()) < 7:
                    continue

                audio_list = row.get("audio") or []
                audio_url = audio_list[0].get("src") if isinstance(audio_list, list) and audio_list else None
                if not audio_url:
                    continue

                req = urllib.request.Request(audio_url, headers={"User-Agent": "voice-studio/1.1"})
                with urllib.request.urlopen(req, timeout=20) as a_resp:
                    audio_bytes = a_resp.read()

                pcm_orig, sr_orig = sf.read(io.BytesIO(audio_bytes), dtype="float32")
                report = assess_clip_quality(
                    pcm_orig,
                    sr_orig,
                    transcript=transcript,
                    min_dur=min_dur,
                    max_dur=max_dur,
                )
                if not report.passed:
                    continue

                pcm_target = resample_audio(pcm_orig, sr_orig, target_sr)
                # Peak-normalize gently to -3 dBFS so reference clips have consistent studio level
                pk = float(np.max(np.abs(pcm_target)))
                if pk > 1e-4:
                    pcm_target = pcm_target * (0.7079 / pk)

                clip_counter += 1
                cid = f"{spk_key}_{split_name}_{off + r_idx:04d}"
                wav_out = dest / f"{clip_counter:02d}_{cid}.wav"
                sf.write(str(wav_out), pcm_target, target_sr)

                curated.append(
                    CuratedClip(
                        clip_id=cid,
                        speaker_id=meta["speaker_id"],
                        speaker_name=meta["name"],
                        lang=meta["lang"],
                        wav_path=str(wav_out),
                        sample_rate=target_sr,
                        duration_sec=report.duration_sec,
                        snr_db=report.snr_db,
                        words_per_sec=report.words_per_sec,
                        transcript=transcript,
                    )
                )

    manifest_file.write_text(
        json.dumps([asdict(c) for c in curated], indent=2) + "\n",
        encoding="utf-8",
    )
    return curated


def curate_local_audio_dir(
    audio_dir: Path,
    out_dir: Optional[Path] = None,
    speaker_name: str = "custom_narrator",
    lang: str = "a",
    target_sr: int = 24000,
    max_clips: int = 50,
    min_dur: float = 2.8,
    max_dur: float = 16.0,
    min_snr_db: float = 18.0,
) -> List[CuratedClip]:
    """
    Curates custom user recordings from a directory containing:
      - `metadata.csv` (`filename|transcript` LJSpeech format), OR
      - `manifest.json` (`[{"wav_path": "...", "transcript": "..."}]`), OR
      - `.wav`/`.flac`/`.mp3` files paired with matching `<stem>.txt` transcript files.
    """
    audio_dir = audio_dir.resolve()
    dest = (out_dir or (audio_dir / "_curated_24k")).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    pairs: List[Tuple[Path, str]] = []
    meta_csv = audio_dir / "metadata.csv"
    meta_json = audio_dir / "manifest.json"

    if meta_csv.exists():
        with meta_csv.open("r", encoding="utf-8") as fh:
            reader = csv.reader(fh, delimiter="|")
            for row in reader:
                if len(row) < 2:
                    continue
                fname, txt = row[0].strip(), row[-1].strip()
                cand = audio_dir / fname
                if not cand.exists() and not cand.suffix:
                    for ext in (".wav", ".flac", ".mp3"):
                        if (audio_dir / f"{fname}{ext}").exists():
                            cand = audio_dir / f"{fname}{ext}"
                            break
                if cand.exists() and txt:
                    pairs.append((cand, txt))
    elif meta_json.exists():
        items = json.loads(meta_json.read_text(encoding="utf-8"))
        for it in items:
            p = Path(it.get("wav_path") or it.get("audio_path") or "")
            if not p.is_absolute():
                p = audio_dir / p
            txt = it.get("transcript") or it.get("text") or ""
            if p.exists() and txt:
                pairs.append((p, txt))
    else:
        for ext in ("*.wav", "*.flac", "*.mp3"):
            for audio_file in sorted(audio_dir.glob(ext)):
                txt_file = audio_file.with_suffix(".txt")
                if txt_file.exists():
                    txt = txt_file.read_text(encoding="utf-8").strip()
                    if txt:
                        pairs.append((audio_file, txt))

    curated: List[CuratedClip] = []
    for idx, (src_audio, transcript) in enumerate(pairs):
        if len(curated) >= max_clips:
            break
        pcm_orig, sr_orig = sf.read(str(src_audio), dtype="float32")
        report = assess_clip_quality(
            pcm_orig,
            sr_orig,
            transcript=transcript,
            min_dur=min_dur,
            max_dur=max_dur,
            min_snr_db=min_snr_db,
        )
        if not report.passed:
            continue
        pcm_24k = resample_audio(pcm_orig, sr_orig, target_sr)
        pk = float(np.max(np.abs(pcm_24k)))
        if pk > 1e-4:
            pcm_24k = pcm_24k * (0.7079 / pk)

        out_wav = dest / f"{len(curated) + 1:03d}_{src_audio.stem}.wav"
        sf.write(str(out_wav), pcm_24k, target_sr)
        curated.append(
            CuratedClip(
                clip_id=f"{speaker_name}_{idx + 1:03d}",
                speaker_id=speaker_name,
                speaker_name=speaker_name,
                lang=lang,
                wav_path=str(out_wav),
                sample_rate=target_sr,
                duration_sec=report.duration_sec,
                snr_db=report.snr_db,
                words_per_sec=report.words_per_sec,
                transcript=clean_transcript_text(transcript),
            )
        )

    (dest / "manifest.json").write_text(
        json.dumps([asdict(c) for c in curated], indent=2) + "\n",
        encoding="utf-8",
    )
    return curated


def stream_hifi_tts_for_gpu(
    speakers: Iterable[str] = ("phil_benson_uk", "john_van_stan_us", "cori_samuel_warm"),
    max_minutes_per_speaker: float = 45.0,
    target_sr: int = 24000,
) -> List[dict]:
    """
    Streaming multi-hour dataset builder for Google Colab GPU fine-tuning (`Orpheus-3B` / `Qwen3-TTS`).
    Uses `datasets.load_dataset('MikhailT/hifi-tts', ..., streaming=True)` so training starts in
    seconds without downloading 35 Parquet shards up front.
    """
    from datasets import load_dataset  # Installed in Colab GPU environment

    by_config: Dict[str, Dict[str, dict]] = {"clean": {}, "other": {}}
    for spk in speakers:
        key, meta = resolve_hifi_speaker(spk)
        by_config[meta["config"]][meta["speaker_id"]] = {"key": key, **meta, "sec": 0.0}

    target_sec = max_minutes_per_speaker * 60.0
    collected: List[dict] = []

    for cfg, spk_map in by_config.items():
        if not spk_map:
            continue
        ds = load_dataset("MikhailT/hifi-tts", cfg, split="train", streaming=True)
        for row in ds:
            if all(v["sec"] >= target_sec for v in spk_map.values()):
                break
            sid = str(row.get("speaker"))
            if sid not in spk_map or spk_map[sid]["sec"] >= target_sec:
                continue
            txt = clean_transcript_text(row.get("text_no_preprocessing") or row.get("text") or "")
            audio_info = row["audio"]
            pcm = np.asarray(audio_info["array"], dtype=np.float32)
            sr = int(audio_info["sampling_rate"])
            rep = assess_clip_quality(pcm, sr, transcript=txt, min_dur=3.0, max_dur=14.0)
            if not rep.passed:
                continue
            pcm_24k = resample_audio(pcm, sr, target_sr)
            spk_map[sid]["sec"] += rep.duration_sec
            collected.append(
                {
                    "speaker": spk_map[sid]["key"],
                    "speaker_name": spk_map[sid]["name"],
                    "text": txt,
                    "audio": {"array": pcm_24k, "sampling_rate": target_sr},
                    "duration_sec": rep.duration_sec,
                    "snr_db": rep.snr_db,
                }
            )
    return collected


def slice_and_transcribe_long_audio_gpu(
    audio_path: Path,
    speaker_name: str = "custom_narrator",
    max_minutes: float = 35.0,
    target_sr: int = 24000,
    whisper_model_size: str = "small.en",
) -> List[dict]:
    """
    Turns a single long vocal-extracted `.mp3` / `.wav` / `.m4a` file (e.g. a 35-minute documentary
    in `/content/drive/MyDrive/Voices/...`) into hundreds of studio-filtered `(audio_24k, transcript)`
    training pairs on Colab GPU using `faster-whisper` utterance timestamps + `assess_clip_quality`.
    """
    import subprocess
    import tempfile
    from faster_whisper import WhisperModel  # Installed in Colab GPU environment

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_24k_path = Path(tmp.name)

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(audio_path),
            "-t",
            str(max_minutes * 60.0 + 30.0),
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            str(wav_24k_path),
        ],
        check=True,
    )
    pcm_all, sr = sf.read(str(wav_24k_path), dtype="float32")
    wav_24k_path.unlink(missing_ok=True)

    whisper = WhisperModel(whisper_model_size, device="cuda", compute_type="float16")
    segments_iter, _ = whisper.transcribe(pcm_all, beam_size=5, vad_filter=True)

    records: List[dict] = []
    acc_sec = 0.0
    target_sec = max_minutes * 60.0

    # Group consecutive short Whisper segments into natural 4.0–12.5s sentence utterances
    buf_start: Optional[float] = None
    buf_end: float = 0.0
    buf_texts: List[str] = []

    def _flush_buf() -> None:
        nonlocal buf_start, buf_end, buf_texts, acc_sec
        if buf_start is None or not buf_texts:
            buf_start, buf_texts = None, []
            return
        i0 = max(0, int((buf_start - 0.08) * sr))
        i1 = min(len(pcm_all), int((buf_end + 0.12) * sr))
        seg_pcm = pcm_all[i0:i1]
        txt = clean_transcript_text(" ".join(buf_texts))
        rep = assess_clip_quality(seg_pcm, sr, transcript=txt, min_dur=3.2, max_dur=13.5, min_snr_db=22.0)
        if rep.passed:
            pk = float(np.max(np.abs(seg_pcm)))
            if pk > 1e-4:
                seg_pcm = seg_pcm * (0.7079 / pk)
            records.append(
                {
                    "speaker": speaker_name,
                    "speaker_name": speaker_name,
                    "text": txt,
                    "audio": {"array": seg_pcm.astype(np.float32), "sampling_rate": target_sr},
                    "duration_sec": rep.duration_sec,
                    "snr_db": rep.snr_db,
                }
            )
            acc_sec += rep.duration_sec
        buf_start, buf_texts = None, []

    for seg in segments_iter:
        if acc_sec >= target_sec:
            break
        s_txt = seg.text.strip()
        if not s_txt:
            continue
        if buf_start is None:
            buf_start = float(seg.start)
            buf_end = float(seg.end)
            buf_texts = [s_txt]
        elif (float(seg.end) - buf_start) <= 11.5 and (float(seg.start) - buf_end) <= 0.85:
            buf_end = float(seg.end)
            buf_texts.append(s_txt)
        else:
            _flush_buf()
            buf_start = float(seg.start)
            buf_end = float(seg.end)
            buf_texts = [s_txt]

        if buf_start is not None and (buf_end - buf_start) >= 4.2 and s_txt.endswith((".", "!", "?")):
            _flush_buf()

    _flush_buf()
    return records
