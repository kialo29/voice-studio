"""
Zero-Subscription Bridge for `yt-studio` (`project.json` -> Mastered Scene MP3s + Exact Word Timestamps).
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Optional

import soundfile as sf

from voice_studio.engines.kokoro_engine import KokoroEngine
from voice_studio.mastering import master_audio_file, probe_duration_sec
from voice_studio.normalizer import load_lexicon, normalize_spoken_text


def sync_yt_studio_project(
    project_json_path: Path,
    voice_spec: str = "atlantic-essayist",
    speed: Optional[float] = None,
    pad_sec: float = 0.45,
    only_scene: Optional[str] = None,
    audio_out_dir: Optional[Path] = None,
    slug_override: Optional[str] = None,
) -> dict:
    """
    Drop-in free replacement for `voice-breeze.mjs` in `yt-studio`.
    Generates mastered MP3s + millisecond-accurate `wordTimings` per scene and updates `project.json`.
    """
    project_json_path = project_json_path.resolve()
    project = json.loads(project_json_path.read_text(encoding="utf-8"))

    # Infer yt-studio layout: <yt_root>/projects/<channel>/<slug>/project.json -> <yt_root>/public/projects/<channel>/<slug>/audio
    parts = project_json_path.parts
    inferred_slug = slug_override
    if audio_out_dir is None:
        if "projects" in parts:
            idx = parts.index("projects")
            yt_root = Path(*parts[:idx])
            rel_slug = "/".join(parts[idx + 1 : -1])
            inferred_slug = inferred_slug or rel_slug
            audio_out_dir = yt_root / "public" / "projects" / rel_slug / "audio"
        else:
            inferred_slug = inferred_slug or project_json_path.parent.name
            audio_out_dir = project_json_path.parent / "audio"

    audio_out_dir.mkdir(parents=True, exist_ok=True)
    lexicon = load_lexicon()
    engine = KokoroEngine()

    scenes = project.get("scenes", [])
    updated_count = 0

    with tempfile.TemporaryDirectory(prefix="yt_voice_") as tmpdir:
        tmp = Path(tmpdir)
        for scene in scenes:
            scene_id = scene.get("id")
            if not scene_id:
                continue
            if only_scene and scene_id != only_scene:
                continue

            spoken = (scene.get("spokenText") or scene.get("narration") or "").strip()
            if not spoken:
                continue

            norm_text = normalize_spoken_text(spoken, lexicon=lexicon, clean_academic=False)
            scene_voice = scene.get("voiceId") or voice_spec
            scene_speed = scene.get("voiceSpeed") if speed is None else speed

            res = engine.synthesize(
                norm_text,
                voice_spec=scene_voice,
                speed=scene_speed,
                use_cache=True,
                need_timings=True,
            )

            raw_wav = tmp / f"{scene_id}.wav"
            sf.write(str(raw_wav), res.audio, res.sample_rate)

            out_mp3 = audio_out_dir / f"{scene_id}.mp3"
            master_audio_file(raw_wav, out_mp3, bitrate="160k", apply_mastering=True)
            actual_dur = probe_duration_sec(out_mp3)

            # Scale token timestamps slightly if FFmpeg resampling/trimming shifted total length by a few ms
            raw_dur = len(res.audio) / res.sample_rate if len(res.audio) > 0 else actual_dur
            scale = (actual_dur / raw_dur) if raw_dur > 0 else 1.0

            scene["audioFile"] = (
                f"projects/{inferred_slug}/audio/{scene_id}.mp3"
                if inferred_slug
                else f"audio/{scene_id}.mp3"
            )
            scene["durationSec"] = round(max(actual_dur + pad_sec, 3.0), 2)
            scene["wordTimings"] = [
                {
                    "text": w.text,
                    "startSec": round(w.startSec * scale, 3),
                    "endSec": round(w.endSec * scale, 3),
                }
                for w in res.word_timings
            ]
            updated_count += 1

    project_json_path.write_text(json.dumps(project, indent=2) + "\n", encoding="utf-8")
    return {
        "project_json": str(project_json_path),
        "audio_dir": str(audio_out_dir),
        "scenes_synced": updated_count,
        "total_scenes": len(scenes),
    }
