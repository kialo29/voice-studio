"""
Point-and-Click Web Studio Server (`voice_studio.webapp.server`).

Provides a zero-code browser interface for:
  - Pasting large text chunks or uploading `.txt`, `.md`, `.epub`, `.pdf` manuscripts
  - Live sentence-by-sentence progress tracking + instant browser playback + 1-click download
  - Automatic upload of finished `.mp3` / `.m4b` files to Google Drive (`Voice Studio Audiobooks`)
  - Optional 16-runner GitHub Actions parallel cloud speedup for massive books
  - Visual voice blending & 1-click audio/video voice cloning or fast `.pt` voice fitting
  - Custom word pronunciation dictionary editor
"""
from __future__ import annotations

import json
import mimetypes
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.parse
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf

from voice_studio.cloud_farm import dispatch_cloud_render
from voice_studio.engines.cloner_engine import CLONES_DIR, register_voice_clone
from voice_studio.engines.kokoro_engine import (
    PRESETS_FILE,
    ROOT_DIR,
    SAMPLE_RATE,
    TRAINED_VOICES_DIR,
    load_voice_presets,
    resolve_voice_spec,
)
from voice_studio.gdrive_sync import upload_to_gdrive
from voice_studio.mastering import (
    ChapterAudioMeta,
    compile_m4b_audiobook,
    generate_audiobook_cover,
    master_audio_file,
    slugify_filename,
)
from voice_studio.normalizer import (
    _make_segment,
    load_lexicon,
    normalize_spoken_text,
    parse_document,
)
from voice_studio.pipeline import (
    VoiceRouter,
    assemble_chapter_pcm,
    synthesize_segment_audio,
)
from voice_studio.trainer.kokoro_fitter import fit_kokoro_voice_from_unlabeled_audio

STATIC_DIR = Path(__file__).resolve().parent / "static"
WEB_WORK_DIR = ROOT_DIR / "output" / "webapp"
UPLOADS_DIR = WEB_WORK_DIR / "uploads"
PREVIEWS_DIR = WEB_WORK_DIR / "previews"
JOBS_OUT_DIR = WEB_WORK_DIR / "creations"
HISTORY_FILE = WEB_WORK_DIR / "history.json"
LEXICON_FILE = ROOT_DIR / "presets" / "lexicon.json"

FRIENDLY_TITLES: Dict[str, str] = {
    "hifi-british-phil": "Phil Benson — British Studio Narrator (Trained .pt)",
    "hifi-american-john": "John Van Stan — American Studio Narrator (Trained .pt)",
    "hifi-storyteller-cori": "Cori Samuel — Warm Literary Storyteller (Trained .pt)",
    "oxford-narrator": "Oxford Historian (Rich British Documentary)",
    "warm-storyteller": "Warm Storyteller (Intimate US Fiction)",
    "atlantic-essayist": "Atlantic Essayist (Crisp Explainer)",
    "bbc-presenter": "BBC Presenter (Articulate UK Female)",
    "archival-chronicler": "Archival Chronicler (Deep Primary-Source Voice)",
    "calm-scholar": "Calm Scholar (Measured Analytical)",
    "dramatic-bard": "Dramatic Bard (Expressive Epic & Dialogue)",
    "american-anchor": "American Anchor (Authoritative Non-Fiction)",
}


def extract_cleanest_voice_window(source_media: Path, out_wav: Path, win_sec: float = 9.5) -> Path:
    """
    Automatically extracts the highest-SNR solo speech window (~9.5s) from any uploaded
    audio or video file (even a 40-minute podcast or lecture).
    """
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        scan_wav = Path(tmp.name)

    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(source_media),
                "-t",
                "600",
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                str(scan_wav),
            ],
            check=True,
        )
        pcm, sr = sf.read(str(scan_wav), dtype="float32")
    finally:
        scan_wav.unlink(missing_ok=True)

    win_n = int(sr * win_sec)
    if len(pcm) <= int(sr * 13.5):
        sf.write(str(out_wav), pcm, sr)
        return out_wav

    best_score = -1e9
    best_start = 0
    step = int(sr * 2.0)
    fl = int(sr * 0.025)
    hop = int(sr * 0.010)

    # Prefer windows after first 15s if file is >60s to skip intro jingles
    start_offset = int(sr * 15.0) if len(pcm) > int(sr * 60.0) else 0

    for i0 in range(start_offset, max(start_offset + 1, len(pcm) - win_n), step):
        seg = pcm[i0 : i0 + win_n]
        if len(seg) < win_n:
            break
        peak = float(np.max(np.abs(seg)))
        if peak < 0.03 or peak > 0.998:
            continue
        frms = np.array(
            [np.sqrt(np.mean(seg[j : j + fl] ** 2) + 1e-12) for j in range(0, len(seg) - fl, hop)],
            dtype=np.float32,
        )
        p90 = float(np.percentile(frms, 90))
        p08 = float(np.percentile(frms, 8))
        snr = 20.0 * np.log10((p90 + 1e-7) / (p08 + 1e-7))
        voiced_frac = float(np.mean(frms > p90 * 0.15))
        edge_pen = 8.0 * float(np.sqrt(np.mean(seg[: int(0.18 * sr)] ** 2)) + np.sqrt(np.mean(seg[-int(0.18 * sr) :] ** 2)))
        duty_pen = 0.0 if (0.50 <= voiced_frac <= 0.86) else 15.0
        score = snr + 8.0 * voiced_frac - edge_pen - duty_pen
        if score > best_score:
            best_score = score
            best_start = i0

    chosen = pcm[best_start : best_start + win_n]
    sf.write(str(out_wav), chosen, sr)
    return out_wav


class StudioWebEngine:
    """Thread-safe controller managing warm synthesis, uploads, voice creation, and jobs."""

    def __init__(self) -> None:
        for d in (WEB_WORK_DIR, UPLOADS_DIR, PREVIEWS_DIR, JOBS_OUT_DIR):
            d.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._router = VoiceRouter()
        self.jobs: Dict[str, dict] = {}
        self.history: List[dict] = self._load_history()

        # Pre-warm Kokoro pipelines in background so first user click is instant
        threading.Thread(target=self._warmup, daemon=True).start()

    def _warmup(self) -> None:
        try:
            with self._lock:
                self._router.kokoro._get_pipeline("b")
                self._router.kokoro._get_pipeline("a")
        except Exception:
            pass

    def _load_history(self) -> List[dict]:
        if HISTORY_FILE.exists():
            try:
                items = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
                return [it for it in items if Path(it.get("local_path", "")).exists()]
            except Exception:
                return []
        return []

    def _save_history(self) -> None:
        HISTORY_FILE.write_text(json.dumps(self.history[:25], indent=2) + "\n", encoding="utf-8")

    def file_url(self, path: Path, download: bool = False) -> str:
        rel = path.resolve().relative_to(WEB_WORK_DIR.resolve()).as_posix()
        q = "?download=1" if download else ""
        return f"/api/files/{urllib.parse.quote(rel)}{q}"

    def build_catalog(self) -> dict:
        cat = load_voice_presets()
        presets = cat.get("presets", {})

        trained_voices = []
        blended_voices = []
        for pid, meta in presets.items():
            formula = meta.get("formula", "")
            label = FRIENDLY_TITLES.get(pid, pid.replace("-", " ").title())
            entry = {
                "id": pid,
                "label": label,
                "speed": float(meta.get("speed", 1.0)),
                "description": meta.get("description", ""),
                "blendable": not formula.startswith("clone"),
                "blend_token": formula if formula.endswith(".pt") else pid,
            }
            if formula.endswith(".pt"):
                entry["blend_token"] = f"trained:{Path(formula).stem}"
                trained_voices.append(entry)
            else:
                # For blend dropdowns, only single-token `.pt` or base IDs blend directly cleanly
                entry["blendable"] = ("+" not in formula and "," not in formula)
                blended_voices.append(entry)

        cloned_voices = []
        if CLONES_DIR.exists():
            for c_wav in sorted(CLONES_DIR.glob("*.wav")):
                stem = c_wav.stem
                pretty = stem.replace("-", " ").replace("_", " ").title()
                cloned_voices.append(
                    {
                        "id": f"clone_hd:{stem}",
                        "label": f"{pretty} (Cloned Voice — 500M Studio HD)",
                        "speed": 1.0,
                        "description": f"High-adherence 500M zero-shot voice clone from {c_wav.name}",
                        "blendable": False,
                    }
                )
                cloned_voices.append(
                    {
                        "id": f"clone:{stem}",
                        "label": f"{pretty} (Cloned Voice — Fast Draft)",
                        "speed": 1.0,
                        "description": f"Fast CPU 110M zero-shot voice clone from {c_wav.name}",
                        "blendable": False,
                    }
                )

        base_voices = []
        for bv in cat.get("featured_base_voices", []):
            base_voices.append(
                {
                    "id": bv["id"],
                    "label": f"{bv['id']} — {bv['accent']} ({bv['notes']})",
                    "speed": 0.94,
                    "description": f"{bv['accent']} · {bv['notes']}",
                    "blendable": True,
                    "blend_token": bv["id"],
                }
            )

        live_history = [it for it in self.history if Path(it.get("local_path", "")).exists()]
        return {
            "voice_groups": [
                {"label": "Studio Human-Trained Voices (Fast)", "voices": trained_voices},
                {"label": "Signature Narrator Presets (Fast)", "voices": blended_voices},
                {"label": "Your Cloned Voices", "voices": cloned_voices},
                {"label": "Individual Base Voices (Mixable)", "voices": base_voices},
            ],
            "lexicon": load_lexicon(),
            "history": live_history[:15],
        }

    def preview_voice(self, voice_spec: str, speed: Optional[float] = None, text: Optional[str] = None) -> dict:
        sample = (
            text
            or "In the quiet warmth of an autumn evening, a great audiobook voice knows precisely where to pause — and how to let every sentence breathe."
        )
        lex = load_lexicon()
        norm = normalize_spoken_text(sample, lexicon=lex, clean_academic=False)
        seg = _make_segment("narrator", norm, para_pause_ms=900)

        with self._lock:
            pcm = synthesize_segment_audio(router=self._router, seg=seg, narrator_voice=voice_spec, speed=speed)

        out_mp3 = PREVIEWS_DIR / f"preview_{slugify_filename(voice_spec)}_{int(time.time() * 1000) % 100000}.mp3"
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            raw_w = Path(tmp.name)
        sf.write(str(raw_w), pcm, SAMPLE_RATE)
        dur = master_audio_file(raw_w, out_mp3, bitrate="160k", apply_mastering=True)
        raw_w.unlink(missing_ok=True)
        return {"audio_url": self.file_url(out_mp3, download=False), "duration_sec": round(dur, 2)}

    def save_blend_preset(self, name: str, formula: str, speed: float) -> dict:
        preset_id = slugify_filename(name, max_len=36)
        cat = load_voice_presets()
        # Infer lang ('a' or 'b') from first component
        _, _, lang, _ = resolve_voice_spec(formula)
        cat.setdefault("presets", {})[preset_id] = {
            "engine": "kokoro",
            "formula": formula,
            "lang": lang,
            "speed": round(speed, 2),
            "description": f"Custom voice mix ({formula})",
        }
        PRESETS_FILE.write_text(json.dumps(cat, indent=2) + "\n", encoding="utf-8")
        FRIENDLY_TITLES[preset_id] = f"{name.strip()} (Custom Mix)"
        return {"preset_id": preset_id}

    def create_voice_from_audio(self, media_path: Path, name: str, method: str = "clone", lang: str = "b") -> dict:
        slug = slugify_filename(name, max_len=32)
        window_wav = UPLOADS_DIR / f"_clean_window_{slug}.wav"
        extract_cleanest_voice_window(media_path, window_wav, win_sec=9.5)

        if method == "fit_pt":
            with self._lock:
                fit_kokoro_voice_from_unlabeled_audio(voice_name=slug, wav_path=window_wav, lang=lang, optimization_steps=8)
            FRIENDLY_TITLES[slug] = f"{name.strip()} (Custom Fast .pt Voice)"
            voice_id = slug
            prev = self.preview_voice(voice_id)
        else:
            saved = register_voice_clone(slug, window_wav, max_sec=10.5)
            voice_id = f"clone:{saved.stem}"
            prev = self.preview_voice(voice_id)

        return {"voice_id": voice_id, "preview_url": prev["audio_url"]}

    def update_lexicon(self, action: str, word: str, pron: str = "") -> dict:
        data = json.loads(LEXICON_FILE.read_text(encoding="utf-8")) if LEXICON_FILE.exists() else {"replacements": {}}
        repls = data.setdefault("replacements", {})
        if action == "delete":
            repls.pop(word, None)
        else:
            repls[word] = pron
        LEXICON_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return {"count": len(repls)}

    def start_job(self, params: dict) -> str:
        job_id = uuid.uuid4().hex[:12]
        self.jobs[job_id] = {
            "job_id": job_id,
            "status": "running",
            "title": params.get("title") or "Studio Audio",
            "voice": params.get("voice") or "hifi-british-phil",
            "format": params.get("format") or "mp3",
            "progress_pct": 3,
            "step_text": "Parsing text & planning natural breath pauses...",
            "started_at": time.time(),
            "elapsed_sec": 0,
        }
        t = threading.Thread(target=self._run_job, args=(job_id, params), daemon=True)
        t.start()
        return job_id

    def get_job(self, job_id: str) -> dict:
        j = self.jobs.get(job_id)
        if not j:
            return {"status": "error", "error": "Job not found."}
        if j["status"] == "running":
            j["elapsed_sec"] = int(time.time() - j["started_at"])
        return dict(j)

    def _run_job(self, job_id: str, params: dict) -> None:
        job = self.jobs[job_id]
        tmp_md: Optional[Path] = None
        try:
            title = (params.get("title") or "Studio Audio").strip()
            author = (params.get("author") or "Voice Studio").strip()
            voice = params.get("voice") or "hifi-british-phil"
            quote_v_raw = params.get("quote_voice")
            quote_v = None if quote_v_raw in (None, "", "none", "same") else quote_v_raw
            speed = float(params["speed"]) if params.get("speed") is not None else None
            fmt = (params.get("format") or "mp3").lower()
            save_gdrive = bool(params.get("save_gdrive", True))
            cloud_turbo = bool(params.get("cloud_turbo", False))

            if params.get("upload_path"):
                src_paths = [Path(params["upload_path"]).resolve()]
            else:
                raw_txt = (params.get("text") or "").strip()
                fd, tmp_name = tempfile.mkstemp(suffix=".md", prefix="vs_ms_")
                os.close(fd)
                tmp_md = Path(tmp_name)
                tmp_md.write_text(raw_txt, encoding="utf-8")
                src_paths = [tmp_md]

            plan = parse_document(src_paths, title=title, author=author, clean_academic=True)
            slug = slugify_filename(plan.title, max_len=48)
            job_dir = JOBS_OUT_DIR / f"{slug}_{job_id[:6]}"
            job_dir.mkdir(parents=True, exist_ok=True)

            # Cloud 16-runner path for massive books (when supported by non-local voice)
            if cloud_turbo and not voice.startswith("clone"):
                job["step_text"] = "Dispatching across 16 parallel cloud workers..."
                job["progress_pct"] = 18
                res = dispatch_cloud_render(
                    plan=plan,
                    out_dir=job_dir,
                    narrator_voice=voice,
                    quote_voice=quote_v,
                    speed=speed,
                    shards=16,
                )
                m4b_file = Path(res["m4b_path"])
                ch_files = [Path(p) for p in res.get("chapter_files", []) if Path(p).exists()]
                play_file = ch_files[0] if ch_files else m4b_file
                final_file = m4b_file
                if fmt == "mp3" and ch_files:
                    merged_mp3 = job_dir / f"{slug}.mp3"
                    self._concat_mp3s(ch_files, merged_mp3)
                    final_file = merged_mp3
                    play_file = merged_mp3
                dur_sec = float(res.get("duration_sec", 0.0))
            else:
                # Warm local synthesis with granular real-time sentence/paragraph progress
                total_segs = max(1, sum(len(ch.segments) for ch in plan.chapters))
                done_segs = 0
                seg_dir = job_dir / ".segs"
                ch_dir = job_dir / "chapters"
                seg_dir.mkdir(parents=True, exist_ok=True)
                ch_dir.mkdir(parents=True, exist_ok=True)
                seg_wavs = {}

                for ch in plan.chapters:
                    for s_idx, seg in enumerate(ch.segments):
                        done_segs += 1
                        pct = int(5 + 78 * (done_segs / float(total_segs)))
                        job["progress_pct"] = min(84, pct)
                        job["step_text"] = f"Reading paragraph {done_segs} of {total_segs}..."
                        with self._lock:
                            pcm = synthesize_segment_audio(
                                router=self._router,
                                seg=seg,
                                narrator_voice=voice,
                                quote_voice=quote_v,
                                speed=speed,
                            )
                        w_path = seg_dir / f"ch{ch.index:03d}_s{s_idx:04d}.wav"
                        sf.write(str(w_path), pcm, SAMPLE_RATE)
                        seg_wavs[(ch.index, s_idx)] = w_path

                job["step_text"] = "Mastering broadcast loudness (-18 LUFS) & studio room tone..."
                job["progress_pct"] = 88

                chapters_meta: List[ChapterAudioMeta] = []
                ch_mp3s: List[Path] = []
                for ch in plan.chapters:
                    ch_pcm = assemble_chapter_pcm(ch, seg_wavs)
                    raw_ch = seg_dir / f"raw_ch_{ch.index:02d}.wav"
                    out_ch_mp3 = ch_dir / f"{ch.index:02d}_{slugify_filename(ch.title)}.mp3"
                    sf.write(str(raw_ch), ch_pcm, SAMPLE_RATE)
                    d_s = master_audio_file(raw_ch, out_ch_mp3, bitrate="160k", apply_mastering=True)
                    raw_ch.unlink(missing_ok=True)
                    ch_mp3s.append(out_ch_mp3)
                    chapters_meta.append(
                        ChapterAudioMeta(
                            index=ch.index,
                            title=ch.title,
                            wav_path=raw_ch,
                            mp3_path=out_ch_mp3,
                            duration_ms=int(round(d_s * 1000)),
                        )
                    )

                for p in seg_dir.glob("*.wav"):
                    p.unlink(missing_ok=True)

                dur_sec = sum(c.duration_ms for c in chapters_meta) / 1000.0
                full_mp3 = job_dir / f"{slug}.mp3"
                if len(ch_mp3s) == 1:
                    full_mp3.write_bytes(ch_mp3s[0].read_bytes())
                else:
                    self._concat_mp3s(ch_mp3s, full_mp3)

                if fmt == "m4b":
                    job["step_text"] = "Packaging chaptered M4B audiobook & cover art..."
                    job["progress_pct"] = 93
                    cover_png = job_dir / "cover.png"
                    generate_audiobook_cover(title=plan.title, author=plan.author, out_png=cover_png)
                    out_m4b = job_dir / f"{slug}.m4b"
                    compile_m4b_audiobook(
                        chapters_meta=chapters_meta,
                        out_m4b=out_m4b,
                        title=plan.title,
                        author=plan.author,
                        cover_png=cover_png,
                        bitrate="96k",
                    )
                    final_file = out_m4b
                    play_file = full_mp3
                else:
                    final_file = full_mp3
                    play_file = full_mp3

            gdrive_url = None
            if save_gdrive and final_file.exists():
                job["step_text"] = "Saving copy to your Google Drive..."
                job["progress_pct"] = 97
                try:
                    gd = upload_to_gdrive(final_file, folder_name="Voice Studio Audiobooks")
                    gdrive_url = gd.get("url")
                except Exception:
                    gdrive_url = None

            elapsed = int(time.time() - job["started_at"])
            record = {
                "job_id": job_id,
                "status": "done",
                "title": plan.title,
                "voice": voice,
                "format": fmt,
                "filename": final_file.name,
                "local_path": str(final_file.resolve()),
                "duration_sec": round(dur_sec, 2),
                "elapsed_sec": elapsed,
                "progress_pct": 100,
                "step_text": "Complete!",
                "play_url": self.file_url(play_file, download=False),
                "stream_url": self.file_url(final_file, download=False),
                "download_url": self.file_url(final_file, download=True),
                "gdrive_url": gdrive_url,
            }
            job.update(record)
            self.history.insert(0, record)
            self._save_history()
        except Exception as exc:
            job["status"] = "error"
            job["error"] = str(exc)
            job["elapsed_sec"] = int(time.time() - job["started_at"])
        finally:
            if tmp_md is not None:
                tmp_md.unlink(missing_ok=True)

    @staticmethod
    def _concat_mp3s(mp3_files: List[Path], out_mp3: Path) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as fh:
            for p in mp3_files:
                escaped = str(p.resolve()).replace("'", "'\\''")
                fh.write(f"file '{escaped}'\n")
            list_path = Path(fh.name)
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(list_path), "-c", "copy", str(out_mp3)],
                check=True,
            )
        finally:
            list_path.unlink(missing_ok=True)


def make_handler(engine: StudioWebEngine):
    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            # Keep server console concise
            pass

        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _serve_file(self, file_path: Path, download: bool = False) -> None:
            if not file_path.exists() or not file_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            ext = file_path.suffix.lower()
            mime = {
                ".html": "text/html; charset=utf-8",
                ".css": "text/css; charset=utf-8",
                ".js": "application/javascript; charset=utf-8",
                ".mp3": "audio/mpeg",
                ".m4b": "audio/mp4",
                ".m4a": "audio/mp4",
                ".wav": "audio/wav",
            }.get(ext) or mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"

            total_size = file_path.stat().st_size
            range_hdr = self.headers.get("Range")

            if range_hdr and range_hdr.startswith("bytes=") and not download:
                m = re.match(r"bytes=(\d*)-(\d*)", range_hdr)
                if m:
                    start = int(m.group(1)) if m.group(1) else 0
                    end = int(m.group(2)) if m.group(2) else total_size - 1
                    end = min(end, total_size - 1)
                    if start <= end:
                        length = end - start + 1
                        self.send_response(HTTPStatus.PARTIAL_CONTENT)
                        self.send_header("Content-Type", mime)
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
                        self.send_header("Content-Length", str(length))
                        self.end_headers()
                        with file_path.open("rb") as fh:
                            fh.seek(start)
                            self.wfile.write(fh.read(length))
                        return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(total_size))
            self.send_header("Accept-Ranges", "bytes")
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{file_path.name}"')
            self.end_headers()
            with file_path.open("rb") as fh:
                while chunk := fh.read(65536):
                    self.wfile.write(chunk)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                self._serve_file(STATIC_DIR / "index.html")
                return
            if path.startswith("/static/"):
                rel = path[len("/static/") :]
                cand = (STATIC_DIR / rel).resolve()
                if str(cand).startswith(str(STATIC_DIR.resolve())):
                    self._serve_file(cand)
                    return
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            if path == "/api/catalog":
                self._send_json(engine.build_catalog())
                return
            if path.startswith("/api/jobs/"):
                jid = urllib.parse.unquote(path[len("/api/jobs/") :])
                self._send_json(engine.get_job(jid))
                return
            if path.startswith("/api/files/"):
                rel = urllib.parse.unquote(path[len("/api/files/") :])
                cand = (WEB_WORK_DIR / rel).resolve()
                if str(cand).startswith(str(WEB_WORK_DIR.resolve())):
                    is_dl = qs.get("download", ["0"])[0] == "1"
                    self._serve_file(cand, download=is_dl)
                    return
                self.send_error(HTTPStatus.FORBIDDEN)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            length = int(self.headers.get("Content-Length") or 0)

            try:
                if path == "/api/upload":
                    raw_name = urllib.parse.unquote(self.headers.get("X-Filename") or "upload.txt")
                    safe_base = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(raw_name).name)
                    dest = UPLOADS_DIR / f"{int(time.time())}_{safe_base}"
                    remaining = length
                    with dest.open("wb") as fh:
                        while remaining > 0:
                            chunk = self.rfile.read(min(65536, remaining))
                            if not chunk:
                                break
                            fh.write(chunk)
                            remaining -= len(chunk)

                    kind = qs.get("kind", ["document"])[0]
                    if kind == "document":
                        plan = parse_document([dest])
                        words = sum(ch.word_count for ch in plan.chapters)
                        est_mins = round(max(0.2, words / 148.0), 1)
                        self._send_json(
                            {
                                "path": str(dest.resolve()),
                                "filename": raw_name,
                                "title": plan.title,
                                "word_count": words,
                                "chapter_count": len(plan.chapters),
                                "est_minutes": est_mins,
                            }
                        )
                    else:
                        self._send_json({"path": str(dest.resolve()), "filename": raw_name})
                    return

                body_bytes = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(body_bytes.decode("utf-8"))

                if path == "/api/preview-voice":
                    res = engine.preview_voice(
                        voice_spec=payload["voice"],
                        speed=payload.get("speed"),
                        text=payload.get("text"),
                    )
                    self._send_json(res)
                    return

                if path == "/api/generate":
                    jid = engine.start_job(payload)
                    self._send_json({"job_id": jid})
                    return

                if path == "/api/voices/blend":
                    res = engine.save_blend_preset(
                        name=payload["name"],
                        formula=payload["formula"],
                        speed=float(payload.get("speed", 0.93)),
                    )
                    self._send_json(res)
                    return

                if path == "/api/voices/from-audio":
                    res = engine.create_voice_from_audio(
                        media_path=Path(payload["path"]),
                        name=payload["name"],
                        method=payload.get("method", "clone"),
                        lang=payload.get("lang", "b"),
                    )
                    self._send_json(res)
                    return

                if path == "/api/lexicon":
                    res = engine.update_lexicon(
                        action=payload.get("action", "upsert"),
                        word=payload.get("word", ""),
                        pron=payload.get("pron", ""),
                    )
                    self._send_json(res)
                    return

                self._send_json({"error": f"Unknown endpoint {path}"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

    return StudioHandler


def run_web_studio(host: str = "0.0.0.0", port: int = 8765) -> None:
    engine = StudioWebEngine()
    server = ThreadingHTTPServer((host, port), make_handler(engine))
    print(f"Voice Studio Web UI listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
