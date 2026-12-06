"""
Google Drive "Drop-and-Go" Automated Audiobook Inbox (`voice_studio.drive_inbox`).

Watches `Voice Studio Audiobooks / 1. Inbox — Drop Text or Books Here` on Google Drive:
  - Supports `.txt`, `.md`, `.epub`, `.pdf`, AND native Google Docs!
  - Optional `[voice]` tag in filename (e.g. `Article [cori].txt`, `Notes [buffett].md`, `Book [john].epub`)
  - Renders mastered `-18 LUFS` `.m4b` chaptered audiobooks + `.mp3` audio files (using 16-runner
    cloud sharding automatically on books >= 3,500 words)
  - Delivers finished audio to `2. Completed Audiobooks` and archives originals to `Processed Originals/`
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from rich.console import Console

from voice_studio.cloud_farm import dispatch_cloud_render
from voice_studio.engines.kokoro_engine import ROOT_DIR, load_voice_presets
from voice_studio.gdrive_sync import _gdrive_bin, ensure_drive_folder, upload_to_gdrive
from voice_studio.mastering import slugify_filename
from voice_studio.normalizer import parse_document
from voice_studio.pipeline import produce_audiobook

console = Console()

ROOT_DRIVE_FOLDER_NAME = "Voice Studio Audiobooks"
INBOX_FOLDER_NAME = "1. Inbox — Drop Text or Books Here"
COMPLETED_FOLDER_NAME = "2. Completed Audiobooks"
PROCESSED_SUBFOLDER_NAME = "Processed Originals"
README_FILENAME = "HOW_TO_USE_THIS_INBOX.txt"
STATE_FILE = ROOT_DIR / "output" / "drive_inbox_state.json"

VOICE_SHORTCUTS: Dict[str, str] = {
    "phil": "hifi-british-phil",
    "british": "hifi-british-phil",
    "john": "hifi-american-john",
    "american": "hifi-american-john",
    "cori": "hifi-storyteller-cori",
    "female": "hifi-storyteller-cori",
    "buffett": "buffett-deep-v2",
    "buffett_v2": "buffett-deep-v2",
    "ancient": "ancient-chronicler",
    "tudor": "tudor-court-herald",
    "velvet": "velvet-nocturne",
    "anchor": "transatlantic-anchor",
    "oxford": "oxford-narrator",
    "warm": "warm-storyteller",
    "bbc": "bbc-presenter",
    "bard": "dramatic-bard",
    "scholar": "calm-scholar",
}

SUPPORTED_EXTS = {".txt", ".md", ".markdown", ".epub", ".pdf"}
GDOC_MIME = "application/vnd.google-apps.document"
FOLDER_MIME = "application/vnd.google-apps.folder"

INBOX_GUIDE_TEXT = """========================================================================
VOICE STUDIO — DROP-AND-GO AUDIOBOOK INBOX
========================================================================

Drop any of the following into this folder from your phone or computer:
  • Google Docs
  • EPUB books (.epub)
  • PDF documents (.pdf)
  • Text or Markdown files (.txt, .md)

Voice Studio checks this folder automatically, converts your document into
BOTH a universal .mp3 file and a chaptered .m4b audiobook, places the
finished audio inside "2. Completed Audiobooks", and moves your original
document neatly into "Processed Originals".

OPTIONAL VOICE TAGS IN FILENAME:
  By default, files are narrated by Phil Benson (British Studio Narrator).
  Add a bracket tag to the filename to pick another voice:
    • My Essay [cori].txt     -> Cori Samuel (Warm Female Storyteller)
    • Market Notes [buffett].md -> Buffett Documentary Host
    • US History [john].epub  -> John Van Stan (American Studio Narrator)
    • Monograph [oxford].pdf  -> Oxford Historian
========================================================================
"""


def _concat_mp3_chapters(mp3_paths: List[Path], out_mp3: Path) -> None:
    if len(mp3_paths) == 1:
        out_mp3.write_bytes(mp3_paths[0].read_bytes())
        return
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as fh:
        for p in mp3_paths:
            esc = str(p.resolve()).replace("'", "'\\''")
            fh.write(f"file '{esc}'\n")
        list_p = Path(fh.name)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(list_p), "-c", "copy", str(out_mp3)],
            check=True,
        )
    finally:
        list_p.unlink(missing_ok=True)


def ensure_inbox_structure(root_folder_id: Optional[str] = None) -> dict:
    root_id = root_folder_id or ensure_drive_folder(ROOT_DRIVE_FOLDER_NAME)
    inbox_id = ensure_drive_folder(INBOX_FOLDER_NAME, parent_id=root_id)
    processed_id = ensure_drive_folder(PROCESSED_SUBFOLDER_NAME, parent_id=inbox_id)
    completed_id = ensure_drive_folder(COMPLETED_FOLDER_NAME, parent_id=root_id)

    # Ensure welcome guide exists inside Inbox
    gdrive = _gdrive_bin()
    ls_out = subprocess.check_output([gdrive, "readonly", "ls", inbox_id, "--json"], text=True).strip()
    items = json.loads(ls_out) if ls_out else []
    if not any(it.get("name") == README_FILENAME for it in items):
        with tempfile.TemporaryDirectory() as td:
            guide_p = Path(td) / README_FILENAME
            guide_p.write_text(INBOX_GUIDE_TEXT, encoding="utf-8")
            upload_to_gdrive(guide_p, folder_id=inbox_id)

    return {
        "root_id": root_id,
        "inbox_id": inbox_id,
        "processed_id": processed_id,
        "completed_id": completed_id,
        "inbox_url": f"https://drive.google.com/drive/folders/{inbox_id}",
        "completed_url": f"https://drive.google.com/drive/folders/{completed_id}",
    }


def parse_voice_tag_from_name(filename: str, default_voice: str = "hifi-british-phil") -> tuple[str, str]:
    """Extracts optional `[voice]` tag from filename, returning `(clean_title, voice_spec)`."""
    stem = Path(filename).stem
    m = re.search(r"\[([A-Za-z0-9_-]+)\]", stem)
    chosen = default_voice
    if m:
        tag = m.group(1).lower()
        presets = load_voice_presets().get("presets", {})
        if tag in VOICE_SHORTCUTS:
            chosen = VOICE_SHORTCUTS[tag]
        elif tag in presets:
            chosen = tag
        stem = (stem[: m.start()] + stem[m.end() :]).strip(" -_")
    return (stem or "Audiobook"), chosen


def process_drive_inbox_once(
    default_voice: str = "hifi-british-phil",
    quote_voice: str = "archival-chronicler",
    cloud_threshold_words: int = 3500,
) -> dict:
    """Scans the Google Drive Inbox once, renders any queued documents, and uploads finished audio."""
    folders = ensure_inbox_structure()
    gdrive = _gdrive_bin()

    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    processed_state: Dict[str, str] = (
        json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.exists() else {}
    )

    ls_raw = subprocess.check_output([gdrive, "readonly", "ls", folders["inbox_id"], "--json"], text=True).strip()
    entries = json.loads(ls_raw) if ls_raw else []

    results = []
    for item in entries:
        fid = item["id"]
        name = item["name"]
        mime = item.get("mimeType", "")
        mod_time = item.get("modifiedTime", "")

        if mime == FOLDER_MIME or name == README_FILENAME or name.startswith("."):
            continue

        ext = Path(name).suffix.lower()
        is_gdoc = mime == GDOC_MIME
        if not is_gdoc and ext not in SUPPORTED_EXTS:
            continue

        state_sig = f"{fid}:{mod_time}"
        if processed_state.get(fid) == state_sig:
            continue

        clean_title, chosen_voice = parse_voice_tag_from_name(name, default_voice=default_voice)
        console.print(f"[bold cyan]📥 Inbox item found:[/] {name} → Voice: [green]{chosen_voice}[/]")

        with tempfile.TemporaryDirectory(prefix="vs_inbox_") as td:
            work = Path(td)
            if is_gdoc:
                local_src = work / f"{slugify_filename(clean_title)}.md"
                subprocess.run(
                    [gdrive, "readonly", "export", fid, str(local_src), "--format", "md"],
                    check=True,
                )
            else:
                local_src = work / f"input{ext}"
                subprocess.run([gdrive, "readonly", "download", fid, "-o", str(local_src)], check=True)

            plan = parse_document([local_src], title=clean_title, author="Voice Studio")
            total_words = sum(ch.word_count for ch in plan.chapters)
            out_dir = work / "rendered"

            if total_words >= cloud_threshold_words and not chosen_voice.startswith(("clone", "f5")):
                summary = dispatch_cloud_render(
                    plan=plan,
                    out_dir=out_dir,
                    narrator_voice=chosen_voice,
                    quote_voice=quote_voice,
                    shards=16,
                )
            else:
                summary = produce_audiobook(
                    plan=plan,
                    out_dir=out_dir,
                    narrator_voice=chosen_voice,
                    quote_voice=quote_voice,
                )

            m4b_path = Path(summary["m4b_path"])
            ch_files = [Path(p) for p in summary.get("chapter_files", []) if Path(p).exists()]
            merged_mp3 = out_dir / f"{m4b_path.stem}.mp3"
            if ch_files:
                _concat_mp3_chapters(ch_files, merged_mp3)

            up_m4b = upload_to_gdrive(m4b_path, folder_id=folders["completed_id"])
            up_mp3 = upload_to_gdrive(merged_mp3, folder_id=folders["completed_id"]) if merged_mp3.exists() else None

            # Move original file into Processed Originals so Inbox stays tidy
            subprocess.run([gdrive, "mutate", "mv", fid, folders["processed_id"]], check=False)

            processed_state[fid] = state_sig
            STATE_FILE.write_text(json.dumps(processed_state, indent=2) + "\n", encoding="utf-8")

            results.append(
                {
                    "source_name": name,
                    "title": plan.title,
                    "words": total_words,
                    "voice": chosen_voice,
                    "duration_sec": summary.get("duration_sec"),
                    "m4b_url": up_m4b["url"],
                    "mp3_url": up_mp3["url"] if up_mp3 else None,
                }
            )
            console.print(
                f"  [bold green]✓ Delivered to '2. Completed Audiobooks':[/] {m4b_path.name} ({up_m4b['url']})"
            )

    return {
        "folders": folders,
        "processed_count": len(results),
        "items": results,
    }
