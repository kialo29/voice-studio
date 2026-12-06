"""
Google Drive Delivery Helper (uses Antigravity's pre-authenticated `gdrive` CLI).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional


def _gdrive_bin() -> str:
    for candidate in ["/opt/antigravity/bin/gdrive", shutil.which("gdrive")]:
        if candidate and Path(candidate).exists():
            return str(candidate)
    raise RuntimeError("`gdrive` CLI not found on PATH.")


def ensure_drive_folder(folder_name: str = "Voice Studio Audiobooks", parent_id: Optional[str] = None) -> str:
    """Finds an existing Drive folder by exact name or creates it once, returning its folder ID."""
    gdrive = _gdrive_bin()
    search_cmd = [gdrive, "readonly", "search", "--name-exact", folder_name, "--type", "folder", "--json"]
    if parent_id:
        search_cmd += ["--parent-id", parent_id]

    out = subprocess.check_output(search_cmd, text=True).strip()
    if out:
        try:
            data = json.loads(out)
            items = data if isinstance(data, list) else data.get("files") or data.get("items") or []
            if items:
                return items[0]["id"]
        except json.JSONDecodeError:
            pass

    mkdir_cmd = [gdrive, "mutate", "mkdir", folder_name]
    if parent_id:
        mkdir_cmd += ["--parent", parent_id]
    created_out = subprocess.check_output(mkdir_cmd, text=True).strip()
    try:
        parsed = json.loads(created_out)
        if isinstance(parsed, dict) and "id" in parsed:
            return parsed["id"]
    except json.JSONDecodeError:
        pass

    # Extract Drive ID from plain output or re-query
    m = re.search(r"\b([A-Za-z0-9_-]{20,})\b", created_out)
    if m:
        return m.group(1)

    out2 = subprocess.check_output(search_cmd, text=True).strip()
    data2 = json.loads(out2)
    items2 = data2 if isinstance(data2, list) else data2.get("files") or data2.get("items") or []
    if items2:
        return items2[0]["id"]
    raise RuntimeError(f"Could not resolve Google Drive folder ID for '{folder_name}': {created_out}")


def upload_to_gdrive(
    local_file: Path,
    folder_id: Optional[str] = None,
    folder_name: str = "Voice Studio Audiobooks",
) -> dict:
    """Uploads (or updates in-place if same filename exists) an audiobook/audio file to Google Drive."""
    gdrive = _gdrive_bin()
    target_folder_id = folder_id or ensure_drive_folder(folder_name=folder_name)

    # Check if file with exact name already exists inside target_folder_id so we update in-place cleanly
    search_cmd = [
        gdrive,
        "readonly",
        "search",
        "--name-exact",
        local_file.name,
        "--parent-id",
        target_folder_id,
        "--json",
    ]
    existing_id: Optional[str] = None
    out = subprocess.check_output(search_cmd, text=True).strip()
    if out:
        try:
            data = json.loads(out)
            items = data if isinstance(data, list) else data.get("files") or data.get("items") or []
            if items:
                existing_id = items[0]["id"]
        except json.JSONDecodeError:
            pass

    mime_map = {
        ".m4b": "audio/mp4",
        ".m4a": "audio/mp4",
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
    }
    mime = mime_map.get(local_file.suffix.lower())

    if existing_id:
        cmd = [gdrive, "mutate", "update", existing_id, str(local_file)]
        if mime:
            cmd += ["--mime-type", mime]
        subprocess.check_output(cmd, text=True)
        file_id = existing_id
    else:
        cmd = [gdrive, "mutate", "upload", str(local_file), "--parent", target_folder_id]
        if mime:
            cmd += ["--mime-type", mime]
        up_out = subprocess.check_output(cmd, text=True).strip()
        file_id = None
        try:
            parsed = json.loads(up_out)
            if isinstance(parsed, dict) and "id" in parsed:
                file_id = parsed["id"]
        except json.JSONDecodeError:
            pass
        if not file_id:
            out_check = subprocess.check_output(search_cmd, text=True).strip()
            data_check = json.loads(out_check)
            items_check = (
                data_check
                if isinstance(data_check, list)
                else data_check.get("files") or data_check.get("items") or []
            )
            if items_check:
                file_id = items_check[0]["id"]
            else:
                m = re.search(r"\b([A-Za-z0-9_-]{20,})\b", up_out)
                file_id = m.group(1) if m else ""

    web_url = f"https://drive.google.com/file/d/{file_id}/view" if file_id else ""
    if file_id:
        try:
            u = subprocess.check_output([gdrive, "readonly", "url", file_id], text=True).strip()
            if u.startswith("http"):
                web_url = u
        except Exception:
            pass

    return {
        "file_id": file_id,
        "folder_id": target_folder_id,
        "url": web_url,
        "folder_url": f"https://drive.google.com/drive/folders/{target_folder_id}",
    }
