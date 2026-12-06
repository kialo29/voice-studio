"""
16-Runner GitHub Actions Parallel Audiobook Cloud Farm Dispatcher & Shard Planner.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import List, Optional, Tuple

from rich.console import Console

from voice_studio.engines.cloner_engine import resolve_clone_prompt_wav
from voice_studio.engines.kokoro_engine import resolve_voice_spec
from voice_studio.mastering import slugify_filename
from voice_studio.normalizer import BookPlan

console = Console()
ROOT_DIR = Path(__file__).resolve().parent.parent


def compute_balanced_shards(plan: BookPlan, max_shards: int = 16) -> List[dict]:
    """
    Greedy LPT / contiguous load-balanced partition of all (chapter_index, seg_index)
    items across up to `max_shards` parallel GitHub Actions runners by character count.
    """
    items: List[Tuple[int, int, int]] = []
    for ch in plan.chapters:
        for s_idx, seg in enumerate(ch.segments):
            char_len = max(20, len(seg.text))
            items.append((ch.index, s_idx, char_len))

    if not items:
        return []

    shard_count = max(1, min(max_shards, len(items)))
    total_chars = sum(c for _, _, c in items)
    target_per_shard = total_chars / shard_count

    shards: List[List[List[int]]] = []
    cur_bucket: List[List[int]] = []
    cur_chars = 0

    for idx, (ch_idx, s_idx, c_len) in enumerate(items):
        remaining_items = len(items) - idx
        remaining_shards = shard_count - len(shards) - 1
        cur_bucket.append([ch_idx, s_idx])
        cur_chars += c_len
        if remaining_shards > 0 and (cur_chars >= target_per_shard or remaining_items <= remaining_shards):
            shards.append(cur_bucket)
            cur_bucket = []
            cur_chars = 0

    if cur_bucket:
        shards.append(cur_bucket)

    return [
        {"shard_id": f"{i + 1:02d}", "count": len(b), "items": b}
        for i, b in enumerate(shards)
        if b
    ]


def uses_cloner_engine(plan: BookPlan, narrator_voice: str, quote_voice: Optional[str]) -> List[str]:
    """Returns list of clone targets referenced by narrator, quote_voice, or segment overrides."""
    specs = {narrator_voice}
    if quote_voice:
        specs.add(quote_voice)
    for ch in plan.chapters:
        for seg in ch.segments:
            if seg.voice_override:
                specs.add(seg.voice_override)

    clone_targets: List[str] = []
    for sp in specs:
        eng, target, _, _ = resolve_voice_spec(sp)
        if eng == "clone":
            clone_targets.append(target)
    return clone_targets


def dispatch_cloud_render(
    plan: BookPlan,
    out_dir: Path,
    repo: str = "kialo29/voice-studio",
    narrator_voice: str = "oxford-narrator",
    quote_voice: Optional[str] = "archival-chronicler",
    speed: Optional[float] = None,
    shards: int = 16,
    bitrate: str = "96k",
) -> dict:
    """
    Stages an ephemeral `job/<id>` branch on `repo`, triggers `.github/workflows/render-audiobook.yml`
    across up to 16 parallel runners, watches until finished, downloads the mastered `.m4b` + `.mp3`s,
    and deletes the ephemeral branch cleanly.
    """
    job_id = f"{slugify_filename(plan.title, max_len=24)}-{uuid.uuid4().hex[:6]}"
    branch_name = f"job/{job_id}"
    clone_targets = uses_cloner_engine(plan, narrator_voice=narrator_voice, quote_voice=quote_voice)

    console.print(f"[bold cyan]Preparing parallel cloud job[/] [yellow]{job_id}[/] on [bold]{repo}[/] ({shards} max shards)...")

    # Create isolated worktree/temp commit on ephemeral branch without disturbing working tree
    orig_branch = subprocess.check_output(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT_DIR), text=True
    ).strip()

    job_dir = ROOT_DIR / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    rewritten_narrator = narrator_voice
    rewritten_quote = quote_voice or ""

    try:
        # Stage any custom WAV clone prompts inside jobs/<job_id>/clones/ if used
        if clone_targets:
            clones_stage = job_dir / "clones"
            clones_stage.mkdir(parents=True, exist_ok=True)
            for tgt in clone_targets:
                wav_p = resolve_clone_prompt_wav(tgt)
                staged_rel = f"jobs/{job_id}/clones/{wav_p.name}"
                shutil.copy2(wav_p, clones_stage / wav_p.name)
                if narrator_voice == f"clone:{tgt}":
                    rewritten_narrator = f"clone:{staged_rel}"
                if quote_voice == f"clone:{tgt}":
                    rewritten_quote = f"clone:{staged_rel}"
                for ch in plan.chapters:
                    for seg in ch.segments:
                        if seg.voice_override == f"clone:{tgt}":
                            seg.voice_override = f"clone:{staged_rel}"

        plan_file = job_dir / "book_plan.json"
        plan_file.write_text(json.dumps(plan.to_dict(), indent=2), encoding="utf-8")

        subprocess.run(["git", "checkout", "-b", branch_name], cwd=str(ROOT_DIR), check=True)
        subprocess.run(["git", "add", "-f", str(job_dir)], cwd=str(ROOT_DIR), check=True)
        subprocess.run(
            ["git", "commit", "-m", f"chore(job): stage audiobook job {job_id}"],
            cwd=str(ROOT_DIR),
            check=True,
        )
        subprocess.run(["git", "push", "-u", "origin", branch_name], cwd=str(ROOT_DIR), check=True)
    finally:
        subprocess.run(["git", "checkout", orig_branch], cwd=str(ROOT_DIR), check=False)
        subprocess.run(["git", "branch", "-D", branch_name], cwd=str(ROOT_DIR), check=False)
        shutil.rmtree(job_dir, ignore_errors=True)

    run_id: Optional[int] = None
    try:
        wf_cmd = [
            "gh",
            "workflow",
            "run",
            "render-audiobook.yml",
            "-R",
            repo,
            "--ref",
            branch_name,
            "-f",
            f"job_id={job_id}",
            "-f",
            f"voice={rewritten_narrator}",
            "-f",
            f"quote_voice={rewritten_quote}",
            "-f",
            f"shards={shards}",
            "-f",
            f"bitrate={bitrate}",
            "-f",
            f"need_cloner={'true' if clone_targets else 'false'}",
        ]
        if speed is not None:
            wf_cmd += ["-f", f"speed={speed}"]
        subprocess.run(wf_cmd, check=True)

        console.print("[cyan]Waiting for GitHub Actions run to register...[/]")
        for _ in range(20):
            time.sleep(3)
            out = subprocess.check_output(
                [
                    "gh",
                    "run",
                    "list",
                    "-R",
                    repo,
                    "--branch",
                    branch_name,
                    "--workflow",
                    "render-audiobook.yml",
                    "--limit",
                    "1",
                    "--json",
                    "databaseId,status,url",
                ],
                text=True,
            ).strip()
            runs = json.loads(out) if out else []
            if runs:
                run_id = runs[0]["databaseId"]
                console.print(f"[green]✓ Dispatched cloud run #{run_id}:[/] {runs[0]['url']}")
                break

        if not run_id:
            raise RuntimeError("Timed out waiting for GitHub Actions workflow run to appear.")

        subprocess.run(["gh", "run", "watch", str(run_id), "-R", repo, "--exit-status"], check=True)

        out_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="dl_audiobook_") as dl_tmp:
            subprocess.run(
                [
                    "gh",
                    "run",
                    "download",
                    str(run_id),
                    "-R",
                    repo,
                    "-n",
                    f"audiobook-{job_id}",
                    "-D",
                    dl_tmp,
                ],
                check=True,
            )
            for item in Path(dl_tmp).iterdir():
                dest = out_dir / item.name
                if dest.exists():
                    if dest.is_dir():
                        shutil.rmtree(dest)
                    else:
                        dest.unlink()
                shutil.move(str(item), str(dest))

        manifest_file = out_dir / "manifest.json"
        manifest = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.exists() else {}
        m4bs = list(out_dir.glob("*.m4b"))
        return {
            "job_id": job_id,
            "run_id": run_id,
            "out_dir": str(out_dir),
            "m4b_path": str(m4bs[0]) if m4bs else manifest.get("m4b_path", ""),
            "manifest": manifest,
        }
    finally:
        # Always clean up the ephemeral remote job branch
        subprocess.run(
            ["gh", "api", "-X", "DELETE", f"repos/{repo}/git/refs/heads/{branch_name}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
