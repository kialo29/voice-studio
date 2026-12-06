#!/usr/bin/env python3
"""
Builds `docs/podcast.xml` (Apple Podcasts / Pocket Casts RSS 2.0 feed) and `docs/library.json`
(for the Voice Studio v2 Audiobook Library tab) from rendered audiobook metadata.
"""
from __future__ import annotations

import email.utils
import json
import sys
import time
from pathlib import Path
from xml.sax.saxutils import escape

ROOT_DIR = Path(__file__).resolve().parent.parent


def _fmt_hms(seconds: float) -> str:
    total = max(1, int(round(seconds)))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def build_podcast_and_library(items: list[dict], site_url: str = "https://kialo29.github.io/voice-studio") -> None:
    docs_dir = ROOT_DIR / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Write docs/library.json
    lib_books = []
    for it in items:
        mins = max(1, round(float(it["duration_sec"]) / 60.0))
        lib_books.append(
            {
                "slug": it["slug"],
                "title": it["title"],
                "description": it["description"],
                "voices": it["voices"],
                "duration": f"{mins} min",
                "durationSec": round(float(it["duration_sec"]), 1),
                "m4bUrl": it.get("m4b_url"),
                "mp3Url": it["mp3_url"],
                "driveUrl": it.get("drive_url"),
            }
        )
    (docs_dir / "library.json").write_text(json.dumps({"books": lib_books}, indent=2) + "\n", encoding="utf-8")

    # 2. Write docs/podcast.xml (Apple Podcasts & Pocket Casts compatible RSS 2.0)
    now_ts = time.time()
    rss_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd" xmlns:atom="http://www.w3.org/2005/Atom">',
        "  <channel>",
        "    <title>Voice Studio — Research Monographs &amp; History Audiobooks</title>",
        f"    <link>{escape(site_url)}/</link>",
        f'    <atom:link href="{escape(site_url)}/podcast.xml" rel="self" type="application/rss+xml" />',
        "    <language>en-gb</language>",
        "    <itunes:author>Voice Studio</itunes:author>",
        "    <description>Full-length, multi-voice mastered historical monographs rendered at -18 LUFS by Voice Studio.</description>",
        "    <itunes:explicit>false</itunes:explicit>",
        '    <itunes:category text="History" />',
    ]

    for idx, it in enumerate(items):
        pub_rfc = email.utils.formatdate(now_ts - idx * 3600, usegmt=True)
        dur_hms = _fmt_hms(float(it["duration_sec"]))
        mp3_bytes = int(it.get("mp3_bytes", 15_000_000))
        rss_lines.extend(
            [
                "    <item>",
                f"      <title>{escape(it['title'])}</title>",
                f"      <description>{escape(it['description'])} (Voices: {escape(it['voices'])})</description>",
                f"      <itunes:author>Voice Studio</itunes:author>",
                f'      <enclosure url="{escape(it["mp3_url"])}" length="{mp3_bytes}" type="audio/mpeg" />',
                f'      <guid isPermaLink="false">voice-studio-{escape(it["slug"])}-v2</guid>',
                f"      <pubDate>{pub_rfc}</pubDate>",
                f"      <itunes:duration>{dur_hms}</itunes:duration>",
                "      <itunes:explicit>false</itunes:explicit>",
                "    </item>",
            ]
        )

    rss_lines.extend(["  </channel>", "</rss>", ""])
    (docs_dir / "podcast.xml").write_text("\n".join(rss_lines), encoding="utf-8")


if __name__ == "__main__":
    manifest_in = Path(sys.argv[1])
    build_podcast_and_library(json.loads(manifest_in.read_text(encoding="utf-8")))
    print("Wrote docs/library.json and docs/podcast.xml")
