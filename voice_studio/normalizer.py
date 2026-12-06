"""
Smart Manuscript Parser, Spoken-English Normalizer & Multi-Voice Caster.

Supports .md, .txt, .epub, and .pdf inputs -> structured Book -> Chapter -> Segment -> Chunk plan.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROMAN_ORDINALS = {
    "I": "the First",
    "II": "the Second",
    "III": "the Third",
    "IV": "the Fourth",
    "V": "the Fifth",
    "VI": "the Sixth",
    "VII": "the Seventh",
    "VIII": "the Eighth",
    "IX": "the Ninth",
    "X": "the Tenth",
    "XI": "the Eleventh",
    "XII": "the Twelfth",
    "XIII": "the Thirteenth",
    "XIV": "the Fourteenth",
    "XV": "the Fifteenth",
    "XVI": "the Sixteenth",
}

ROMAN_CARDINALS = {
    "I": "One",
    "II": "Two",
    "III": "Three",
    "IV": "Four",
    "V": "Five",
    "VI": "Six",
    "VII": "Seven",
    "VIII": "Eight",
    "IX": "Nine",
    "X": "Ten",
    "XI": "Eleven",
    "XII": "Twelve",
    "XIII": "Thirteen",
    "XIV": "Fourteen",
    "XV": "Fifteen",
    "XVI": "Sixteen",
    "XVII": "Seventeen",
    "XVIII": "Eighteen",
    "XIX": "Nineteen",
    "XX": "Twenty",
}

MONARCH_NAMES = (
    r"(?:Henry|Edward|Elizabeth|Mary|James|Charles|Richard|William|George|Philip|"
    r"Louis|Pius|Leo|Clement|Paul|Innocent|Urban|Gregory|Benedict|John|"
    r"Ramesses|Thutmose|Amenhotep|Shalmaneser|Tiglath-Pileser|Sargon|Darius|Xerxes|"
    r"Ptolemy|Antiochus|Constantine|Theodosius)"
)


@dataclass
class Segment:
    """A logical spoken block within a chapter (heading, prose paragraph, blockquote, or custom-voiced line)."""

    role: str  # "heading" | "subheading" | "narrator" | "quote" | "custom"
    text: str
    chunks: List[str] = field(default_factory=list)
    voice_override: Optional[str] = None
    pause_after_ms: int = 620


@dataclass
class Chapter:
    index: int
    title: str
    segments: List[Segment] = field(default_factory=list)

    @property
    def word_count(self) -> int:
        return sum(len(s.text.split()) for s in self.segments)


@dataclass
class BookPlan:
    title: str
    author: str
    source_path: str
    chapters: List[Chapter] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "BookPlan":
        chapters = []
        for ch in data.get("chapters", []):
            segs = [Segment(**s) for s in ch.get("segments", [])]
            chapters.append(Chapter(index=ch["index"], title=ch["title"], segments=segs))
        return cls(
            title=data["title"],
            author=data.get("author", ""),
            source_path=data.get("source_path", ""),
            chapters=chapters,
        )


def load_lexicon(lexicon_path: Optional[Path] = None) -> Dict[str, str]:
    if lexicon_path is None:
        default_path = Path(__file__).resolve().parent.parent / "presets" / "lexicon.json"
        lexicon_path = default_path if default_path.exists() else None
    if lexicon_path and lexicon_path.exists():
        data = json.loads(lexicon_path.read_text(encoding="utf-8"))
        return data.get("replacements", data)
    return {}


def _scale_word(suffix: str) -> str:
    s = suffix.lower()
    if s == "k":
        return "thousand"
    if s == "m":
        return "million"
    if s == "b":
        return "billion"
    return ""


def normalize_spoken_text(
    raw: str,
    lexicon: Optional[Dict[str, str]] = None,
    clean_academic: bool = True,
) -> str:
    """Transforms written Markdown / academic / book prose into natural spoken English."""
    text = raw

    # 1. Strip HTML tags & Markdown links/formatting while preserving inner text
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[\^[^\]]+\]", "", text)  # Footnote refs [^1]

    # Unwrap inline code backticks (`119` -> 119), dropping raw script/file refs in clean_academic mode
    if clean_academic:
        text = re.sub(
            r"\b(?:Script|File)\s+`?[A-Za-z0-9_./-]+\.(?:py|csv|json|sh|mjs|ts)`?",
            "Our analytical pipeline",
            text,
        )
        text = re.sub(r"\([^)]*\.(?:py|csv|json|xlsx)[^)]*\)", "", text)
        # Strip dense multi-author parenthetical citations e.g. (Hoyle 2001; Bush 1996)
        text = re.sub(r"\((?:[A-Z][A-Za-z'&\s.-]+\d{4}[a-z]?;\s*)+[A-Z][A-Za-z'&\s.-]+\d{4}[a-z]?\)", "", text)
        # Strip figure/panel parenthetical callouts e.g. (Figure 4, Panel A)
        text = re.sub(r"\((?:see\s+)?Fig(?:ure|\.)\s*\d+[^)]*\)", "", text, flags=re.IGNORECASE)

    text = re.sub(r"`([^`]+)`", r"\1", text)

    # Strip bold/italic stars and underscores (keep apostrophes & hyphens intact)
    text = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", text)
    text = re.sub(r"(?<!\w)_{1,2}([^_]+)_{1,2}(?!\w)", r"\1", text)

    # 2. LaTeX & scientific notation cleanup
    text = re.sub(
        r"\$?p\s*<\s*10\^\{?-(\d+)\}?\$?",
        r"p less than 10 to the minus \1",
        text,
    )
    text = re.sub(r"\$?\\chi\^2\s*=\s*([0-9.,]+)\$?", r"chi-squared equals \1", text)
    text = re.sub(r"\$?\\chi\^2\$?", "chi-squared", text)
    text = re.sub(r"\$H'\$|\bH'\b", "Shannon H-prime", text)
    text = re.sub(r"\$([^$]+)\$", r"\1", text)

    # 3. Symbols, currencies, ranges, and statistical units
    text = re.sub(
        r"([£$€])(\d[\d,]*(?:\.\d+)?)\s*([kKmMbB])\b",
        lambda m: (
            f"{m.group(2)} {_scale_word(m.group(3))} "
            f"{ {'£': 'pounds', '$': 'dollars', '€': 'euros'}[m.group(1)] }"
        ),
        text,
    )
    text = re.sub(
        r"([£$€])(\d[\d,]*(?:\.\d+)?)\+",
        lambda m: (
            f"{m.group(2)} or more "
            f"{ {'£': 'pounds', '$': 'dollars', '€': 'euros'}[m.group(1)] }"
        ),
        text,
    )
    text = re.sub(
        r"([£$€])(\d[\d,]*(?:\.\d+)?)",
        lambda m: f"{m.group(2)} { {'£': 'pounds', '$': 'dollars', '€': 'euros'}[m.group(1)] }",
        text,
    )

    # Approximate tilde before numbers (~608 -> approximately 608)
    text = re.sub(r"~(\d)", r"approximately \1", text)

    # Multipliers & standard deviations
    text = re.sub(r"(\d+(?:\.\d+)?)\s*×", r"\1 times", text)
    text = re.sub(r"([+-])(\d+(?:\.\d+)?)σ\b", lambda m: f"{'plus' if m.group(1) == '+' else 'minus'} {m.group(2)} standard deviations", text)
    text = re.sub(r"(\d+(?:\.\d+)?)σ\b", r"\1 standard deviations", text)
    text = re.sub(r"([+-])(\d+(?:\.\d+)?)%", lambda m: f"{'plus' if m.group(1) == '+' else 'minus'} {m.group(2)} percent", text)
    text = re.sub(r"(\d+(?:\.\d+)?)%", r"\1 percent", text)

    # Arrows & Greek symbols
    text = text.replace("↔", " and ").replace("→", " to ").replace("ρ", "rho")
    text = re.sub(r"\bn\s*=\s*(\d+)", r"n equals \1", text)
    text = re.sub(r"\bp\s*=\s*(\d+\.\d+)", r"p equals \1", text)

    # Historical eras & abbreviations
    text = re.sub(r"\bc\.\s*(\d)", r"circa \1", text)
    text = re.sub(r"\bca\.\s*(\d)", r"circa \1", text)
    text = re.sub(r"\bBCE\b", "B.C.E.", text)
    text = re.sub(r"\bCE\b", "C.E.", text)
    text = re.sub(r"\bpp\.\s*(\d+)\s*[–-]\s*(\d+)", r"pages \1 to \2", text)
    text = re.sub(r"\bp\.\s*(\d+)", r"page \1", text)
    text = re.sub(r"\bArt\.\s*(\d+)", r"Article \1", text)
    text = re.sub(r"§\s*(\d+)", r"Section \1", text)
    text = re.sub(r"\be\.g\.,?\s*", "for example, ", text)
    text = re.sub(r"\bi\.e\.,?\s*", "that is, ", text)
    text = re.sub(r"\bvs\.\s*", "versus ", text)

    # Numeric/date ranges with en-dash (1485–1603 -> 1485 to 1603)
    text = re.sub(r"(\d+)\s*–\s*(\d+)", r"\1 to \2", text)
    # Em-dashes to natural spoken pause comma/dash
    text = re.sub(r"\s*—\s*", " — ", text)

    # 4. Monarchs & chapter Roman numerals
    def _replace_monarch(match: re.Match) -> str:
        name, roman, possessive = match.group(1), match.group(2), match.group(3) or ""
        spoken = ROMAN_ORDINALS.get(roman)
        if not spoken:
            return match.group(0)
        return f"{name} {spoken}{possessive}"

    text = re.sub(
        rf"\b({MONARCH_NAMES})\s+(X?V?I{{1,3}}|I?[VX]|X{{1,2}}I{{0,3}})('s|’s)?\b",
        _replace_monarch,
        text,
    )

    def _replace_heading_roman(match: re.Match) -> str:
        label, roman = match.group(1), match.group(2)
        spoken = ROMAN_CARDINALS.get(roman)
        return f"{label} {spoken}" if spoken else match.group(0)

    text = re.sub(
        r"\b(Chapter|Part|Act|Book|Volume|Section|Stage)\s+(XX|X?I?X|X?V?I{0,3}|I?V)\b",
        _replace_heading_roman,
        text,
    )

    # 5. Custom lexicon replacements
    if lexicon:
        for word, phonetic in lexicon.items():
            if word in text:
                text = re.sub(rf"\b{re.escape(word)}\b", phonetic, text)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_into_chunks(text: str, max_chars: int = 360) -> List[str]:
    """
    Splits normalized text at natural sentence boundaries (<max_chars)
    for rock-solid Kokoro & Cloner prosody without long-utterance rush.
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    # Split on sentence-ending punctuation followed by whitespace
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: List[str] = []
    current = ""

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_chars:
            # Flush current first
            if current:
                chunks.append(current)
                current = ""
            # Split extra-long academic sentences at semicolons, em-dashes, or commas
            clauses = re.split(r"(?<=[;:])\s+|\s+—\s+", sent)
            sub_cur = ""
            for cl in clauses:
                if len(cl) > max_chars:
                    parts = re.split(r"(?<=,)\s+", cl)
                    for pt in parts:
                        if sub_cur and len(sub_cur) + 1 + len(pt) <= max_chars:
                            sub_cur = f"{sub_cur} {pt}"
                        else:
                            if sub_cur:
                                chunks.append(sub_cur)
                            sub_cur = pt
                elif sub_cur and len(sub_cur) + 1 + len(cl) <= max_chars:
                    sub_cur = f"{sub_cur} {cl}"
                else:
                    if sub_cur:
                        chunks.append(sub_cur)
                    sub_cur = cl
            if sub_cur:
                chunks.append(sub_cur)
        elif current and len(current) + 1 + len(sent) <= max_chars:
            current = f"{current} {sent}"
        else:
            if current:
                chunks.append(current)
            current = sent

    if current:
        chunks.append(current)
    return chunks


def _parse_markdown_or_txt(
    raw_content: str,
    default_title: str,
    lexicon: Dict[str, str],
    clean_academic: bool = True,
    max_chunk_chars: int = 360,
) -> Tuple[str, List[Chapter]]:
    # Strip YAML frontmatter
    content = re.sub(r"\A---\s*\n.*?\n---\s*\n", "", raw_content, flags=re.DOTALL)
    # Strip fenced code blocks
    content = re.sub(r"```.*?```", "", content, flags=re.DOTALL)

    lines = content.splitlines()
    book_title = default_title
    chapters: List[Chapter] = []
    current_chapter: Optional[Chapter] = None
    para_buffer: List[str] = []
    para_role: str = "narrator"
    para_voice: Optional[str] = None

    def flush_paragraph():
        nonlocal para_buffer, para_role, para_voice, current_chapter
        if not para_buffer:
            return
        joined = " ".join(para_buffer).strip()
        para_buffer = []
        if not joined:
            return

        # Skip provenance/callout metadata blockquotes in academic manuscripts
        if para_role == "quote" and clean_academic:
            if re.match(r"^\*{0,2}(?:Epistemic Provenance|\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\])", joined):
                para_role = "narrator"
                para_voice = None
                return

        norm = normalize_spoken_text(joined, lexicon=lexicon, clean_academic=clean_academic)
        if not norm or re.fullmatch(r"[\W_]+", norm):
            para_role = "narrator"
            para_voice = None
            return

        if current_chapter is None:
            current_chapter = Chapter(index=1, title=book_title)
            chapters.append(current_chapter)

        pause_ms = 850 if para_role in ("quote", "custom") else 620
        seg = Segment(
            role=para_role,
            text=norm,
            chunks=split_into_chunks(norm, max_chars=max_chunk_chars),
            voice_override=para_voice,
            pause_after_ms=pause_ms,
        )
        current_chapter.segments.append(seg)
        para_role = "narrator"
        para_voice = None

    # Decide whether chapters split on # (H1) or ## (H2)
    h1_count = sum(1 for ln in lines if re.match(r"^#\s+\S", ln))
    h2_count = sum(1 for ln in lines if re.match(r"^##\s+\S", ln))
    split_on_h2 = h1_count <= 1 and h2_count >= 2

    for raw_line in lines:
        line = raw_line.strip()

        # Blank line or horizontal rule
        if not line or re.match(r"^(?:---|\*\*\*|___)\s*$", line):
            flush_paragraph()
            continue

        # Skip Markdown table lines (| col | col |) and standalone image lines
        if line.startswith("|") and line.endswith("|"):
            flush_paragraph()
            continue
        if re.match(r"^!\[.*\]\(.*\)$", line):
            flush_paragraph()
            continue

        # Heading detection
        h_match = re.match(r"^(#{1,4})\s+(.+)$", line)
        if h_match:
            flush_paragraph()
            hashes, raw_heading = h_match.group(1), h_match.group(2).strip()
            level = len(hashes)
            clean_heading = normalize_spoken_text(raw_heading, lexicon=lexicon, clean_academic=clean_academic)
            if level == 1:
                book_title = clean_heading or book_title
                if not split_on_h2:
                    current_chapter = Chapter(index=len(chapters) + 1, title=clean_heading)
                    chapters.append(current_chapter)
                    current_chapter.segments.append(
                        Segment(
                            role="heading",
                            text=clean_heading,
                            chunks=split_into_chunks(clean_heading, max_chars=max_chunk_chars),
                            pause_after_ms=1600,
                        )
                    )
                else:
                    # Keep H1 as Prologue / Title announcement in Chapter 1 if prose precedes H2
                    current_chapter = Chapter(index=1, title=clean_heading)
                    chapters.append(current_chapter)
                    current_chapter.segments.append(
                        Segment(
                            role="heading",
                            text=clean_heading,
                            chunks=split_into_chunks(clean_heading, max_chars=max_chunk_chars),
                            pause_after_ms=1600,
                        )
                    )
            elif level == 2 and split_on_h2:
                # If Chapter 1 only had the H1 title and zero prose, merge or start fresh cleanly
                if current_chapter and len(current_chapter.segments) == 1 and current_chapter.segments[0].role == "heading":
                    current_chapter.segments.append(
                        Segment(
                            role="subheading",
                            text=clean_heading,
                            chunks=split_into_chunks(clean_heading, max_chars=max_chunk_chars),
                            pause_after_ms=1200,
                        )
                    )
                else:
                    current_chapter = Chapter(index=len(chapters) + 1, title=clean_heading)
                    chapters.append(current_chapter)
                    current_chapter.segments.append(
                        Segment(
                            role="heading",
                            text=clean_heading,
                            chunks=split_into_chunks(clean_heading, max_chars=max_chunk_chars),
                            pause_after_ms=1500,
                        )
                    )
            else:
                if current_chapter is None:
                    current_chapter = Chapter(index=1, title=book_title)
                    chapters.append(current_chapter)
                current_chapter.segments.append(
                    Segment(
                        role="subheading",
                        text=clean_heading,
                        chunks=split_into_chunks(clean_heading, max_chars=max_chunk_chars),
                        pause_after_ms=1100,
                    )
                )
            continue

        # Explicit speaker / voice tag: @voice(name): text OR [voice: name] text [/voice]
        v_match = re.match(r"^(?:@voice\(([^)]+)\):|\[voice:\s*([^\]]+)\])\s*(.+?)(?:\[/voice\])?$", line, flags=re.IGNORECASE)
        if v_match:
            flush_paragraph()
            v_spec = (v_match.group(1) or v_match.group(2)).strip()
            v_text = v_match.group(3).strip()
            para_role = "custom"
            para_voice = v_spec
            para_buffer.append(v_text)
            flush_paragraph()
            continue

        # Blockquote detection (> ...)
        if line.startswith(">"):
            q_content = re.sub(r"^>+\s*", "", line).strip()
            if not q_content:
                flush_paragraph()
                continue
            if para_role != "quote":
                flush_paragraph()
                para_role = "quote"
            para_buffer.append(q_content)
            continue

        # Bullet or numbered list item -> flush previous item so each list point breathes naturally
        list_match = re.match(r"^(?:[-*•]|\d+\.)\s+(.+)$", line)
        if list_match:
            flush_paragraph()
            para_role = "narrator"
            para_buffer.append(list_match.group(1).strip())
            flush_paragraph()
            continue

        # Normal paragraph continuation
        if para_role != "narrator":
            flush_paragraph()
            para_role = "narrator"
        para_buffer.append(line)

    flush_paragraph()
    # Filter out any empty chapters
    chapters = [ch for ch in chapters if ch.segments]
    for idx, ch in enumerate(chapters, start=1):
        ch.index = idx
    return book_title, chapters


def _parse_epub(
    epub_path: Path,
    lexicon: Dict[str, str],
    max_chunk_chars: int = 360,
) -> Tuple[str, str, List[Chapter]]:
    import ebooklib
    from bs4 import BeautifulSoup
    from ebooklib import epub

    book = epub.read_epub(str(epub_path))
    titles = book.get_metadata("DC", "title")
    creators = book.get_metadata("DC", "creator")
    book_title = titles[0][0] if titles else epub_path.stem.replace("_", " ").title()
    author = creators[0][0] if creators else ""

    chapters: List[Chapter] = []
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_body_content(), "lxml")
        for tag in soup(["script", "style", "nav", "sup"]):
            tag.decompose()

        heading_tag = soup.find(["h1", "h2", "h3", "title"])
        ch_title = heading_tag.get_text(" ", strip=True) if heading_tag else ""
        segments: List[Segment] = []

        if ch_title:
            norm_h = normalize_spoken_text(ch_title, lexicon=lexicon, clean_academic=False)
            if norm_h:
                segments.append(
                    Segment(
                        role="heading",
                        text=norm_h,
                        chunks=split_into_chunks(norm_h, max_chars=max_chunk_chars),
                        pause_after_ms=1500,
                    )
                )

        blocks = soup.find_all(["p", "blockquote", "li"])
        if not blocks:
            raw_txt = soup.get_text("\n", strip=True)
            _, parsed_chs = _parse_markdown_or_txt(raw_txt, ch_title or book_title, lexicon, clean_academic=False)
            for pch in parsed_chs:
                segments.extend(pch.segments)
        else:
            for blk in blocks:
                if blk.name == "p" and blk.find_parent("blockquote"):
                    continue  # Avoid duplicating <p> inside <blockquote>
                txt = blk.get_text(" ", strip=True)
                if not txt or len(txt) < 2:
                    continue
                norm = normalize_spoken_text(txt, lexicon=lexicon, clean_academic=False)
                if not norm:
                    continue
                role = "quote" if blk.name == "blockquote" else "narrator"
                segments.append(
                    Segment(
                        role=role,
                        text=norm,
                        chunks=split_into_chunks(norm, max_chars=max_chunk_chars),
                        pause_after_ms=850 if role == "quote" else 620,
                    )
                )

        word_total = sum(len(s.text.split()) for s in segments)
        if word_total >= 25:  # Skip tiny copyright/cover/TOC stub docs
            chapters.append(
                Chapter(
                    index=len(chapters) + 1,
                    title=ch_title or f"Chapter {len(chapters) + 1}",
                    segments=segments,
                )
            )

    return book_title, author, chapters


def _parse_pdf(
    pdf_path: Path,
    lexicon: Dict[str, str],
    clean_academic: bool = True,
    max_chunk_chars: int = 360,
) -> Tuple[str, str, List[Chapter]]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    meta = reader.metadata
    book_title = (meta.title if meta and meta.title else None) or pdf_path.stem.replace("_", " ").title()
    author = (meta.author if meta and meta.author else None) or ""

    pages_text: List[str] = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        # Strip standalone page numbers at top or bottom
        txt = re.sub(r"^\s*\d+\s*\n", "", txt)
        txt = re.sub(r"\n\s*\d+\s*$", "", txt)
        # Rejoin hyphenated line breaks
        txt = re.sub(r"([a-z])-\n([a-z])", r"\1\2", txt)
        pages_text.append(txt)

    combined = "\n\n".join(pages_text)
    _, chapters = _parse_markdown_or_txt(
        combined,
        default_title=book_title,
        lexicon=lexicon,
        clean_academic=clean_academic,
        max_chunk_chars=max_chunk_chars,
    )
    return book_title, author, chapters


def parse_document(
    source_paths: List[Path],
    title: Optional[str] = None,
    author: str = "",
    lexicon_path: Optional[Path] = None,
    clean_academic: bool = True,
    max_chunk_chars: int = 360,
) -> BookPlan:
    """
    Ingests one or more .md, .txt, .epub, or .pdf files into a unified BookPlan.
    Passing multiple Markdown files (e.g. ch01.md, ch02.md, ch03.md) automatically
    assembles a multi-chapter book!
    """
    lexicon = load_lexicon(lexicon_path)
    all_chapters: List[Chapter] = []
    inferred_title = title
    inferred_author = author

    for src in source_paths:
        ext = src.suffix.lower()
        if ext == ".epub":
            b_title, b_author, chs = _parse_epub(src, lexicon=lexicon, max_chunk_chars=max_chunk_chars)
            inferred_title = inferred_title or b_title
            inferred_author = inferred_author or b_author
            all_chapters.extend(chs)
        elif ext == ".pdf":
            b_title, b_author, chs = _parse_pdf(
                src, lexicon=lexicon, clean_academic=clean_academic, max_chunk_chars=max_chunk_chars
            )
            inferred_title = inferred_title or b_title
            inferred_author = inferred_author or b_author
            all_chapters.extend(chs)
        else:
            raw = src.read_text(encoding="utf-8")
            default_t = src.stem.replace("_", " ").replace("-", " ").title()
            b_title, chs = _parse_markdown_or_txt(
                raw,
                default_title=default_t,
                lexicon=lexicon,
                clean_academic=clean_academic,
                max_chunk_chars=max_chunk_chars,
            )
            if len(source_paths) > 1:
                # Merge each file as a top-level chapter if multi-file book manuscript
                merged_segs: List[Segment] = []
                for c in chs:
                    merged_segs.extend(c.segments)
                if merged_segs:
                    all_chapters.append(Chapter(index=len(all_chapters) + 1, title=b_title, segments=merged_segs))
            else:
                inferred_title = inferred_title or b_title
                all_chapters.extend(chs)

    for idx, ch in enumerate(all_chapters, start=1):
        ch.index = idx

    final_title = inferred_title or (source_paths[0].stem.replace("_", " ").title() if source_paths else "Untitled Audiobook")
    return BookPlan(
        title=final_title,
        author=inferred_author or "Voice Studio",
        source_path=", ".join(str(p) for p in source_paths),
        chapters=all_chapters,
    )
