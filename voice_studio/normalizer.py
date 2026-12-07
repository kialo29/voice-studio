"""
Smart Manuscript Parser, Spoken-English Normalizer & Multi-Voice Caster (v2 Human Prosody Edition).

Supports .md, .txt, .epub, and .pdf inputs -> structured Book -> Chapter -> Segment -> Sentence Plan.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from voice_studio.linguistics import (
    convert_italics_to_emphasis,
    demash_compound_hyphens,
    disambiguate_heteronyms,
    expand_decades_years_and_units,
    plan_sentences_with_cadence,
    smooth_punctuation_for_natural_flow,
)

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
    r"Suppiluliuma|Hattusili|Mursili|Tudhaliya|Ashurbanipal|Sennacherib|Nebuchadnezzar|Jeroboam|"
    r"Ptolemy|Antiochus|Constantine|Theodosius)"
)


@dataclass
class Segment:
    """A logical spoken block within a chapter with breath-group pauses & tempo rubato."""

    role: str  # "heading" | "subheading" | "narrator" | "quote" | "custom"
    text: str
    chunks: List[str] = field(default_factory=list)
    chunk_pauses_ms: List[int] = field(default_factory=list)
    chunk_speeds_mult: List[float] = field(default_factory=list)
    voice_override: Optional[str] = None
    pause_after_ms: int = 1220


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


def _format_scaled_currency(symbol: str, num_str: str, suffix: str) -> str:
    unit = {"£": "pounds", "$": "dollars", "€": "euros"}[symbol]
    val = float(num_str.replace(",", ""))
    s = suffix.lower()
    if s == "k" and val >= 1000:
        # e.g. £1,900k -> 1.9 million pounds (human reading instead of "1,900 thousand")
        millions = val / 1000.0
        m_str = f"{millions:g}"
        return f"{m_str} million {unit}"
    scale = {"k": "thousand", "m": "million", "b": "billion"}[s]
    clean_num = num_str.replace(",", "") if val < 10000 else num_str
    return f"{clean_num} {scale} {unit}"


def normalize_spoken_text(
    raw: str,
    lexicon: Optional[Dict[str, str]] = None,
    clean_academic: bool = True,
    apply_heteronyms: bool = True,
    british: bool = True,
) -> str:
    """Transforms written Markdown / academic / book prose into natural human-phrased speech."""
    text = raw

    # 0. Preserve any explicit Kokoro `[word](/ipa/)`, `[word](+1)`, `[word](#POS#)` annotations
    preserved_links: List[str] = []

    def _stash_prosody_link(m: re.Match) -> str:
        preserved_links.append(m.group(0))
        return f"__VSPROSODY{len(preserved_links) - 1}__"

    text = re.sub(r"\[[^\]]+\]\((?:[+-]?\d+(?:\.\d+)?|/[^)]*/|#[^)]*#)\)", _stash_prosody_link, text)

    # 1. Strip HTML comments, images, regular Markdown links `[label](url)`, and footnote markers
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[\^[^\]]+\]", "", text)

    # Strip redundant parenthetical Greek / Hebrew script glosses e.g. `(τὸν ἀδελφὸν τοῦ Κυρίου)`
    text = re.sub(r"\([^)]*[\u0370-\u03ff\u1f00-\u1fff\u0590-\u05ff][^)]*\)", "", text)
    text = text.replace("יהוה", "YHWH")
    # Avoid duplicate 'YHWH (Yahweh)' -> 'YHWH'
    text = re.sub(r"\bYHWH\s*\(\s*Yahweh\s*\)", "YHWH", text, flags=re.IGNORECASE)

    # Transliterate common standalone inline New Testament Greek key terms & Anatolian diacritics
    for grk, lat in (
        ("κύριος", "kyrios"),
        ("θεός", "theos"),
        ("βασιλεία", "basileia"),
        ("σωτήρ", "soter"),
        ("λόγος", "logos"),
        ("ἀδελφός", "adelphos"),
        ("σημεῖον", "semeion"),
        ("εὐθέως", "eutheos"),
        ("εὐθύς", "euthys"),
        ("πολιτάρχης", "politarchs"),
        ("ἐγώ εἰμι", "ego eimi"),
        ("ἐγώ", "ego"),
        ("δαιμονίζομαι", "daimonizomai"),
        ("δαιμόνιον", "daimonion"),
        ("ἄρχομαι", "archomai"),
        ("καί", "kai"),
        ("ζωή", "zoe"),
        ("φῶς", "phos"),
        ("ἀλήθεια", "aletheia"),
        ("μέν", "men"),
        ("δέ", "de"),
        ("οὖν", "oun"),
    ):
        if grk in text:
            text = text.replace(grk, lat)

    for dia, plain in (
        ("ğ", "g"),
        ("Ğ", "G"),
        ("ı", "i"),
        ("š", "sh"),
        ("Š", "S"),
        ("ş", "sh"),
        ("ḫ", "h"),
        ("Ḫ", "H"),
        ("ṣ", "s"),
        ("Ṣ", "S"),
        ("ṭ", "t"),
        ("Ṭ", "T"),
        ("ü", "u"),
        ("ö", "o"),
        ("û", "u"),
    ):
        if dia in text:
            text = text.replace(dia, plain)

    text = re.sub(r"δ\s*(?:¹³|13)C\b", "delta carbon-13", text)
    text = re.sub(r"δ\s*(?:¹⁸|18)O\b", "delta oxygen-18", text)
    text = re.sub(r"°\s*C\b", " degrees Celsius", text)

    # Convert Unicode superscript negative exponents e.g. 10⁻²⁹ -> 10^{-29}
    _sup_map = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")
    text = re.sub(
        r"10([⁻][⁰¹²³⁴⁵⁶⁷⁸⁹]+)",
        lambda m: f"10^{{{m.group(1).translate(_sup_map)}}}",
        text,
    )

    if clean_academic:
        text = re.sub(
            r"\b(?:Script|File)\s+`?[A-Za-z0-9_./-]+\.(?:py|csv|json|sh|mjs|ts)`?",
            "Our analytical pipeline",
            text,
        )
        text = re.sub(r"\([^)]*\.(?:py|csv|json|xlsx)[^)]*\)", "", text)
        # Strip multi-author academic parentheticals e.g. (Hoyle 2001; Bush 1996) or (Wood 2007)
        text = re.sub(r"\((?:[A-Z][A-Za-z'&\s.-]+\d{4}[a-z]?(?:;\s*)?)+\)", "", text)
        # Strip parenthetical figure/panel callouts & dense statistical p-value brackets
        text = re.sub(r"\((?:see\s+)?Fig(?:ure|\.)\s*\d+[^)]*\)", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\([^)]*(?:Fisher\s+p|Mann-Whitney|LOOCV|p\s*[=<]\s*(?:0\.|10\^))[^)]*\)", "", text)

    text = re.sub(r"\bNon-P\b", "Non-Priestly", text)
    text = re.sub(r"\bLOOCV\b", "leave-one-out cross-validation", text)

    # Unwrap inline code backticks (`119` -> 119)
    text = re.sub(r"`([^`]+)`", r"\1", text)

    # Apply custom IPA / phonetic lexicon FIRST so italicized foreign/archaic terms (*Koine*, *landsknechts*)
    # keep their exact deterministic IPA rather than generic `+1` stress
    if lexicon:
        for word, phonetic in lexicon.items():
            if word in text:
                text = re.sub(rf"\b{re.escape(word)}\b", lambda _m, ph=phonetic: ph, text)
                text = re.sub(r"\[[^\]]+\]\((?:[+-]?\d+(?:\.\d+)?|/[^)]*/|#[^)]*#)\)", _stash_prosody_link, text)
        # Unwrap any single/triple asterisks directly wrapping a stashed lexicon token
        text = re.sub(r"\*{1,3}(__VSPROSODY\d+__)\*{1,3}", r"\1", text)

    # Convert italic *emphasis* into native `[word](+1)` stress BEFORE stripping remaining stars!
    text = convert_italics_to_emphasis(text)
    text = re.sub(r"\[[^\]]+\]\((?:[+-]?\d+(?:\.\d+)?|/[^)]*/|#[^)]*#)\)", _stash_prosody_link, text)

    # 2. LaTeX & scientific notation cleanup
    text = re.sub(r"\$?p\s*[=<]\s*([0-9.]+)\s*×\s*10\^\{?-(\d+)\}?\$?", r"p less than 10 to the minus \2", text)
    text = re.sub(r"\$?p\s*<\s*10\^\{?-(\d+)\}?\$?", r"p less than 10 to the minus \1", text)
    text = re.sub(r"10\^\{-(\d+)\}", r"10 to the minus \1", text)
    text = re.sub(r"\$?\\chi\^2\s*=\s*([0-9.,]+)\$?", r"chi-squared equals \1", text)
    text = re.sub(r"\$?\\chi\^2\$?", "chi-squared", text)
    text = re.sub(r"\$H'\$|\bH'\b", "Shannon H-prime", text)
    text = re.sub(r"\$([^$]+)\$", r"\1", text)

    # 3. Currencies, scales, multipliers, and statistical shorthands
    text = re.sub(
        r"([£$€])(\d[\d,]*(?:\.\d+)?)\s*([kKmMbB])\b",
        lambda m: _format_scaled_currency(m.group(1), m.group(2), m.group(3)),
        text,
    )
    text = re.sub(
        r"([£$€])(\d[\d,]*(?:\.\d+)?)\+",
        lambda m: f"{m.group(2)} or more { {'£': 'pounds', '$': 'dollars', '€': 'euros'}[m.group(1)] }",
        text,
    )
    text = re.sub(
        r"([£$€])(\d[\d,]*(?:\.\d+)?)",
        lambda m: f"{m.group(2)} { {'£': 'pounds', '$': 'dollars', '€': 'euros'}[m.group(1)] }",
        text,
    )

    text = re.sub(r"~(\d)", r"approximately \1", text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*×", r"\1 times", text)
    text = re.sub(
        r"([+-])(\d+(?:\.\d+)?)σ\b",
        lambda m: f"{'plus' if m.group(1) == '+' else 'minus'} {m.group(2)} standard deviations",
        text,
    )
    text = re.sub(r"(\d+(?:\.\d+)?)σ\b", r"\1 standard deviations", text)
    text = re.sub(
        r"([+-])(\d+(?:\.\d+)?)%",
        lambda m: f"{'plus' if m.group(1) == '+' else 'minus'} {m.group(2)} percent",
        text,
    )
    text = re.sub(r"(\d+(?:\.\d+)?)%", r"\1 percent", text)

    text = text.replace("↔", " and ").replace("→", " to ")
    text = re.sub(r"(?<!\w)ρ(?!\w)", "rho", text)
    text = re.sub(r"\bn\s*=\s*(\d+)", r"n equals \1", text)
    text = re.sub(r"\bp\s*=\s*(\d+\.\d+)", r"p equals \1", text)

    # 4. Decades, abbreviated year spans, radiocarbon, Saint, Bible refs & metric units
    text = re.sub(r"\bc\.\s*(\d)", r"circa \1", text)
    text = re.sub(r"\bca\.\s*(\d)", r"circa \1", text)
    text = expand_decades_years_and_units(text)
    text = re.sub(r"\bBCE\b", "B.C.E.", text)
    text = re.sub(r"\bCE\b", "C.E.", text)
    text = re.sub(r"\bpp\.\s*(\d+)\s*[–-]\s*(\d+)", r"pages \1 to \2", text)
    text = re.sub(r"\bp\.\s*(\d+)", r"page \1", text)
    text = re.sub(r"\bArt\.\s*(\d+)", r"Article \1", text)
    text = re.sub(r"§\s*(\d+)", r"Section \1", text)
    text = re.sub(r"\be\.g\.,?\s*", "for example, ", text)
    text = re.sub(r"\bi\.e\.,?\s*", "that is, ", text)
    text = re.sub(r"\bvs\.\s*", "versus ", text)

    # Remaining numeric ranges with en-dash (1485–1603 -> 1485 to 1603)
    text = re.sub(r"(\d+)\s*–\s*(\d+)", r"\1 to \2", text)
    text = re.sub(r"\s*—\s*", " — ", text)

    # 5. Monarchs & heading Roman numerals
    def _replace_monarch(match: re.Match) -> str:
        name, roman, possessive = match.group(1), match.group(2), match.group(3) or ""
        spoken = ROMAN_ORDINALS.get(roman)
        return f"{name} {spoken}{possessive}" if spoken else match.group(0)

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
        r"\b(Chapter|Part|Act|Book|Volume|Section|Stage|Tablet|Scroll|Column|Plate)\s+(XX|X?I?X|X?V?I{0,3}|I?V)\b",
        _replace_heading_roman,
        text,
    )

    # 6. Custom IPA / phonetic lexicon replacements (stash links so hyphens/regexes don't touch IPA)
    if lexicon:
        for word, phonetic in lexicon.items():
            if word in text:
                text = re.sub(rf"\b{re.escape(word)}\b", lambda _m, ph=phonetic: ph, text)
                text = re.sub(r"\[[^\]]+\]\((?:[+-]?\d+(?:\.\d+)?|/[^)]*/|#[^)]*#)\)", _stash_prosody_link, text)

    # Restore stashed prosody links
    for idx, orig in enumerate(preserved_links):
        text = text.replace(f"__VSPROSODY{idx}__", orig)

    # 7. De-mash compound hyphens (`sixteenth-century` -> `sixteenth century`) so words don't slur
    text = demash_compound_hyphens(text)

    # 8. Optional direct single-pass heteronym + opener smoothing (for `speak` / `yt-sync` callers)
    if apply_heteronyms:
        text = smooth_punctuation_for_natural_flow(text)
        text = disambiguate_heteronyms(text, british=british)

    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_into_chunks(text: str, max_chars: int = 400) -> List[str]:
    """Backwards-compatible sentence chunker that preserves intact sentences (never splits at commas)."""
    phrased = plan_sentences_with_cadence(text, para_pause_ms=680, max_sentence_chars=max_chars)
    return [p.text for p in phrased]


def _make_segment(
    role: str,
    norm_text: str,
    para_pause_ms: int,
    max_chunk_chars: int = 420,
    voice_override: Optional[str] = None,
) -> Segment:
    if role in ("heading", "subheading") and norm_text and norm_text[-1] not in ".!?":
        norm_text = norm_text + "."

    phrased = plan_sentences_with_cadence(
        norm_text,
        para_pause_ms=para_pause_ms,
        max_sentence_chars=max_chunk_chars,
        role=role,
    )
    return Segment(
        role=role,
        text=norm_text,
        chunks=[p.text for p in phrased],
        chunk_pauses_ms=[p.pause_after_ms for p in phrased],
        chunk_speeds_mult=[p.speed_mult for p in phrased],
        voice_override=voice_override,
        pause_after_ms=phrased[-1].pause_after_ms if phrased else para_pause_ms,
    )


def _parse_markdown_or_txt(
    raw_content: str,
    default_title: str,
    lexicon: Dict[str, str],
    clean_academic: bool = True,
    max_chunk_chars: int = 420,
) -> Tuple[str, List[Chapter]]:
    content = re.sub(r"\A---\s*\n.*?\n---\s*\n", "", raw_content, flags=re.DOTALL)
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

        if para_role == "quote" and clean_academic:
            if re.match(r"^\*{0,2}(?:(?:Note on\s+)?Epistemic Provenance|\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\])", joined, flags=re.IGNORECASE):
                para_role = "narrator"
                para_voice = None
                return

        norm = normalize_spoken_text(
            joined, lexicon=lexicon, clean_academic=clean_academic, apply_heteronyms=False
        )
        if not norm or re.fullmatch(r"[\W_]+", norm):
            para_role = "narrator"
            para_voice = None
            return

        if current_chapter is None:
            current_chapter = Chapter(index=1, title=book_title)
            chapters.append(current_chapter)

        pause_ms = 1300 if para_role in ("quote", "custom") else 1220
        current_chapter.segments.append(
            _make_segment(
                role=para_role,
                norm_text=norm,
                para_pause_ms=pause_ms,
                max_chunk_chars=max_chunk_chars,
                voice_override=para_voice,
            )
        )
        para_role = "narrator"
        para_voice = None

    h1_count = sum(1 for ln in lines if re.match(r"^#\s+\S", ln))
    h2_count = sum(1 for ln in lines if re.match(r"^##\s+\S", ln))
    split_on_h2 = h1_count <= 1 and h2_count >= 2

    for raw_line in lines:
        line = raw_line.strip()

        if not line or re.match(r"^(?:---|\*\*\*|___)\s*$", line):
            flush_paragraph()
            continue

        if line.startswith("|") and line.endswith("|"):
            flush_paragraph()
            continue
        if re.match(r"^!\[.*\]\(.*\)$", line):
            flush_paragraph()
            continue

        h_match = re.match(r"^(#{1,4})\s+(.+)$", line)
        if h_match:
            flush_paragraph()
            hashes, raw_heading = h_match.group(1), h_match.group(2).strip()
            level = len(hashes)
            clean_heading = normalize_spoken_text(
                raw_heading, lexicon=lexicon, clean_academic=clean_academic, apply_heteronyms=False
            )
            title_display = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", clean_heading).rstrip(".")
            if level == 1:
                book_title = title_display or book_title
                current_chapter = Chapter(index=len(chapters) + 1, title=title_display)
                chapters.append(current_chapter)
                current_chapter.segments.append(
                    _make_segment("heading", clean_heading, para_pause_ms=1320, max_chunk_chars=max_chunk_chars)
                )
            elif level == 2 and split_on_h2:
                if current_chapter and len(current_chapter.segments) == 1 and current_chapter.segments[0].role == "heading":
                    current_chapter.segments.append(
                        _make_segment("subheading", clean_heading, para_pause_ms=1050, max_chunk_chars=max_chunk_chars)
                    )
                else:
                    current_chapter = Chapter(index=len(chapters) + 1, title=title_display)
                    chapters.append(current_chapter)
                    current_chapter.segments.append(
                        _make_segment("heading", clean_heading, para_pause_ms=1280, max_chunk_chars=max_chunk_chars)
                    )
            else:
                if current_chapter is None:
                    current_chapter = Chapter(index=1, title=book_title)
                    chapters.append(current_chapter)
                current_chapter.segments.append(
                    _make_segment("subheading", clean_heading, para_pause_ms=1050, max_chunk_chars=max_chunk_chars)
                )
            continue

        v_match = re.match(
            r"^(?:@voice\(([^)]+)\):|\[voice:\s*([^\]]+)\])\s*(.+?)(?:\[/voice\])?$",
            line,
            flags=re.IGNORECASE,
        )
        if v_match:
            flush_paragraph()
            v_spec = (v_match.group(1) or v_match.group(2)).strip()
            v_text = v_match.group(3).strip()
            para_role = "custom"
            para_voice = v_spec
            para_buffer.append(v_text)
            flush_paragraph()
            continue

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

        list_match = re.match(r"^(?:[-*•]|\d+\.)\s+(.+)$", line)
        if list_match:
            flush_paragraph()
            para_role = "narrator"
            para_buffer.append(list_match.group(1).strip())
            flush_paragraph()
            continue

        if para_role != "narrator":
            flush_paragraph()
            para_role = "narrator"
        para_buffer.append(line)

    flush_paragraph()
    chapters = [ch for ch in chapters if ch.segments]
    for idx, ch in enumerate(chapters, start=1):
        ch.index = idx
    return book_title, chapters


def _parse_epub(
    epub_path: Path,
    lexicon: Dict[str, str],
    max_chunk_chars: int = 420,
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

        # Preserve <em> / <i> emphasis in EPUB HTML by wrapping in *...* before extracting text!
        for em in soup.find_all(["em", "i"]):
            txt_em = em.get_text(" ", strip=True)
            if txt_em and len(txt_em.split()) <= 3:
                em.replace_with(f" *{txt_em}* ")

        heading_tag = soup.find(["h1", "h2", "h3", "title"])
        ch_title = heading_tag.get_text(" ", strip=True) if heading_tag else ""
        segments: List[Segment] = []

        if ch_title:
            norm_h = normalize_spoken_text(ch_title, lexicon=lexicon, clean_academic=False, apply_heteronyms=False)
            if norm_h:
                segments.append(_make_segment("heading", norm_h, para_pause_ms=1050, max_chunk_chars=max_chunk_chars))

        blocks = soup.find_all(["p", "blockquote", "li"])
        if not blocks:
            raw_txt = soup.get_text("\n", strip=True)
            _, parsed_chs = _parse_markdown_or_txt(raw_txt, ch_title or book_title, lexicon, clean_academic=False)
            for pch in parsed_chs:
                segments.extend(pch.segments)
        else:
            for blk in blocks:
                if blk.name == "p" and blk.find_parent("blockquote"):
                    continue
                txt = blk.get_text(" ", strip=True)
                if not txt or len(txt) < 2:
                    continue
                norm = normalize_spoken_text(txt, lexicon=lexicon, clean_academic=False, apply_heteronyms=False)
                if not norm:
                    continue
                role = "quote" if blk.name == "blockquote" else "narrator"
                segments.append(
                    _make_segment(
                        role=role,
                        norm_text=norm,
                        para_pause_ms=740 if role == "quote" else 680,
                        max_chunk_chars=max_chunk_chars,
                    )
                )

        word_total = sum(len(s.text.split()) for s in segments)
        if word_total >= 25:
            chapters.append(
                Chapter(
                    index=len(chapters) + 1,
                    title=re.sub(r"\*+", "", ch_title).strip() or f"Chapter {len(chapters) + 1}",
                    segments=segments,
                )
            )

    return book_title, author, chapters


def _parse_pdf(
    pdf_path: Path,
    lexicon: Dict[str, str],
    clean_academic: bool = True,
    max_chunk_chars: int = 420,
) -> Tuple[str, str, List[Chapter]]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    meta = reader.metadata
    book_title = (meta.title if meta and meta.title else None) or pdf_path.stem.replace("_", " ").title()
    author = (meta.author if meta and meta.author else None) or ""

    pages_text: List[str] = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        txt = re.sub(r"^\s*\d+\s*\n", "", txt)
        txt = re.sub(r"\n\s*\d+\s*$", "", txt)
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
    max_chunk_chars: int = 420,
) -> BookPlan:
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

    final_title = inferred_title or (
        source_paths[0].stem.replace("_", " ").title() if source_paths else "Untitled Audiobook"
    )
    return BookPlan(
        title=final_title,
        author=inferred_author or "Voice Studio",
        source_path=", ".join(str(p) for p in source_paths),
        chapters=all_chapters,
    )
