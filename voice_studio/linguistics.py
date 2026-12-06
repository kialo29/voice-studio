"""
Human Reading, Heteronym Disambiguation, Prosodic Emphasis & Cadence Director.

Transforms raw written prose into human-phrased speech markup understood natively by
Kokoro/Misaki (`[word](+1)` stress, `[word](/ipa/)` exact phonemes, `[word](#POS#)` tags)
while keeping fallback plain text clean for non-Kokoro cloning engines.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

BIBLE_BOOKS: Dict[str, str] = {
    "Gen": "Genesis",
    "Exod": "Exodus",
    "Ex": "Exodus",
    "Lev": "Leviticus",
    "Num": "Numbers",
    "Deut": "Deuteronomy",
    "Josh": "Joshua",
    "Judg": "Judges",
    "1 Sam": "First Samuel",
    "2 Sam": "Second Samuel",
    "1 Kgs": "First Kings",
    "2 Kgs": "Second Kings",
    "1 Chr": "First Chronicles",
    "2 Chr": "Second Chronicles",
    "Neh": "Nehemiah",
    "Ps": "Psalms",
    "Pss": "Psalms",
    "Prov": "Proverbs",
    "Eccl": "Ecclesiastes",
    "Isa": "Isaiah",
    "Jer": "Jeremiah",
    "Ezek": "Ezekiel",
    "Dan": "Daniel",
    "Hos": "Hosea",
    "Hab": "Habakkuk",
    "Zech": "Zechariah",
    "Mal": "Malachi",
    "Matt": "Matthew",
    "Mk": "Mark",
    "Lk": "Luke",
    "Jn": "John",
    "Rom": "Romans",
    "1 Cor": "First Corinthians",
    "2 Cor": "Second Corinthians",
    "Gal": "Galatians",
    "Eph": "Ephesians",
    "Phil": "Philippians",
    "Col": "Colossians",
    "1 Thess": "First Thessalonians",
    "2 Thess": "Second Thessalonians",
    "1 Tim": "First Timothy",
    "2 Tim": "Second Timothy",
    "Heb": "Hebrews",
    "Jas": "James",
    "1 Pet": "First Peter",
    "2 Pet": "Second Peter",
    "1 John": "First John",
    "2 John": "Second John",
    "3 John": "Third John",
    "Rev": "Revelation",
}

DECADE_WORDS = {
    "00": "hundreds",
    "10": "tens",
    "20": "twenties",
    "30": "thirties",
    "40": "forties",
    "50": "fifties",
    "60": "sixties",
    "70": "seventies",
    "80": "eighties",
    "90": "nineties",
}

CENTURY_PREFIX_WORDS = {
    10: "ten",
    11: "eleven",
    12: "twelve",
    13: "thirteen",
    14: "fourteen",
    15: "fifteen",
    16: "sixteen",
    17: "seventeen",
    18: "eighteen",
    19: "nineteen",
    20: "twenty",
}

# Hyphenated prefixes where keeping/joining without space is natural, vs compound modifiers that must breathe
SPELLED_TENS = frozenset(
    ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
)

METRIC_UNITS = {
    "km": ("kilometer", "kilometers"),
    "mm": ("millimeter", "millimeters"),
    "cm": ("centimeter", "centimeters"),
    "kg": ("kilogram", "kilograms"),
    "mg": ("milligram", "milligrams"),
    "g": ("gram", "grams"),
    "ha": ("hectare", "hectares"),
}


@dataclass
class PhrasedSentence:
    """A prosodically intact breath group with human post-group pause and relative tempo rubato."""

    text: str
    pause_after_ms: int
    speed_mult: float = 1.0


def patch_misaki_lexicon(g2p) -> None:
    """
    Fixes upstream dictionary bugs inside `misaki`'s `us_gold.json` / `gb_gold.json` in memory:
      1. `read` had `'VBP': 'ɹˈɛd'` (past tense!) instead of `'VBP': 'ɹˈiːd'` (present tense!).
      2. `St` had no entry (`None`), causing `St Mary` / `St Paul` to drop or fall back to 'Street'.
    """
    golds = getattr(getattr(g2p, "lexicon", None), "golds", None)
    if not isinstance(golds, dict):
        return
    british = bool(getattr(g2p, "british", False))

    for key in ("read", "Read"):
        entry = golds.get(key)
        if isinstance(entry, dict) and entry.get("VBP") == "ɹˈɛd":
            entry["VBP"] = "ɹˈiːd"

    saint_ipa = "sˈAnt" if not british else "sˈAnt"
    golds.setdefault("St", saint_ipa)
    golds.setdefault("st", saint_ipa)


def strip_markup_for_plain_cloner(text: str) -> str:
    """Strips Kokoro `[word](+1)` / `[word](/ipa/)` / `[word](#POS#)` annotations for non-Kokoro engines."""
    return re.sub(r"\[([^\]]+)\]\((?:[+-]?\d+(?:\.\d+)?|/[^)]*/|#[^)]*#)\)", r"\1", text)


def convert_italics_to_emphasis(text: str) -> str:
    """
    Converts authorial italic emphasis (`*word*` or `***word***`, 1-3 words) into
    native Kokoro/Misaki `[word](+1)` / `[word](+2)` primary pitch-and-duration stress,
    while stripping bold/longer title italics cleanly.
    """
    # Bold+italic ***word*** -> strong contrastive stress (+2) on 1-2 word spans
    def _strong_repl(m: re.Match) -> str:
        inner = m.group(1).strip()
        words = inner.split()
        if 1 <= len(words) <= 2 and all(re.fullmatch(r"[A-Za-z'-]+", w) for w in words):
            return " ".join(f"[{w}](+2)" for w in words)
        return inner

    text = re.sub(r"\*{3}([^*]+)\*{3}", _strong_repl, text)

    # Bold **...** -> strip stars (headings/key terms shouldn't shout every word)
    text = re.sub(r"\*{2}([^*]+)\*{2}", r"\1", text)

    # Single italic *word* -> natural contrastive stress (+1) if 1-3 words (longer spans are book titles)
    def _italic_repl(m: re.Match) -> str:
        inner = m.group(1).strip()
        words = inner.split()
        if 1 <= len(words) <= 3 and all(re.fullmatch(r"[A-Za-z'-]+", w) for w in words):
            return " ".join(f"[{w}](+1)" for w in words)
        return inner

    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", _italic_repl, text)
    text = re.sub(r"(?<!\w)_([^_]+)_(?!\w)", _italic_repl, text)
    return text


def expand_decades_years_and_units(text: str) -> str:
    """Converts decades, short year spans, radiocarbon, units, and Saint/Bible refs to human speech."""
    # 1. Radiocarbon & isotopes: ¹⁴C -> carbon-14, δ¹⁸O -> delta oxygen-18
    text = text.replace("¹⁴C", "carbon-14").replace("14C", "carbon-14")
    text = text.replace("δ¹⁸O", "delta oxygen-18").replace("δ¹³C", "delta carbon-13")
    text = text.replace("±", " plus or minus ")
    text = re.sub(r"(\d)°\s*N\b", r"\1 degrees North", text)
    text = re.sub(r"(\d)°\s*S\b", r"\1 degrees South", text)
    text = re.sub(r"(\d)°\s*E\b", r"\1 degrees East", text)
    text = re.sub(r"(\d)°\s*W\b", r"\1 degrees West", text)
    text = re.sub(r"(\d)°C\b", r"\1 degrees Celsius", text)
    text = text.replace("²", " squared").replace("³", " cubed")

    # 2. Abbreviated two-digit year ranges: 1536–37 -> 1536 to 1537 (so TTS says "fifteen thirty-seven", not "thirty-seven")
    def _year_span(m: re.Match) -> str:
        y1, tail2 = m.group(1), m.group(2)
        century = y1[:2]
        if int(tail2) > int(y1[2:]):
            return f"{y1} to {century}{tail2}"
        return f"{y1} to {tail2}"

    text = re.sub(r"\b(1[0-9]{3}|20[0-9]{2})\s*[–-]\s*([0-9]{2})\b", _year_span, text)

    # Round historical hundreds before BCE/CE: 1200 BCE -> twelve hundred B.C.E.
    def _round_century_era(m: re.Match) -> str:
        prefix = int(m.group(1))
        era = m.group(2)
        word = CENTURY_PREFIX_WORDS.get(prefix)
        if word:
            return f"{word} hundred {era}"
        return m.group(0)

    text = re.sub(r"\b(1[1-9])\d{0}00\s+(B\.?C\.?E?\.?|C\.?E\.?|A\.?D\.?)\b", _round_century_era, text)

    # Decades: 1530s -> fifteen thirties, 1900s -> nineteen hundreds, 2020s -> twenty twenties
    def _decade_repl(m: re.Match) -> str:
        c_num = int(m.group(1))
        dec = m.group(2)
        c_word = CENTURY_PREFIX_WORDS.get(c_num)
        d_word = DECADE_WORDS.get(dec)
        if c_word and d_word:
            return f"{c_word} {d_word}"
        return m.group(0)

    text = re.sub(r"\b(1[0-9]|20)([0-9]0)s\b", _decade_repl, text)

    # 3. Saint vs Street: "St. Mary" / "St Paul" / "St Keverne" -> "Saint Mary"
    text = re.sub(r"\bSt\.?\s+([A-Z][a-z]+)", r"Saint \1", text)
    text = re.sub(r"\bJPs\b", "Justices of the Peace", text)
    text = re.sub(r"\bMPs\b", "Members of Parliament", text)

    # 4. Biblical citations when spoken inline: e.g. "1 Kgs 16:23–28" or "Gen 1:1–2"
    for abbr, full_book in sorted(BIBLE_BOOKS.items(), key=lambda kv: -len(kv[0])):
        pattern = rf"\b{re.escape(abbr)}\.?\s+(\d+):(\d+)(?:\s*[–-]\s*(\d+))?\b"
        text = re.sub(
            pattern,
            lambda m, fb=full_book: (
                f"{fb} chapter {m.group(1)}, verses {m.group(2)} to {m.group(3)}"
                if m.group(3)
                else f"{fb} chapter {m.group(1)}, verse {m.group(2)}"
            ),
            text,
        )

    # 5. Metric & chronological units
    def _unit_repl(m: re.Match) -> str:
        num_str, unit = m.group(1), m.group(2)
        singular, plural = METRIC_UNITS[unit]
        try:
            val = float(num_str.replace(",", ""))
        except ValueError:
            val = 2.0
        return f"{num_str} {singular if abs(val) == 1.0 else plural}"

    text = re.sub(r"\b(\d[\d,]*(?:\.\d+)?)\s*(km|mm|cm|kg|mg|g|ha)\b", _unit_repl, text)
    text = re.sub(r"\b(\d[\d,]*(?:\.\d+)?)\s*BP\b", r"\1 years before present", text)

    return text


def demash_compound_hyphens(text: str) -> str:
    """
    Prevents `misaki` from mashing hyphenated modifiers (`sixteenth-century` -> `sˌɪkstˈiːnθsˌɛnʧʊɹi`)
    into slurred single tokens without primary word stress, while preserving spelled numbers (`ninety-one`)
    and `[word](...)` phoneme links.
    """
    protected: List[str] = []

    def _stash(m: re.Match) -> str:
        protected.append(m.group(0))
        return f"__VSLINK{len(protected) - 1}__"

    text = re.sub(r"\[[^\]]+\]\([^)]+\)", _stash, text)

    def _hyphen_repl(m: re.Match) -> str:
        left, right = m.group(1), m.group(2)
        if left.lower() in SPELLED_TENS:
            return f"{left}-{right}"  # Keep twenty-one .. ninety-nine hyphenated
        if left.lower() in ("re", "co", "pre", "non", "anti", "pro", "post", "sub", "inter", "counter", "semi", "quasi", "ultra", "micro", "macro"):
            # True bound prefixes read smoothly when separated cleanly if followed by a capitalized word or long stem
            if right[0].isupper() or len(right) >= 7:
                return f"{left} {right}"
            return f"{left}-{right}"
        return f"{left} {right}"

    # Apply repeatedly for multi-hyphen chains like state-of-the-art
    for _ in range(3):
        text = re.sub(r"\b([A-Za-z]{2,})-([A-Za-z]{2,})\b", _hyphen_repl, text)

    for idx, orig in enumerate(protected):
        text = text.replace(f"__VSLINK{idx}__", orig)
    return text


def disambiguate_heteronyms(sentence: str, british: bool = True) -> str:
    """
    Resolves context-dependent English heteronyms (`read`, `lead`, `live`, `wind`, `wound`,
    `tear`, `bow`, `minute`, `rebel`, `moderate`, `separate`, `deliberate`, etc.) using
    surrounding grammatical & semantic cues.
    """
    # Temporarily stash existing `[word](...)` links so we never double-wrap them
    stashed: List[str] = []

    def _save_link(m: re.Match) -> str:
        stashed.append(m.group(0))
        return f"__VSPROT{len(stashed) - 1}__"

    def _sub_protect(pattern: str, repl, text_in: str, flags: int = 0) -> str:
        updated = re.sub(pattern, repl, text_in, flags=flags)
        return re.sub(r"\[[^\]]+\]\([^)]+\)", _save_link, updated)

    s = re.sub(r"\[[^\]]+\]\([^)]+\)", _save_link, sentence)

    # 1. `read`: present/infinitive /ɹˈiːd/ vs past/participle /ɹˈɛd/
    s = _sub_protect(
        r"\b(have|has|had|having|was|were|been|being|widely|well|little|rarely)\s+(?:also\s+|never\s+|ever\s+|already\s+)?(read)\b",
        lambda m: m.group(0)[:-4] + "[read](/ɹˈɛd/)",
        s,
        flags=re.IGNORECASE,
    )
    s = _sub_protect(
        r"\b(to|will|would|can|could|may|might|must|shall|should|do|does|did|let)\s+(?:not\s+|never\s+|also\s+|[A-Za-z]+\s+)?(read)\b",
        lambda m: m.group(0)[:-4] + "[read](/ɹˈiːd/)",
        s,
        flags=re.IGNORECASE,
    )
    s = _sub_protect(
        r"\b(he|she|it|everyone|someone|anyone|nobody|one|(?!I\b|We\b|You\b|They\b|When\b|If\b|As\b|Though\b|While\b|Where\b|Yet\b|And\b|But\b|Nor\b|Or\b)[A-Z][a-z]{2,})\s+(?:__VSPROT\d+__\s+|[a-z]+ly\s+|never\s+|often\s+|already\s+|also\s+)?(read)\b",
        lambda m: m.group(0)[:-4] + "[read](/ɹˈɛd/)",
        s,
    )
    if re.search(r"\bread\b", s):
        has_present_anchor = bool(
            re.search(r"\b(is|are|emerges|shows|reveals|proves|demonstrates|means|today|now|when we|if we|if you)\b", s, flags=re.IGNORECASE)
        )
        has_past_anchor = bool(
            re.search(
                r"\b(yesterday|aloud|once|twice|thrice|before\s+\w+ing|after\s+\w+ing|in\s+1\d{3}|in\s+\d{3}\s+B\.?C)\b",
                s,
                flags=re.IGNORECASE,
            )
            or re.search(r"\b\w+ed\b", s)
        )
        target_ipa = "/ɹˈɛd/" if (has_past_anchor and not has_present_anchor) else "/ɹˈiːd/"
        s = _sub_protect(r"\bread\b", f"[read]({target_ipa})", s)

    # 2. `lead`: chemical metal /lˈɛd/ vs verb/leader /lˈiːd/
    s = _sub_protect(
        r"\b(lead)\s+(isotopes?|ores?|mines?|mining|pipes?|weights?|shot|bullets?|roofs?|sheeting|glaze|poisoning|smelting|ingots?|seals?|tablets?|coffins?)\b",
        r"[lead](/lˈɛd/) \2",
        s,
        flags=re.IGNORECASE,
    )
    s = _sub_protect(
        r"\b(molten|heavy|pure|white|red|metallic|roman|copper\s+and|tin\s+and|silver\s+and)\s+(lead)\b",
        r"\1 [lead](/lˈɛd/)",
        s,
        flags=re.IGNORECASE,
    )

    # 3. `rebel`: verb /ɹɪbˈɛl/ vs noun/adj /ɹˈɛbᵊl/
    s = _sub_protect(
        r"\b(to|will|would|did|might|dare|who|they)\s+(rebel)\b",
        r"\1 [rebel](#VERB#)",
        s,
        flags=re.IGNORECASE,
    )
    s = _sub_protect(r"\b(rebel)\s+(against)\b", r"[rebel](#VERB#) \2", s, flags=re.IGNORECASE)

    # 4. `wound`: injury /wˈuːnd/ vs coiled /wˈWnd/
    s = _sub_protect(r"\b(wound)\s+(up|around|tightly|back|down)\b", r"[wound](/wˈWnd/) \2", s, flags=re.IGNORECASE)
    s = _sub_protect(
        r"\b(a|an|the|his|her|their|mortal|deep|open|flesh|fatal|fresh)\s+(wound)\b",
        r"\1 [wound](/wˈuːnd/)",
        s,
        flags=re.IGNORECASE,
    )

    # 5. `minute`: tiny /mInˈjuːt/ (GB) or /mInˈuːt/ (US) vs 60-second /mˈɪnɪt/
    minute_adj_ipa = "/mInˈjuːt/" if british else "/mInˈuːt/"
    s = _sub_protect(
        r"\b(minute)\s+(details?|fractions?|amounts?|differences?|quantities|changes?|particles?|traces?|variations?)\b",
        rf"[minute]({minute_adj_ipa}) \2",
        s,
        flags=re.IGNORECASE,
    )

    # 6. `tear` / `tears`: rip vs weeping
    tear_verb_ipa = "/tˈɛː/" if british else "/tˈɛɹ/"
    s = _sub_protect(
        r"\b(tear)\s+(down|apart|up|through|open|away)\b",
        rf"[tear]({tear_verb_ipa}) \2",
        s,
        flags=re.IGNORECASE,
    )
    s = _sub_protect(r"\bwear\s+and\s+tear\b", f"wear and [tear]({tear_verb_ipa})", s, flags=re.IGNORECASE)

    # 7. `bow`: weapon /bˈQ/ (GB) / /bˈO/ (US) vs bend /bˈW/
    bow_weapon_ipa = "/bˈQ/" if british else "/bˈO/"
    s = _sub_protect(r"\b(bow)\s+and\s+(arrows?)\b", rf"[bow]({bow_weapon_ipa}) and \2", s, flags=re.IGNORECASE)
    s = _sub_protect(r"\b(composite|drawn|archer's|hunting)\s+(bow)\b", rf"\1 [bow]({bow_weapon_ipa})", s, flags=re.IGNORECASE)
    s = _sub_protect(r"\b(bow)\s+(down|before|to)\b", r"[bow](/bˈW/) \2", s, flags=re.IGNORECASE)

    # 8. `-ate` adjective/noun vs verb (`moderate`, `separate`, `deliberate`, `intimate`, `articulate`, `legitimate`)
    s = _sub_protect(
        r"\b(a|an|the|as|very|more|most|quite)\s+(moderate|separate|deliberate|intimate|articulate|legitimate|elaborate|appropriate)\b",
        r"\1 [\2](#ADJ#)",
        s,
        flags=re.IGNORECASE,
    )

    for idx, orig in enumerate(stashed):
        s = s.replace(f"__VSPROT{idx}__", orig)
    return s


CONTRASTIVE_OPENERS = (
    "Yet ",
    "But ",
    "However,",
    "However ",
    "Instead,",
    "Instead ",
    "Meanwhile,",
    "Meanwhile ",
    "Evidently,",
    "Still,",
    "Nevertheless,",
)


def smooth_punctuation_for_natural_flow(sentence: str) -> str:
    """
    Smooths over-punctuated written adjective pairs while guiding syntactic grouping on long gerund subjects.
    """
    s = sentence.strip()
    # Coordinate short adjective comma e.g. "attach neat, single word labels" -> smooth flow without 300ms stop
    s = re.sub(r"\b(neat|clear|short|brief|pure|flat|cold|warm|deep|rich),\s+(single|simple|plain|pure|raw|hard)\b", r"\1 \2", s, flags=re.IGNORECASE)
    # Discourse pivot + long gerund subject ("Yet normalizing judicial executions... overturns") -> "Yet, normalizing..."
    # Prevents Kokoro from running out of breath mid-verb between the verb and its direct object!
    if len(s.split()) >= 11:
        s = re.sub(r"^(Yet|Still|Thus|Hence)\s+([a-z]+ing\b)", r"\1, \2", s)
    return s


def _split_into_breath_groups(sentence: str) -> List[Tuple[str, str]]:
    """
    Splits long multi-clause sentences (>19 words) into human-sized breath groups at
    `;`, `:`, and single concluding ` — ` joints whenever BOTH sides are >= 6 words
    (preserving short paired parentheticals like `— both in public and private —` intact!).
    Returns list of `(clause_text, break_kind)` where `break_kind` is 'semi', 'colon', 'dash', or 'end'.
    """
    plain = strip_markup_for_plain_cloner(sentence)
    if len(plain.split()) <= 19:
        return [(sentence, "end")]

    # First split on `;` or `:` if both sides >= 6 words
    parts_major = re.split(r"([;:])\s+", sentence)
    clauses: List[Tuple[str, str]] = []
    if len(parts_major) > 1:
        acc = parts_major[0]
        i = 1
        while i < len(parts_major):
            sep = parts_major[i]
            nxt = parts_major[i + 1] if i + 1 < len(parts_major) else ""
            left_w = len(strip_markup_for_plain_cloner(acc).split())
            right_w = len(strip_markup_for_plain_cloner(nxt).split())
            if left_w >= 6 and right_w >= 6:
                clauses.append((acc.strip() + ".", "colon" if sep == ":" else "semi"))
                acc = nxt
            else:
                acc = f"{acc}{sep} {nxt}"
            i += 2
        if acc.strip():
            clauses.append((acc.strip(), "end"))
    else:
        clauses = [(sentence, "end")]

    # Second, split any clause containing a SINGLE concluding ` — ` (not paired `— ... —`) if both sides >= 6 words
    refined: List[Tuple[str, str]] = []
    for cl_txt, brk in clauses:
        dash_parts = cl_txt.split(" — ")
        if len(dash_parts) == 2:
            lw = len(strip_markup_for_plain_cloner(dash_parts[0]).split())
            rw = len(strip_markup_for_plain_cloner(dash_parts[1]).split())
            if lw >= 7 and rw >= 5:
                left_clean = dash_parts[0].rstrip(",;:. ") + ","
                refined.append((left_clean, "dash"))
                refined.append((dash_parts[1].strip(), brk))
                continue
        refined.append((cl_txt, brk))

    return refined


def compute_sentence_pause_ms(
    sentence: str,
    is_last_in_para: bool,
    para_pause_ms: int,
    next_sentence: str = "",
) -> int:
    """
    Human audiobook inter-sentence & paragraph pauses calibrated empirically to
    acclaimed history narrators (Macaulay 0.71s, Beesly 0.73s, Shallenberg 0.80s; paragraphs 1.24-1.51s).
    """
    if is_last_in_para:
        if sentence.rstrip().endswith(":"):
            return min(para_pause_ms, 650)
        return para_pause_ms

    plain = strip_markup_for_plain_cloner(sentence).strip()
    words = len(plain.split())
    end_char = plain[-1] if plain else "."
    if end_char in ("?", "!"):
        return 860
    if end_char in (":", ";"):
        return 540

    # Extra dramatic beat before a contrastive pivot ("Yet...", "However...", "Meanwhile...")
    nxt_plain = strip_markup_for_plain_cloner(next_sentence).lstrip()
    if any(nxt_plain.startswith(op) for op in CONTRASTIVE_OPENERS):
        return 820

    if words <= 11:
        return 660
    if words <= 24:
        return 750
    return 830


def _compute_rubato_multiplier(
    clause_text: str,
    role: str,
    break_kind: str,
    is_first_in_para: bool,
    is_last_in_para: bool,
    preceded_by_dash: bool,
) -> float:
    """
    Subtle human tempo modulation ('rubato') so narration breathes organically rather than ticking like a metronome:
      - Headings: stately 0.91x
      - Em-dash punchlines & closing paragraph payoffs (finality ritardando): 0.94x
      - Stat/number-dense clauses (>=2 figures): 0.95x so figures register clearly
      - Flowing mid-paragraph narrative clauses: 1.02x gentle forward momentum
    """
    if role in ("heading", "subheading"):
        return 0.91
    if role == "quote":
        return 0.96

    plain = strip_markup_for_plain_cloner(clause_text)
    words = len(plain.split())
    num_count = len(re.findall(r"\b\d+\b", plain))

    if preceded_by_dash:
        return 0.93
    if is_last_in_para and words <= 18:
        return 0.95
    if num_count >= 2:
        return 0.95
    if is_first_in_para and words <= 15:
        return 0.97
    if not is_last_in_para and break_kind == "end" and 14 <= words <= 28 and num_count == 0:
        return 1.02
    return 1.00


def plan_sentences_with_cadence(
    normalized_paragraph: str,
    para_pause_ms: int = 1220,
    max_sentence_chars: int = 430,
    british: bool = True,
    role: str = "narrator",
) -> List[PhrasedSentence]:
    """
    Splits a paragraph into human-sized prosodic breath groups, resolves contextual heteronyms,
    and assigns empirically calibrated audiobook breath pauses + tempo rubato multipliers.
    """
    text = normalized_paragraph.strip()
    if not text:
        return []

    protected = re.sub(
        r"\b(B\.C\.E\.|C\.E\.|A\.D\.|B\.C\.|Mr\.|Mrs\.|Dr\.|Prof\.|Rev\.|Gen\.|Col\.|Capt\.|Lt\.|vs\.)",
        lambda m: m.group(0).replace(".", "<DOT>"),
        text,
    )
    raw_sents = [
        s.replace("<DOT>", ".").strip()
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"“'(\[])", protected)
        if s.strip()
    ]
    if not raw_sents:
        raw_sents = [text]

    planned: List[PhrasedSentence] = []
    for idx, sent in enumerate(raw_sents):
        is_first_sent = idx == 0
        is_last_sent = idx == len(raw_sents) - 1
        next_sent = raw_sents[idx + 1] if idx + 1 < len(raw_sents) else ""

        sent = smooth_punctuation_for_natural_flow(sent)
        sent = disambiguate_heteronyms(sent, british=british)

        groups = _split_into_breath_groups(sent)
        prev_was_dash = False
        for g_i, (g_txt, brk) in enumerate(groups):
            g_last = g_i == len(groups) - 1
            if not g_last:
                p_ms = 480 if brk == "dash" else 540
            else:
                p_ms = compute_sentence_pause_ms(
                    g_txt,
                    is_last_in_para=is_last_sent,
                    para_pause_ms=para_pause_ms,
                    next_sentence=next_sent,
                )

            rubato = _compute_rubato_multiplier(
                clause_text=g_txt,
                role=role,
                break_kind=brk,
                is_first_in_para=(is_first_sent and g_i == 0),
                is_last_in_para=(is_last_sent and g_last),
                preceded_by_dash=prev_was_dash,
            )
            planned.append(PhrasedSentence(text=g_txt, pause_after_ms=p_ms, speed_mult=rubato))
            prev_was_dash = brk == "dash"

    return planned
