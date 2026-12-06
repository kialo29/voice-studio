from pathlib import Path

from kokoro import KPipeline

from voice_studio.cloud_farm import compute_balanced_shards
from voice_studio.engines.kokoro_engine import WordTiming, merge_punctuation_timings, resolve_voice_spec
from voice_studio.linguistics import patch_misaki_lexicon, strip_markup_for_plain_cloner
from voice_studio.mastering import tame_internal_pauses, trim_utterance_edges
from voice_studio.normalizer import load_lexicon, normalize_spoken_text, parse_document, split_into_chunks


def test_normalize_monarchs_currencies_decades_units_and_bible():
    raw = (
        "In the 1530s and 1536–37, Elizabeth I marched 131 km past St Mary, "
        "spending £1,900k (+1.84σ) on ¹⁴C tests (p < 10^{-300}) citing 1 Kgs 16:23–28."
    )
    norm = normalize_spoken_text(raw, clean_academic=True)
    assert "fifteen thirties" in norm
    assert "1536 to 1537" in norm
    assert "Elizabeth the First" in norm
    assert "131 kilometers" in norm
    assert "Saint Mary" in norm
    assert "1.9 million pounds" in norm
    assert "carbon-14" in norm
    assert "First Kings chapter 16, verses 23 to 28" in norm


def test_heteronyms_emphasis_and_hyphen_demashing():
    lex = load_lexicon()
    p = KPipeline(lang_code="b", repo_id="hexgrad/Kokoro-82M", model=False)
    patch_misaki_lexicon(p.g2p)

    # 1. Present 'read' vs past 'read'
    s_pres = normalize_spoken_text(
        "Yet when we *actually* read these sixteenth-century rebel articles, a sharper reality emerges.",
        lexicon=lex,
    )
    _, tks_pres = p.g2p(s_pres)
    ps_pres = KPipeline.tokens_to_ps(tks_pres)
    assert "ɹˈiːd" in ps_pres, f"Expected present /ɹˈiːd/, got: {ps_pres}"
    assert "sˌɪkstˈiːnθ sˈɛnʧʊɹi" in ps_pres  # De-mashed hyphen!

    s_past = normalize_spoken_text("Yesterday they read the proclamation aloud.", lexicon=lex)
    _, tks_past = p.g2p(s_past)
    ps_past = KPipeline.tokens_to_ps(tks_past)
    assert "ɹˈɛd" in ps_past, f"Expected past /ɹˈɛd/, got: {ps_past}"

    s_prop = normalize_spoken_text("By candlelight, Margaret read the parchment twice.", lexicon=lex)
    _, tks_prop = p.g2p(s_prop)
    assert "ɹˈɛd" in KPipeline.tokens_to_ps(tks_prop)

    s_ques = normalize_spoken_text("Did Margaret read the letter?", lexicon=lex)
    _, tks_ques = p.g2p(s_ques)
    assert "ɹˈiːd" in KPipeline.tokens_to_ps(tks_ques)

    # 2. Metal 'lead' (/lˈɛd/) vs verb 'lead' (/lˈiːd/) + Mousehold (/mˈWshQld/)
    s_lead = normalize_spoken_text(
        "Heavy lead shot on Mousehold Heath can lead an army.",
        lexicon=lex,
    )
    _, tks_lead = p.g2p(s_lead)
    ps_lead = KPipeline.tokens_to_ps(tks_lead)
    assert "lˈɛd" in ps_lead and "lˈiːd" in ps_lead, f"Expected both LED and LEED, got: {ps_lead}"
    assert "mˈWshQld" in ps_lead, f"Expected Mousehold IPA, got: {ps_lead}"

    # 3. Plain cloner stripper removes all `[word](...)` tags cleanly
    plain = strip_markup_for_plain_cloner(s_lead)
    assert "[" not in plain and "]" not in plain and "Mousehold" in plain


def test_parse_multi_voice_markdown_and_sentence_cadence(tmp_path: Path):
    md = tmp_path / "sample.md"
    md.write_text(
        "# Book Title\n\n"
        "## Chapter I: Rising\n\n"
        "Short sentence. Did *anyone* expect a second rising? Here is what they wrote:\n\n"
        "> \"We pray that all bondmen may be made free.\"\n\n"
        "@voice(dramatic-bard): Custom voiced line!\n",
        encoding="utf-8",
    )
    plan = parse_document([md])
    assert len(plan.chapters) == 1
    narr_seg = [s for s in plan.chapters[0].segments if s.role == "narrator"][0]
    assert len(narr_seg.chunks) == 3
    assert narr_seg.chunk_pauses_ms[1] == 860  # Human audiobook question pause!
    assert narr_seg.chunk_pauses_ms[2] == 650  # Expectant colon pause before quote!
    assert len(narr_seg.chunk_speeds_mult) == 3


def test_dsp_edge_trim_and_phantom_pause_remover():
    import numpy as np
    from voice_studio.mastering import remove_unpunctuated_phantom_pauses

    sr = 24000
    tone = 0.2 * np.sin(2 * np.pi * 220 * np.linspace(0, 0.4, int(sr * 0.4), dtype=np.float32))
    gap_350ms = np.zeros(int(sr * 0.35), dtype=np.float32)
    padded = np.concatenate([gap_350ms, tone, gap_350ms, tone, gap_350ms])

    trimmed, lead_sec = trim_utterance_edges(padded, sample_rate=sr)
    assert 0.31 <= lead_sec <= 0.37
    # Unpunctuated boundary right around first tone end (~0.40s + 0.35s gap = 0.75s)
    cleaned = remove_unpunctuated_phantom_pauses(trimmed, [(0.02, 0.76)], sample_rate=sr)
    assert len(cleaned) < len(trimmed) - int(sr * 0.24)


def test_balanced_shards_and_punctuation_merging(tmp_path: Path):
    md = tmp_path / "long.md"
    md.write_text("\n\n".join(f"## Section {i}\n\nParagraph {i}." for i in range(1, 10)), encoding="utf-8")
    plan = parse_document([md])
    shards = compute_balanced_shards(plan, max_shards=4)
    assert sum(s["count"] for s in shards) == sum(len(ch.segments) for ch in plan.chapters)

    eng, formula, lang, speed = resolve_voice_spec("oxford-narrator")
    assert eng == "kokoro" and lang == "b" and speed == 0.93

    merged = merge_punctuation_timings(
        [WordTiming("fifty", 0.1, 0.35), WordTiming("-", 0.35, 0.36), WordTiming("five", 0.36, 0.62)]
    )
    assert [m.text for m in merged] == ["fifty-five"]


def test_chunk_splitting_never_breaks_normal_sentences_at_commas():
    txt = "Popular textbooks routinely attach neat, single-word labels, even when primary texts disagree."
    chunks = split_into_chunks(txt, max_chars=400)
    assert len(chunks) == 1


def test_scholarly_ancient_greek_anatolian_and_lexicon():
    from voice_studio.drive_inbox import parse_voice_tag_from_name

    lex = load_lexicon()
    raw = (
        "At Wymondham and Rievaulx, Šuppiluliuma marched past Carchemish; "
        "in Non-P texts YHWH (Yahweh) meets Utnapishtim while Josephus cites κύριος "
        "(Fisher p = 0.002; Mann-Whitney p < 10^{-5}) with p < 10⁻²⁹."
    )
    norm = normalize_spoken_text(raw, lexicon=lex, clean_academic=True)
    assert "wˈɪndəm" in norm
    assert "ɹˈiːvQ" in norm
    assert "ʃˌuːpɪluːljˈuːmə" in norm
    assert "kˈɑːkɪmɪʃ" in norm
    assert "Non Priestly" in norm
    assert "Yahweh" not in norm or norm.lower().count("yahweh") <= 1
    assert "kyrios" in norm
    assert "Fisher" not in norm
    assert "10 to the minus 29" in norm

    title, voice = parse_voice_tag_from_name("My Market Notes [buffett].md")
    assert title == "My Market Notes"
    assert voice == "buffett-deep-v2"

    eng_f5, target_f5, _, _ = resolve_voice_spec("f5:buffett-narrator")
    assert eng_f5 == "f5" and target_f5 == "buffett-narrator"

