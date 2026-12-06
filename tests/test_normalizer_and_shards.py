from pathlib import Path

from voice_studio.cloud_farm import compute_balanced_shards
from voice_studio.engines.kokoro_engine import WordTiming, merge_punctuation_timings, resolve_voice_spec
from voice_studio.normalizer import normalize_spoken_text, parse_document, split_into_chunks


def test_normalize_monarchs_currencies_and_stats():
    raw = "Elizabeth I executed 33.5× Henry VIII's rate (p < 10^{-300}), spending £1,900k (+1.84σ) in c. 1599 CE."
    norm = normalize_spoken_text(raw, clean_academic=True)
    assert "Elizabeth the First" in norm
    assert "Henry the Eighth's" in norm
    assert "33.5 times" in norm
    assert "1,900 thousand pounds" in norm
    assert "plus 1.84 standard deviations" in norm
    assert "circa 1599 C.E." in norm


def test_parse_multi_voice_markdown(tmp_path: Path):
    md = tmp_path / "sample.md"
    md.write_text(
        "# Book Title\n\n"
        "## Chapter I: Rising\n\n"
        "Main narrative paragraph.\n\n"
        "> \"We pray that all bondmen may be made free.\"\n\n"
        "@voice(dramatic-bard): Custom voiced line!\n",
        encoding="utf-8",
    )
    plan = parse_document([md])
    assert len(plan.chapters) == 1
    roles = [s.role for s in plan.chapters[0].segments]
    assert "quote" in roles
    assert "custom" in roles
    custom_seg = [s for s in plan.chapters[0].segments if s.role == "custom"][0]
    assert custom_seg.voice_override == "dramatic-bard"


def test_balanced_shards_and_voice_resolution(tmp_path: Path):
    md = tmp_path / "long.md"
    paras = "\n\n".join(f"## Section {i}\n\nParagraph number {i} with spoken content." for i in range(1, 12))
    md.write_text(paras, encoding="utf-8")
    plan = parse_document([md])
    shards = compute_balanced_shards(plan, max_shards=4)
    assert len(shards) == 4
    total_assigned = sum(s["count"] for s in shards)
    total_expected = sum(len(ch.segments) for ch in plan.chapters)
    assert total_assigned == total_expected

    eng, formula, lang, speed = resolve_voice_spec("oxford-narrator")
    assert eng == "kokoro"
    assert "bm_george" in formula
    assert lang == "b"
    assert speed == 0.95


def test_merge_punctuation_timings():
    raw = [
        WordTiming("fifty", 0.1, 0.35),
        WordTiming("-", 0.35, 0.36),
        WordTiming("five", 0.36, 0.62),
        WordTiming(",", 0.62, 0.68),
        WordTiming("now", 0.75, 1.05),
    ]
    merged = merge_punctuation_timings(raw)
    assert [m.text for m in merged] == ["fifty-five,", "now"]
    assert merged[0].startSec == 0.1
    assert merged[0].endSec == 0.68


def test_chunk_splitting_respects_max_chars():
    long_txt = " ".join(["This is a fairly detailed historical sentence about Tudor administration."] * 10)
    chunks = split_into_chunks(long_txt, max_chars=240)
    assert len(chunks) >= 3
    assert all(len(c) <= 240 for c in chunks)
