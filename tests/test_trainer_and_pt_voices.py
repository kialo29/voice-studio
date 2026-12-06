import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from voice_studio.engines.kokoro_engine import (
    TRAINED_VOICES_DIR,
    parse_weighted_voice_entry,
    resolve_kokoro_token,
    resolve_voice_spec,
)
from voice_studio.trainer.dataset_curator import (
    assess_clip_quality,
    curate_local_audio_dir,
    resolve_hifi_speaker,
)
from voice_studio.trainer.kokoro_fitter import extract_voice_profile


def _synth_harmonic_voice(f0_hz: float, dur_sec: float = 4.5, sr: int = 24000, noise_amp: float = 0.0005) -> np.ndarray:
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, dur_sec, int(sr * dur_sec), endpoint=False, dtype=np.float32)
    # Harmonic glottal-like series + 4 Hz syllabic envelope + quiet leading/trailing room floor
    harmonics = (
        0.55 * np.sin(2 * np.pi * f0_hz * t)
        + 0.28 * np.sin(2 * np.pi * (2 * f0_hz) * t)
        + 0.14 * np.sin(2 * np.pi * (3 * f0_hz) * t)
        + 0.07 * np.sin(2 * np.pi * (4 * f0_hz) * t)
    )
    syl_env = 0.65 + 0.35 * np.sin(2 * np.pi * 4.0 * t)
    speech = (0.35 * harmonics * syl_env).astype(np.float32)
    # Make first and last 0.35s quiet studio breath floor so SNR estimator sees speech vs room floor
    pad = int(sr * 0.35)
    speech[:pad] = 0.0
    speech[-pad:] = 0.0
    noise = rng.normal(0.0, noise_amp, size=speech.shape).astype(np.float32)
    return speech + noise


def test_quality_filter_accepts_clean_and_rejects_noisy_or_clipped():
    sr = 24000
    txt = "In the quiet warmth of an autumn evening, the chronicler read the charter aloud."
    clean = _synth_harmonic_voice(125.0, dur_sec=4.8, sr=sr, noise_amp=0.0004)
    rep_ok = assess_clip_quality(clean, sr, transcript=txt)
    assert rep_ok.passed, f"Expected clean studio take to pass, got: {rep_ok}"
    assert rep_ok.snr_db >= 25.0

    # Noisy recording should be rejected
    noisy = _synth_harmonic_voice(125.0, dur_sec=4.8, sr=sr, noise_amp=0.09)
    rep_noisy = assess_clip_quality(noisy, sr, transcript=txt)
    assert not rep_noisy.passed and "low_snr" in rep_noisy.reason

    # Clipped recording should be rejected
    clipped = np.clip(clean * 4.0, -1.0, 1.0)
    rep_clip = assess_clip_quality(clipped, sr, transcript=txt)
    assert not rep_clip.passed and "clipping" in rep_clip.reason


def test_local_directory_curator_with_metadata_csv(tmp_path: Path):
    sr = 44100
    wav1 = tmp_path / "take01.wav"
    wav2 = tmp_path / "take02_short.wav"
    sf.write(str(wav1), _synth_harmonic_voice(132.0, dur_sec=4.6, sr=sr), sr)
    sf.write(str(wav2), _synth_harmonic_voice(132.0, dur_sec=1.0, sr=sr), sr)
    (tmp_path / "metadata.csv").write_text(
        "take01.wav|The northern earls gathered beside the river before marching south toward York.\n"
        "take02_short.wav|Too short.\n",
        encoding="utf-8",
    )

    curated = curate_local_audio_dir(tmp_path, speaker_name="test_reader", lang="b", target_sr=24000)
    assert len(curated) == 1
    assert curated[0].sample_rate == 24000
    assert Path(curated[0].wav_path).exists()


def test_voice_profile_pitch_accuracy_and_gain_invariance():
    sr = 24000
    baritone = _synth_harmonic_voice(115.0, dur_sec=4.0, sr=sr)
    soprano = _synth_harmonic_voice(225.0, dur_sec=4.0, sr=sr)

    p_low = extract_voice_profile(baritone, sr=sr, phoneme_count=65)
    p_low_quiet = extract_voice_profile(baritone * 0.15, sr=sr, phoneme_count=65)
    p_high = extract_voice_profile(soprano, sr=sr, phoneme_count=65)

    assert 108.0 <= p_low.f0_median_hz <= 122.0
    assert 215.0 <= p_high.f0_median_hz <= 235.0
    # Gain invariance check
    assert np.allclose(p_low.timbre_vec, p_low_quiet.timbre_vec, atol=1e-2)


def test_trained_pt_voice_spec_and_blend_parsing(tmp_path: Path):
    tok1, w1 = parse_weighted_voice_entry("trained:custom_pack:0.75")
    assert tok1 == "trained:custom_pack" and abs(w1 - 0.75) < 1e-6

    tok2, w2 = parse_weighted_voice_entry("trained:custom_pack")
    assert tok2 == "trained:custom_pack" and abs(w2 - 1.0) < 1e-6

    # Verify temporary .pt + .meta.json resolution
    dummy_pt = tmp_path / "bm_unit_test.pt"
    dummy_meta = tmp_path / "bm_unit_test.meta.json"
    torch.save(torch.zeros((510, 1, 256), dtype=torch.float32), str(dummy_pt))
    dummy_meta.write_text(json.dumps({"lang": "b", "calibrated_speed": 0.91}), encoding="utf-8")

    resolved_path, lang_hint, spd_hint = resolve_kokoro_token(str(dummy_pt))
    assert resolved_path == str(dummy_pt.resolve())
    assert lang_hint == "b" and abs((spd_hint or 0.0) - 0.91) < 1e-6

    eng, formula, lang, spd = resolve_voice_spec(str(dummy_pt))
    assert eng == "kokoro" and lang == "b" and abs(spd - 0.91) < 1e-6

    k, meta = resolve_hifi_speaker("6097")
    assert k == "phil_benson_uk" and meta["lang"] == "b"
    _ = TRAINED_VOICES_DIR
