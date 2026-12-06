# Voice Studio (`voice-studio`)

Zero-subscription AI Voice & Audiobook Studio built on open-weight neural speech synthesis:

- **Browser Web App v2 (`https://kialo29.github.io/voice-studio/`):** 100% client-side WebGPU (`fp32`) / WASM (`q8`) audiobook studio featuring **9 studio-trained `.bin` voicepacks**, **Interactive Multi-Chapter Queue** (Chapter 1 plays immediately while Chapters 2..N synthesize in the background), **Crash/Sleep-Safe `IndexedDB` Chapter Persistence & Resume**, **Auto-Dialogue Voice Switching (`"..."` & `> quotes`)**, **All Chapters `.zip` / Merged `.mp3` Export**, and a built-in **Mastered Audiobook Library & Apple Podcasts RSS Feed (`podcast.xml`)**.
- **Google Drive "Drop-and-Go" Audiobook Inbox (`voice-studio watch-inbox`):** Drop any Google Doc, `.epub`, `.pdf`, `.md`, or `.txt` (with optional `[cori]`, `[buffett]`, `[john]`, `[ancient]` voice tags) into `1. Inbox — Drop Text or Books Here` on Google Drive and receive mastered `.m4b` + `.mp3` audiobooks automatically in `2. Completed Audiobooks`.
- **Workhorse Narrator & Vector Voice Mixer (`Kokoro-82M`, Apache 2.0):** 82M parameters, fast pure-CPU inference, warm narrative style-vector floor (`>=75`), weighted voice blending (`bm_george:0.65+bm_fable:0.35`), and millisecond-accurate word timestamps.
- **Human Prosody, Scholarly Normalizer & Heteronym Director (`voice_studio/linguistics.py` + `normalizer.py`):**
  - **Context-Aware Heteronym Resolution:** Distinguishes present *read* (`/ɹˈiːd/`) vs. past *read* (`/ɹˈɛd/`), metallic *lead* (`/lˈɛd/`) vs. verb *lead* (`/lˈiːd/`), *bow*, *tear*, *minute*, *wound*, *rebel*, and *-ate* adjectives (*moderate*, *separate*, *deliberate*).
  - **Scholarly & Ancient Text Normalization:** Expands monarchs (`Elizabeth I`), decades (`1530s`), year spans (`1536–37`), scaled currencies (`£1,900k` → *1.9 million pounds*), radiocarbon & stable isotopes (`¹⁴C`, `δ¹³C`, `δ¹⁸O`), inline Koine Greek (`κύριος` → *kyrios*), Anatolian diacritics (`Šuppiluliuma`), Biblical citations (`1 Kgs 16:23`), and 45+ deterministic IPA proper nouns in [`presets/lexicon.json`](presets/lexicon.json).
  - **Human-Calibrated Cadence & Room-Tone Mastering:** Stitches calibrated human audiobook pauses (`660–860ms` sentence, `1,220–1,300ms` paragraph/quote) over `-66 dBFS` warm studio room tone and masters to **ACX/Audible `-18 LUFS`**.
- **3-Tier Zero-Shot Voice Cloning (`F5-TTS` + `Chatterbox-500M-HD` + `Chatterbox-110M-Nano`):**
  - `f5:<name>` (`--f5`): **335M `F5-TTS` Flow-Matching DiT** — preserves authentic regional accents (Irish, Scottish, UK regional, AU, US) & cadence from an 8s clip + reference transcript.
  - `clone_hd:<name>` (`--hd`): **500M `ChatterboxTTS` Studio HD** — rich broadcast articulation (`cfg_weight=0.65`).
  - `clone:<name>`: **110M `Chatterbox-Nano`** — rapid lightweight CPU drafts.
- **Dual Studio Voice Training Suite (`voice_studio/trainer/` + Colab A100/L4 GPU Bridge):**
  - **CPU `Kokoro-82M` `.pt` Manifold Trainer (`voice-studio train-kokoro`):** Fits genuine `(510, 1, 256)` `.pt` & browser `.bin` voicepacks against studio human recordings using decoupled **Timbre (`[:128]`)** and **Prosody (`[128:]`)** SVD manifolds.
  - **Google Colab GPU Trainer + Overnight `_gpu_bridge` ([`notebooks/Voice_Studio_Colab_GPU_Trainer.ipynb`](notebooks/Voice_Studio_Colab_GPU_Trainer.ipynb)):** Fine-tunes **`unsloth/orpheus-3b-0.1-ft` (16-bit LoRA `r=64` + `SNAC 24kHz`)** on long unlabeled Drive MP3s (`faster-whisper` auto-slicer) or `HiFi-TTS` and polls `_gpu_bridge/inbox` on Google Drive for autonomous GPU jobs.
- **Unlimited \$0 16-Runner Cloud Farm:** Shards multi-hour books across 16 parallel GitHub Actions CPU runners (`voice-studio cloud-render --shards 16`) so full books finish in ~3 minutes for \$0.

---

## Live Browser Studio & Podcast Feed

- **Voice Studio v2 Web App:** **[https://kialo29.github.io/voice-studio/](https://kialo29.github.io/voice-studio/)**
- **Apple Podcasts / Pocket Casts RSS Feed:** **`https://kialo29.github.io/voice-studio/podcast.xml`**

---

## Quick CLI Recipes

### 1. List All Studio-Trained `.pt` Voices, Blended Presets & Clones
```bash
.venv/bin/voice-studio voices
```

| Studio `.pt` / `.bin` Pack | Speed | Character |
| :--- | :---: | :--- |
| `hifi-british-phil` | `0.91x` | Fitted to Phil Benson (44.1 kHz HiFi-TTS) · Warm British RP narrator |
| `buffett-deep-v2` | *auto* | Deep 8-segment fit across 35-min Warren Buffett documentary vocals |
| `hifi-american-john` | `0.95x` | Fitted to John Van Stan (44.1 kHz HiFi-TTS) · Grounded US non-fiction |
| `hifi-storyteller-cori` | `0.92x` | Fitted to Cori Samuel (44.1 kHz HiFi-TTS) · Expressive warm female storyteller |
| `ancient-chronicler` | `0.89x` | Decoupled resonant baritone for Bronze Age letters & Biblical inscriptions |
| `tudor-court-herald` | `0.91x` | Decoupled British voice for sixteenth-century proclamations & rebel petitions |
| `velvet-nocturne` | `0.90x` | Soft, intimate late-night literary & fiction storyteller |
| `transatlantic-anchor` | `0.96x` | Crisp mid-Atlantic documentary & economics essayist |

### 2. Zero-Shot Voice Cloning (3 Tiers: Fast, Studio HD, or Accent-Exact Flow-Matching)
```bash
# Register a clean 5-12s voice sample (+ optional transcript for F5-TTS accent cloning):
.venv/bin/voice-studio clone register my-host sample.wav \
  --ref-text "Exact sentence spoken in sample.wav."

# Tier 1 — Accent-Preserving Flow-Matching (F5-TTS 335M DiT):
.venv/bin/voice-studio clone speak my-host --f5 -t "Exact regional accent & dry cadence preserved." -o output/f5.mp3

# Tier 2 — Studio HD 500M Chatterbox:
.venv/bin/voice-studio clone speak my-host --hd -t "Broadcast studio vocal warmth." -o output/hd.mp3

# Tier 3 — Fast 110M Chatterbox-Nano:
.venv/bin/voice-studio clone speak my-host -t "Quick CPU voice draft." -o output/fast.mp3
```

### 3. Google Drive "Drop-and-Go" Audiobook Inbox
```bash
.venv/bin/voice-studio watch-inbox
```

### 4. Render Full Multi-Voice `.m4b` Audiobooks on the \$0 16-Runner Cloud Farm
```bash
.venv/bin/voice-studio cloud-render ch01.md ch02.md ch03.md \
  --title "The Tudor Crucible" \
  --voice hifi-british-phil \
  --quote-voice tudor-court-herald \
  --shards 16 \
  --gdrive
```

### 5. Sync `yt-studio` Video Voiceovers + Exact Word Timestamps (\$0)
```bash
.venv/bin/voice-studio yt-sync /path/to/yt-studio/projects/economics/episode/project.json \
  --voice transatlantic-anchor
```
