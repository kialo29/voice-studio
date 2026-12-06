# Voice Studio (`voice-studio`)

Zero-subscription AI Voice & Audiobook Studio built on open-weight neural speech synthesis:

- **Workhorse Narrator & Vector Voice Mixer (`Kokoro-82M`, Apache 2.0):** 82M parameters, fast pure-CPU inference, warm narrative style-vector floor (`>=75`) so short sentences & headings never sound clipped, weighted voice blending (`bm_george:0.65+bm_fable:0.35`), and millisecond-accurate word timestamps.
- **Human Prosody, Emphasis & Heteronym Director (`voice_studio/linguistics.py`):**
  - **Context-Aware Heteronym Resolution:** Distinguishes present *read* (`/ɹˈiːd/`) vs. past *read* (`/ɹˈɛd/`), metallic *lead* (`/lˈɛd/`) vs. verb *lead* (`/lˈiːd/`), *bow* (weapon `/bˈQ/` vs. bend `/bˈW/`), *tear* (rip vs. weep), *minute* (tiny vs. 60s), *wound*, *rebel*, and *-ate* adjectives (*moderate*, *separate*, *deliberate*).
  - **Authorial Emphasis Preservation:** Converts Markdown/EPUB italics (`*word*` → `[word](+1)`, `***word***` → `[word](+2)`) into native pitch & duration emphasis instead of flattening stress.
  - **Natural Human Reading:** De-mashes compound hyphens (`sixteenth-century` → crisp two-word stress), expands decades (`1530s` → *fifteen thirties*), `1536–37` → *1536 to 1537*, `£1,900k` → *1.9 million pounds*, `¹⁴C` → *carbon-14*, `St Mary` → *Saint Mary*, metric units (`km`, `mm`, `g`), Biblical verse refs (`1 Kgs 16:23`), and exact IPA overrides in [`presets/lexicon.json`](presets/lexicon.json).
  - **Human-Calibrated Cadence & Room-Tone Mastering:** Synthesizes prosodically intact breath groups, excises unpunctuated neural phantom pauses, trims arbitrary model edge silence, applies sentence-level tempo rubato, and stitches empirically calibrated human audiobook pauses (`660–860ms` sentence, `1,220–1,300ms` paragraph/quote) over `-66 dBFS` warm studio room tone.
- **Dual Studio Voice Training Suite (`voice_studio/trainer/` + Colab GPU):**
  - **CPU `Kokoro-82M` `.pt` Manifold Trainer (`voice-studio train-kokoro`):** Fits genuine `(510, 1, 256)` `.pt` voice tensors directly on CPU against 44.1 kHz studio human narrators (`MikhailT/hifi-tts` or your own WAV+transcripts) using decoupled **Acoustic Timbre (`[:128]`)** and **Prosody/Cadence (`[128:]`)** SVD manifolds — keeping fast CPU & 16-runner cloud rendering!
  - **1-Click Google Colab GPU Neural Trainer ([`notebooks/Voice_Studio_Colab_GPU_Trainer.ipynb`](notebooks/Voice_Studio_Colab_GPU_Trainer.ipynb)):** Streams & quality-filters hours of real studio narrators to fine-tune **`unsloth/orpheus-3b-0.1-ft` (16-bit LoRA `r=64` + `SNAC 24kHz`)** on T4/L4/A100 GPUs, saving checkpoints and mastered `.m4b` audiobooks straight to Google Drive.
- **Zero-Shot CPU Voice Cloning (`Chatterbox-Nano`, 110M, MIT):** Clone any voice from a clean 5–12 second audio clip directly on CPU (`voice-studio clone register <name> sample.wav`).
- **Broadcast Mastering & Chaptered `.m4b` Packaging:** Applies studio high-pass, warmth/presence EQ, and **Audible/ACX `-18 LUFS` loudness normalization**, auto-generates 1400×1400 publisher cover art, embeds clickable chapter markers (`stik=2` Audiobook tag), and syncs directly to **Google Drive** (`--gdrive`).
- **Drop-In `yt-studio` Synced Word Timestamps:** Replaces paid per-character TTS APIs with mastered per-scene MP3s + exact `wordTimings` JSON (`voice-studio yt-sync <project.json>`).
- **Unlimited \$0 16-Runner Cloud Farm:** Shards multi-hour books across 16 parallel GitHub Actions CPU runners (`.github/workflows/render-audiobook.yml`) so full books finish in minutes for \$0.

---

## Quick Setup

```bash
bash scripts/setup.sh
```

This provisions:
- `.venv` — Core Kokoro-82M + Point-and-Click Web Studio + Studio `.pt` Voice Trainer + multi-format audiobook compiler + `.venv/bin/voice-studio` CLI
- `.venv-cloner` — Isolated zero-shot voice cloner (`Chatterbox-Nano` + 500M `ChatterboxTTS` HD)

### Open the Zero-Setup Browser Web App (No Coding or Install Required)
- **Live Web App:** **[https://kialo29.github.io/voice-studio/](https://kialo29.github.io/voice-studio/)** — runs `Kokoro-82M` + all 4 studio-trained `.bin` voicepacks directly in your browser on WebGPU/WASM (100% private, \$0, works anywhere).
- Or launch the local Python studio server: `.venv/bin/voice-studio ui --port 8765`

---

## Core CLI Recipes

### 1. List Voices, Trained `.pt` Packs & Blended Presets
```bash
.venv/bin/voice-studio voices
```

| Preset | Formula / `.pt` Pack | Speed | Character |
| :--- | :--- | :---: | :--- |
| `oxford-narrator` | `bm_george:0.65+bm_fable:0.35` | `0.93x` | Rich British history & documentary narrator (~148 WPM) |
| `archival-chronicler` | `bm_lewis:0.60+am_onyx:0.40` | `0.90x` | Deep gravitas voice for primary-source blockquotes |
| `warm-storyteller` | `af_heart:0.70+af_bella:0.30` | `0.92x` | Warm American fiction & narrative non-fiction |
| `atlantic-essayist` | `am_michael:0.55+bm_daniel:0.45` | `1.00x` | Crisp mid-Atlantic explainer (`yt-studio` voiceover) |
| `bbc-presenter` | `bf_emma:0.70+bf_isabella:0.30` | `0.94x` | Articulate British presenter |
| `calm-scholar` | `bm_daniel:0.60+bm_george:0.40` | `0.92x` | Analytical academic & revision narrator |
| `dramatic-bard` | `bm_fable:0.75+am_fenrir:0.25` | `0.91x` | Theatrical epic & dialogue voice |
| `hifi-british-phil` | `voices/trained/hifi-british-phil.pt` | *auto* | Studio `.pt` voicepack fitted to Phil Benson (44.1 kHz HiFi-TTS) |
| `hifi-american-john` | `voices/trained/hifi-american-john.pt` | *auto* | Studio `.pt` voicepack fitted to John Van Stan (44.1 kHz HiFi-TTS) |
| `hifi-storyteller-cori` | `voices/trained/hifi-storyteller-cori.pt` | *auto* | Studio `.pt` voicepack fitted to Cori Samuel (44.1 kHz HiFi-TTS) |

You can also pass **any custom blend formula** (including trained `.pt` packs!):
```bash
.venv/bin/voice-studio speak -v "trained:hifi-british-phil:0.75+bm_fable:0.25" -t "Custom studio manifold blend." -o output/blend.mp3
```

### 2. Audition Multiple Voices Side-by-Side
```bash
.venv/bin/voice-studio audition --voices "hifi-british-phil,hifi-american-john,hifi-storyteller-cori,oxford-narrator"
```

### 3. Build a Multi-Voice Chaptered `.m4b` Audiobook (+ Google Drive Sync)
```bash
# Single EPUB, PDF, or multi-chapter Markdown files:
.venv/bin/voice-studio audiobook ch01.md ch02.md ch03.md \
  --title "The Tudor Crucible" \
  --author "Research Monograph" \
  --voice hifi-british-phil \
  --quote-voice archival-chronicler \
  --gdrive
```
Inside `.md` or `.txt` manuscripts:
- `> Blockquotes` automatically switch to `--quote-voice` (`archival-chronicler`).
- `@voice(dramatic-bard): Custom line here` overrides the voice for any specific paragraph or character dialogue.
- Custom pronunciations live in [`presets/lexicon.json`](presets/lexicon.json) (supports both phonetic respellings and Kokoro IPA `[Word](/fəˈnɛtɪk/)`).

### 4. Train Custom Voices on Real Human Studio Narrators (CPU + Colab GPU)

#### Option A: Fast CPU `.pt` Voice-Manifold Training (`voice-studio train-kokoro`)
Optimizes a genuine `(510, 1, 256)` `.pt` Kokoro voice tensor directly on CPU by fitting decoupled **Timbre (`[:128]`)** and **Prosody (`[128:]`)** SVD subspaces against clean 44.1 kHz studio human recordings (`SNR >= 20 dB`):

```bash
# List built-in 44.1 kHz HiFi-TTS studio narrators:
.venv/bin/voice-studio train-kokoro --list-speakers

# Fit a custom .pt voicepack to a HiFi-TTS studio narrator & register it automatically:
.venv/bin/voice-studio train-kokoro \
  --name hifi-british-phil \
  --hifi-speaker phil_benson_uk \
  --clips 6 --steps 20 \
  --audition-out output/phil_sample.mp3

# Or train from your own folder of WAV/FLAC/MP3 + transcripts (metadata.csv or sidecar .txt):
.venv/bin/voice-studio train-kokoro \
  --name my-studio-voice \
  --audio-dir /path/to/my_recordings \
  --lang b --gender male
```

#### Option B: Full Neural LoRA Fine-Tuning on Google Colab GPU (`Orpheus-3B` + `SNAC 24kHz`)
Open [`notebooks/Voice_Studio_Colab_GPU_Trainer.ipynb`](notebooks/Voice_Studio_Colab_GPU_Trainer.ipynb) directly in Google Colab (T4 / L4 / A100 GPU) to:
1. Stream & quality-filter hours of multi-speaker or single-narrator 44.1 kHz studio audio from `MikhailT/hifi-tts` (or `/content/drive/MyDrive/Voice Studio Audiobooks/Custom Training Voices`).
2. Fine-tune `unsloth/orpheus-3b-0.1-ft` with 16-bit LoRA (`r=64`) and save adapters straight to Google Drive.
3. Render mastered chaptered `.m4b` audiobooks on GPU directly into your `Voice Studio Audiobooks` Drive folder.

### 5. Zero-Shot CPU Voice Cloning (5–12s WAV Sample)
```bash
# 1. Register a clean 5-12s voice sample once:
.venv/bin/voice-studio clone register my-narrator /path/to/clean_sample.wav

# 2. Synthesize speech or an entire audiobook with it:
.venv/bin/voice-studio clone speak my-narrator -t "Cloned locally on CPU with zero subscriptions." -o output/clone.mp3
.venv/bin/voice-studio audiobook book.epub --voice clone:my-narrator
```

### 6. Full Multi-Hour Books via the \$0 16-Runner GitHub Actions Farm
```bash
.venv/bin/voice-studio cloud-render my_novel.epub \
  --voice hifi-british-phil \
  --quote-voice dramatic-bard \
  --shards 16 \
  --gdrive
```
> **Privacy note:** `kialo29/voice-studio` is a public repo so GitHub Actions provides unlimited \$0 16-runner parallel CPU execution. Temporary job branches/artifacts are deleted after download, but render sensitive/private manuscripts locally (`voice-studio audiobook`) or on your private Google Colab Drive rather than via `cloud-render`.

### 7. Sync `yt-studio` Video Voiceovers + Word Timestamps (\$0)
```bash
.venv/bin/voice-studio yt-sync /path/to/yt-studio/projects/economics/my-episode/project.json \
  --voice atlantic-essayist
```
