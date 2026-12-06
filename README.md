# Voice Studio (`voice-studio`)

Zero-subscription AI Voice & Audiobook Studio built on open-weight neural speech synthesis:

- **Workhorse Narrator & Vector Voice Mixer (`Kokoro-82M`, Apache 2.0):** 82M parameters, fast pure-CPU inference, warm narrative style-vector floor (`>=75`) so short sentences & headings never sound clipped, weighted voice blending (`bm_george:0.65+bm_fable:0.35`), and millisecond-accurate word timestamps.
- **Human Prosody, Emphasis & Heteronym Director (`voice_studio/linguistics.py`):**
  - **Context-Aware Heteronym Resolution:** Distinguishes present *read* (`/ɹˈiːd/`) vs. past *read* (`/ɹˈɛd/`), metallic *lead* (`/lˈɛd/`) vs. verb *lead* (`/lˈiːd/`), *bow* (weapon `/bˈQ/` vs. bend `/bˈW/`), *tear* (rip vs. weep), *minute* (tiny vs. 60s), *wound*, *rebel*, and *-ate* adjectives (*moderate*, *separate*, *deliberate*).
  - **Authorial Emphasis Preservation:** Converts Markdown/EPUB italics (`*word*` → `[word](+1)`, `***word***` → `[word](+2)`) into native pitch & duration emphasis instead of flattening stress.
  - **Natural Human Reading:** De-mashes compound hyphens (`sixteenth-century` → crisp two-word stress), expands decades (`1530s` → *fifteen thirties*), `1536–37` → *1536 to 1537*, `£1,900k` → *1.9 million pounds*, `¹⁴C` → *carbon-14*, `St Mary` → *Saint Mary*, metric units (`km`, `mm`, `g`), Biblical verse refs (`1 Kgs 16:23`), and exact IPA overrides in [`presets/lexicon.json`](presets/lexicon.json).
  - **DSP Pause & Room-Tone Mastering:** Synthesizes prosodically intact single sentences, trims arbitrary model edge silence, tames robotic mid-sentence comma stalls (`>160ms`), and stitches exact linguistic breath pauses (`310–480ms` sentence, `680ms` paragraph, `1,100ms` chapter) over `-66 dBFS` warm studio room tone.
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
- `.venv` — Core Kokoro-82M + multi-format audiobook compiler + `.venv/bin/voice-studio` CLI
- `.venv-cloner` — Isolated CPU zero-shot voice cloner (`Chatterbox-Nano`)

---

## Core CLI Recipes

### 1. List Voices & Blended Presets
```bash
.venv/bin/voice-studio voices
```

| Preset | Formula | Speed | Character |
| :--- | :--- | :---: | :--- |
| `oxford-narrator` | `bm_george:0.65+bm_fable:0.35` | `0.95x` | Rich British history & documentary narrator |
| `archival-chronicler` | `bm_lewis:0.60+am_onyx:0.40` | `0.90x` | Deep gravitas voice for primary-source blockquotes |
| `warm-storyteller` | `af_heart:0.70+af_bella:0.30` | `0.94x` | Warm American fiction & narrative non-fiction |
| `atlantic-essayist` | `am_michael:0.55+bm_daniel:0.45` | `1.02x` | Crisp mid-Atlantic explainer (`yt-studio` voiceover) |
| `bbc-presenter` | `bf_emma:0.70+bf_isabella:0.30` | `0.96x` | Articulate British presenter |
| `calm-scholar` | `bm_daniel:0.60+bm_george:0.40` | `0.93x` | Analytical academic & revision narrator |
| `dramatic-bard` | `bm_fable:0.75+am_fenrir:0.25` | `0.92x` | Theatrical epic & dialogue voice |

You can also pass **any custom blend formula** inline:
```bash
.venv/bin/voice-studio speak -v "bf_emma:0.6+af_heart:0.4" -t "Custom transatlantic blend." -o output/blend.mp3
```

### 2. Audition Multiple Voices Side-by-Side
```bash
.venv/bin/voice-studio audition --voices "oxford-narrator,warm-storyteller,atlantic-essayist,bbc-presenter"
```

### 3. Build a Multi-Voice Chaptered `.m4b` Audiobook (+ Google Drive Sync)
```bash
# Single EPUB, PDF, or multi-chapter Markdown files:
.venv/bin/voice-studio audiobook ch01.md ch02.md ch03.md \
  --title "The Tudor Crucible" \
  --author "Research Monograph" \
  --voice oxford-narrator \
  --quote-voice archival-chronicler \
  --gdrive
```
Inside `.md` or `.txt` manuscripts:
- `> Blockquotes` automatically switch to `--quote-voice` (`archival-chronicler`).
- `@voice(dramatic-bard): Custom line here` overrides the voice for any specific paragraph or character dialogue.
- Custom pronunciations live in [`presets/lexicon.json`](presets/lexicon.json) (supports both phonetic respellings and Kokoro IPA `[Word](/fəˈnɛtɪk/)`).

### 4. Zero-Shot CPU Voice Cloning (5–12s WAV Sample)
```bash
# 1. Register a clean 5-12s voice sample once:
.venv/bin/voice-studio clone register my-narrator /path/to/clean_sample.wav

# 2. Synthesize speech or an entire audiobook with it:
.venv/bin/voice-studio clone speak my-narrator -t "Cloned locally on CPU with zero subscriptions." -o output/clone.mp3
.venv/bin/voice-studio audiobook book.epub --voice clone:my-narrator
```

### 5. Full Multi-Hour Books via the \$0 16-Runner GitHub Actions Farm
```bash
.venv/bin/voice-studio cloud-render my_novel.epub \
  --voice warm-storyteller \
  --quote-voice dramatic-bard \
  --shards 16 \
  --gdrive
```
> **Privacy note:** `kialo29/voice-studio` is a public repo so GitHub Actions provides unlimited \$0 16-runner parallel CPU execution. Temporary job branches/artifacts are deleted after download, but render sensitive/private manuscripts locally (`voice-studio audiobook`) rather than via `cloud-render`.

### 6. Sync `yt-studio` Video Voiceovers + Word Timestamps (\$0)
```bash
.venv/bin/voice-studio yt-sync /path/to/yt-studio/projects/economics/my-episode/project.json \
  --voice atlantic-essayist
```
