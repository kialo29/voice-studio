/**
 * Voice Studio v2 — Standalone Browser Audiobook & Voice App (`docs/app.js`)
 *
 * Runs 100% client-side on GitHub Pages (`https://kialo29.github.io/voice-studio/`):
 *   - Multi-Chapter Interactive Queue: Chapter 1 plays immediately while Chapters 2..N render in background
 *   - Crash/Sleep-Safe IndexedDB Chapter Persistence & 1-Click Resume
 *   - Auto-Dialogue Voice Switching (`"..."` / `“...”` + `> blockquotes`) + Live Read-Along Preview
 *   - 9 Studio-Trained `.bin` Voicepacks + Custom Voice Mixer + Audio-Clip Matcher
 *   - Download Individual Chapter MP3/WAV, All Chapters (.zip), or Full Merged Audiobook (.mp3)
 *   - Built-in Research Audiobook Library & Apple Podcasts / Pocket Casts RSS Feed (`./podcast.xml`)
 */

const VOICE_CATALOG = [
  {
    group: "Studio Human-Trained & Decoupled .bin Voices (Recommended)",
    voices: [
      {
        id: "hifi-british-phil",
        label: "Phil Benson — British Studio Narrator",
        speed: 0.91,
        desc: "Trained on 44.1 kHz studio recordings · Warm, measured British RP baritone",
        blendable: true,
      },
      {
        id: "buffett-deep-v2",
        label: "Buffett Documentary v2 (10-Segment Deep Studio Fit)",
        speed: 0.96,
        desc: "Deep 10-clip manifold fit across your 35-min Warren Buffett documentary vocals",
        blendable: true,
      },
      {
        id: "hifi-american-john",
        label: "John Van Stan — American Studio Narrator",
        speed: 0.95,
        desc: "Trained on 44.1 kHz studio recordings · Grounded American non-fiction narrator",
        blendable: true,
      },
      {
        id: "hifi-storyteller-cori",
        label: "Cori Samuel — Warm Literary Storyteller",
        speed: 0.92,
        desc: "Trained on 44.1 kHz studio recordings · Expressive, intimate female narrator",
        blendable: true,
      },
      {
        id: "ancient-chronicler",
        label: "Ancient Chronicler — Bronze Age & Biblical Texts",
        speed: 0.89,
        desc: "Decoupled resonant studio baritone for ancient inscriptions, letters & epics",
        blendable: true,
      },
      {
        id: "tudor-court-herald",
        label: "Tudor Court Herald — Royal Decrees & Chronicles",
        speed: 0.91,
        desc: "Decoupled expressive British voice for sixteenth-century proclamations & dialogue",
        blendable: true,
      },
      {
        id: "velvet-nocturne",
        label: "Velvet Nocturne — Intimate Late-Night Storyteller",
        speed: 0.90,
        desc: "Soft, warm decoupled studio voice for evening fiction & essays",
        blendable: true,
      },
      {
        id: "transatlantic-anchor",
        label: "Transatlantic Anchor — Finance & Documentary Host",
        speed: 0.96,
        desc: "Crisp mid-Atlantic studio voice for economics, markets & explainers",
        blendable: true,
      },
      {
        id: "buffett-documentary",
        label: "Buffett Documentary v1 (8s Reference Fit)",
        speed: 0.95,
        desc: "Single-clip fast voicepack fitted to your Warren Buffett documentary sample",
        blendable: true,
      },
    ],
  },
  {
    group: "Signature Blended Presets",
    voices: [
      { id: "oxford-narrator", label: "Oxford Historian (Rich UK Documentary)", speed: 0.93, desc: "Authoritative British history & monograph narrator", blendable: false },
      { id: "warm-storyteller", label: "Warm Storyteller (Intimate US Fiction)", speed: 0.92, desc: "Warm American female fiction & memoir narrator", blendable: false },
      { id: "atlantic-essayist", label: "Atlantic Essayist (Crisp Explainer)", speed: 0.98, desc: "Clear mid-Atlantic essay & documentary voice", blendable: false },
      { id: "bbc-presenter", label: "BBC Presenter (Articulate UK Female)", speed: 0.94, desc: "Polished British female presenter & essayist", blendable: false },
      { id: "archival-chronicler", label: "Archival Chronicler (Deep Primary-Source Voice)", speed: 0.90, desc: "Deep, resonant voice ideal for quoted letters & decrees", blendable: false },
      { id: "calm-scholar", label: "Calm Scholar (Analytical & Clear)", speed: 0.92, desc: "Measured academic & study narrator", blendable: false },
      { id: "dramatic-bard", label: "Dramatic Bard (Expressive Storytelling)", speed: 0.91, desc: "Theatrical voice for epic narratives & dialogue", blendable: false },
    ],
  },
  {
    group: "Individual Base Voices (Mixable)",
    voices: [
      { id: "bm_george", label: "George (UK Male — Classic Historian)", speed: 0.93, desc: "UK Male · Warm historian", blendable: true },
      { id: "bm_fable", label: "Fable (UK Male — Expressive Storyteller)", speed: 0.93, desc: "UK Male · Expressive cadence", blendable: true },
      { id: "bm_lewis", label: "Lewis (UK Male — Deep Baritone)", speed: 0.91, desc: "UK Male · Deep gravitas", blendable: true },
      { id: "bm_daniel", label: "Daniel (UK Male — Crisp BBC)", speed: 0.94, desc: "UK Male · Analytical clarity", blendable: true },
      { id: "bf_emma", label: "Emma (UK Female — Polished RP)", speed: 0.94, desc: "UK Female · Articulate RP", blendable: true },
      { id: "bf_isabella", label: "Isabella (UK Female — Warm Literary)", speed: 0.93, desc: "UK Female · Literary warmth", blendable: true },
      { id: "af_heart", label: "Heart (US Female — Warm Natural)", speed: 0.93, desc: "US Female · Top-rated natural voice", blendable: true },
      { id: "af_bella", label: "Bella (US Female — Soft Narrative)", speed: 0.93, desc: "US Female · Soft expressive delivery", blendable: true },
      { id: "af_nicole", label: "Nicole (US Female — Intimate Studio)", speed: 0.93, desc: "US Female · Calm late-night tone", blendable: true },
      { id: "am_michael", label: "Michael (US Male — Documentary)", speed: 0.95, desc: "US Male · Grounded documentary host", blendable: true },
      { id: "am_adam", label: "Adam (US Male — Audiobook Anchor)", speed: 0.95, desc: "US Male · Classic audiobook narrator", blendable: true },
      { id: "am_onyx", label: "Onyx (US Male — Deep Bass)", speed: 0.92, desc: "US Male · Resonant bass baritone", blendable: true },
      { id: "am_fenrir", label: "Fenrir (US Male — Dynamic)", speed: 0.94, desc: "US Male · Energetic resonant tone", blendable: true },
    ],
  },
];

const DEFAULT_LEXICON = {
  Mousehold: "Mows hold",
  Rievaulx: "Ree voh",
  Jervaulx: "Jar voh",
  Wymondham: "Wind am",
  Suppiluliuma: "Shoo pee loo lee oo mah",
  Ugarit: "Oo gah reet",
  Carchemish: "Kar ke mish",
  Utnapishtim: "Oot nah pish teem",
  "et al.": "and colleagues",
};

const STORAGE_LEX_KEY = "vs_custom_lexicon_v2";
const STORAGE_VOICES_KEY = "vs_custom_voices_v1";
const IDB_NAME = "voice_studio_v2_db";
const IDB_STORE = "projects";
const IDB_ACTIVE_KEY = "active_project";

const el = (id) => document.getElementById(id);

const state = {
  worker: null,
  engineReady: false,
  customVoices: loadStoredJson(STORAGE_VOICES_KEY, {}),
  lexicon: loadStoredJson(STORAGE_LEX_KEY, DEFAULT_LEXICON),
  selectedAudioFile: null,
  activeJobId: null,
  queueRunning: false,
  pauseRequested: false,
  jobStartMs: 0,
  elapsedTimer: null,
  previewCallbacks: new Map(),
  sessionCreations: [],
  project: null, // { title, rawText, narrator, quoteVoice, autoDialogue, speed, chapters: [] }
  playingChapterIdx: 0,
};

function loadStoredJson(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : { ...fallback };
  } catch (_e) {
    return { ...fallback };
  }
}

function saveStoredJson(key, val) {
  try {
    localStorage.setItem(key, JSON.stringify(val));
  } catch (_e) {}
}

// ---------------------------------------------------------------------------
// Crash/Sleep-Safe IndexedDB Chapter Store
// ---------------------------------------------------------------------------
function openProjectDb() {
  return new Promise((resolve, reject) => {
    if (!window.indexedDB) return resolve(null);
    const req = indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        db.createObjectStore(IDB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function saveProjectToIdb(proj) {
  try {
    const db = await openProjectDb();
    if (!db) return;
    const serializable = {
      title: proj.title,
      rawText: proj.rawText,
      narrator: proj.narrator,
      quoteVoice: proj.quoteVoice,
      autoDialogue: proj.autoDialogue,
      speed: proj.speed,
      updatedAt: Date.now(),
      chapters: proj.chapters.map((c) => ({
        index: c.index,
        title: c.title,
        rawSection: c.rawSection,
        words: c.words,
        status: c.status === "working" ? "queued" : c.status,
        durationSec: c.durationSec || 0,
        mp3Blob: c.mp3Blob || null,
      })),
    };
    await new Promise((res, rej) => {
      const tx = db.transaction(IDB_STORE, "readwrite");
      tx.objectStore(IDB_STORE).put(serializable, IDB_ACTIVE_KEY);
      tx.oncomplete = () => res();
      tx.onerror = () => rej(tx.error);
    });
  } catch (_e) {}
}

async function loadProjectFromIdb() {
  try {
    const db = await openProjectDb();
    if (!db) return null;
    return await new Promise((res, rej) => {
      const tx = db.transaction(IDB_STORE, "readonly");
      const r = tx.objectStore(IDB_STORE).get(IDB_ACTIVE_KEY);
      r.onsuccess = () => res(r.result || null);
      r.onerror = () => rej(r.error);
    });
  } catch (_e) {
    return null;
  }
}

async function clearProjectFromIdb() {
  try {
    const db = await openProjectDb();
    if (!db) return;
    await new Promise((res) => {
      const tx = db.transaction(IDB_STORE, "readwrite");
      tx.objectStore(IDB_STORE).delete(IDB_ACTIVE_KEY);
      tx.oncomplete = () => res();
      tx.onerror = () => res();
    });
  } catch (_e) {}
}

// ---------------------------------------------------------------------------
// Human Spoken Text Normalizer, Multi-Chapter Splitter & Dialogue Caster
// ---------------------------------------------------------------------------
const ROMAN_ORD = {
  I: "the First",
  II: "the Second",
  III: "the Third",
  IV: "the Fourth",
  V: "the Fifth",
  VI: "the Sixth",
  VII: "the Seventh",
  VIII: "the Eighth",
  IX: "the Ninth",
  X: "the Tenth",
};

const DECADE_WORDS = {
  "10": "tens",
  "20": "twenties",
  "30": "thirties",
  "40": "forties",
  "50": "fifties",
  "60": "sixties",
  "70": "seventies",
  "80": "eighties",
  "90": "nineties",
};

function normalizeSpokenProse(raw, lexicon) {
  let s = raw || "";
  s = s.replace(/\[([^\]]+)\]\([^)]+\)/g, "$1");
  s = s.replace(/\*{1,3}([^*]+)\*{1,3}/g, "$1");
  s = s.replace(/(?<!\w)_([^_]+)_(?!\w)/g, "$1");

  for (const [word, pron] of Object.entries(lexicon || {})) {
    if (!word) continue;
    const escaped = word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    s = s.replace(new RegExp(`\\b${escaped}\\b`, "gi"), pron);
  }

  s = s.replace(
    /\b(Henry|Edward|Elizabeth|Mary|James|Charles|Richard|William|George|Philip|Louis|John|Pius|Leo|Ramesses|Thutmose)\s+(VIII|VII|III|IV|VI|IX|II|V|X|I)\b/g,
    (_, name, rom) => `${name} ${ROMAN_ORD[rom] || rom}`
  );

  s = s.replace(/\b(1\d)(\d{2})\s*[–—-]\s*(\d{2})\b/g, "$1$2 to $1$3");
  s = s.replace(/\b(\d{4})\s*[–—]\s*(\d{4})\b/g, "$1 to $2");
  s = s.replace(/\b(1[1-9])(\d0)s\b/g, (_, c, d) => `${c} ${DECADE_WORDS[d] || d + "s"}`);
  s = s.replace(/\bSt\.?\s+([A-Z][a-z]+)\b/g, "Saint $1");

  s = s.replace(/([£$€])(\d[\d,.]*)\s*([kmb])\b/gi, (_, sym, numStr, suf) => {
    const unit = sym === "£" ? "pounds" : sym === "€" ? "euros" : "dollars";
    const val = parseFloat(numStr.replace(/,/g, ""));
    const sl = suf.toLowerCase();
    if (sl === "k" && val >= 1000) return `${+(val / 1000).toFixed(2)} million ${unit}`;
    const scale = sl === "k" ? "thousand" : sl === "m" ? "million" : "billion";
    return `${val} ${scale} ${unit}`;
  });

  s = s.replace(
    /\b(?!twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)([A-Za-z]{3,})-([A-Za-z]{3,})\b/gi,
    "$1 $2"
  );

  return s.replace(/\s+/g, " ").trim();
}

function splitManuscriptIntoChapters(rawText, fallbackTitle) {
  const clean = (rawText || "").replace(/\r\n/g, "\n").trim();
  if (!clean) return [];

  const lines = clean.split("\n");
  const sections = [];
  let currentTitle = null;
  let currentLines = [];

  for (const line of lines) {
    const m = line.match(/^#{1,2}\s+(.+)$/);
    if (m) {
      const content = currentLines.join("\n").trim();
      if (content) {
        sections.push({
          title: currentTitle || fallbackTitle || "Introduction",
          body: currentTitle ? `## ${currentTitle}\n\n${content}` : content,
        });
      }
      currentTitle = m[1].replace(/\*+/g, "").trim();
      currentLines = [];
    } else {
      currentLines.push(line);
    }
  }

  const tail = currentLines.join("\n").trim();
  if (tail) {
    sections.push({
      title: currentTitle || fallbackTitle || "Chapter 1",
      body: currentTitle ? `## ${currentTitle}\n\n${tail}` : tail,
    });
  }

  // If user pasted one huge unheaded text (> 2,200 words), auto-chunk every ~1,500 words on paragraph breaks
  if (sections.length === 1) {
    const totalWords = sections[0].body.split(/\s+/).length;
    if (totalWords > 2200) {
      const paras = sections[0].body.split(/\n{2,}/);
      const autoChs = [];
      let bucket = [];
      let wCount = 0;
      for (const p of paras) {
        const pw = p.split(/\s+/).length;
        if (wCount + pw > 1500 && bucket.length > 0) {
          autoChs.push(bucket.join("\n\n"));
          bucket = [p];
          wCount = pw;
        } else {
          bucket.push(p);
          wCount += pw;
        }
      }
      if (bucket.length) autoChs.push(bucket.join("\n\n"));
      return autoChs.map((body, idx) => ({
        index: idx,
        title: `${fallbackTitle || "Audiobook"} — Part ${idx + 1}`,
        rawSection: body,
        words: body.split(/\s+/).length,
      }));
    }
  }

  return sections.map((sec, idx) => ({
    index: idx,
    title: sec.title,
    rawSection: sec.body,
    words: sec.body.split(/\s+/).length,
  }));
}

function splitParagraphIntoBreathChunks(text, paraPauseMs) {
  const sentences = text
    .split(/(?<=[.!?]["'”’)]*)\s+/)
    .map((x) => x.trim())
    .filter(Boolean);

  const result = [];
  sentences.forEach((sent, sIdx) => {
    const isLastSent = sIdx === sentences.length - 1;
    const subClauses =
      sent.length > 175
        ? sent.split(/(?<=[;:—])\s+/).map((c) => c.trim()).filter(Boolean)
        : [sent];

    subClauses.forEach((clause, cIdx) => {
      const isLastClause = cIdx === subClauses.length - 1;
      let pause = 720;
      if (!isLastClause) {
        pause = clause.endsWith("—") ? 430 : 510;
      } else if (isLastSent) {
        pause = paraPauseMs;
      } else if (clause.endsWith("?")) {
        pause = 860;
      } else if (clause.endsWith(":")) {
        pause = 640;
      }
      result.push({ text: clause.replace(/\s*—\s*/g, ", "), pauseMs: pause });
    });
  });
  return result;
}

function splitInlineDialogueSpans(paragraph, autoDialogue, hasDistinctQuoteVoice) {
  if (!autoDialogue || !hasDistinctQuoteVoice) {
    return [{ role: "narrator", text: paragraph }];
  }
  // Match spoken dialogue inside "..." or “...” with at least 4 words so short scare-quotes stay with narrator
  const quoteRegex = /(["“])([^"”]{18,}?)(["”])/g;
  const spans = [];
  let lastIdx = 0;
  let match;
  while ((match = quoteRegex.exec(paragraph)) !== null) {
    const inner = match[2].trim();
    if (inner.split(/\s+/).length < 4) continue;
    const before = paragraph.slice(lastIdx, match.index).trim();
    if (before) spans.push({ role: "narrator", text: before });
    spans.push({ role: "quote", text: inner });
    lastIdx = match.index + match[0].length;
  }
  const rest = paragraph.slice(lastIdx).trim();
  if (rest) spans.push({ role: "narrator", text: rest });
  return spans.length ? spans : [{ role: "narrator", text: paragraph }];
}

function planChapterChunks(rawSection, narratorVoice, quoteVoice, autoDialogue, baseSpeed, lexicon) {
  const blocks = rawSection
    .replace(/\r\n/g, "\n")
    .split(/\n{2,}/)
    .map((b) => b.trim())
    .filter(Boolean);

  const hasQuoteVoice = Boolean(quoteVoice && quoteVoice !== "none" && quoteVoice !== narratorVoice);
  const chunks = [];

  for (const block of blocks) {
    const isHeading = /^#{1,4}\s+/.test(block);
    const isBlockquote = block.startsWith(">");
    const cleanRaw = block
      .replace(/^#{1,4}\s+/, "")
      .replace(/^>\s?/gm, "")
      .trim();

    if (isHeading) {
      const normH = normalizeSpokenProse(cleanRaw, lexicon);
      if (!normH) continue;
      const hTxt = /[.!?]$/.test(normH) ? normH : `${normH}.`;
      chunks.push({
        text: hTxt,
        voice: narratorVoice,
        role: "heading",
        speed: Math.max(0.84, +(baseSpeed * 0.95).toFixed(2)),
        pauseMs: 1280,
      });
      continue;
    }

    if (isBlockquote) {
      const normQ = normalizeSpokenProse(cleanRaw, lexicon);
      if (!normQ) continue;
      const v = hasQuoteVoice && autoDialogue ? quoteVoice : narratorVoice;
      for (const bi of splitParagraphIntoBreathChunks(normQ, 1280)) {
        chunks.push({ text: bi.text, voice: v, role: "quote", speed: baseSpeed, pauseMs: bi.pauseMs });
      }
      continue;
    }

    const spans = splitInlineDialogueSpans(cleanRaw, autoDialogue, hasQuoteVoice);
    spans.forEach((sp, spIdx) => {
      const normS = normalizeSpokenProse(sp.text, lexicon);
      if (!normS) return;
      const isLastSpan = spIdx === spans.length - 1;
      const v = sp.role === "quote" && hasQuoteVoice ? quoteVoice : narratorVoice;
      const breathItems = splitParagraphIntoBreathChunks(normS, isLastSpan ? 1180 : 520);
      for (const bi of breathItems) {
        chunks.push({
          text: bi.text,
          voice: v,
          role: sp.role,
          speed: baseSpeed,
          pauseMs: bi.pauseMs,
        });
      }
    });
  }
  return chunks;
}

// ---------------------------------------------------------------------------
// MP3 (`lamejs`), WAV & ZIP Encoders
// ---------------------------------------------------------------------------
function encodeWavBlob(float32Pcm, sampleRate) {
  const numSamples = float32Pcm.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);

  const writeStr = (off, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, float32Pcm[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

function encodeMp3Blob(float32Pcm, sampleRate) {
  if (!window.lamejs) {
    return encodeWavBlob(float32Pcm, sampleRate);
  }
  const int16 = new Int16Array(float32Pcm.length);
  for (let i = 0; i < float32Pcm.length; i++) {
    const s = Math.max(-1, Math.min(1, float32Pcm[i]));
    int16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  const encoder = new window.lamejs.Mp3Encoder(1, sampleRate, 128);
  const mp3Chunks = [];
  const blockSize = 1152;
  for (let i = 0; i < int16.length; i += blockSize) {
    const buf = encoder.encodeBuffer(int16.subarray(i, i + blockSize));
    if (buf.length > 0) mp3Chunks.push(new Int8Array(buf));
  }
  const tail = encoder.flush();
  if (tail.length > 0) mp3Chunks.push(new Int8Array(tail));
  return new Blob(mp3Chunks, { type: "audio/mpeg" });
}

function slugify(str) {
  return (
    (str || "studio-audio")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 48) || "studio-audio"
  );
}

function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 15000);
}

// ---------------------------------------------------------------------------
// Document Parsers (.txt, .md, .epub via JSZip, .pdf via PDF.js)
// ---------------------------------------------------------------------------
async function extractFileText(file) {
  const ext = (file.name.split(".").pop() || "").toLowerCase();
  if (ext === "txt" || ext === "md" || ext === "markdown") {
    return await file.text();
  }

  if (ext === "epub") {
    const JSZipMod = await import("https://cdn.jsdelivr.net/npm/jszip@3.10.1/+esm");
    const JSZip = JSZipMod.default || JSZipMod;
    const zip = await JSZip.loadAsync(await file.arrayBuffer());
    const htmlFiles = Object.keys(zip.files)
      .filter((k) => /\.(xhtml|html|htm)$/i.test(k) && !/nav|toc|cover/i.test(k))
      .sort();
    const parser = new DOMParser();
    const parts = [];
    for (const path of htmlFiles) {
      const rawHtml = await zip.files[path].async("string");
      const doc = parser.parseFromString(rawHtml, "text/html");
      doc.querySelectorAll("script, style, nav").forEach((n) => n.remove());
      const blocks = [];
      doc.querySelectorAll("h1, h2, h3, p, blockquote").forEach((node) => {
        const t = (node.textContent || "").replace(/\s+/g, " ").trim();
        if (!t) return;
        const tag = node.tagName.toLowerCase();
        if (tag === "h1" || tag === "h2") blocks.push(`## ${t}`);
        else if (tag === "blockquote") blocks.push(`> ${t}`);
        else blocks.push(t);
      });
      if (blocks.length) parts.push(blocks.join("\n\n"));
    }
    return parts.join("\n\n");
  }

  if (ext === "pdf") {
    const pdfjs = await import("https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/pdf.min.mjs");
    pdfjs.GlobalWorkerOptions.workerSrc =
      "https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/pdf.worker.min.mjs";
    const pdf = await pdfjs.getDocument({ data: await file.arrayBuffer() }).promise;
    const pages = [];
    for (let p = 1; p <= pdf.numPages; p++) {
      const page = await pdf.getPage(p);
      const tc = await page.getTextContent();
      const pageTxt = tc.items.map((it) => it.str).join(" ").replace(/\s+/g, " ").trim();
      if (pageTxt) pages.push(pageTxt);
    }
    return pages.join("\n\n");
  }

  throw new Error(`Unsupported file type: .${ext}`);
}

// ---------------------------------------------------------------------------
// Browser Audio-Clip Voice Matcher (Autocorrelation F0 + Spectral Warmth)
// ---------------------------------------------------------------------------
async function matchVoiceFromAudioFile(file, accentLang) {
  const ctx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 24000 });
  try {
    const decoded = await ctx.decodeAudioData(await file.arrayBuffer());
    const ch = decoded.getChannelData(0);
    const sr = decoded.sampleRate;
    const maxScan = Math.min(ch.length, sr * 45);

    const frameLen = Math.floor(sr * 0.03);
    const hop = Math.floor(sr * 0.015);
    const minLag = Math.floor(sr / 340);
    const maxLag = Math.floor(sr / 70);
    const f0s = [];
    let lowEnergy = 0;
    let highEnergy = 0;

    for (let i = 0; i + frameLen < maxScan; i += hop) {
      let rms = 0;
      let diffEnergy = 0;
      for (let j = 0; j < frameLen; j++) {
        const v = ch[i + j];
        rms += v * v;
        if (j > 0) {
          const d = v - ch[i + j - 1];
          diffEnergy += d * d;
        }
      }
      rms = Math.sqrt(rms / frameLen);
      if (rms < 0.025) continue;

      lowEnergy += rms;
      highEnergy += Math.sqrt(diffEnergy / frameLen);

      let bestCorr = 0;
      let bestLag = minLag;
      for (let lag = minLag; lag <= maxLag; lag += 2) {
        let corr = 0;
        for (let j = 0; j < frameLen - lag; j += 2) {
          corr += ch[i + j] * ch[i + j + lag];
        }
        if (corr > bestCorr) {
          bestCorr = corr;
          bestLag = lag;
        }
      }
      const normCorr = (bestCorr * 2) / (frameLen * rms * rms + 1e-8);
      if (normCorr > 0.32) {
        f0s.push(sr / bestLag);
      }
    }

    f0s.sort((a, b) => a - b);
    const medianF0 = f0s.length ? f0s[Math.floor(f0s.length / 2)] : 132;
    const brightness = highEnergy / (lowEnergy + 1e-6);
    const isFemale = medianF0 >= 168;

    let formula;
    let speed = 0.93;
    if (!isFemale && accentLang === "b") {
      if (medianF0 < 120) formula = "hifi-british-phil:0.65+ancient-chronicler:0.35";
      else if (brightness > 0.42) formula = "buffett-deep-v2:0.70+bm_daniel:0.30";
      else formula = "hifi-british-phil:0.70+tudor-court-herald:0.30";
      speed = 0.93;
    } else if (!isFemale && accentLang === "a") {
      if (medianF0 < 118) formula = "hifi-american-john:0.60+am_onyx:0.40";
      else formula = "transatlantic-anchor:0.65+hifi-american-john:0.35";
      speed = 0.95;
    } else if (isFemale && accentLang === "b") {
      formula = brightness > 0.45 ? "bf_emma:0.65+hifi-storyteller-cori:0.35" : "velvet-nocturne:0.65+hifi-storyteller-cori:0.35";
      speed = 0.92;
    } else {
      formula = brightness > 0.45 ? "af_heart:0.70+af_bella:0.30" : "velvet-nocturne:0.55+af_heart:0.45";
      speed = 0.92;
    }

    return { formula, speed, medianF0: Math.round(medianF0), lang: accentLang };
  } finally {
    ctx.close().catch(() => {});
  }
}

// ---------------------------------------------------------------------------
// Worker Initialization & Multi-Chapter Queue Runner
// ---------------------------------------------------------------------------
function initWorker() {
  const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  state.worker = worker;

  worker.onmessage = (ev) => {
    const msg = ev.data || {};
    if (msg.type === "status") {
      el("engine-badge").textContent = msg.text;
    } else if (msg.type === "model_progress") {
      el("engine-badge").textContent = `Downloading Voice Model (${msg.pct}%) — cached after 1st visit`;
    } else if (msg.type === "ready") {
      state.engineReady = true;
      const badge = el("engine-badge");
      badge.textContent = `Ready · ${msg.backend}`;
      badge.classList.add("is-ready");
      syncCustomPresetsToWorker();
    } else if (msg.type === "preview_done") {
      const cb = state.previewCallbacks.get(msg.requestId);
      if (cb) {
        state.previewCallbacks.delete(msg.requestId);
        cb.resolve(msg);
      }
    } else if (msg.type === "preview_error") {
      const cb = state.previewCallbacks.get(msg.requestId);
      if (cb) {
        state.previewCallbacks.delete(msg.requestId);
        cb.reject(new Error(msg.error));
      }
    } else if (msg.type === "job_progress" && msg.jobId === state.activeJobId) {
      const totalCh = state.project ? state.project.chapters.length : 1;
      const chPrefix = totalCh > 1 ? `Ch ${msg.chapterIndex + 1}/${totalCh} · ` : "";
      el("job-step-label").textContent = `${chPrefix}${msg.stepText || "Synthesizing..."}`;
      el("job-pct-label").textContent = `${msg.pct || 0}%`;
      el("job-progress-fill").style.width = `${Math.max(4, msg.pct || 0)}%`;
      const liveEl = el("job-live-sentence");
      if (msg.currentText) {
        const tag = msg.currentRole === "quote" ? "Dialogue: " : "Voicing: ";
        liveEl.textContent = `${tag}“${msg.currentText}”`;
        liveEl.classList.remove("hidden");
      } else {
        liveEl.classList.add("hidden");
      }
    } else if (msg.type === "job_done" && msg.jobId === state.activeJobId) {
      onChapterFinished(msg);
    } else if (msg.type === "job_cancelled") {
      onQueuePaused();
    } else if ((msg.type === "job_error" || msg.type === "error") && state.activeJobId) {
      state.queueRunning = false;
      stopJobTimer();
      el("btn-generate").disabled = false;
      el("btn-cancel").classList.add("hidden");
      el("job-progress-panel").classList.add("hidden");
      showError(msg.error || "Synthesis failed.");
    }
  };

  worker.postMessage({ type: "init" });
  syncCustomPresetsToWorker();
}

function syncCustomPresetsToWorker() {
  if (!state.worker) return;
  state.worker.postMessage({ type: "register_presets", presets: state.customVoices });
}

// ---------------------------------------------------------------------------
// Interactive Multi-Chapter Queue & IndexedDB Persistence
// ---------------------------------------------------------------------------
function startGeneration() {
  el("job-error-banner").classList.add("hidden");
  el("saved-project-banner").classList.add("hidden");

  const rawText = el("manuscript-text").value.trim();
  if (!rawText) {
    showError("Please paste some text or upload a .txt, .md, .epub, or .pdf file first.");
    return;
  }

  const title = el("book-title").value.trim() || "Studio Audiobook";
  const narrator = el("narrator-voice").value;
  const quoteVoice = el("quote-voice").value;
  const autoDialogue = el("auto-dialogue-toggle").checked;
  const speed = parseFloat(el("speed-slider").value);

  const rawChapters = splitManuscriptIntoChapters(rawText, title);
  if (!rawChapters.length) {
    showError("No speakable chapters found in text.");
    return;
  }

  state.project = {
    title,
    rawText,
    narrator,
    quoteVoice,
    autoDialogue,
    speed,
    chapters: rawChapters.map((rc) => ({
      ...rc,
      status: "queued",
      durationSec: 0,
      mp3Blob: null,
      mp3Url: null,
      wavUrl: null,
    })),
  };

  if (state.project.chapters.length === 1) {
    el("job-result-card").classList.add("hidden");
    el("chapter-queue-section").classList.add("hidden");
  } else {
    el("chapter-queue-section").classList.remove("hidden");
    renderChapterQueue();
  }

  saveProjectToIdb(state.project);
  runNextQueuedChapter(true);
}

function runNextQueuedChapter(resetTimer = false) {
  if (!state.project) return;
  const nextCh = state.project.chapters.find((c) => c.status !== "ready");
  if (!nextCh) {
    // Entire book / audio complete!
    state.queueRunning = false;
    state.activeJobId = null;
    stopJobTimer();
    el("btn-generate").disabled = false;
    el("btn-cancel").classList.add("hidden");
    el("job-progress-panel").classList.add("hidden");
    renderChapterQueue();
    updateResultCardForChapter(state.playingChapterIdx || 0);
    return;
  }

  const chunks = planChapterChunks(
    nextCh.rawSection,
    state.project.narrator,
    state.project.quoteVoice,
    state.project.autoDialogue,
    state.project.speed,
    state.lexicon
  );

  if (!chunks.length) {
    nextCh.status = "ready";
    nextCh.durationSec = 0;
    runNextQueuedChapter(false);
    return;
  }

  nextCh.status = "working";
  state.queueRunning = true;
  state.pauseRequested = false;
  const jobId = `job_${Date.now()}_ch${nextCh.index}`;
  state.activeJobId = jobId;

  if (resetTimer) {
    state.jobStartMs = Date.now();
    stopJobTimer();
    state.elapsedTimer = setInterval(() => {
      const sec = Math.floor((Date.now() - state.jobStartMs) / 1000);
      el("job-elapsed-label").textContent = `Elapsed: ${sec}s`;
    }, 500);
  }

  const totalCh = state.project.chapters.length;
  el("btn-generate").disabled = true;
  el("btn-cancel").classList.remove("hidden");
  el("job-progress-panel").classList.remove("hidden");
  el("job-step-label").textContent = state.engineReady
    ? totalCh > 1
      ? `Ch ${nextCh.index + 1}/${totalCh}: Starting (${chunks.length} sentences)...`
      : `Starting (${chunks.length} sentences)...`
    : "Downloading neural voice engine (one-time setup, cached in browser)...";
  el("job-pct-label").textContent = "2%";
  el("job-progress-fill").style.width = "3%";
  renderChapterQueue();

  state.worker.postMessage({
    type: "synthesize_batch",
    jobId,
    chapterIndex: nextCh.index,
    chunks,
  });
}

async function onChapterFinished(msg) {
  if (!state.project) return;
  const ch = state.project.chapters[msg.chapterIndex];
  if (!ch) return;

  const mp3Blob = encodeMp3Blob(msg.pcm, msg.sampleRate);
  ch.status = "ready";
  ch.durationSec = msg.durationSec;
  ch.mp3Blob = mp3Blob;
  ch.mp3Url = URL.createObjectURL(mp3Blob);
  if (state.project.chapters.length === 1) {
    const wavBlob = encodeWavBlob(msg.pcm, msg.sampleRate);
    ch.wavUrl = URL.createObjectURL(wavBlob);
  }

  await saveProjectToIdb(state.project);
  renderChapterQueue();

  // Immediately surface Chapter 1 in the player while Chapters 2..N continue in background!
  if (ch.index === 0) {
    updateResultCardForChapter(0, true);
  } else {
    updateMultiBookActionButtons();
  }

  // Record in session creations
  const mins = (msg.durationSec / 60).toFixed(1);
  const chFileSlug =
    state.project.chapters.length > 1
      ? `${String(ch.index + 1).padStart(2, "0")}_${slugify(ch.title)}.mp3`
      : `${slugify(state.project.title)}.mp3`;
  state.sessionCreations.unshift({
    title: state.project.chapters.length > 1 ? `${state.project.title} — ${ch.title}` : state.project.title,
    voice: el("narrator-voice").options[el("narrator-voice").selectedIndex]?.text || state.project.narrator,
    mins,
    mp3Url: ch.mp3Url,
    mp3Name: chFileSlug,
  });
  renderSessionShelf();

  if (state.pauseRequested) {
    onQueuePaused();
    return;
  }
  runNextQueuedChapter(false);
}

function onQueuePaused() {
  state.queueRunning = false;
  state.activeJobId = null;
  stopJobTimer();
  if (state.project) {
    state.project.chapters.forEach((c) => {
      if (c.status === "working") c.status = "queued";
    });
    saveProjectToIdb(state.project);
    renderChapterQueue();
    showRestoreBanner(state.project, "Queue paused — completed chapters are saved in your browser.");
  }
  el("btn-generate").disabled = false;
  el("btn-cancel").classList.add("hidden");
  el("job-progress-panel").classList.add("hidden");
}

function updateResultCardForChapter(chIdx, autoPlay = false) {
  if (!state.project) return;
  const ch = state.project.chapters[chIdx];
  if (!ch || !ch.mp3Url) return;

  state.playingChapterIdx = chIdx;
  const totalCh = state.project.chapters.length;
  const mins = (ch.durationSec / 60).toFixed(1);

  el("result-title").textContent =
    totalCh > 1 ? `Ch ${chIdx + 1}: ${ch.title}` : `${state.project.title} (${mins} min)`;
  el("result-subtitle").textContent =
    totalCh > 1
      ? `${mins} min · ${state.project.chapters.filter((c) => c.status === "ready").length}/${totalCh} chapters ready`
      : "";

  const player = el("result-audio-player");
  if (player.src !== ch.mp3Url) {
    player.src = ch.mp3Url;
    if (autoPlay) player.play().catch(() => {});
  }

  const dlMp3 = el("result-download-mp3");
  const fname =
    totalCh > 1
      ? `${String(chIdx + 1).padStart(2, "0")}_${slugify(ch.title)}.mp3`
      : `${slugify(state.project.title)}.mp3`;
  dlMp3.href = ch.mp3Url;
  dlMp3.download = fname;
  dlMp3.textContent = totalCh > 1 ? `Download Ch ${chIdx + 1} MP3` : `Download MP3 (${fname})`;

  const dlWav = el("result-download-wav");
  if (totalCh === 1 && ch.wavUrl) {
    dlWav.href = ch.wavUrl;
    dlWav.download = `${slugify(state.project.title)}.wav`;
    dlWav.classList.remove("hidden");
  } else {
    dlWav.classList.add("hidden");
  }

  updateMultiBookActionButtons();
  el("job-result-card").classList.remove("hidden");
  renderChapterQueue();
}

function updateMultiBookActionButtons() {
  if (!state.project) return;
  const totalCh = state.project.chapters.length;
  const readyCount = state.project.chapters.filter((c) => c.status === "ready" && c.mp3Blob).length;

  el("result-subtitle").textContent =
    totalCh > 1 ? `${readyCount}/${totalCh} chapters ready` : "";

  if (totalCh > 1 && readyCount >= 2) {
    el("btn-download-merged").classList.remove("hidden");
    el("btn-download-zip").classList.remove("hidden");
  } else {
    el("btn-download-merged").classList.add("hidden");
    el("btn-download-zip").classList.add("hidden");
  }
}

function renderChapterQueue() {
  const sec = el("chapter-queue-section");
  const list = el("chapter-queue-list");
  if (!state.project || state.project.chapters.length <= 1) {
    sec.classList.add("hidden");
    return;
  }
  sec.classList.remove("hidden");
  list.innerHTML = "";

  const readyCount = state.project.chapters.filter((c) => c.status === "ready").length;
  el("queue-summary").textContent = `${readyCount} of ${state.project.chapters.length} chapters ready · Saved automatically in browser storage`;

  for (const ch of state.project.chapters) {
    const row = document.createElement("div");
    row.className = `chapter-row${ch.status === "working" ? " is-active" : ""}${ch.status === "ready" ? " is-ready" : ""}`;

    const pillClass =
      ch.status === "ready" ? "pill is-ready" : ch.status === "working" ? "pill is-working" : "pill";
    const pillLabel =
      ch.status === "ready"
        ? `Ready · ${(ch.durationSec / 60).toFixed(1)}m`
        : ch.status === "working"
        ? "Synthesizing..."
        : "Queued";

    row.innerHTML = `
      <div class="chapter-meta">
        <strong></strong>
        <span></span>
      </div>
      <div class="action-links" style="align-items:center;">
        <span class="${pillClass}">${pillLabel}</span>
      </div>
    `;
    row.querySelector("strong").textContent = `Chapter ${ch.index + 1} · ${ch.title}`;
    row.querySelector("span").textContent = `${ch.words.toLocaleString()} words`;

    if (ch.status === "ready" && ch.mp3Url) {
      const actions = row.querySelector(".action-links");
      const playBtn = document.createElement("button");
      playBtn.type = "button";
      playBtn.className = "btn-secondary";
      playBtn.style.padding = "6px 12px";
      playBtn.textContent = state.playingChapterIdx === ch.index ? "Playing" : "Play";
      playBtn.addEventListener("click", () => {
        updateResultCardForChapter(ch.index, true);
        el("result-audio-player").play().catch(() => {});
      });

      const dlLink = document.createElement("a");
      dlLink.className = "link-btn";
      dlLink.style.padding = "6px 12px";
      dlLink.href = ch.mp3Url;
      dlLink.download = `${String(ch.index + 1).padStart(2, "0")}_${slugify(ch.title)}.mp3`;
      dlLink.textContent = "MP3";

      actions.appendChild(playBtn);
      actions.appendChild(dlLink);
    }

    list.appendChild(row);
  }
}

function showRestoreBanner(proj, customMsg) {
  const ready = proj.chapters.filter((c) => c.status === "ready").length;
  const total = proj.chapters.length;
  el("saved-project-title").textContent = `Saved Project: ${proj.title} (${ready}/${total} chapters ready)`;
  el("saved-project-detail").textContent =
    customMsg ||
    (ready < total
      ? "Click Resume to finish generating the remaining chapters from where you left off."
      : "All chapters were preserved in your browser and are ready to play or download.");
  if (ready < total) {
    el("btn-resume-saved").classList.remove("hidden");
  } else {
    el("btn-resume-saved").classList.add("hidden");
  }
  el("saved-project-banner").classList.remove("hidden");
}

async function restoreSavedProjectOnBoot() {
  const saved = await loadProjectFromIdb();
  if (!saved || !saved.chapters || !saved.chapters.length) return;
  const hasAnyReady = saved.chapters.some((c) => c.status === "ready" && c.mp3Blob);
  if (!hasAnyReady) return;

  for (const ch of saved.chapters) {
    if (ch.mp3Blob) {
      ch.mp3Url = URL.createObjectURL(ch.mp3Blob);
    }
  }
  state.project = saved;
  el("book-title").value = saved.title || "";
  el("manuscript-text").value = saved.rawText || "";
  if ([...el("narrator-voice").options].some((o) => o.value === saved.narrator)) {
    el("narrator-voice").value = saved.narrator;
    onNarratorChanged();
  }
  if ([...el("quote-voice").options].some((o) => o.value === saved.quoteVoice)) {
    el("quote-voice").value = saved.quoteVoice;
  }
  el("auto-dialogue-toggle").checked = saved.autoDialogue !== false;
  if (saved.speed) {
    el("speed-slider").value = Number(saved.speed).toFixed(2);
    el("speed-readout").textContent = `${Number(saved.speed).toFixed(2)}x`;
  }

  updateWordStats();
  renderChapterQueue();
  const firstReadyIdx = saved.chapters.findIndex((c) => c.status === "ready" && c.mp3Url);
  if (firstReadyIdx >= 0) {
    updateResultCardForChapter(firstReadyIdx, false);
  }
  showRestoreBanner(saved);
}

// ---------------------------------------------------------------------------
// Download All Chapters (.zip) & Full Merged Book (.mp3)
// ---------------------------------------------------------------------------
async function downloadChaptersZip() {
  if (!state.project) return;
  const ready = state.project.chapters.filter((c) => c.status === "ready" && c.mp3Blob);
  if (!ready.length) return;

  const btn = el("btn-download-zip");
  const orig = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Building ZIP...";
  try {
    const JSZipMod = await import("https://cdn.jsdelivr.net/npm/jszip@3.10.1/+esm");
    const JSZip = JSZipMod.default || JSZipMod;
    const zip = new JSZip();
    for (const ch of ready) {
      const fname = `${String(ch.index + 1).padStart(2, "0")}_${slugify(ch.title)}.mp3`;
      zip.file(fname, ch.mp3Blob);
    }
    const zipBlob = await zip.generateAsync({ type: "blob" });
    triggerBlobDownload(zipBlob, `${slugify(state.project.title)}-chapters.zip`);
  } finally {
    btn.disabled = false;
    btn.textContent = orig;
  }
}

function downloadMergedBookMp3() {
  if (!state.project) return;
  const ready = state.project.chapters.filter((c) => c.status === "ready" && c.mp3Blob);
  if (!ready.length) return;
  // Concatenate raw CBR 128 kbps MPEG frames cleanly into a single universal MP3 file
  const merged = new Blob(
    ready.map((c) => c.mp3Blob),
    { type: "audio/mpeg" }
  );
  triggerBlobDownload(merged, `${slugify(state.project.title)}-complete.mp3`);
}

// ---------------------------------------------------------------------------
// Audiobook Library & Podcast Feed Loader
// ---------------------------------------------------------------------------
async function loadAudiobookLibrary() {
  const grid = el("library-grid");
  try {
    const resp = await fetch("./library.json", { cache: "no-store" });
    if (!resp.ok) throw new Error("Library catalog pending");
    const data = await resp.json();
    const books = data.books || [];
    if (!books.length) {
      grid.innerHTML = '<p class="mono-stat">No library audiobooks published yet.</p>';
      return;
    }
    grid.innerHTML = "";
    for (const b of books) {
      const card = document.createElement("article");
      card.className = "library-item";
      card.innerHTML = `
        <div class="sheet-header" style="margin-bottom:6px;">
          <h3></h3>
          <span class="mono-stat"></span>
        </div>
        <p></p>
        <audio class="audio-player" controls preload="none"></audio>
        <div class="action-links"></div>
      `;
      card.querySelector("h3").textContent = b.title;
      card.querySelector(".mono-stat").textContent = `${b.duration || ""} · ${b.voices || ""}`;
      card.querySelector("p").textContent = b.description || "";
      const audio = card.querySelector("audio");
      audio.src = b.mp3Url || b.m4bUrl;

      const links = card.querySelector(".action-links");
      if (b.m4bUrl) {
        const aM4b = document.createElement("a");
        aM4b.className = "link-btn";
        aM4b.href = b.m4bUrl;
        aM4b.textContent = "Download Chaptered .M4B";
        links.appendChild(aM4b);
      }
      if (b.mp3Url) {
        const aMp3 = document.createElement("a");
        aMp3.className = "link-btn is-outline";
        aMp3.href = b.mp3Url;
        aMp3.textContent = "Download Full .MP3";
        links.appendChild(aMp3);
      }
      if (b.driveUrl) {
        const aDrv = document.createElement("a");
        aDrv.className = "link-btn is-outline";
        aDrv.href = b.driveUrl;
        aDrv.target = "_blank";
        aDrv.rel = "noopener";
        aDrv.textContent = "Open in Google Drive";
        links.appendChild(aDrv);
      }
      grid.appendChild(card);
    }
  } catch (_e) {
    grid.innerHTML =
      '<p class="mono-stat">Mastered research audiobooks are being uploaded to the library catalog.</p>';
  }
}

// ---------------------------------------------------------------------------
// UI Dropdowns, Previews & Event Handlers
// ---------------------------------------------------------------------------
function populateDropdowns(preferredId) {
  const narrSel = el("narrator-voice");
  const quoteSel = el("quote-voice");
  const blend1 = el("blend-v1");
  const blend2 = el("blend-v2");
  const keepId = preferredId || narrSel.value || "hifi-british-phil";
  const keepQuote = quoteSel.value || "tudor-court-herald";

  narrSel.innerHTML = "";
  quoteSel.innerHTML = '<option value="none">Same as Main Narrator</option>';
  blend1.innerHTML = "";
  blend2.innerHTML = "";

  const customEntries = Object.entries(state.customVoices);
  if (customEntries.length > 0) {
    const ogCustom = document.createElement("optgroup");
    ogCustom.label = "Your Saved Custom Voices";
    const ogCustomQ = document.createElement("optgroup");
    ogCustomQ.label = "Your Saved Custom Voices";
    for (const [id, meta] of customEntries) {
      const o = new Option(meta.label, id);
      o.dataset.desc = meta.desc || "Custom voice preset";
      o.dataset.speed = meta.speed || 0.93;
      ogCustom.appendChild(o);
      ogCustomQ.appendChild(new Option(meta.label, id));
    }
    narrSel.appendChild(ogCustom);
    quoteSel.appendChild(ogCustomQ);
  }

  for (const grp of VOICE_CATALOG) {
    const og1 = document.createElement("optgroup");
    og1.label = grp.group;
    const og2 = document.createElement("optgroup");
    og2.label = grp.group;

    for (const v of grp.voices) {
      const opt = new Option(v.label, v.id);
      opt.dataset.desc = v.desc;
      opt.dataset.speed = v.speed;
      og1.appendChild(opt);
      og2.appendChild(new Option(v.label, v.id));

      if (v.blendable) {
        blend1.appendChild(new Option(v.label, v.id));
        blend2.appendChild(new Option(v.label, v.id));
      }
    }
    narrSel.appendChild(og1);
    quoteSel.appendChild(og2);
  }

  if ([...narrSel.options].some((o) => o.value === keepId)) {
    narrSel.value = keepId;
  }
  if ([...quoteSel.options].some((o) => o.value === keepQuote)) {
    quoteSel.value = keepQuote;
  }
  if (blend2.options.length > 2) blend2.selectedIndex = 2;
  onNarratorChanged();
}

function onNarratorChanged() {
  const sel = el("narrator-voice");
  const opt = sel.options[sel.selectedIndex];
  if (!opt) return;
  el("narrator-desc").textContent = opt.dataset.desc || "";
  const spd = parseFloat(opt.dataset.speed || "0.91");
  el("speed-slider").value = spd.toFixed(2);
  el("speed-readout").textContent = `${spd.toFixed(2)}x`;
}

function updateWordStats() {
  const txt = el("manuscript-text").value.trim();
  const words = txt ? txt.split(/\s+/).length : 0;
  const chs = txt ? splitManuscriptIntoChapters(txt, "Audio").length : 1;
  const mins = words ? Math.max(0.1, Math.round((words / 148) * 10) / 10) : 0;
  const secLabel = chs > 1 ? `${chs} chapters` : "1 section";
  el("word-stats").textContent = `${words.toLocaleString()} words · ${secLabel} · ~${mins} min`;
}

function requestPreview(voice, speed, text, buttonEl, audioEl) {
  const reqId = `prev_${Date.now()}_${Math.random()}`;
  const orig = buttonEl.textContent;
  buttonEl.disabled = true;
  buttonEl.textContent = state.engineReady ? "Synthesizing..." : "Loading Model...";

  const sample =
    text ||
    "In the quiet warmth of an autumn evening, a thoughtful narrator knows precisely where to pause, and how to let every word breathe.";

  const p = new Promise((resolve, reject) => {
    state.previewCallbacks.set(reqId, { resolve, reject });
  });

  state.worker.postMessage({
    type: "preview",
    requestId: reqId,
    voice,
    speed: speed || 0.93,
    text: normalizeSpokenProse(sample, state.lexicon),
  });

  p.then((res) => {
    const mp3Blob = encodeMp3Blob(res.pcm, res.sampleRate);
    audioEl.src = URL.createObjectURL(mp3Blob);
    audioEl.classList.remove("hidden");
    audioEl.play().catch(() => {});
  })
    .catch((err) => alert("Preview failed: " + err.message))
    .finally(() => {
      buttonEl.disabled = false;
      buttonEl.textContent = orig;
    });
}

function showError(msg) {
  const b = el("job-error-banner");
  b.textContent = msg;
  b.classList.remove("hidden");
}

function stopJobTimer() {
  if (state.elapsedTimer) {
    clearInterval(state.elapsedTimer);
    state.elapsedTimer = null;
  }
}

function renderSessionShelf() {
  const shelf = el("recent-shelf");
  const list = el("recent-list");
  if (!state.sessionCreations.length) {
    shelf.classList.add("hidden");
    return;
  }
  shelf.classList.remove("hidden");
  list.innerHTML = "";
  for (const item of state.sessionCreations) {
    const row = document.createElement("div");
    row.className = "history-row";
    row.innerHTML = `
      <div class="history-meta">
        <strong></strong>
        <span></span>
      </div>
      <div class="action-links">
        <audio controls preload="metadata" src="${item.mp3Url}" style="height:34px; max-width:240px;"></audio>
        <a class="link-btn" href="${item.mp3Url}" download="${item.mp3Name}">Download MP3</a>
      </div>
    `;
    row.querySelector("strong").textContent = item.title;
    row.querySelector("span").textContent = `${item.voice} · ${item.mins} min`;
    list.appendChild(row);
  }
}

function renderLexiconTable() {
  const tbody = el("lexicon-tbody");
  tbody.innerHTML = "";
  for (const [word, pron] of Object.entries(state.lexicon)) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td><strong></strong></td><td><code></code></td><td><button type="button" class="btn-secondary" style="padding:4px 10px;font-size:0.78rem;">Delete</button></td>`;
    tr.querySelector("strong").textContent = word;
    tr.querySelector("code").textContent = pron;
    tr.querySelector("button").addEventListener("click", () => {
      delete state.lexicon[word];
      saveStoredJson(STORAGE_LEX_KEY, state.lexicon);
      renderLexiconTable();
    });
    tbody.appendChild(tr);
  }
}

function wireEvents() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-selected", active ? "true" : "false");
      });
      document.querySelectorAll(".tab-panel").forEach((p) => {
        p.classList.toggle("is-active", p.id === `panel-${target}`);
      });
    });
  });

  el("narrator-voice").addEventListener("change", onNarratorChanged);
  el("speed-slider").addEventListener("input", () => {
    el("speed-readout").textContent = `${parseFloat(el("speed-slider").value).toFixed(2)}x`;
  });
  el("manuscript-text").addEventListener("input", updateWordStats);

  const handleDoc = async (file) => {
    if (!file) return;
    el("uploaded-doc-badge").classList.remove("hidden");
    el("uploaded-doc-label").textContent = `Extracting text from ${file.name}...`;
    try {
      const text = await extractFileText(file);
      el("manuscript-text").value = text;
      if (!el("book-title").value.trim()) {
        el("book-title").value = file.name.replace(/\.[^.]+$/, "");
      }
      const words = text.trim() ? text.trim().split(/\s+/).length : 0;
      const chs = splitManuscriptIntoChapters(text, file.name).length;
      el("uploaded-doc-label").textContent = `Loaded: ${file.name} (${words.toLocaleString()} words · ${chs} chapter${chs === 1 ? "" : "s"})`;
      updateWordStats();
    } catch (err) {
      el("uploaded-doc-badge").classList.add("hidden");
      showError("Could not read file: " + err.message);
    }
  };

  el("doc-file-input").addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) handleDoc(e.target.files[0]);
  });

  const wireDrop = (zone, cb) => {
    ["dragenter", "dragover"].forEach((ev) =>
      zone.addEventListener(ev, (e) => {
        e.preventDefault();
        zone.classList.add("is-dragover");
      })
    );
    ["dragleave", "drop"].forEach((ev) =>
      zone.addEventListener(ev, (e) => {
        e.preventDefault();
        zone.classList.remove("is-dragover");
      })
    );
    zone.addEventListener("drop", (e) => {
      if (e.dataTransfer?.files?.[0]) cb(e.dataTransfer.files[0]);
    });
  };
  wireDrop(el("doc-dropzone"), handleDoc);

  el("btn-clear-doc").addEventListener("click", () => {
    el("doc-file-input").value = "";
    el("manuscript-text").value = "";
    el("uploaded-doc-badge").classList.add("hidden");
    updateWordStats();
  });

  el("btn-preview-narrator").addEventListener("click", () => {
    requestPreview(
      el("narrator-voice").value,
      parseFloat(el("speed-slider").value),
      null,
      el("btn-preview-narrator"),
      el("narrator-preview-audio")
    );
  });

  el("btn-generate").addEventListener("click", startGeneration);
  el("btn-cancel").addEventListener("click", () => {
    state.pauseRequested = true;
    state.worker.postMessage({ type: "cancel" });
  });

  el("btn-resume-saved").addEventListener("click", () => {
    el("saved-project-banner").classList.add("hidden");
    runNextQueuedChapter(true);
  });

  el("btn-clear-saved").addEventListener("click", async () => {
    await clearProjectFromIdb();
    state.project = null;
    el("saved-project-banner").classList.add("hidden");
    el("chapter-queue-section").classList.add("hidden");
    el("job-result-card").classList.add("hidden");
  });

  el("btn-download-zip").addEventListener("click", downloadChaptersZip);
  el("btn-download-merged").addEventListener("click", downloadMergedBookMp3);

  // Tab 2A: Visual Mixer
  const currentFormula = () => {
    const v1 = el("blend-v1").value;
    const v2 = el("blend-v2").value;
    const w1 = (parseInt(el("blend-ratio").value, 10) / 100).toFixed(2);
    const w2 = (1 - parseFloat(w1)).toFixed(2);
    return v1 === v2 ? v1 : `${v1}:${w1}+${v2}:${w2}`;
  };

  el("blend-ratio").addEventListener("input", () => {
    const r = parseInt(el("blend-ratio").value, 10);
    el("blend-ratio-label").textContent = `${r}% Primary / ${100 - r}% Secondary`;
  });
  el("blend-speed").addEventListener("input", () => {
    el("blend-speed-label").textContent = `${parseFloat(el("blend-speed").value).toFixed(2)}x`;
  });
  el("btn-preview-blend").addEventListener("click", () => {
    requestPreview(
      currentFormula(),
      parseFloat(el("blend-speed").value),
      null,
      el("btn-preview-blend"),
      el("blend-preview-audio")
    );
  });

  el("btn-save-blend").addEventListener("click", () => {
    const name = el("blend-name").value.trim();
    const banner = el("blend-status");
    if (!name) {
      banner.textContent = "Please give your mixed voice a name first.";
      banner.className = "status-banner is-error";
      return;
    }
    const id = `custom-${slugify(name)}`;
    const formula = currentFormula();
    const speed = parseFloat(el("blend-speed").value);
    const lang = formula.startsWith("a") || formula.includes("hifi-american") || formula.includes("transatlantic") ? "a" : "b";
    state.customVoices[id] = {
      label: `${name} (Custom Mix)`,
      formula,
      lang,
      speed,
      desc: `Custom voice mix (${formula})`,
    };
    saveStoredJson(STORAGE_VOICES_KEY, state.customVoices);
    syncCustomPresetsToWorker();
    populateDropdowns(id);
    banner.textContent = `Saved "${name}"! Selected in Create Audio.`;
    banner.className = "status-banner is-success";
  });

  // Tab 2B: Match Voice From Audio Clip
  const handleAudioClip = (file) => {
    if (!file) return;
    state.selectedAudioFile = file;
    el("audio-drop-label").textContent = `Selected: ${file.name}`;
    if (!el("custom-voice-name").value.trim()) {
      el("custom-voice-name").value = file.name.replace(/\.[^.]+$/, "").slice(0, 26);
    }
  };
  el("voice-file-input").addEventListener("change", (e) => {
    if (e.target.files?.[0]) handleAudioClip(e.target.files[0]);
  });
  wireDrop(el("audio-dropzone"), handleAudioClip);

  el("btn-build-voice").addEventListener("click", async () => {
    const banner = el("clone-status");
    if (!state.selectedAudioFile) {
      banner.textContent = "Please choose an audio clip (.mp3, .wav, .m4a) first.";
      banner.className = "status-banner is-error";
      return;
    }
    const name = el("custom-voice-name").value.trim() || "Matched Narrator";
    const accent = el("custom-voice-accent").value;
    el("btn-build-voice").disabled = true;
    banner.className = "status-banner";
    banner.textContent = "Analyzing speaker pitch, resonance & cadence...";
    try {
      const matched = await matchVoiceFromAudioFile(state.selectedAudioFile, accent);
      const id = `matched-${slugify(name)}`;
      state.customVoices[id] = {
        label: `${name} (Matched ~${matched.medianF0} Hz)`,
        formula: matched.formula,
        lang: matched.lang,
        speed: matched.speed,
        desc: `Matched to ${state.selectedAudioFile.name} (~${matched.medianF0} Hz pitch)`,
      };
      saveStoredJson(STORAGE_VOICES_KEY, state.customVoices);
      syncCustomPresetsToWorker();
      populateDropdowns(id);
      banner.className = "status-banner is-success";
      banner.textContent = `Created "${name}" (~${matched.medianF0} Hz)! Generating voice preview...`;
      requestPreview(id, matched.speed, null, el("btn-build-voice"), el("clone-preview-audio"));
    } catch (err) {
      banner.className = "status-banner is-error";
      banner.textContent = "Audio analysis error: " + err.message;
    } finally {
      el("btn-build-voice").disabled = false;
    }
  });

  // Tab 3: Pronunciations
  el("btn-test-lex").addEventListener("click", () => {
    const pron = el("lex-phonetic").value.trim() || el("lex-word").value.trim();
    if (!pron) return;
    requestPreview(
      el("narrator-voice").value,
      parseFloat(el("speed-slider").value),
      `Here is how ${pron} sounds in a natural sentence.`,
      el("btn-test-lex"),
      el("lex-preview-audio")
    );
  });

  el("btn-save-lex").addEventListener("click", () => {
    const word = el("lex-word").value.trim();
    const pron = el("lex-phonetic").value.trim();
    const banner = el("lex-status");
    if (!word || !pron) {
      banner.textContent = "Enter both the written word and how it should sound.";
      banner.className = "status-banner is-error";
      return;
    }
    state.lexicon[word] = pron;
    saveStoredJson(STORAGE_LEX_KEY, state.lexicon);
    el("lex-word").value = "";
    el("lex-phonetic").value = "";
    renderLexiconTable();
    banner.textContent = `Saved pronunciation: "${word}" → "${pron}"`;
    banner.className = "status-banner is-success";
  });

  // Tab 4: Podcast RSS copy
  el("btn-copy-rss").addEventListener("click", async () => {
    const rssUrl = new URL("./podcast.xml", window.location.href).href;
    try {
      await navigator.clipboard.writeText(rssUrl);
    } catch (_e) {}
    const b = el("rss-copied-banner");
    b.textContent = `Copied Podcast Feed URL: ${rssUrl} — Paste into Apple Podcasts ("Follow a Show by URL") or Pocket Casts!`;
    b.classList.remove("hidden");
  });
}

// Boot application
populateDropdowns();
renderLexiconTable();
wireEvents();
initWorker();
restoreSavedProjectOnBoot();
loadAudiobookLibrary();
