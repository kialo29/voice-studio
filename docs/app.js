/**
 * Voice Studio — Standalone Browser Audiobook & Voice App (`docs/app.js`)
 *
 * Runs 100% client-side on GitHub Pages (`https://kialo29.github.io/voice-studio/`):
 *   - Parses `.txt`, `.md`, `.epub` (`JSZip`), and `.pdf` (`pdf.js`) locally
 *   - Applies human spoken text normalization & calibrated audiobook breath pauses
 *   - Synthesizes via `docs/worker.js` (WebGPU `fp32` / WASM `q8`)
 *   - Encodes downloadable `.mp3` (`lamejs`) and lossless `.wav` right in the browser
 */

const VOICE_CATALOG = [
  {
    group: "Studio Human-Trained Voices (Recommended)",
    voices: [
      {
        id: "hifi-british-phil",
        label: "Phil Benson — British Studio Narrator",
        speed: 0.91,
        desc: "Trained on 44.1 kHz studio recordings · Warm, measured British RP baritone",
        blendable: true,
      },
      {
        id: "buffett-documentary",
        label: "Buffett Documentary Host (Fitted From Your Drive MP3)",
        speed: 0.94,
        desc: "Custom fast voicepack fitted to your uploaded Warren Buffett documentary narrator",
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
  Pontefract: "Ponte fract",
  "et al.": "and colleagues",
};

const STORAGE_LEX_KEY = "vs_custom_lexicon_v1";
const STORAGE_VOICES_KEY = "vs_custom_voices_v1";

const el = (id) => document.getElementById(id);

const state = {
  worker: null,
  engineReady: false,
  customVoices: loadStoredJson(STORAGE_VOICES_KEY, {}),
  lexicon: loadStoredJson(STORAGE_LEX_KEY, DEFAULT_LEXICON),
  selectedAudioFile: null,
  activeJobId: null,
  jobStartMs: 0,
  elapsedTimer: null,
  previewCallbacks: new Map(),
  sessionCreations: [],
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
// Human Spoken Text Normalizer & Breath-Group Cadence Planner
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
  // Strip Markdown bold/italics/links cleanly while preserving text
  s = s.replace(/\[([^\]]+)\]\([^)]+\)/g, "$1");
  s = s.replace(/\*{1,3}([^*]+)\*{1,3}/g, "$1");
  s = s.replace(/(?<!\w)_([^_]+)_(?!\w)/g, "$1");

  // Apply custom pronunciation dictionary
  for (const [word, pron] of Object.entries(lexicon || {})) {
    if (!word) continue;
    const escaped = word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    s = s.replace(new RegExp(`\\b${escaped}\\b`, "gi"), pron);
  }

  // Monarch ordinals: Henry VIII -> Henry the Eighth
  s = s.replace(
    /\b(Henry|Edward|Elizabeth|Mary|James|Charles|Richard|William|George|Philip|Louis|John|Pius|Leo)\s+(VIII|VII|III|IV|VI|IX|II|V|X|I)\b/g,
    (_, name, rom) => `${name} ${ROMAN_ORD[rom] || rom}`
  );

  // Year spans: 1536–37 -> 1536 to 1537
  s = s.replace(/\b(1\d)(\d{2})\s*[–—-]\s*(\d{2})\b/g, "$1$2 to $1$3");
  s = s.replace(/\b(\d{4})\s*[–—]\s*(\d{4})\b/g, "$1 to $2");

  // Decades: 1530s -> fifteen thirties
  s = s.replace(/\b(1[1-9])(\d0)s\b/g, (_, c, d) => `${c} ${DECADE_WORDS[d] || d + "s"}`);

  // Saint abbreviations: St Mary -> Saint Mary
  s = s.replace(/\bSt\.?\s+([A-Z][a-z]+)\b/g, "Saint $1");

  // Currencies: £1,900k -> 1.9 million pounds
  s = s.replace(/([£$€])(\d[\d,.]*)\s*([kmb])\b/gi, (_, sym, numStr, suf) => {
    const unit = sym === "£" ? "pounds" : sym === "€" ? "euros" : "dollars";
    const val = parseFloat(numStr.replace(/,/g, ""));
    const sl = suf.toLowerCase();
    if (sl === "k" && val >= 1000) return `${+(val / 1000).toFixed(2)} million ${unit}`;
    const scale = sl === "k" ? "thousand" : sl === "m" ? "million" : "billion";
    return `${val} ${scale} ${unit}`;
  });

  // De-mash non-number compound hyphens (sixteenth-century -> sixteenth century)
  s = s.replace(
    /\b(?!twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)([A-Za-z]{3,})-([A-Za-z]{3,})\b/gi,
    "$1 $2"
  );

  return s.replace(/\s+/g, " ").trim();
}

function splitParagraphIntoBreathChunks(text, paraPauseMs) {
  const sentences = text
    .split(/(?<=[.!?]["'”’)]*)\s+/)
    .map((x) => x.trim())
    .filter(Boolean);

  const result = [];
  sentences.forEach((sent, sIdx) => {
    const isLastSent = sIdx === sentences.length - 1;
    // Split very long clauses gently on em-dash, semicolon, or colon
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

function planManuscriptChunks(rawManuscript, narratorVoice, quoteVoice, baseSpeed, lexicon) {
  const blocks = rawManuscript
    .replace(/\r\n/g, "\n")
    .split(/\n{2,}/)
    .map((b) => b.trim())
    .filter(Boolean);

  const chunks = [];
  for (const block of blocks) {
    const isHeading = /^#{1,4}\s+/.test(block);
    const isQuote = block.startsWith(">");
    const cleanRaw = block
      .replace(/^#{1,4}\s+/, "")
      .replace(/^>\s?/gm, "")
      .trim();

    const norm = normalizeSpokenProse(cleanRaw, lexicon);
    if (!norm) continue;

    if (isHeading) {
      const hTxt = /[.!?]$/.test(norm) ? norm : `${norm}.`;
      chunks.push({
        text: hTxt,
        voice: narratorVoice,
        speed: Math.max(0.84, +(baseSpeed * 0.95).toFixed(2)),
        pauseMs: 1280,
      });
      continue;
    }

    const chosenVoice = isQuote && quoteVoice && quoteVoice !== "none" ? quoteVoice : narratorVoice;
    const paraPause = isQuote ? 1280 : 1180;
    const breathItems = splitParagraphIntoBreathChunks(norm, paraPause);
    for (const bi of breathItems) {
      chunks.push({
        text: bi.text,
        voice: chosenVoice,
        speed: baseSpeed,
        pauseMs: bi.pauseMs,
      });
    }
  }
  return chunks;
}

// ---------------------------------------------------------------------------
// MP3 (`lamejs`) & Lossless WAV Encoders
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

    // Track voiced F0 on active 30ms frames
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
      if (medianF0 < 120) formula = "hifi-british-phil:0.65+bm_lewis:0.35";
      else if (brightness > 0.42) formula = "buffett-documentary:0.65+bm_daniel:0.35";
      else formula = "hifi-british-phil:0.70+bm_fable:0.30";
      speed = 0.93;
    } else if (!isFemale && accentLang === "a") {
      if (medianF0 < 118) formula = "hifi-american-john:0.60+am_onyx:0.40";
      else formula = "hifi-american-john:0.65+am_michael:0.35";
      speed = 0.95;
    } else if (isFemale && accentLang === "b") {
      formula = brightness > 0.45 ? "bf_emma:0.65+hifi-storyteller-cori:0.35" : "hifi-storyteller-cori:0.70+bf_isabella:0.30";
      speed = 0.93;
    } else {
      formula = brightness > 0.45 ? "af_heart:0.70+af_sarah:0.30" : "af_heart:0.65+af_nicole:0.35";
      speed = 0.93;
    }

    return { formula, speed, medianF0: Math.round(medianF0), lang: accentLang };
  } finally {
    ctx.close().catch(() => {});
  }
}

// ---------------------------------------------------------------------------
// Worker Initialization & Messaging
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
      el("job-step-label").textContent = msg.stepText || "Synthesizing...";
      el("job-pct-label").textContent = `${msg.pct || 0}%`;
      el("job-progress-fill").style.width = `${Math.max(4, msg.pct || 0)}%`;
    } else if (msg.type === "job_done" && msg.jobId === state.activeJobId) {
      finishJobSuccess(msg);
    } else if (msg.type === "job_cancelled") {
      stopJobTimer();
      el("btn-generate").disabled = false;
      el("btn-cancel").classList.add("hidden");
      el("job-progress-panel").classList.add("hidden");
    } else if ((msg.type === "job_error" || msg.type === "error") && state.activeJobId) {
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
// UI Wiring
// ---------------------------------------------------------------------------
function populateDropdowns(preferredId) {
  const narrSel = el("narrator-voice");
  const quoteSel = el("quote-voice");
  const blend1 = el("blend-v1");
  const blend2 = el("blend-v2");
  const keepId = preferredId || narrSel.value || "hifi-british-phil";

  narrSel.innerHTML = "";
  quoteSel.innerHTML = '<option value="none">Same as Main Narrator</option>';
  blend1.innerHTML = "";
  blend2.innerHTML = "";

  // Custom user-saved voices first if any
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
  if (blend2.options.length > 2) blend2.selectedIndex = 2;
  onNarratorChanged();
}

function onNarratorChanged() {
  const sel = el("narrator-voice");
  const opt = sel.options[sel.selectedIndex];
  if (!opt) return;
  el("narrator-desc").textContent = opt.dataset.desc || "";
  const spd = parseFloat(opt.dataset.speed || "0.92");
  el("speed-slider").value = spd.toFixed(2);
  el("speed-readout").textContent = `${spd.toFixed(2)}x`;
}

function updateWordStats() {
  const txt = el("manuscript-text").value.trim();
  const words = txt ? txt.split(/\s+/).length : 0;
  const mins = words ? Math.max(0.1, Math.round((words / 148) * 10) / 10) : 0;
  el("word-stats").textContent = `${words.toLocaleString()} words · ~${mins} min audio`;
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

function startGeneration() {
  el("job-error-banner").classList.add("hidden");
  el("job-result-card").classList.add("hidden");

  const rawText = el("manuscript-text").value.trim();
  if (!rawText) {
    showError("Please paste some text or upload a .txt, .md, .epub, or .pdf file first.");
    return;
  }

  const narrator = el("narrator-voice").value;
  const quoteV = el("quote-voice").value;
  const speed = parseFloat(el("speed-slider").value);
  const chunks = planManuscriptChunks(rawText, narrator, quoteV, speed, state.lexicon);

  if (!chunks.length) {
    showError("No speakable sentences found in text.");
    return;
  }

  const jobId = `job_${Date.now()}`;
  state.activeJobId = jobId;
  state.jobStartMs = Date.now();

  el("btn-generate").disabled = true;
  el("btn-cancel").classList.remove("hidden");
  el("job-progress-panel").classList.remove("hidden");
  el("job-step-label").textContent = state.engineReady
    ? `Starting (${chunks.length} breath groups)...`
    : "Downloading neural voice engine (one-time setup, cached in browser)...";
  el("job-pct-label").textContent = "2%";
  el("job-progress-fill").style.width = "3%";
  el("job-elapsed-label").textContent = "Elapsed: 0s";

  stopJobTimer();
  state.elapsedTimer = setInterval(() => {
    const sec = Math.floor((Date.now() - state.jobStartMs) / 1000);
    el("job-elapsed-label").textContent = `Elapsed: ${sec}s`;
  }, 500);

  state.worker.postMessage({
    type: "synthesize_batch",
    jobId,
    chunks,
  });
}

function finishJobSuccess(msg) {
  stopJobTimer();
  el("btn-generate").disabled = false;
  el("btn-cancel").classList.add("hidden");
  el("job-progress-panel").classList.add("hidden");

  const title = el("book-title").value.trim() || "Studio Audio";
  const baseSlug = slugify(title);
  const mp3Blob = encodeMp3Blob(msg.pcm, msg.sampleRate);
  const wavBlob = encodeWavBlob(msg.pcm, msg.sampleRate);
  const mp3Url = URL.createObjectURL(mp3Blob);
  const wavUrl = URL.createObjectURL(wavBlob);

  const mins = (msg.durationSec / 60).toFixed(1);
  el("result-title").textContent = `${title} (${mins} min)`;
  el("result-audio-player").src = mp3Url;

  const dlMp3 = el("result-download-mp3");
  dlMp3.href = mp3Url;
  dlMp3.download = `${baseSlug}.mp3`;
  dlMp3.textContent = `Download MP3 (${baseSlug}.mp3)`;

  const dlWav = el("result-download-wav");
  dlWav.href = wavUrl;
  dlWav.download = `${baseSlug}.wav`;

  el("job-result-card").classList.remove("hidden");

  state.sessionCreations.unshift({
    title,
    voice: el("narrator-voice").options[el("narrator-voice").selectedIndex]?.text || el("narrator-voice").value,
    mins,
    mp3Url,
    mp3Name: `${baseSlug}.mp3`,
  });
  renderSessionShelf();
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
  // Tabs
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

  // Document file upload / drop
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
      el("uploaded-doc-label").textContent = `Loaded: ${file.name} (${words.toLocaleString()} words)`;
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
    state.worker.postMessage({ type: "cancel" });
  });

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
    const lang = formula.startsWith("a") || formula.includes("hifi-american") ? "a" : "b";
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
}

// Boot application
populateDropdowns();
renderLexiconTable();
wireEvents();
initWorker();
