/**
 * Voice Studio v2 — Background Neural Synthesis Web Worker (`docs/worker.js`)
 *
 * Runs `Kokoro-82M` (`onnx-community/Kokoro-82M-v1.0-ONNX`) directly in the user's browser
 * using WebGPU (`fp32` GPU acceleration) with seamless fallback to multi-core WASM (`q8`).
 *
 * v2 Upgrades:
 *   - 9 Studio-Trained `.bin` voicepacks (`hifi-british-phil`, `buffett-deep-v2`,
 *     `buffett-documentary`, `hifi-american-john`, `hifi-storyteller-cori`,
 *     `ancient-chronicler`, `tudor-court-herald`, `velvet-nocturne`, `transatlantic-anchor`)
 *   - Live `currentText` sentence read-along progress events for multi-chapter queue rendering
 *   - Warm narrative style floor (`styleIdx >= 75`) + -66 dBFS analog room tone breath pauses
 */

import { KokoroTTS } from "https://cdn.jsdelivr.net/npm/kokoro-js@1.2.1/dist/kokoro.web.js";

const MODEL_ID = "onnx-community/Kokoro-82M-v1.0-ONNX";
const HF_VOICES_BASE = "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/voices";
const SAMPLE_RATE = 24000;
const STYLE_DIM = 256;
const MIN_NARRATIVE_STYLE_IDX = 75;

const LOCAL_TRAINED_BINS = {
  "hifi-british-phil": { file: "./voices/hifi-british-phil.bin", lang: "b" },
  "buffett-deep-v2": { file: "./voices/buffett-deep-v2.bin", lang: "b" },
  "buffett-documentary": { file: "./voices/buffett-documentary.bin", lang: "b" },
  "hifi-american-john": { file: "./voices/hifi-american-john.bin", lang: "a" },
  "hifi-storyteller-cori": { file: "./voices/hifi-storyteller-cori.bin", lang: "b" },
  "ancient-chronicler": { file: "./voices/ancient-chronicler.bin", lang: "b" },
  "tudor-court-herald": { file: "./voices/tudor-court-herald.bin", lang: "b" },
  "velvet-nocturne": { file: "./voices/velvet-nocturne.bin", lang: "b" },
  "transatlantic-anchor": { file: "./voices/transatlantic-anchor.bin", lang: "a" },
};

const BUILTIN_PRESETS = {
  "oxford-narrator": { formula: "bm_george:0.65+bm_fable:0.35", lang: "b" },
  "warm-storyteller": { formula: "af_heart:0.70+af_bella:0.30", lang: "a" },
  "atlantic-essayist": { formula: "am_michael:0.55+bm_daniel:0.45", lang: "a" },
  "bbc-presenter": { formula: "bf_emma:0.70+bf_isabella:0.30", lang: "b" },
  "archival-chronicler": { formula: "bm_lewis:0.60+am_onyx:0.40", lang: "b" },
  "calm-scholar": { formula: "bm_daniel:0.60+bm_george:0.40", lang: "b" },
  "dramatic-bard": { formula: "bm_fable:0.75+am_fenrir:0.25", lang: "b" },
  "american-anchor": { formula: "am_adam:0.50+am_michael:0.50", lang: "a" },
};

let ttsInstance = null;
let initPromise = null;
let activeBackend = "initializing";
let cancelRequested = false;

const voiceBufferCache = new Map(); // token -> Float32Array(510 * 256)
const customPresets = new Map();    // id -> { formula, lang }

async function fetchCachedArrayBuffer(url) {
  let cache = null;
  try {
    cache = await caches.open("voice-studio-voices-v2");
    const hit = await cache.match(url);
    if (hit) return await hit.arrayBuffer();
  } catch (_e) {
    // Cache API unavailable in private mode; fetch directly
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch voice tensor: ${url} (${resp.status})`);
  const buf = await resp.arrayBuffer();
  if (cache) {
    try {
      await cache.put(url, new Response(buf, { headers: { "Content-Type": "application/octet-stream" } }));
    } catch (_e) {}
  }
  return buf;
}

async function loadSingleVoiceFloat32(token) {
  const clean = token.trim();
  if (voiceBufferCache.has(clean)) return voiceBufferCache.get(clean);

  let url;
  if (LOCAL_TRAINED_BINS[clean]) {
    url = new URL(LOCAL_TRAINED_BINS[clean].file, import.meta.url).href;
  } else {
    url = `${HF_VOICES_BASE}/${clean}.bin`;
  }
  const arr = new Float32Array(await fetchCachedArrayBuffer(url));
  voiceBufferCache.set(clean, arr);
  return arr;
}

function resolveFormulaAndLang(spec) {
  const s = (spec || "hifi-british-phil").trim();
  if (customPresets.has(s)) {
    const cp = customPresets.get(s);
    return { formula: cp.formula, lang: cp.lang || "b" };
  }
  if (LOCAL_TRAINED_BINS[s]) {
    return { formula: s, lang: LOCAL_TRAINED_BINS[s].lang };
  }
  if (BUILTIN_PRESETS[s]) {
    return BUILTIN_PRESETS[s];
  }
  const firstPart = s.split(/[+,]/)[0].trim().split(":")[0].trim();
  if (LOCAL_TRAINED_BINS[firstPart]) {
    return { formula: s, lang: LOCAL_TRAINED_BINS[firstPart].lang };
  }
  const lang = firstPart.startsWith("b") ? "b" : "a";
  return { formula: s, lang };
}

async function buildVoiceFloat32(spec) {
  const { formula } = resolveFormulaAndLang(spec);
  if (voiceBufferCache.has(`blend::${formula}`)) {
    return voiceBufferCache.get(`blend::${formula}`);
  }

  const parts = formula.split(/[+,]/).map((p) => p.trim()).filter(Boolean);
  const parsed = parts.map((entry) => {
    const idx = entry.lastIndexOf(":");
    if (idx > 0) {
      const w = parseFloat(entry.slice(idx + 1));
      if (!Number.isNaN(w)) {
        return { id: entry.slice(0, idx).trim(), weight: w };
      }
    }
    return { id: entry, weight: 1.0 };
  });

  if (parsed.length === 1) {
    return await loadSingleVoiceFloat32(parsed[0].id);
  }

  const totalW = parsed.reduce((acc, p) => acc + p.weight, 0) || 1.0;
  const blended = new Float32Array(510 * STYLE_DIM);
  for (const item of parsed) {
    const vec = await loadSingleVoiceFloat32(item.id);
    const w = item.weight / totalW;
    for (let i = 0; i < blended.length; i++) {
      blended[i] += vec[i] * w;
    }
  }
  voiceBufferCache.set(`blend::${formula}`, blended);
  return blended;
}

function trimEdges(pcm, sr = SAMPLE_RATE) {
  if (!pcm || pcm.length < sr * 0.08) return pcm;
  const win = Math.floor(sr * 0.01);
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) {
    const a = Math.abs(pcm[i]);
    if (a > peak) peak = a;
  }
  if (peak < 1e-4) return pcm;
  const thresh = Math.max(peak * 0.018, 0.0015);

  let start = 0;
  for (let i = 0; i < pcm.length - win; i += win) {
    let sumSq = 0;
    for (let j = 0; j < win; j++) sumSq += pcm[i + j] * pcm[i + j];
    if (Math.sqrt(sumSq / win) >= thresh) {
      start = Math.max(0, i - Math.floor(sr * 0.012));
      break;
    }
  }

  let end = pcm.length;
  for (let i = pcm.length - win; i >= start; i -= win) {
    let sumSq = 0;
    for (let j = 0; j < win; j++) sumSq += pcm[i + j] * pcm[i + j];
    if (Math.sqrt(sumSq / win) >= thresh) {
      end = Math.min(pcm.length, i + win + Math.floor(sr * 0.018));
      break;
    }
  }
  const sliced = pcm.slice(start, end);
  const fade = Math.min(Math.floor(sr * 0.008), Math.floor(sliced.length / 4));
  for (let i = 0; i < fade; i++) {
    const g = i / fade;
    sliced[i] *= g;
    sliced[sliced.length - 1 - i] *= g;
  }
  return sliced;
}

function roomToneSamples(ms, sr = SAMPLE_RATE) {
  const n = Math.max(0, Math.floor((sr * ms) / 1000));
  const out = new Float32Array(n);
  const amp = 0.00045;
  let prev = 0;
  for (let i = 0; i < n; i++) {
    const white = (Math.random() * 2 - 1) * amp;
    prev = 0.82 * prev + 0.18 * white;
    out[i] = prev;
  }
  return out;
}

function normalizeLoudness(pcm) {
  if (!pcm.length) return pcm;
  let sumSq = 0;
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) {
    sumSq += pcm[i] * pcm[i];
    const a = Math.abs(pcm[i]);
    if (a > peak) peak = a;
  }
  const rms = Math.sqrt(sumSq / pcm.length) || 1e-6;
  const targetGain = Math.min(0.118 / rms, 0.92 / Math.max(peak, 1e-6));
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) {
    out[i] = Math.tanh(pcm[i] * targetGain * 1.04) * 0.94;
  }
  return out;
}

async function ensureEngine() {
  if (ttsInstance) return ttsInstance;
  if (initPromise) return await initPromise;

  initPromise = (async () => {
    let useWebGPU = false;
    if (self.navigator && self.navigator.gpu) {
      try {
        const adapter = await self.navigator.gpu.requestAdapter();
        useWebGPU = !!adapter;
      } catch (_e) {
        useWebGPU = false;
      }
    }

    const progressCb = (p) => {
      if (p && p.status === "progress" && typeof p.progress === "number") {
        self.postMessage({
          type: "model_progress",
          file: p.file || "model",
          pct: Math.round(p.progress),
        });
      }
    };

    let tts = null;
    if (useWebGPU) {
      try {
        self.postMessage({ type: "status", text: "Loading Neural Voice Engine on your GPU (WebGPU)..." });
        tts = await KokoroTTS.from_pretrained(MODEL_ID, {
          dtype: "fp32",
          device: "webgpu",
          progress_callback: progressCb,
        });
        activeBackend = "WebGPU Accelerated";
      } catch (_gpuErr) {
        tts = null;
      }
    }

    if (!tts) {
      self.postMessage({ type: "status", text: "Loading Neural Voice Engine (WASM)..." });
      tts = await KokoroTTS.from_pretrained(MODEL_ID, {
        dtype: "q8",
        device: "wasm",
        progress_callback: progressCb,
      });
      activeBackend = "Browser Neural Engine (WASM)";
    }

    tts._validate_voice = (voiceSpec) => resolveFormulaAndLang(voiceSpec).lang;
    tts.generate_from_ids = async function (input_ids, { voice = "hifi-british-phil", speed = 1 } = {}) {
      const TensorClass = input_ids.constructor;
      const rawTokens = Math.max(input_ids.dims.at(-1) - 2, 0);
      const styleIdx = Math.min(509, Math.max(rawTokens, MIN_NARRATIVE_STYLE_IDX));
      const voiceBuf = await buildVoiceFloat32(voice);
      const offset = styleIdx * STYLE_DIM;
      const slice = voiceBuf.slice(offset, offset + STYLE_DIM);

      const inputs = {
        input_ids,
        style: new TensorClass("float32", slice, [1, STYLE_DIM]),
        speed: new TensorClass("float32", [speed], [1]),
      };
      const { waveform } = await this.model(inputs);
      return waveform.data;
    };

    ttsInstance = tts;
    self.postMessage({ type: "ready", backend: activeBackend });
    return tts;
  })();

  return await initPromise;
}

self.onmessage = async (event) => {
  const msg = event.data || {};

  if (msg.type === "init") {
    try {
      await ensureEngine();
    } catch (err) {
      self.postMessage({ type: "error", error: err.message || String(err) });
    }
    return;
  }

  if (msg.type === "cancel") {
    cancelRequested = true;
    return;
  }

  if (msg.type === "register_presets") {
    for (const [id, meta] of Object.entries(msg.presets || {})) {
      customPresets.set(id, meta);
    }
    return;
  }

  if (msg.type === "preview") {
    try {
      const tts = await ensureEngine();
      const rawPcm = await tts.generate(msg.text, { voice: msg.voice, speed: msg.speed || 0.93 });
      const trimmed = normalizeLoudness(trimEdges(rawPcm));
      self.postMessage(
        { type: "preview_done", requestId: msg.requestId, pcm: trimmed, sampleRate: SAMPLE_RATE },
        [trimmed.buffer]
      );
    } catch (err) {
      self.postMessage({ type: "preview_error", requestId: msg.requestId, error: err.message || String(err) });
    }
    return;
  }

  if (msg.type === "synthesize_batch") {
    cancelRequested = false;
    try {
      const tts = await ensureEngine();
      const chunks = msg.chunks || [];
      const pieces = [roomToneSamples(350)];
      const total = Math.max(1, chunks.length);

      for (let i = 0; i < chunks.length; i++) {
        if (cancelRequested) {
          self.postMessage({ type: "job_cancelled", jobId: msg.jobId });
          return;
        }
        const item = chunks[i];
        self.postMessage({
          type: "job_progress",
          jobId: msg.jobId,
          chapterIndex: msg.chapterIndex ?? 0,
          index: i + 1,
          total,
          pct: Math.round(((i + 0.2) / total) * 92),
          stepText: `Sentence ${i + 1} of ${total}`,
          currentText: item.text,
          currentRole: item.role || "narrator",
        });

        const rawWave = await tts.generate(item.text, {
          voice: item.voice,
          speed: item.speed,
        });
        const cleanWave = trimEdges(rawWave);
        pieces.push(cleanWave);
        if (item.pauseMs > 0 && i < chunks.length - 1) {
          pieces.push(roomToneSamples(item.pauseMs));
        }
      }

      pieces.push(roomToneSamples(650));
      self.postMessage({
        type: "job_progress",
        jobId: msg.jobId,
        chapterIndex: msg.chapterIndex ?? 0,
        pct: 96,
        stepText: "Mastering studio loudness (-18 LUFS)...",
        currentText: "",
      });

      const totalSamples = pieces.reduce((acc, a) => acc + a.length, 0);
      const full = new Float32Array(totalSamples);
      let offset = 0;
      for (const p of pieces) {
        full.set(p, offset);
        offset += p.length;
      }
      const mastered = normalizeLoudness(full);

      self.postMessage(
        {
          type: "job_done",
          jobId: msg.jobId,
          chapterIndex: msg.chapterIndex ?? 0,
          pcm: mastered,
          sampleRate: SAMPLE_RATE,
          durationSec: mastered.length / SAMPLE_RATE,
        },
        [mastered.buffer]
      );
    } catch (err) {
      self.postMessage({
        type: "job_error",
        jobId: msg.jobId,
        chapterIndex: msg.chapterIndex ?? 0,
        error: err.message || String(err),
      });
    }
  }
};
