/* ==========================================================================
   Voice Studio — Point-and-Click Frontend Controller
   ========================================================================== */

(function () {
  "use strict";

  const state = {
    catalog: null,
    uploadedDoc: null,       // { path, filename, title, word_count, chapter_count, est_minutes }
    uploadedVoiceFile: null, // { path, filename }
    format: "mp3",
    voiceMethod: "clone",
    useCustomSpeed: false,
    activeJobId: null,
    pollTimer: null,
  };

  const el = (id) => document.getElementById(id);

  // -------------------------------------------------------------------------
  // Tab Switching
  // -------------------------------------------------------------------------
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-selected", active ? "true" : "false");
      });
      document.querySelectorAll(".tab-panel").forEach((panel) => {
        panel.classList.toggle("is-active", panel.id === `panel-${target}`);
      });
    });
  });

  // -------------------------------------------------------------------------
  // Load Voice Catalog, Lexicon & Recent History
  // -------------------------------------------------------------------------
  async function loadCatalog(selectVoiceId) {
    const resp = await fetch("/api/catalog");
    const data = await resp.json();
    state.catalog = data;
    populateVoiceDropdowns(selectVoiceId);
    renderLexiconTable(data.lexicon || {});
    renderRecentHistory(data.history || []);
  }

  function populateVoiceDropdowns(preferredId) {
    const narrSel = el("narrator-voice");
    const quoteSel = el("quote-voice");
    const blend1 = el("blend-v1");
    const blend2 = el("blend-v2");
    const prevVal = preferredId || narrSel.value || "hifi-british-phil";

    narrSel.innerHTML = "";
    quoteSel.innerHTML = '<option value="none">Same as Main Narrator</option>';
    blend1.innerHTML = "";
    blend2.innerHTML = "";

    const groups = state.catalog.voice_groups || [];
    groups.forEach((grp) => {
      if (!grp.voices || !grp.voices.length) return;
      const ogNarr = document.createElement("optgroup");
      ogNarr.label = grp.label;
      const ogQuote = document.createElement("optgroup");
      ogQuote.label = grp.label;

      grp.voices.forEach((v) => {
        const opt1 = new Option(v.label, v.id);
        opt1.dataset.desc = v.description || "";
        opt1.dataset.speed = v.speed || 1.0;
        ogNarr.appendChild(opt1);
        ogQuote.appendChild(new Option(v.label, v.id));

        if (v.blendable) {
          blend1.appendChild(new Option(v.label, v.blend_token || v.id));
          blend2.appendChild(new Option(v.label, v.blend_token || v.id));
        }
      });

      narrSel.appendChild(ogNarr);
      quoteSel.appendChild(ogQuote);
    });

    if ([...narrSel.options].some((o) => o.value === prevVal)) {
      narrSel.value = prevVal;
    }
    if (blend2.options.length > 1) {
      blend2.selectedIndex = 1;
    }
    updateNarratorDescription();
  }

  function updateNarratorDescription() {
    const narrSel = el("narrator-voice");
    const opt = narrSel.options[narrSel.selectedIndex];
    if (!opt) return;
    el("narrator-desc").textContent = opt.dataset.desc || "";
    if (!state.useCustomSpeed) {
      const spd = parseFloat(opt.dataset.speed || "1.0");
      el("speed-slider").value = spd.toFixed(2);
      el("speed-readout").textContent = `Preset Default (${spd.toFixed(2)}x)`;
    }
  }

  el("narrator-voice").addEventListener("change", () => {
    state.useCustomSpeed = false;
    updateNarratorDescription();
  });

  el("speed-slider").addEventListener("input", () => {
    state.useCustomSpeed = true;
    const v = parseFloat(el("speed-slider").value);
    el("speed-readout").textContent = `${v.toFixed(2)}x`;
  });

  // -------------------------------------------------------------------------
  // Word Counter & Format Switch
  // -------------------------------------------------------------------------
  function updateWordStats() {
    if (state.uploadedDoc) {
      const d = state.uploadedDoc;
      el("word-stats").textContent =
        `${d.word_count.toLocaleString()} words · ${d.chapter_count} ch · ~${d.est_minutes} min audio`;
      if (d.word_count >= 4500 && !el("narrator-voice").value.startsWith("clone")) {
        el("chk-cloud").checked = true;
      }
      return;
    }
    const raw = el("manuscript-text").value.trim();
    const words = raw ? raw.split(/\s+/).length : 0;
    const mins = words > 0 ? Math.max(0.2, Math.round((words / 148) * 10) / 10) : 0;
    el("word-stats").textContent = `${words.toLocaleString()} words · ~${mins} min audio`;
  }

  el("manuscript-text").addEventListener("input", updateWordStats);

  document.querySelectorAll("[data-format]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.format = btn.dataset.format;
      document.querySelectorAll("[data-format]").forEach((b) => {
        b.classList.toggle("is-selected", b === btn);
      });
    });
  });

  // -------------------------------------------------------------------------
  // File Upload Helper (Raw Binary Stream — Zero Multipart Overhead)
  // -------------------------------------------------------------------------
  async function uploadBinaryFile(file, kind) {
    const resp = await fetch(`/api/upload?kind=${encodeURIComponent(kind)}`, {
      method: "POST",
      headers: {
        "X-Filename": encodeURIComponent(file.name),
        "Content-Type": "application/octet-stream",
      },
      body: file,
    });
    const data = await resp.json();
    if (!resp.ok || data.error) {
      throw new Error(data.error || "File upload failed.");
    }
    return data;
  }

  async function handleDocFile(file) {
    if (!file) return;
    el("uploaded-doc-badge").classList.remove("hidden");
    el("uploaded-doc-label").textContent = `Reading ${file.name}...`;
    try {
      const info = await uploadBinaryFile(file, "document");
      state.uploadedDoc = info;
      el("uploaded-doc-label").textContent =
        `Loaded: ${info.filename} (${info.word_count.toLocaleString()} words, ${info.chapter_count} chapter${info.chapter_count === 1 ? "" : "s"})`;
      if (!el("book-title").value.trim() && info.title) {
        el("book-title").value = info.title;
      }
      if (info.chapter_count > 1) {
        el("fmt-m4b").click();
      }
      updateWordStats();
    } catch (err) {
      state.uploadedDoc = null;
      el("uploaded-doc-badge").classList.add("hidden");
      showJobError(err.message);
    }
  }

  el("doc-file-input").addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) handleDocFile(e.target.files[0]);
  });

  function wireDropzone(zoneEl, onFile) {
    ["dragenter", "dragover"].forEach((ev) => {
      zoneEl.addEventListener(ev, (e) => {
        e.preventDefault();
        zoneEl.classList.add("is-dragover");
      });
    });
    ["dragleave", "drop"].forEach((ev) => {
      zoneEl.addEventListener(ev, (e) => {
        e.preventDefault();
        zoneEl.classList.remove("is-dragover");
      });
    });
    zoneEl.addEventListener("drop", (e) => {
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
        onFile(e.dataTransfer.files[0]);
      }
    });
  }

  wireDropzone(el("doc-dropzone"), handleDocFile);

  el("btn-clear-doc").addEventListener("click", () => {
    state.uploadedDoc = null;
    el("doc-file-input").value = "";
    el("uploaded-doc-badge").classList.add("hidden");
    updateWordStats();
  });

  // -------------------------------------------------------------------------
  // 1-Click Voice Sample Preview
  // -------------------------------------------------------------------------
  async function previewVoiceSpec(voiceSpec, speed, buttonEl, audioEl, customText) {
    const origLabel = buttonEl.textContent;
    buttonEl.disabled = true;
    buttonEl.textContent = "Generating...";
    try {
      const resp = await fetch("/api/preview-voice", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ voice: voiceSpec, speed: speed, text: customText || null }),
      });
      const data = await resp.json();
      if (!resp.ok || data.error) throw new Error(data.error || "Preview failed");
      audioEl.src = data.audio_url;
      audioEl.classList.remove("hidden");
      await audioEl.play();
    } catch (err) {
      alert("Preview error: " + err.message);
    } finally {
      buttonEl.disabled = false;
      buttonEl.textContent = origLabel;
    }
  }

  el("btn-preview-narrator").addEventListener("click", () => {
    const spd = state.useCustomSpeed ? parseFloat(el("speed-slider").value) : null;
    previewVoiceSpec(el("narrator-voice").value, spd, el("btn-preview-narrator"), el("narrator-preview-audio"));
  });

  // -------------------------------------------------------------------------
  // Main Audio / Audiobook Generation + Live Progress Polling
  // -------------------------------------------------------------------------
  function showJobError(msg) {
    const banner = el("job-error-banner");
    banner.textContent = msg;
    banner.classList.remove("hidden");
  }

  el("btn-generate").addEventListener("click", async () => {
    el("job-error-banner").classList.add("hidden");
    el("job-result-card").classList.add("hidden");

    const text = el("manuscript-text").value.trim();
    if (!state.uploadedDoc && !text) {
      showJobError("Please paste some text or upload a file (.txt, .md, .epub, .pdf) first.");
      return;
    }

    const payload = {
      text: state.uploadedDoc ? null : text,
      upload_path: state.uploadedDoc ? state.uploadedDoc.path : null,
      title: el("book-title").value.trim() || (state.uploadedDoc ? state.uploadedDoc.title : "Studio Audio"),
      author: el("book-author").value.trim() || "Voice Studio",
      voice: el("narrator-voice").value,
      quote_voice: el("quote-voice").value,
      speed: state.useCustomSpeed ? parseFloat(el("speed-slider").value) : null,
      format: state.format,
      save_gdrive: el("chk-gdrive").checked,
      cloud_turbo: el("chk-cloud").checked,
    };

    el("btn-generate").disabled = true;
    el("job-progress-panel").classList.remove("hidden");
    el("job-step-label").textContent = "Starting synthesis...";
    el("job-pct-label").textContent = "2%";
    el("job-progress-fill").style.width = "2%";

    try {
      const resp = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok || data.error) throw new Error(data.error || "Could not start generation.");
      state.activeJobId = data.job_id;
      pollJobStatus(data.job_id);
    } catch (err) {
      el("btn-generate").disabled = false;
      el("job-progress-panel").classList.add("hidden");
      showJobError(err.message);
    }
  });

  function pollJobStatus(jobId) {
    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = setInterval(async () => {
      try {
        const resp = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
        const job = await resp.json();
        el("job-step-label").textContent = job.step_text || "Working...";
        el("job-pct-label").textContent = `${job.progress_pct || 0}%`;
        el("job-progress-fill").style.width = `${Math.max(3, job.progress_pct || 0)}%`;
        el("job-elapsed-label").textContent = `Elapsed: ${job.elapsed_sec || 0}s`;

        if (job.status === "done") {
          clearInterval(state.pollTimer);
          el("btn-generate").disabled = false;
          el("job-progress-panel").classList.add("hidden");
          showCompletedJob(job);
          loadCatalog();
        } else if (job.status === "error") {
          clearInterval(state.pollTimer);
          el("btn-generate").disabled = false;
          el("job-progress-panel").classList.add("hidden");
          showJobError(job.error || "Generation failed.");
        }
      } catch (_e) {
        // Transient network hiccup; keep polling
      }
    }, 900);
  }

  function showCompletedJob(job) {
    const mins = job.duration_sec ? (job.duration_sec / 60).toFixed(1) : "0.0";
    el("result-title").textContent = `${job.title} (${mins} min)`;
    const player = el("result-audio-player");
    player.src = job.play_url || job.stream_url;
    const dl = el("result-download-link");
    dl.href = job.download_url;
    dl.textContent = `Download ${job.format.toUpperCase()} (${job.filename})`;

    const gdLink = el("result-gdrive-link");
    if (job.gdrive_url) {
      gdLink.href = job.gdrive_url;
      gdLink.classList.remove("hidden");
    } else {
      gdLink.classList.add("hidden");
    }
    el("job-result-card").classList.remove("hidden");
  }

  function renderRecentHistory(items) {
    const shelf = el("recent-shelf");
    const list = el("recent-list");
    if (!items || !items.length) {
      shelf.classList.add("hidden");
      return;
    }
    shelf.classList.remove("hidden");
    list.innerHTML = "";
    items.forEach((it) => {
      const row = document.createElement("div");
      row.className = "history-row";
      const durStr = it.duration_sec ? `${(it.duration_sec / 60).toFixed(1)} min` : "";
      row.innerHTML = `
        <div class="history-meta">
          <strong></strong>
          <span></span>
        </div>
        <div class="action-links">
          <audio controls preload="none" src="${it.play_url || it.stream_url}" style="height:34px; max-width:240px;"></audio>
          <a class="link-btn" href="${it.download_url}" download>Download ${it.format.toUpperCase()}</a>
          ${it.gdrive_url ? `<a class="link-btn is-outline" href="${it.gdrive_url}" target="_blank" rel="noopener">Drive</a>` : ""}
        </div>
      `;
      row.querySelector("strong").textContent = it.title || it.filename;
      row.querySelector("span").textContent = `${it.voice} · ${durStr} · ${it.format.toUpperCase()}`;
      list.appendChild(row);
    });
  }

  // -------------------------------------------------------------------------
  // Tab 2A: Visual Voice Mixer
  // -------------------------------------------------------------------------
  function currentBlendFormula() {
    const v1 = el("blend-v1").value;
    const v2 = el("blend-v2").value;
    const w1 = (parseInt(el("blend-ratio").value, 10) / 100).toFixed(2);
    const w2 = (1 - parseFloat(w1)).toFixed(2);
    if (v1 === v2) return v1;
    return `${v1}:${w1}+${v2}:${w2}`;
  }

  el("blend-ratio").addEventListener("input", () => {
    const r = parseInt(el("blend-ratio").value, 10);
    el("blend-ratio-label").textContent = `${r}% Primary / ${100 - r}% Secondary`;
  });

  el("blend-speed").addEventListener("input", () => {
    el("blend-speed-label").textContent = `${parseFloat(el("blend-speed").value).toFixed(2)}x`;
  });

  el("btn-preview-blend").addEventListener("click", () => {
    const spd = parseFloat(el("blend-speed").value);
    previewVoiceSpec(currentBlendFormula(), spd, el("btn-preview-blend"), el("blend-preview-audio"));
  });

  el("btn-save-blend").addEventListener("click", async () => {
    const name = el("blend-name").value.trim();
    const banner = el("blend-status");
    if (!name) {
      banner.textContent = "Please enter a name for your custom voice first.";
      banner.className = "status-banner is-error";
      return;
    }
    el("btn-save-blend").disabled = true;
    try {
      const resp = await fetch("/api/voices/blend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: name,
          formula: currentBlendFormula(),
          speed: parseFloat(el("blend-speed").value),
        }),
      });
      const data = await resp.json();
      if (!resp.ok || data.error) throw new Error(data.error || "Could not save blend.");
      banner.textContent = `Saved "${data.preset_id}"! It is now selected in Create Audio.`;
      banner.className = "status-banner is-success";
      await loadCatalog(data.preset_id);
    } catch (err) {
      banner.textContent = err.message;
      banner.className = "status-banner is-error";
    } finally {
      el("btn-save-blend").disabled = false;
    }
  });

  // -------------------------------------------------------------------------
  // Tab 2B: Create Voice From Any Audio/Video File
  // -------------------------------------------------------------------------
  document.querySelectorAll("[data-method]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.voiceMethod = btn.dataset.method;
      document.querySelectorAll("[data-method]").forEach((b) => b.classList.toggle("is-selected", b === btn));
      el("method-hint").textContent =
        state.voiceMethod === "clone"
          ? "Copies the exact speaker directly (creates both Fast & 500M Studio HD clones; best for articles & short chapters)."
          : "Fits a fast Kokoro .pt voicepack matched to the speaker's pitch, warmth & rhythm (~45s once; renders huge books in minutes!).";
    });
  });

  async function handleVoiceAudioUpload(file) {
    if (!file) return;
    el("audio-drop-label").textContent = `Uploading ${file.name}...`;
    try {
      const info = await uploadBinaryFile(file, "audio");
      state.uploadedVoiceFile = info;
      el("audio-drop-label").textContent = `Selected: ${info.filename}`;
      if (!el("custom-voice-name").value.trim()) {
        const stem = info.filename.replace(/\.[^.]+$/, "").slice(0, 28);
        el("custom-voice-name").value = stem;
      }
    } catch (err) {
      el("audio-drop-label").textContent = "Upload failed — try again";
      alert(err.message);
    }
  }

  el("voice-file-input").addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) handleVoiceAudioUpload(e.target.files[0]);
  });
  wireDropzone(el("audio-dropzone"), handleVoiceAudioUpload);

  el("btn-build-voice").addEventListener("click", async () => {
    const banner = el("clone-status");
    if (!state.uploadedVoiceFile) {
      banner.textContent = "Please select an audio or video file (.mp3, .wav, .m4a, .mp4) first.";
      banner.className = "status-banner is-error";
      return;
    }
    const name = el("custom-voice-name").value.trim() || "custom-voice";
    el("btn-build-voice").disabled = true;
    banner.className = "status-banner";
    banner.textContent =
      state.voiceMethod === "clone"
        ? "Scanning audio for cleanest solo speech window & registering voice clone..."
        : "Isolating cleanest vocal window & fitting fast .pt studio voicepack (~45 seconds)...";

    try {
      const resp = await fetch("/api/voices/from-audio", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          path: state.uploadedVoiceFile.path,
          name: name,
          method: state.voiceMethod,
          lang: el("custom-voice-accent").value,
        }),
      });
      const data = await resp.json();
      if (!resp.ok || data.error) throw new Error(data.error || "Voice creation failed.");
      banner.className = "status-banner is-success";
      banner.textContent = `Created "${data.voice_id}"! Playing a sample below — it's ready in Create Audio.`;
      if (data.preview_url) {
        const player = el("clone-preview-audio");
        player.src = data.preview_url;
        player.classList.remove("hidden");
        player.play().catch(() => {});
      }
      await loadCatalog(data.voice_id);
    } catch (err) {
      banner.className = "status-banner is-error";
      banner.textContent = err.message;
    } finally {
      el("btn-build-voice").disabled = false;
    }
  });

  // -------------------------------------------------------------------------
  // Tab 3: Pronunciation Dictionary
  // -------------------------------------------------------------------------
  function renderLexiconTable(lex) {
    const tbody = el("lexicon-tbody");
    tbody.innerHTML = "";
    Object.entries(lex).forEach(([word, pron]) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><strong></strong></td><td><code></code></td><td><button type="button" class="btn-secondary" style="padding:4px 10px;font-size:0.78rem;">Delete</button></td>`;
      tr.querySelector("strong").textContent = word;
      tr.querySelector("code").textContent = pron;
      tr.querySelector("button").addEventListener("click", async () => {
        await fetch("/api/lexicon", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ action: "delete", word: word }),
        });
        loadCatalog();
      });
      tbody.appendChild(tr);
    });
  }

  el("btn-test-lex").addEventListener("click", () => {
    const pron = el("lex-phonetic").value.trim() || el("lex-word").value.trim();
    if (!pron) return;
    previewVoiceSpec(
      el("narrator-voice").value,
      null,
      el("btn-test-lex"),
      el("lex-preview-audio"),
      `Here is how ${pron} sounds in a natural sentence.`
    );
  });

  el("btn-save-lex").addEventListener("click", async () => {
    const word = el("lex-word").value.trim();
    const pron = el("lex-phonetic").value.trim();
    const banner = el("lex-status");
    if (!word || !pron) {
      banner.textContent = "Enter both the written word and how it should sound.";
      banner.className = "status-banner is-error";
      return;
    }
    await fetch("/api/lexicon", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "upsert", word: word, pron: pron }),
    });
    el("lex-word").value = "";
    el("lex-phonetic").value = "";
    banner.textContent = `Saved pronunciation: "${word}" → "${pron}"`;
    banner.className = "status-banner is-success";
    loadCatalog();
  });

  // Boot
  loadCatalog();
})();
