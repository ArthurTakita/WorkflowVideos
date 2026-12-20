(() => {
  "use strict";

  const state = {
    system: null,
    aiMemory: null,
    projects: [],
    activeProjectId: null,
    activeProject: null,
    analysis: null,
    transcript: null,
    selection: [], // [{segment_id, start, end, grade, note}]
    activeTab: "flow1",
    gradeFilter: "ALL",
    playingSegment: null,
    activeJobId: null,
    fsBrowseKind: "video",
    fsCurrentPath: "",
    fsParentPath: "",
    musicCatalog: null,
    selectedMusic: null,
    selectedTargetVideoPath: "",
  };

  // ---------- Utilities ----------
  const $ = (id) => document.getElementById(id);

  function fmtTime(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const rem = Math.floor(s % 60);
    const tenths = Math.floor((s - Math.floor(s)) * 10);
    if (h > 0) {
      return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
    }
    return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}.${tenths}`;
  }

  function fmtBytes(bytes) {
    if (!bytes) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    let v = bytes;
    let i = 0;
    while (v >= 1024 && i < units.length - 1) {
      v /= 1024;
      i++;
    }
    return `${v.toFixed(i >= 2 ? 1 : 0)} ${units[i]}`;
  }

  function toast(msg, kind = "info") {
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = msg;
    $("toast-container").appendChild(el);
    setTimeout(() => el.remove(), 4200);
  }

  async function api(url, options = {}) {
    const resp = await fetch(url, options);
    if (!resp.ok) {
      let detail = `Erro HTTP ${resp.status}`;
      try {
        const data = await resp.json();
        if (data.detail) detail = data.detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return resp.json();
  }

  function styleLabel(styleId) {
    const found = state.system?.presets?.find((p) => p.id === styleId);
    return found ? found.label : styleId || "—";
  }

  // ---------- System Status ----------
  async function loadSystemStatus() {
    try {
      state.system = await api("/api/system/status");
      const ff = $("sys-ffmpeg");
      ff.className = `sys-item ${state.system.ffmpeg_available ? "ok" : "err"}`;
      ff.innerHTML = `<i class="dot"></i>${state.system.ffmpeg_available ? "FFmpeg OK" : "Sem FFmpeg"}`;

      const gpu = $("sys-gpu");
      gpu.className = `sys-item ${state.system.nvenc_available ? "ok" : "warn"}`;
      gpu.innerHTML = `<i class="dot"></i>${state.system.nvenc_available ? "NVENC GPU" : "CPU x264"}`;

      const ol = $("sys-ollama");
      const olInfo = state.system.ollama;
      if (olInfo.available && olInfo.vision_models.length > 0) {
        ol.className = "sys-item ok";
        ol.innerHTML = `<i class="dot"></i>Ollama (${olInfo.vision_models.length} visão)`;
      } else if (olInfo.available) {
        ol.className = "sys-item warn";
        ol.innerHTML = `<i class="dot"></i>Ollama (sem visão)`;
      } else {
        ol.className = "sys-item";
        ol.innerHTML = `<i class="dot"></i>Ollama offline`;
      }

      // Populate Ollama model dropdown
      const modelSel = $("f1-ollama-model");
      modelSel.innerHTML = "";
      const list = olInfo.vision_models.length ? olInfo.vision_models : olInfo.models;
      if (list.length) {
        list.forEach((m) => {
          const opt = document.createElement("option");
          opt.value = m;
          opt.textContent = m;
          if (m === olInfo.recommended_model) opt.selected = true;
          modelSel.appendChild(opt);
        });
        $("ollama-mode-hint").textContent = `Pronto! Modelo detectado: ${olInfo.recommended_model}`;
      } else {
        const opt = document.createElement("option");
        opt.value = olInfo.recommended_model;
        opt.textContent = `${olInfo.recommended_model} (instale via: ollama pull ${olInfo.recommended_model})`;
        modelSel.appendChild(opt);
        $("ollama-mode-hint").textContent = olInfo.available
          ? `Ollama rodando, mas falta um modelo de visão (ex.: ollama pull ${olInfo.recommended_model}).`
          : `Ollama não detectado em ${olInfo.base_url}. O Modo Rápido funciona normalmente.`;
      }
      if (state.system.ai_memory) {
        state.aiMemory = state.system.ai_memory;
        updateVramBadge();
      }
    } catch (err) {
      toast(`Falha ao verificar sistema: ${err.message}`, "error");
    }
  }

  function updateVramBadge() {
    const badge = $("badge-vram-loaded");
    const count = state.aiMemory?.total_loaded_count || 0;
    badge.textContent = String(count);
    badge.classList.toggle("hidden", count === 0);
    badge.classList.toggle("accent", count > 0);
  }

  async function refreshAiMemory() {
    try {
      state.aiMemory = await api("/api/system/ai-memory");
      updateVramBadge();
      renderVramModal();
    } catch (err) {
      toast(`Erro ao ler status da VRAM: ${err.message}`, "error");
    }
  }

  function openVramModal() {
    $("modal-vram").classList.remove("hidden");
    refreshAiMemory();
  }

  function closeVramModal() {
    $("modal-vram").classList.add("hidden");
  }

  function renderVramModal() {
    const mem = state.aiMemory;
    if (!mem) return;

    // 1. GPU section
    const gpuSec = $("vram-gpu-section");
    if (mem.gpu?.available && mem.gpu.gpus?.length) {
      gpuSec.innerHTML =
        `<div class="vram-section-title">GPU NVIDIA (VRAM)</div>` +
        mem.gpu.gpus
          .map(
            (g) => `
          <div>
            <div class="row-between small" style="margin-bottom:6px">
              <strong>${escapeHtml(g.name)}</strong>
              <span class="mono">${(g.used_mb / 1024).toFixed(2)} GB / ${(g.total_mb / 1024).toFixed(2)} GB (${g.used_pct}%)</span>
            </div>
            <div class="progress-track">
              <div class="progress-fill" style="width:${Math.min(100, g.used_pct)}%"></div>
            </div>
            <div class="small muted" style="margin-top:4px">Livre: ${(g.free_mb / 1024).toFixed(2)} GB · Uso GPU: ${g.utilization_pct}%</div>
          </div>`
          )
          .join("");
    } else {
      gpuSec.innerHTML = `
        <div class="vram-section-title">GPU NVIDIA (VRAM)</div>
        <div class="small muted">nvidia-smi não detectado neste ambiente. No Windows 10 com sua RTX 3060 Ti o uso exato de VRAM aparece aqui automaticamente.</div>
      `;
    }

    // 2. Ollama loaded models
    const olSec = $("vram-ollama-section");
    const olModels = mem.ollama?.loaded_models || [];
    if (!mem.ollama?.available) {
      olSec.innerHTML = `
        <div class="vram-section-title">Ollama (Modelos na Memória)</div>
        <div class="small muted">Ollama offline no momento.</div>
      `;
    } else if (!olModels.length) {
      olSec.innerHTML = `
        <div class="vram-section-title">Ollama (Modelos na Memória)</div>
        <div class="small muted">Nenhum modelo Ollama carregado na VRAM agora.</div>
      `;
    } else {
      olSec.innerHTML = `<div class="vram-section-title">Ollama (${olModels.length} carregado${olModels.length > 1 ? "s" : ""})</div>`;
      olModels.forEach((m) => {
        const row = document.createElement("div");
        row.className = "vram-model-row";
        row.innerHTML = `
          <div>
            <strong class="mono">${escapeHtml(m.name)}</strong>
            <div class="small muted mono">VRAM: ${fmtBytes(m.size_vram_bytes)} (${m.vram_pct}%) · Total: ${fmtBytes(m.size_bytes)}</div>
          </div>
          <button type="button" class="btn btn-secondary btn-sm btn-unload-ol">Descarregar</button>
        `;
        row.querySelector(".btn-unload-ol").addEventListener("click", async (ev) => {
          const btn = ev.currentTarget;
          btn.disabled = true;
          btn.textContent = "Liberando...";
          try {
            const res = await api("/api/system/ai-memory/unload", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ target: "ollama", model: m.name }),
            });
            state.aiMemory = res.status;
            updateVramBadge();
            renderVramModal();
            toast(`Modelo ${m.name} descarregado da VRAM!`, "ok");
          } catch (err) {
            toast(err.message, "error");
            btn.disabled = false;
            btn.textContent = "Descarregar";
          }
        });
        olSec.appendChild(row);
      });
    }

    // 3. Whisper loaded model
    const whSec = $("vram-whisper-section");
    const wh = mem.whisper;
    if (!wh) {
      whSec.innerHTML = `
        <div class="vram-section-title">Whisper (Transcrição Local)</div>
        <div class="small muted">Nenhum modelo Whisper carregado na memória agora.</div>
      `;
    } else {
      whSec.innerHTML = `<div class="vram-section-title">Whisper (Transcrição Local)</div>`;
      const row = document.createElement("div");
      row.className = "vram-model-row";
      row.innerHTML = `
        <div>
          <strong class="mono">faster-whisper · ${escapeHtml(wh.model_size)}</strong>
          <div class="small muted mono">Dispositivo: ${escapeHtml(wh.device_label || wh.device)}</div>
        </div>
        <button type="button" class="btn btn-secondary btn-sm" id="btn-unload-whisper">Descarregar</button>
      `;
      row.querySelector("#btn-unload-whisper").addEventListener("click", async (ev) => {
        const btn = ev.currentTarget;
        btn.disabled = true;
        btn.textContent = "Liberando...";
        try {
          const res = await api("/api/system/ai-memory/unload", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ target: "whisper" }),
          });
          state.aiMemory = res.status;
          updateVramBadge();
          renderVramModal();
          toast("Modelo Whisper descarregado da memória!", "ok");
        } catch (err) {
          toast(err.message, "error");
          btn.disabled = false;
          btn.textContent = "Descarregar";
        }
      });
      whSec.appendChild(row);
    }

    $("btn-vram-unload-all").disabled = (mem.total_loaded_count || 0) === 0;
  }

  // ---------- Projects ----------
  async function loadProjects(selectId = null) {
    state.projects = await api("/api/projects");
    renderProjectList();

    const targetId = selectId || state.activeProjectId || (state.projects[0]?.id ?? null);
    if (targetId && state.projects.some((p) => p.id === targetId)) {
      await openProject(targetId);
    } else {
      state.activeProjectId = null;
      state.activeProject = null;
      state.analysis = null;
      state.transcript = null;
      state.selection = [];
      $("empty-state").classList.remove("hidden");
      $("project-workspace").classList.add("hidden");
    }
  }

  function renderProjectList() {
    const container = $("project-list");
    container.innerHTML = "";
    if (!state.projects.length) {
      container.innerHTML = `<div class="empty-hint">Nenhum vídeo carregado ainda.</div>`;
      return;
    }

    state.projects.forEach((proj) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `project-item ${proj.id === state.activeProjectId ? "active" : ""}`;
      const gc = proj.grade_counts || { A: 0, B: 0, C: 0 };
      const gradesHtml = proj.has_analysis
        ? `<div class="project-item-grades">
             <span style="color:var(--grade-a)">A:${gc.A || 0}</span>
             <span style="color:var(--grade-b)">B:${gc.B || 0}</span>
             <span style="color:var(--grade-c)">C:${gc.C || 0}</span>
             ${proj.has_transcript ? `<span class="muted">· CC</span>` : ""}
             <span class="muted" style="margin-left:auto">${proj.selected_count || 0} sel.</span>
           </div>`
        : `<div class="project-item-grades"><span class="muted">${proj.has_transcript ? "Legenda pronta" : "Aguardando Fluxo 1"}</span></div>`;

      btn.innerHTML = `
        <div class="project-item-title">${escapeHtml(proj.name)}</div>
        <div class="project-item-meta">
          <span>${fmtTime(proj.video.duration)} · ${proj.video.width}x${proj.video.height}</span>
          <span>${proj.detected_style ? styleLabel(proj.detected_style).split(" ")[0] : ""}</span>
        </div>
        ${gradesHtml}
      `;
      btn.addEventListener("click", () => openProject(proj.id));
      container.appendChild(btn);
    });
  }

  async function openProject(projectId) {
    const data = await api(`/api/projects/${projectId}`);
    state.activeProjectId = projectId;
    state.activeProject = data.project;
    state.analysis = data.analysis;
    state.transcript = data.transcript || null;
    state.selection = data.selection?.items || [];
    state.playingSegment = null;

    $("empty-state").classList.add("hidden");
    $("project-workspace").classList.remove("hidden");
    renderProjectList();
    renderActiveProject();
  }

  function renderActiveProject() {
    const p = state.activeProject;
    if (!p) return;

    $("active-project-name").textContent = p.name;
    $("active-project-meta").textContent =
      `${p.video.filename} · ${fmtTime(p.video.duration)} · ${p.video.width}x${p.video.height} @ ${p.video.fps}fps · ${fmtBytes(p.video.file_size_bytes)}`;

    $("cache-badge").classList.toggle("hidden", !p.has_signals_cache);
    $("f2-output-name").placeholder = `${p.name.toLowerCase().replace(/[^a-z0-9]+/g, "_")}`;

    // Bind video player source only when changed
    const player = $("video-player");
    const desiredSrc = `/api/projects/${p.id}/video`;
    if (player.getAttribute("src") !== desiredSrc) {
      player.setAttribute("src", desiredSrc);
      player.load();
    }

    updateNavBadges();
    renderFlow1Summary();
    renderCuratePanel();
    renderSubtitlesPanel();
    renderFlow2Panel();
    renderSoundtrackPanel();
  }

  function updateNavBadges() {
    const segCount = state.analysis?.segments?.length || 0;
    const bCurate = $("badge-curate-count");
    bCurate.textContent = String(segCount);
    bCurate.classList.toggle("hidden", segCount === 0);

    const subCount = state.transcript?.segments?.length || 0;
    const bSub = $("badge-sub-count");
    bSub.textContent = String(subCount);
    bSub.classList.toggle("hidden", subCount === 0);

    const selCount = state.selection.length;
    const bSel = $("badge-selected-count");
    bSel.textContent = String(selCount);
    bSel.classList.toggle("hidden", selCount === 0);
  }

  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".step-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tabName);
    });
    $("panel-flow1").classList.toggle("hidden", tabName !== "flow1");
    $("panel-curate").classList.toggle("hidden", tabName !== "curate");
    $("panel-subtitles").classList.toggle("hidden", tabName !== "subtitles");
    $("panel-flow2").classList.toggle("hidden", tabName !== "flow2");
    $("panel-soundtrack").classList.toggle("hidden", tabName !== "soundtrack");

    if (tabName === "curate") {
      requestAnimationFrame(() => drawWaveform());
    } else if (tabName === "soundtrack") {
      renderSoundtrackPanel();
      loadMusicCatalog();
    }
  }

  // ---------- Flow 1 ----------
  function renderFlow1Summary() {
    const box = $("flow1-summary");
    const a = state.analysis;
    if (!a) {
      box.innerHTML = `<p class="muted">Ainda não analisado. Clique em <strong>Executar Fluxo 1</strong> para gerar thumbnails, timestamps e classificação A / B / C.</p>`;
      return;
    }

    const aiCount = a.segments.filter((s) => s.ai_used).length;
    box.innerHTML = `
      <div class="stat-row">
        <div class="stat-box a"><span class="val">${a.counts.A || 0}</span><span class="lbl">Nota A</span></div>
        <div class="stat-box b"><span class="val">${a.counts.B || 0}</span><span class="lbl">Nota B</span></div>
        <div class="stat-box c"><span class="val">${a.counts.C || 0}</span><span class="lbl">Nota C</span></div>
      </div>
      <div class="small">
        <strong>Estilo aplicado:</strong> ${escapeHtml(styleLabel(a.detected_style))}<br/>
        <span class="muted">${escapeHtml(a.style_detection_reason)}</span>
      </div>
      <div class="small muted">
        Total: <strong>${a.segments.length}</strong> trechos ·
        ${a.used_cached_signals ? "Reutilizou cache de áudio/imagem" : "Extração completa salva em cache"} ·
        ${aiCount > 0 ? `${aiCount} refinados com Ollama` : "Modo rápido (sinais)"}
      </div>
      <div class="summary-actions">
        <button id="btn-open-curate-from-summary" class="btn btn-secondary" type="button">
          Abrir Galeria de Curadoria (${a.segments.length} trechos) →
        </button>
        <button id="btn-f1-unload-vram" class="btn btn-ghost btn-sm" type="button">
          Descarregar modelos da VRAM (Liberar GPU)
        </button>
      </div>
    `;
    $("btn-open-curate-from-summary").addEventListener("click", () => switchTab("curate"));
    $("btn-f1-unload-vram").addEventListener("click", async (ev) => {
      const btn = ev.currentTarget;
      const orig = btn.textContent;
      btn.disabled = true;
      btn.textContent = "Liberando VRAM...";
      try {
        const res = await api("/api/system/ai-memory/unload", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ target: "all" }),
        });
        state.aiMemory = res.status;
        updateVramBadge();
        toast("Modelos de IA descarregados da VRAM!", "ok");
      } catch (err) {
        toast(err.message, "error");
      } finally {
        btn.disabled = false;
        btn.textContent = orig;
      }
    });
  }

  async function submitFlow1(e) {
    e.preventDefault();
    if (!state.activeProjectId) return;

    const mode = document.querySelector('input[name="mode"]:checked')?.value || "fast";
    const payload = {
      style: $("f1-style").value,
      mode,
      ollama_model: mode === "ollama" ? $("f1-ollama-model").value : null,
      custom_instructions: $("f1-custom-instructions").value.trim(),
      min_segment_sec: parseFloat($("f1-min-sec").value) || 2.5,
      max_segment_sec: parseFloat($("f1-max-sec").value) || 10.0,
      scene_sensitivity: parseFloat($("f1-sensitivity").value) || 0.5,
      grade_a_threshold: parseFloat($("f1-grade-a").value) || 70,
      grade_b_threshold: parseFloat($("f1-grade-b").value) || 45,
      force_reextract: $("f1-force-reextract").checked,
      ollama_max_segments: parseInt($("f1-ollama-max").value, 10) || 40,
      unload_ollama_after: $("f1-unload-ollama-after")?.checked ?? true,
    };

    try {
      $("btn-run-flow1").disabled = true;
      const job = await api(`/api/projects/${state.activeProjectId}/flow1`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      await pollJob(job.job_id, async () => {
        await loadProjects(state.activeProjectId);
        await refreshAiMemory();
        toast("Fluxo 1 concluído! Trechos classificados em A / B / C.", "ok");
        switchTab("curate");
      });
    } catch (err) {
      toast(err.message, "error");
    } finally {
      $("btn-run-flow1").disabled = false;
    }
  }

  // ---------- Curate Panel (Waveform + Player + Gallery) ----------
  function isSegmentSelected(segId) {
    return state.selection.some((it) => it.segment_id === segId);
  }

  async function persistSelection() {
    if (!state.activeProjectId) return;
    updateNavBadges();
    renderFlow2Panel();
    try {
      await api(`/api/projects/${state.activeProjectId}/selection`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ items: state.selection }),
      });
      // Sync sidebar count quietly
      const proj = state.projects.find((p) => p.id === state.activeProjectId);
      if (proj) {
        proj.selected_count = state.selection.length;
        renderProjectList();
      }
    } catch (err) {
      toast(`Erro ao salvar seleção: ${err.message}`, "error");
    }
  }

  function renderCuratePanel() {
    const a = state.analysis;
    if (!a || !a.segments.length) {
      $("curate-empty").classList.remove("hidden");
      $("curate-content").classList.add("hidden");
      return;
    }
    $("curate-empty").classList.add("hidden");
    $("curate-content").classList.remove("hidden");

    $("cnt-a").textContent = String(a.counts.A || 0);
    $("cnt-b").textContent = String(a.counts.B || 0);
    $("cnt-c").textContent = String(a.counts.C || 0);
    $("curate-style-banner").textContent = `${styleLabel(a.detected_style)} — ${a.style_detection_reason}`;

    drawWaveform();
    renderSegmentsGrid();
  }

  function drawWaveform() {
    const canvas = $("waveform-canvas");
    if (!canvas || !state.analysis) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0) return;

    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);

    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    const W = rect.width;
    const H = rect.height;

    ctx.clearRect(0, 0, W, H);

    const duration = Math.max(state.analysis.waveform_duration || state.activeProject?.video?.duration || 1, 0.1);
    const segs = state.analysis.segments || [];

    // 1. Background bands colored by A/B/C grade
    const bandColors = {
      A: "rgba(16, 185, 129, 0.22)",
      B: "rgba(245, 158, 11, 0.18)",
      C: "rgba(100, 116, 139, 0.12)",
    };
    const topColors = {
      A: "#10b981",
      B: "#f59e0b",
      C: "#64748b",
    };

    segs.forEach((seg) => {
      const x1 = (seg.start / duration) * W;
      const x2 = (seg.end / duration) * W;
      const bw = Math.max(1.5, x2 - x1);

      ctx.fillStyle = bandColors[seg.grade] || bandColors.C;
      ctx.fillRect(x1, 14, bw, H - 22);

      // Grade ribbon on top
      ctx.fillStyle = topColors[seg.grade] || topColors.C;
      ctx.fillRect(x1, 0, bw, isSegmentSelected(seg.id) ? 6 : 3);

      // Divider
      ctx.fillStyle = "rgba(255,255,255,0.08)";
      ctx.fillRect(x1, 0, 1, H);
    });

    // 2. Waveform bars
    const wf = state.analysis.waveform || [];
    if (wf.length) {
      const midY = 14 + (H - 22) / 2;
      const maxAmp = (H - 36) / 2;
      const step = W / wf.length;

      ctx.fillStyle = "rgba(241, 244, 248, 0.72)";
      for (let i = 0; i < wf.length; i++) {
        const amp = Math.max(1.5, wf[i] * maxAmp);
        const x = i * step;
        ctx.fillRect(x, midY - amp, Math.max(1, step - 0.6), amp * 2);
      }
    }

    // 3. Playhead indicator
    const player = $("video-player");
    if (player && !Number.isNaN(player.currentTime) && duration > 0) {
      const px = (player.currentTime / duration) * W;
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(px - 1, 0, 2, H);
    }
  }

  function playSegment(seg) {
    const player = $("video-player");
    state.playingSegment = seg;
    player.currentTime = seg.start;
    player.play().catch(() => {});
    $("player-now-playing").textContent =
      `Reproduzindo ${seg.id} [Nota ${seg.grade}] · ${fmtTime(seg.start)} → ${fmtTime(seg.end)}`;

    document.querySelectorAll(".seg-card").forEach((el) => {
      el.classList.toggle("playing", el.dataset.segId === seg.id);
    });
    drawWaveform();
  }

  function filteredSegments() {
    const segs = state.analysis?.segments || [];
    switch (state.gradeFilter) {
      case "A":
        return segs.filter((s) => s.grade === "A");
      case "B":
        return segs.filter((s) => s.grade === "B");
      case "C":
        return segs.filter((s) => s.grade === "C");
      case "AB":
        return segs.filter((s) => s.grade === "A" || s.grade === "B");
      case "SELECTED":
        return segs.filter((s) => isSegmentSelected(s.id));
      default:
        return segs;
    }
  }

  function renderSegmentsGrid() {
    const grid = $("segments-grid");
    grid.innerHTML = "";
    const segs = filteredSegments();
    if (!segs.length) {
      grid.innerHTML = `<div class="empty-hint">Nenhum trecho corresponde a este filtro.</div>`;
      return;
    }

    const pid = state.activeProjectId;

    segs.forEach((seg) => {
      const selected = isSegmentSelected(seg.id);
      const card = document.createElement("article");
      card.className = `seg-card ${selected ? "selected" : ""} ${state.playingSegment?.id === seg.id ? "playing" : ""}`;
      card.dataset.segId = seg.id;

      const thumbs = seg.thumbnails || [];
      const firstThumbUrl = thumbs.length ? `/api/projects/${pid}/thumbs/${thumbs[0]}` : "";
      const dotsHtml =
        thumbs.length > 1
          ? `<div class="seg-thumb-strip">${thumbs
              .map((_, i) => `<span class="seg-thumb-dot ${i === 0 ? "active" : ""}"></span>`)
              .join("")}</div>`
          : "";

      const tagsHtml = (seg.tags || [])
        .map((t) => `<span class="mini-tag">${escapeHtml(t)}</span>`)
        .join("");

      card.innerHTML = `
        <div class="seg-thumb-wrap" title="Clique para dar preview neste trecho">
          ${firstThumbUrl ? `<img src="${firstThumbUrl}" alt="Thumbnail ${seg.id}" loading="lazy" />` : ""}
          <div class="seg-overlay-top">
            <span class="grade-badge ${seg.grade}">Nota ${seg.grade}</span>
            <span class="time-chip">${fmtTime(seg.start)} – ${fmtTime(seg.end)} (${seg.duration.toFixed(1)}s)</span>
          </div>
          ${dotsHtml}
        </div>
        <div class="seg-body">
          <div class="seg-head">
            <label class="seg-select-label">
              <input type="checkbox" class="chk-select-seg" ${selected ? "checked" : ""} />
              <span>${seg.id}</span>
            </label>
            <span class="seg-score">${Math.round(seg.score)}/100${seg.ai_used ? " · IA" : ""}</span>
          </div>
          <p class="seg-reason">${escapeHtml(seg.reason)}</p>
          ${tagsHtml ? `<div class="seg-tags">${tagsHtml}</div>` : ""}
          <div class="seg-controls">
            <div class="grade-switcher" role="group" aria-label="Alterar classificação">
              ${["A", "B", "C"]
                .map(
                  (g) =>
                    `<button type="button" class="grade-btn ${seg.grade === g ? `active ${g}` : ""}" data-grade="${g}">${g}</button>`
                )
                .join("")}
            </div>
            <div class="trim-inline" title="Ajuste fino em segundos (início / fim)">
              <input type="number" step="0.2" min="0" class="inp-trim-start" value="${seg.start.toFixed(1)}" aria-label="Início (s)" />
              <span>–</span>
              <input type="number" step="0.2" min="0.3" class="inp-trim-end" value="${seg.end.toFixed(1)}" aria-label="Fim (s)" />
            </div>
          </div>
        </div>
      `;

      // Hover scrub across the 3 extracted thumbnails
      const thumbWrap = card.querySelector(".seg-thumb-wrap");
      const imgEl = thumbWrap.querySelector("img");
      const dotEls = thumbWrap.querySelectorAll(".seg-thumb-dot");
      if (thumbs.length > 1 && imgEl) {
        thumbWrap.addEventListener("mousemove", (ev) => {
          const r = thumbWrap.getBoundingClientRect();
          const ratio = Math.min(0.999, Math.max(0, (ev.clientX - r.left) / r.width));
          const idx = Math.floor(ratio * thumbs.length);
          const url = `/api/projects/${pid}/thumbs/${thumbs[idx]}`;
          if (imgEl.getAttribute("src") !== url) {
            imgEl.setAttribute("src", url);
            dotEls.forEach((d, di) => d.classList.toggle("active", di === idx));
          }
        });
      }
      thumbWrap.addEventListener("click", () => playSegment(seg));

      // Toggle selection checkbox
      card.querySelector(".chk-select-seg").addEventListener("change", (ev) => {
        if (ev.target.checked) {
          if (!isSegmentSelected(seg.id)) {
            state.selection.push({
              segment_id: seg.id,
              start: seg.start,
              end: seg.end,
              grade: seg.grade,
              note: "",
            });
          }
        } else {
          state.selection = state.selection.filter((it) => it.segment_id !== seg.id);
        }
        card.classList.toggle("selected", ev.target.checked);
        drawWaveform();
        persistSelection();
      });

      // Manual grade buttons
      card.querySelectorAll(".grade-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const newGrade = btn.dataset.grade;
          if (newGrade === seg.grade) return;
          await updateSegmentOnServer(seg.id, { grade: newGrade });
        });
      });

      // Manual trim inputs
      const startInp = card.querySelector(".inp-trim-start");
      const endInp = card.querySelector(".inp-trim-end");
      const handleTrim = async () => {
        const ns = parseFloat(startInp.value);
        const ne = parseFloat(endInp.value);
        if (Number.isNaN(ns) || Number.isNaN(ne) || ne <= ns + 0.25) return;
        await updateSegmentOnServer(seg.id, { start: ns, end: ne });
      };
      startInp.addEventListener("change", handleTrim);
      endInp.addEventListener("change", handleTrim);

      grid.appendChild(card);
    });
  }

  async function updateSegmentOnServer(segmentId, patch) {
    try {
      const res = await api(`/api/projects/${state.activeProjectId}/segments/${segmentId}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      const idx = state.analysis.segments.findIndex((s) => s.id === segmentId);
      if (idx >= 0) state.analysis.segments[idx] = res.segment;
      state.analysis.counts = res.counts;

      // Sync selection item if selected
      state.selection.forEach((it) => {
        if (it.segment_id === segmentId) {
          it.start = res.segment.start;
          it.end = res.segment.end;
          it.grade = res.segment.grade;
        }
      });

      renderFlow1Summary();
      renderCuratePanel();
      renderFlow2Panel();
    } catch (err) {
      toast(`Erro ao atualizar trecho: ${err.message}`, "error");
    }
  }

  // ---------- Subtitles / Transcription Panel ----------
  function renderSubtitlesPanel() {
    const tr = state.transcript;
    const list = $("transcript-editor-list");
    const metaBox = $("transcript-meta-box");
    const dlBtn = $("btn-download-srt");
    const saveBtn = $("btn-save-transcript");
    const goFlow2Btn = $("btn-sub-to-flow2");

    if (!tr || !tr.segments?.length) {
      $("tr-seg-count").textContent = "0";
      metaBox.classList.add("hidden");
      dlBtn.classList.add("hidden");
      saveBtn.classList.add("hidden");
      goFlow2Btn.classList.add("hidden");
      list.innerHTML = `<div class="empty-hint">Nenhuma transcrição gerada para este vídeo ainda. Selecione o idioma ao lado e clique em <strong>Gerar Transcrição do Vídeo</strong>.</div>`;
      return;
    }

    $("tr-seg-count").textContent = String(tr.segments.length);
    metaBox.classList.remove("hidden");
    metaBox.innerHTML = `
      <div><strong>Idioma detectado:</strong> <span class="mono">${escapeHtml(tr.detected_language)}</span>${tr.language_probability ? ` (${Math.round(tr.language_probability * 100)}%)` : ""}</div>
      <div><strong>Modelo:</strong> <span class="mono">${escapeHtml(tr.model_size)}</span> · ${escapeHtml(tr.device_used)}</div>
    `;

    dlBtn.href = `/api/projects/${state.activeProjectId}/transcript.srt`;
    dlBtn.classList.remove("hidden");
    saveBtn.classList.remove("hidden");
    goFlow2Btn.classList.remove("hidden");

    list.innerHTML = "";
    tr.segments.forEach((seg, idx) => {
      const row = document.createElement("div");
      row.className = "transcript-row";
      row.innerHTML = `
        <button type="button" class="transcript-time-btn" title="Ir para este trecho no player">
          ${fmtTime(seg.start)} → ${fmtTime(seg.end)}
        </button>
        <input type="text" class="transcript-text-input" value="${escapeHtml(seg.text)}" aria-label="Legenda ${idx + 1}" />
        <button type="button" class="btn btn-ghost btn-sm danger-text btn-del-cue" title="Remover fala">✕</button>
      `;

      row.querySelector(".transcript-time-btn").addEventListener("click", () => {
        switchTab("curate");
        playSegment({ id: `fala_${idx + 1}`, start: seg.start, end: seg.end, grade: "A" });
      });

      row.querySelector(".transcript-text-input").addEventListener("input", (ev) => {
        seg.text = ev.target.value;
      });

      row.querySelector(".btn-del-cue").addEventListener("click", () => {
        tr.segments.splice(idx, 1);
        renderSubtitlesPanel();
        updateNavBadges();
      });

      list.appendChild(row);
    });
  }

  async function submitTranscribe(e) {
    e.preventDefault();
    if (!state.activeProjectId) return;

    const rawMaxDur = parseFloat(String($("tr-max-dur")?.value || "4.0").replace(",", "."));
    const rawMaxChars = parseInt(String($("tr-max-chars")?.value || "68"), 10);
    const payload = {
      language: $("tr-language").value || "pt",
      model_size: $("tr-model").value || "small",
      device: $("tr-device").value || "auto",
      unload_after: $("tr-unload-after").checked,
      max_cue_duration_sec: Number.isFinite(rawMaxDur) ? Math.min(10.0, Math.max(1.5, rawMaxDur)) : 4.0,
      max_cue_chars: Number.isFinite(rawMaxChars) ? Math.min(120, Math.max(24, rawMaxChars)) : 68,
    };

    const btn = $("btn-run-transcribe");
    const origText = btn.textContent;
    try {
      btn.disabled = true;
      btn.textContent = "Transcrevendo áudio...";
      const job = await api(`/api/projects/${state.activeProjectId}/transcribe`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      $("job-banner").scrollIntoView({ behavior: "smooth", block: "nearest" });
      await pollJob(job.job_id, async () => {
        await loadProjects(state.activeProjectId);
        await refreshAiMemory();
        toast("Transcrição concluída! Você pode revisar ou aplicar como legenda no Fluxo 2.", "ok");
      });
    } catch (err) {
      toast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = origText;
      refreshAiMemory();
    }
  }

  async function saveTranscriptEdits() {
    if (!state.activeProjectId || !state.transcript) return;
    try {
      const res = await api(`/api/projects/${state.activeProjectId}/transcript`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ segments: state.transcript.segments }),
      });
      state.transcript = res.transcript;
      renderSubtitlesPanel();
      renderFlow2Panel();
      toast("Legendas salvas e .SRT atualizado!", "ok");
    } catch (err) {
      toast(`Erro ao salvar legendas: ${err.message}`, "error");
    }
  }

  // ---------- Flow 2 Panel ----------
  let draggedQueueIdx = null;

  function renderFlow2Panel() {
    const queue = $("selection-queue");
    $("f2-sel-count").textContent = String(state.selection.length);
    const totalDur = state.selection.reduce((acc, it) => acc + Math.max(0, it.end - it.start), 0);
    $("f2-total-dur").textContent = fmtTime(totalDur);

    // Subtitle status hint inside Flow 2
    const subHint = $("f2-sub-status-hint");
    if (state.transcript?.segments?.length) {
      subHint.innerHTML = `<span style="color:var(--ok)">✓ Transcrição pronta (${state.transcript.segments.length} falas · ${escapeHtml(state.transcript.detected_language)}). Os tempos serão sincronizados automaticamente com os cortes.</span>`;
    } else {
      subHint.innerHTML = `Nenhuma transcrição gerada ainda. <button type="button" class="link-btn" id="btn-inline-goto-sub">Gerar transcrição na aba Legendas</button>`;
      subHint.querySelector("#btn-inline-goto-sub")?.addEventListener("click", () => switchTab("subtitles"));
    }

    queue.innerHTML = "";
    if (!state.selection.length) {
      queue.innerHTML = `<div class="empty-hint">Nenhum trecho selecionado. Volte à aba Curadoria e marque os trechos desejados.</div>`;
    } else {
      const pid = state.activeProjectId;
      const segMap = new Map((state.analysis?.segments || []).map((s) => [s.id, s]));

      state.selection.forEach((item, idx) => {
        const seg = segMap.get(item.segment_id);
        const thumbUrl = seg?.thumbnails?.[0] ? `/api/projects/${pid}/thumbs/${seg.thumbnails[0]}` : "";
        const row = document.createElement("div");
        row.className = "queue-item";
        row.draggable = true;
        row.dataset.index = String(idx);
        row.innerHTML = `
          <span class="drag-handle" title="Arraste para reordenar" aria-hidden="true">⋮⋮</span>
          <span class="queue-order">${String(idx + 1).padStart(2, "0")}</span>
          ${thumbUrl ? `<img class="queue-thumb" src="${thumbUrl}" alt="${item.segment_id}" draggable="false" />` : `<div class="queue-thumb"></div>`}
          <div class="queue-info">
            <div class="queue-info-top">
              <span class="grade-badge ${item.grade}">${item.grade}</span>
              <span>${item.segment_id}</span>
            </div>
            <div class="queue-info-times">${fmtTime(item.start)} → ${fmtTime(item.end)} (${(item.end - item.start).toFixed(1)}s)</div>
          </div>
          <div class="queue-actions">
            <button type="button" class="btn btn-ghost btn-sm btn-up" title="Mover para cima" ${idx === 0 ? "disabled" : ""}>↑</button>
            <button type="button" class="btn btn-ghost btn-sm btn-down" title="Mover para baixo" ${idx === state.selection.length - 1 ? "disabled" : ""}>↓</button>
            <button type="button" class="btn btn-ghost btn-sm danger-text btn-rem" title="Remover">✕</button>
          </div>
        `;

        // Drag-and-drop reordering
        row.addEventListener("dragstart", (ev) => {
          draggedQueueIdx = idx;
          row.classList.add("dragging");
          if (ev.dataTransfer) {
            ev.dataTransfer.effectAllowed = "move";
            ev.dataTransfer.setData("text/plain", String(idx));
          }
        });

        row.addEventListener("dragover", (ev) => {
          ev.preventDefault();
          if (draggedQueueIdx === null || draggedQueueIdx === idx) return;
          if (ev.dataTransfer) ev.dataTransfer.dropEffect = "move";
          const rect = row.getBoundingClientRect();
          const after = ev.clientY > rect.top + rect.height / 2;
          row.classList.toggle("drag-over-bottom", after);
          row.classList.toggle("drag-over-top", !after);
        });

        row.addEventListener("dragleave", () => {
          row.classList.remove("drag-over-top", "drag-over-bottom");
        });

        row.addEventListener("drop", (ev) => {
          ev.preventDefault();
          const dropAfter = row.classList.contains("drag-over-bottom");
          row.classList.remove("drag-over-top", "drag-over-bottom");
          if (draggedQueueIdx === null || draggedQueueIdx === idx) return;

          const [moved] = state.selection.splice(draggedQueueIdx, 1);
          let insertAt = idx > draggedQueueIdx ? idx - 1 : idx;
          if (dropAfter) insertAt += 1;
          insertAt = Math.max(0, Math.min(state.selection.length, insertAt));
          state.selection.splice(insertAt, 0, moved);
          draggedQueueIdx = null;
          persistSelection();
        });

        row.addEventListener("dragend", () => {
          draggedQueueIdx = null;
          queue.querySelectorAll(".queue-item").forEach((el) => {
            el.classList.remove("dragging", "drag-over-top", "drag-over-bottom");
          });
        });

        row.querySelector(".btn-up").addEventListener("click", () => {
          if (idx === 0) return;
          [state.selection[idx - 1], state.selection[idx]] = [state.selection[idx], state.selection[idx - 1]];
          persistSelection();
        });
        row.querySelector(".btn-down").addEventListener("click", () => {
          if (idx >= state.selection.length - 1) return;
          [state.selection[idx + 1], state.selection[idx]] = [state.selection[idx], state.selection[idx + 1]];
          persistSelection();
        });
        row.querySelector(".btn-rem").addEventListener("click", () => {
          state.selection.splice(idx, 1);
          renderCuratePanel();
          persistSelection();
        });

        queue.appendChild(row);
      });
    }

    renderExportsHistory();
  }

  function renderExportsHistory() {
    const box = $("exports-history");
    const exportsList = state.activeProject?.exports || [];
    box.innerHTML = "";
    if (!exportsList.length) {
      box.innerHTML = `<div class="empty-hint">Nenhuma exportação gerada neste projeto ainda.</div>`;
      return;
    }

    exportsList.forEach((exp) => {
      const card = document.createElement("div");
      card.className = "export-card";
      const modeTitle =
        exp.mode === "soundtrack"
          ? "Vídeo com trilha sonora"
          : exp.mode === "full_video"
            ? "Vídeo inteiro original"
            : exp.mode === "montage"
              ? "Videoclipe único"
              : `${exp.clip_count} mini-vídeos`;
      const artsHtml = (exp.artifacts || [])
        .map(
          (a) => `
          <div class="artifact-row">
            <span class="artifact-name" title="${escapeHtml(a.filename)}">${escapeHtml(a.filename)}</span>
            <div style="display:flex;gap:6px;align-items:center;flex-shrink:0">
              <span class="muted mono small">${fmtBytes(a.size_bytes)}</span>
              ${a.kind === "video" && exp.mode !== "soundtrack" ? `<button type="button" class="btn btn-ghost btn-sm btn-use-st" data-vpath="${escapeHtml(a.path)}">Trilha →</button>` : ""}
              <a class="btn btn-secondary btn-sm" href="${a.url}" target="_blank" rel="noopener">Abrir</a>
            </div>
          </div>`
        )
        .join("");

      card.innerHTML = `
        <div class="export-card-head">
          <div>
            <strong>${modeTitle}</strong>
            <span class="muted small mono"> · ${fmtTime(exp.total_duration)} · ${exp.encoder_used}</span>
          </div>
          <button type="button" class="btn btn-ghost btn-sm btn-open-dir">Abrir pasta</button>
        </div>
        <div class="export-artifacts">${artsHtml}</div>
      `;

      card.querySelectorAll(".btn-use-st").forEach((b) => {
        b.addEventListener("click", () => {
          state.selectedTargetVideoPath = b.dataset.vpath || "";
          switchTab("soundtrack");
        });
      });

      card.querySelector(".btn-open-dir").addEventListener("click", async () => {
        try {
          const res = await api("/api/system/open-folder", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ path: exp.output_dir }),
          });
          if (!res.ok) toast(`Pasta salva em: ${exp.output_dir}`);
        } catch (_) {
          toast(`Pasta salva em: ${exp.output_dir}`);
        }
      });

      box.appendChild(card);
    });
  }

  async function submitFlow2(e) {
    e.preventDefault();
    if (!state.activeProjectId) return;

    const mode = document.querySelector('input[name="export_mode"]:checked')?.value || "montage";
    if (mode !== "full_video" && !state.selection.length) {
      toast("Selecione pelo menos um trecho na aba Curadoria antes de exportar (ou escolha 'Vídeo inteiro original').", "error");
      return;
    }

    const rawCrossfade = parseFloat(String($("f2-crossfade-sec").value || "0.35").replace(",", "."));
    const crossfadeSec = Number.isFinite(rawCrossfade) ? Math.min(2.0, Math.max(0.1, rawCrossfade)) : 0.35;
    const subMode = $("f2-subtitle-mode").value || "none";

    if ((subMode === "burn" || subMode === "soft") && !(state.transcript?.segments?.length)) {
      toast("Gere a transcrição na aba Legendas antes de incluir legendas no vídeo.", "error");
      switchTab("subtitles");
      return;
    }

    const payload = {
      mode,
      encoder: $("f2-encoder").value,
      transition: $("f2-transition").value,
      crossfade_sec: crossfadeSec,
      normalize_audio: $("f2-normalize-audio").checked,
      output_name: $("f2-output-name").value.trim(),
      export_edl: $("f2-export-edl").checked,
      subtitle_mode: subMode,
      subtitle_font_size: parseInt($("f2-sub-font-size").value, 10) || 44,
      export_srt: $("f2-export-srt").checked,
      items: state.selection,
    };

    const btn = $("btn-run-flow2");
    const origText = btn.textContent;
    try {
      btn.disabled = true;
      btn.textContent = "Exportando vídeo...";
      const job = await api(`/api/projects/${state.activeProjectId}/flow2`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      $("job-banner").scrollIntoView({ behavior: "smooth", block: "nearest" });
      await pollJob(job.job_id, async () => {
        await openProject(state.activeProjectId);
        toast("Fluxo 2 concluído! Vídeo exportado. Você já pode adicionar uma trilha sonora na Etapa 5.", "ok");
      });
    } catch (err) {
      toast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = origText;
    }
  }

  // ---------- Stage 5: Soundtrack & Music Library ----------
  function previewAudioTrack(track) {
    const bar = $("music-preview-bar");
    const audio = $("music-preview-audio");
    const src = track.audio_url || track.url;
    if (!src) return;
    $("music-preview-title").textContent = `${track.title}${track.artist ? ` — ${track.artist}` : ""}`;
    $("music-preview-license").textContent = track.license || "";
    bar.classList.remove("hidden");
    if (audio.getAttribute("src") !== src) {
      audio.setAttribute("src", src);
      audio.load();
    }
    audio.play().catch(() => {});
  }

  function renderSelectedTrackBox() {
    const box = $("st-selected-track-box");
    const tr = state.selectedMusic;
    if (!tr) {
      box.className = "selected-track-box";
      box.innerHTML = `<span class="muted small">Nenhuma trilha selecionada — escolha uma música na coluna ao lado.</span>`;
      return;
    }
    box.className = "selected-track-box has-track";
    box.innerHTML = `
      <div class="row-between">
        <div>
          <strong>🎵 ${escapeHtml(tr.title)}</strong>
          <div class="small muted">${escapeHtml(tr.artist || "Trilha")} · ${escapeHtml(tr.license || "Royalty-Free")}${tr.duration ? ` · ${fmtTime(tr.duration)}` : ""}</div>
        </div>
        <button type="button" class="btn btn-ghost btn-sm" id="btn-preview-selected-track">▶ Ouvir</button>
      </div>
      ${
        tr.attribution
          ? `<div class="row-between small" style="margin-top:4px;gap:8px">
               <span class="muted" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${escapeHtml(tr.attribution)}">${escapeHtml(tr.attribution)}</span>
               <button type="button" class="link-btn" id="btn-copy-attrib">Copiar crédito</button>
             </div>`
          : ""
      }
    `;
    box.querySelector("#btn-preview-selected-track")?.addEventListener("click", () => previewAudioTrack(tr));
    box.querySelector("#btn-copy-attrib")?.addEventListener("click", () => {
      navigator.clipboard?.writeText(tr.attribution).then(
        () => toast("Crédito da música copiado!", "ok"),
        () => toast(tr.attribution)
      );
    });
  }

  async function selectMusicTrack(track, btnEl = null) {
    // If track is already local, select immediately
    if (track.local_track_id) {
      const localMatch = state.musicCatalog?.local?.find((x) => x.id === track.local_track_id);
      if (localMatch) {
        state.selectedMusic = localMatch;
        renderSelectedTrackBox();
        renderCuratedMusicList();
        renderLocalMusicList();
        toast(`Trilha "${localMatch.title}" selecionada!`, "ok");
        return;
      }
    }
    if (track.path && track.audio_url) {
      state.selectedMusic = track;
      renderSelectedTrackBox();
      renderCuratedMusicList();
      renderLocalMusicList();
      toast(`Trilha "${track.title}" selecionada!`, "ok");
      return;
    }

    // Online track: download once into local workspace/music library so preview & FFmpeg work offline
    if (track.url) {
      const origText = btnEl ? btnEl.textContent : "";
      if (btnEl) {
        btnEl.disabled = true;
        btnEl.textContent = "Baixando...";
      }
      try {
        const res = await api("/api/music/download", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            url: track.url,
            title: track.title || "",
            artist: track.artist || "",
            license: track.license || "Royalty-Free",
            source: track.source || "url",
            attribution: track.attribution || "",
          }),
        });
        state.selectedMusic = res.track;
        await loadMusicCatalog();
        renderSelectedTrackBox();
        toast(`Trilha "${res.track.title}" baixada e selecionada!`, "ok");
      } catch (err) {
        toast(`Erro ao baixar trilha: ${err.message}`, "error");
      } finally {
        if (btnEl) {
          btnEl.disabled = false;
          btnEl.textContent = origText;
        }
      }
    }
  }

  function renderTrackListInto(container, tracks, { isLocal = false } = {}) {
    container.innerHTML = "";
    if (!tracks || !tracks.length) {
      container.innerHTML = `<div class="empty-hint">${isLocal ? "Nenhuma música na biblioteca local ainda. Baixe uma sugestão ou envie um arquivo do PC." : "Nenhuma trilha encontrada."}</div>`;
      return;
    }

    tracks.forEach((tr) => {
      const isSelected =
        state.selectedMusic &&
        (state.selectedMusic.id === tr.id ||
          (tr.local_track_id && state.selectedMusic.id === tr.local_track_id) ||
          (tr.url && state.selectedMusic.origin_url === tr.url));

      const row = document.createElement("div");
      row.className = `music-row ${isSelected ? "active" : ""}`;
      const durText = tr.duration ? fmtTime(tr.duration) : tr.duration_label || "";
      row.innerHTML = `
        <div class="music-row-info">
          <div class="music-row-title">
            <span>${escapeHtml(tr.title)}</span>
            ${tr.recommended ? `<span class="tag-pill">Recomendada</span>` : ""}
            ${tr.local_track_id && !isLocal ? `<span class="mini-tag">Em cache</span>` : ""}
          </div>
          <div class="music-row-meta">
            ${escapeHtml(tr.artist || "")}${tr.mood ? ` · ${escapeHtml(tr.mood)}` : ""}${tr.bpm ? ` · ${tr.bpm} BPM` : ""}${durText ? ` · ${escapeHtml(durText)}` : ""} · ${escapeHtml(tr.license || "Royalty-Free")}
          </div>
        </div>
        <div class="music-row-actions">
          <button type="button" class="btn btn-ghost btn-sm btn-preview-m" title="Ouvir preview">▶</button>
          <button type="button" class="btn ${isSelected ? "btn-primary" : "btn-secondary"} btn-sm btn-pick-m">
            ${isSelected ? "Selecionada" : isLocal || tr.local_track_id ? "Usar" : "Baixar e usar"}
          </button>
          ${isLocal ? `<button type="button" class="btn btn-ghost btn-sm danger-text btn-del-m" title="Remover da biblioteca">✕</button>` : ""}
        </div>
      `;

      row.querySelector(".btn-preview-m").addEventListener("click", () => previewAudioTrack(tr));
      row.querySelector(".btn-pick-m").addEventListener("click", (ev) => selectMusicTrack(tr, ev.currentTarget));

      if (isLocal) {
        row.querySelector(".btn-del-m").addEventListener("click", async () => {
          await api(`/api/music/${tr.id}`, { method: "DELETE" });
          if (state.selectedMusic?.id === tr.id) {
            state.selectedMusic = null;
            renderSelectedTrackBox();
          }
          await loadMusicCatalog();
          toast("Música removida da biblioteca.");
        });
      }

      container.appendChild(row);
    });
  }

  function renderCuratedMusicList() {
    if (!state.musicCatalog) return;
    const style = state.activeProject?.detected_style || state.analysis?.detected_style || "all";
    $("curated-style-hint").textContent =
      style !== "all"
        ? `Priorizadas para o estilo detectado: ${styleLabel(style)}.`
        : "Trilhas royalty-free selecionadas por estilo de vídeo.";
    renderTrackListInto($("curated-music-list"), state.musicCatalog.curated || []);

    const reposBox = $("external-repos-list");
    reposBox.innerHTML = (state.musicCatalog.repositories || [])
      .map(
        (r) => `
        <a class="repo-card" href="${r.url}" target="_blank" rel="noopener">
          <strong class="small">${escapeHtml(r.name)} ↗</strong>
          <span class="small muted">${escapeHtml(r.license)} — ${escapeHtml(r.description)}</span>
        </a>`
      )
      .join("");
  }

  function renderLocalMusicList() {
    const local = state.musicCatalog?.local || [];
    $("local-music-count").textContent = String(local.length);
    renderTrackListInto($("local-music-list"), local, { isLocal: true });
  }

  async function loadMusicCatalog() {
    try {
      const style = state.activeProject?.detected_style || state.analysis?.detected_style || "all";
      state.musicCatalog = await api(`/api/music/catalog?style=${encodeURIComponent(style)}`);
      renderCuratedMusicList();
      renderLocalMusicList();
    } catch (err) {
      toast(`Erro ao carregar catálogo de músicas: ${err.message}`, "error");
    }
  }

  async function submitMusicSearch(e) {
    e.preventDefault();
    const source = $("music-search-source").value || "incompetech";
    const q = $("music-search-query").value.trim();
    const style = state.activeProject?.detected_style || "";
    const btn = $("btn-music-search");
    const orig = btn.textContent;
    btn.disabled = true;
    btn.textContent = "Buscando...";
    $("music-search-results").innerHTML = `<div class="empty-hint">Consultando repositório ${escapeHtml(source)}...</div>`;
    try {
      const data = await api(
        `/api/music/search?source=${encodeURIComponent(source)}&q=${encodeURIComponent(q)}&style=${encodeURIComponent(style)}`
      );
      renderTrackListInto($("music-search-results"), data.items || []);
    } catch (err) {
      $("music-search-results").innerHTML = `<div class="empty-hint">${escapeHtml(err.message)}</div>`;
      toast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = orig;
    }
  }

  async function submitMusicUrl(e) {
    e.preventDefault();
    const url = $("music-url-input").value.trim();
    if (!url) {
      toast("Cole a URL de um arquivo de áudio (.mp3, .wav, .ogg ou archive.org/details/...).", "error");
      return;
    }
    const btn = $("btn-music-url-download");
    const orig = btn.textContent;
    btn.disabled = true;
    btn.textContent = "Baixando áudio...";
    try {
      const res = await api("/api/music/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url,
          title: $("music-url-title").value.trim(),
          source: "url",
        }),
      });
      state.selectedMusic = res.track;
      $("music-url-form").reset();
      await loadMusicCatalog();
      renderSelectedTrackBox();
      toast(`Trilha "${res.track.title}" baixada e selecionada!`, "ok");
    } catch (err) {
      toast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = orig;
    }
  }

  async function handleMusicUpload(ev) {
    const file = ev.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await api("/api/music/upload", { method: "POST", body: fd });
      state.selectedMusic = res.track;
      await loadMusicCatalog();
      renderSelectedTrackBox();
      toast(`Música "${res.track.title}" adicionada à biblioteca e selecionada!`, "ok");
    } catch (err) {
      toast(`Erro ao enviar música: ${err.message}`, "error");
    } finally {
      ev.target.value = "";
    }
  }

  function renderSoundtrackPanel() {
    const p = state.activeProject;
    if (!p) return;

    // Populate target video selector (Flow 2 exports first, then original video)
    const sel = $("st-target-video");
    const prevVal = state.selectedTargetVideoPath || sel.value;
    sel.innerHTML = "";

    const options = [];
    (p.exports || []).forEach((exp) => {
      if (exp.mode === "soundtrack") return;
      (exp.artifacts || []).forEach((a) => {
        if (a.kind === "video") {
          const prefix =
            exp.mode === "montage"
              ? "Videoclipe"
              : exp.mode === "full_video"
                ? "Vídeo inteiro"
                : "Mini-vídeo";
          options.push({
            path: a.path,
            label: `${prefix}: ${a.filename} (${fmtTime(a.duration)})`,
          });
        }
      });
    });

    options.push({
      path: p.video.path,
      label: `Vídeo original: ${p.video.filename} (${fmtTime(p.video.duration)})`,
    });

    options.forEach((o) => {
      const opt = document.createElement("option");
      opt.value = o.path;
      opt.textContent = o.label;
      if (prevVal && prevVal === o.path) opt.selected = true;
      sel.appendChild(opt);
    });
    if (sel.options.length && sel.selectedIndex < 0) sel.selectedIndex = 0;

    renderSelectedTrackBox();

    // Render soundtrack exports history
    const histBox = $("soundtrack-history");
    const stExports = (p.exports || []).filter((e) => e.mode === "soundtrack");
    histBox.innerHTML = "";
    if (!stExports.length) {
      histBox.innerHTML = `<div class="empty-hint">Nenhum vídeo com trilha gerado neste projeto ainda.</div>`;
    } else {
      stExports.forEach((exp) => {
        const card = document.createElement("div");
        card.className = "export-card";
        const artsHtml = (exp.artifacts || [])
          .map(
            (a) => `
            <div class="artifact-row">
              <span class="artifact-name" title="${escapeHtml(a.filename)}">${escapeHtml(a.filename)}</span>
              <div style="display:flex;gap:6px;align-items:center;flex-shrink:0">
                <span class="muted mono small">${fmtBytes(a.size_bytes)}</span>
                <a class="btn btn-secondary btn-sm" href="${a.url}" target="_blank" rel="noopener">Abrir</a>
              </div>
            </div>`
          )
          .join("");
        card.innerHTML = `
          <div class="export-card-head">
            <div>
              <strong>Vídeo com trilha sonora</strong>
              <span class="muted small mono"> · ${fmtTime(exp.total_duration)} · ${exp.encoder_used}</span>
            </div>
            <button type="button" class="btn btn-ghost btn-sm btn-open-dir">Abrir pasta</button>
          </div>
          <div class="export-artifacts">${artsHtml}</div>
        `;
        card.querySelector(".btn-open-dir").addEventListener("click", async () => {
          try {
            const res = await api("/api/system/open-folder", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ path: exp.output_dir }),
            });
            if (!res.ok) toast(`Pasta salva em: ${exp.output_dir}`);
          } catch (_) {
            toast(`Pasta salva em: ${exp.output_dir}`);
          }
        });
        histBox.appendChild(card);
      });
    }
  }

  async function submitSoundtrack(e) {
    e.preventDefault();
    if (!state.activeProjectId) return;
    if (!state.selectedMusic) {
      toast("Selecione uma música na coluna à esquerda antes de aplicar a trilha.", "error");
      return;
    }

    const mixMode = document.querySelector('input[name="st_mix_mode"]:checked')?.value || "mix";
    const payload = {
      target_video_path: $("st-target-video").value || "",
      music_id: state.selectedMusic.id || null,
      music_path: state.selectedMusic.path || null,
      music_url: state.selectedMusic.url || null,
      music_title: state.selectedMusic.title || "",
      mix_mode: mixMode,
      original_volume: (parseFloat($("st-orig-vol").value) || 100) / 100.0,
      music_volume: (parseFloat($("st-music-vol").value) || 35) / 100.0,
      music_start_sec: Math.max(0, parseFloat($("st-music-start").value) || 0),
      loop_music: $("st-loop-music").checked,
      fade_in_sec: Math.max(0, parseFloat($("st-fade-in").value) || 0),
      fade_out_sec: Math.max(0, parseFloat($("st-fade-out").value) || 0),
      fade_original_out: $("st-fade-orig-out").checked,
      output_name: $("st-output-name").value.trim(),
    };

    const btn = $("btn-run-soundtrack");
    const origText = btn.textContent;
    try {
      btn.disabled = true;
      btn.textContent = "Aplicando trilha sonora...";
      const job = await api(`/api/projects/${state.activeProjectId}/soundtrack`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      $("job-banner").scrollIntoView({ behavior: "smooth", block: "nearest" });
      await pollJob(job.job_id, async () => {
        await openProject(state.activeProjectId);
        toast("Trilha sonora aplicada com sucesso!", "ok");
      });
    } catch (err) {
      toast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = origText;
    }
  }

  // ---------- Background Job Polling ----------
  async function pollJob(jobId, onComplete) {
    state.activeJobId = jobId;
    const banner = $("job-banner");
    const cancelBtn = $("btn-cancel-job");
    cancelBtn.disabled = false;
    cancelBtn.textContent = "Cancelar";
    banner.classList.remove("hidden");

    while (true) {
      const job = await api(`/api/jobs/${jobId}`);
      const pct = Math.round((job.progress || 0) * 100);
      $("job-stage").textContent = job.stage || "Processando...";
      $("job-message").textContent = job.message || "";
      $("job-pct").textContent = `${pct}%`;
      $("job-progress-fill").style.width = `${pct}%`;

      if (job.status === "completed") {
        setTimeout(() => {
          if (state.activeJobId === jobId) banner.classList.add("hidden");
        }, 1600);
        if (onComplete) await onComplete(job);
        return job;
      }
      if (job.status === "cancelled") {
        banner.classList.add("hidden");
        toast("Tarefa cancelada e VRAM liberada.");
        await refreshAiMemory();
        return job;
      }
      if (job.status === "failed") {
        banner.classList.add("hidden");
        throw new Error(job.error || "A tarefa falhou.");
      }
      await new Promise((r) => setTimeout(r, 450));
    }
  }

  // ---------- Local File Browser Modal (Video & Audio) ----------
  function openNewProjectModal(kind = "video") {
    state.fsBrowseKind = kind;
    const isAudio = kind === "audio";
    $("modal-title").textContent = isAudio ? "Selecionar Música do Computador" : "Adicionar Vídeo ao Workflow";
    $("input-local-path").value = "";
    $("input-local-path").placeholder = isAudio
      ? "Ex.: D:\\Musicas\\trilha_viagem.mp3"
      : "Ex.: D:\\Videos\\Viagem\\clip01.mp4";
    document.querySelector(".modal-tabs").classList.toggle("hidden", isAudio);
    $("mtab-browse").classList.remove("hidden");
    $("mtab-upload").classList.add("hidden");
    $("modal-new-project").classList.remove("hidden");
    loadFsBrowser("");
  }

  function closeNewProjectModal() {
    $("modal-new-project").classList.add("hidden");
  }

  async function loadFsBrowser(path) {
    try {
      const kind = state.fsBrowseKind || "video";
      const data = await api(`/api/fs/browse?path=${encodeURIComponent(path || "")}&kind=${encodeURIComponent(kind)}`);
      state.fsCurrentPath = data.current_path;
      state.fsParentPath = data.parent_path;

      $("fs-current-path").textContent = data.current_path;
      $("btn-fs-up").disabled = !data.parent_path;

      const qp = $("fs-quick-paths");
      qp.innerHTML = "";
      (data.quick_paths || []).forEach((q) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "pill-btn";
        b.textContent = q.label;
        b.addEventListener("click", () => loadFsBrowser(q.path));
        qp.appendChild(b);
      });

      const entries = $("fs-entries");
      entries.innerHTML = "";
      const fileList = data.files || data.videos || [];

      if (!data.directories.length && !fileList.length) {
        entries.innerHTML = `<div class="empty-hint" style="padding:14px">Nenhuma pasta ou ${kind === "audio" ? "áudio" : "vídeo"} encontrado aqui.</div>`;
        return;
      }

      data.directories.forEach((d) => {
        const row = document.createElement("button");
        row.type = "button";
        row.className = "fs-row";
        row.innerHTML = `<span class="fs-name">📁 ${escapeHtml(d.name)}</span><span class="muted small">Pasta</span>`;
        row.addEventListener("click", () => loadFsBrowser(d.path));
        entries.appendChild(row);
      });

      fileList.forEach((v) => {
        const row = document.createElement("button");
        row.type = "button";
        row.className = "fs-row video";
        const icon = kind === "audio" ? "🎵" : "🎬";
        row.innerHTML = `<span class="fs-name">${icon} ${escapeHtml(v.name)}</span><span class="mono small muted">${fmtBytes(v.size_bytes)}</span>`;
        row.addEventListener("click", () => {
          $("input-local-path").value = v.path;
          if (kind === "audio") {
            addLocalAudioFromPath(v.path);
          } else {
            createLocalProject(v.path);
          }
        });
        entries.appendChild(row);
      });
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function addLocalAudioFromPath(audioPath) {
    if (!audioPath || !audioPath.trim()) return;
    try {
      $("btn-open-local-path").disabled = true;
      const res = await api("/api/music/local", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ audio_path: audioPath.trim() }),
      });
      closeNewProjectModal();
      state.selectedMusic = res.track;
      await loadMusicCatalog();
      renderSelectedTrackBox();
      toast(`Música "${res.track.title}" selecionada do PC!`, "ok");
    } catch (err) {
      toast(err.message, "error");
    } finally {
      $("btn-open-local-path").disabled = false;
    }
  }

  async function createLocalProject(videoPath) {
    if (!videoPath || !videoPath.trim()) return;
    try {
      $("btn-open-local-path").disabled = true;
      const proj = await api("/api/projects/local", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ video_path: videoPath.trim() }),
      });
      closeNewProjectModal();
      await loadProjects(proj.id);
      switchTab("flow1");
      toast(`Vídeo "${proj.name}" carregado! Pronto para o Fluxo 1.`, "ok");
    } catch (err) {
      toast(err.message, "error");
    } finally {
      $("btn-open-local-path").disabled = false;
    }
  }

  async function submitUpload(e) {
    e.preventDefault();
    const fileInput = $("input-upload-file");
    if (!fileInput.files.length) return;

    const fd = new FormData();
    fd.append("file", fileInput.files[0]);
    const customName = $("input-upload-name").value.trim();
    if (customName) fd.append("name", customName);

    try {
      $("btn-submit-upload").disabled = true;
      $("btn-submit-upload").textContent = "Enviando...";
      const proj = await api("/api/projects/upload", { method: "POST", body: fd });
      closeNewProjectModal();
      $("upload-form").reset();
      await loadProjects(proj.id);
      switchTab("flow1");
      toast(`Vídeo "${proj.name}" enviado! Pronto para o Fluxo 1.`, "ok");
    } catch (err) {
      toast(err.message, "error");
    } finally {
      $("btn-submit-upload").disabled = false;
      $("btn-submit-upload").textContent = "Enviar e criar projeto";
    }
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // ---------- Event Wiring ----------
  function wireEvents() {
    // Top step tabs
    document.querySelectorAll(".step-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    // Modals
    $("btn-new-project").addEventListener("click", () => openNewProjectModal("video"));
    $("btn-empty-new").addEventListener("click", () => openNewProjectModal("video"));
    $("btn-close-modal").addEventListener("click", closeNewProjectModal);
    $("modal-new-project").addEventListener("click", (e) => {
      if (e.target.id === "modal-new-project") closeNewProjectModal();
    });

    document.querySelectorAll(".modal-tab").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll(".modal-tab").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        $("mtab-browse").classList.toggle("hidden", b.dataset.mtab !== "browse");
        $("mtab-upload").classList.toggle("hidden", b.dataset.mtab !== "upload");
      });
    });

    $("btn-fs-up").addEventListener("click", () => {
      if (state.fsParentPath) loadFsBrowser(state.fsParentPath);
    });
    $("btn-open-local-path").addEventListener("click", () => {
      const val = $("input-local-path").value;
      if (state.fsBrowseKind === "audio") {
        addLocalAudioFromPath(val);
      } else {
        createLocalProject(val);
      }
    });
    $("upload-form").addEventListener("submit", submitUpload);

    // Delete project
    $("btn-delete-project").addEventListener("click", async () => {
      if (!state.activeProjectId) return;
      if (!confirm(`Remover o projeto "${state.activeProject.name}" do workspace? (Seu vídeo original no disco NÃO será apagado.)`)) {
        return;
      }
      await api(`/api/projects/${state.activeProjectId}`, { method: "DELETE" });
      state.activeProjectId = null;
      await loadProjects();
      toast("Projeto removido do workspace.");
    });

    // Flow 1 form interactions
    $("f1-style").addEventListener("change", () => {
      const p = state.system?.presets?.find((x) => x.id === $("f1-style").value);
      if (p) $("f1-style-desc").textContent = p.short_description;
    });
    document.querySelectorAll('input[name="mode"]').forEach((r) => {
      r.addEventListener("change", () => {
        const isOllama = document.querySelector('input[name="mode"]:checked')?.value === "ollama";
        $("ollama-options").classList.toggle("hidden", !isOllama);
      });
    });
    $("f1-sensitivity").addEventListener("input", (e) => ($("f1-sens-val").textContent = Number(e.target.value).toFixed(2)));
    $("f1-grade-a").addEventListener("input", (e) => ($("f1-a-val").textContent = e.target.value));
    $("f1-grade-b").addEventListener("input", (e) => ($("f1-b-val").textContent = e.target.value));
    $("flow1-form").addEventListener("submit", submitFlow1);

    // Curate filters & batch selection
    document.querySelectorAll(".filter-pills .pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".filter-pills .pill-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.gradeFilter = btn.dataset.filter;
        renderSegmentsGrid();
      });
    });

    $("btn-sel-a").addEventListener("click", () => {
      const segs = (state.analysis?.segments || []).filter((s) => s.grade === "A");
      state.selection = segs.map((s) => ({ segment_id: s.id, start: s.start, end: s.end, grade: s.grade, note: "" }));
      renderCuratePanel();
      persistSelection();
      toast(`${segs.length} trechos Nota A selecionados.`, "ok");
    });

    $("btn-sel-ab").addEventListener("click", () => {
      const segs = (state.analysis?.segments || []).filter((s) => s.grade === "A" || s.grade === "B");
      state.selection = segs.map((s) => ({ segment_id: s.id, start: s.start, end: s.end, grade: s.grade, note: "" }));
      renderCuratePanel();
      persistSelection();
      toast(`${segs.length} trechos Nota A + B selecionados.`, "ok");
    });

    $("btn-sel-clear").addEventListener("click", () => {
      state.selection = [];
      renderCuratePanel();
      persistSelection();
    });

    $("btn-goto-flow1").addEventListener("click", () => switchTab("flow1"));
    $("btn-goto-subtitles").addEventListener("click", () => switchTab("subtitles"));
    $("btn-goto-flow2").addEventListener("click", () => switchTab("flow2"));

    $("btn-cancel-job").addEventListener("click", async () => {
      if (!state.activeJobId) return;
      const btn = $("btn-cancel-job");
      btn.disabled = true;
      btn.textContent = "Cancelando...";
      try {
        await api(`/api/jobs/${state.activeJobId}/cancel`, { method: "POST" });
      } catch (err) {
        toast(`Erro ao cancelar: ${err.message}`, "error");
        btn.disabled = false;
        btn.textContent = "Cancelar";
      }
    });

    // Waveform click-to-play
    $("waveform-canvas").addEventListener("click", (ev) => {
      if (!state.analysis) return;
      const rect = ev.currentTarget.getBoundingClientRect();
      const ratio = Math.min(1, Math.max(0, (ev.clientX - rect.left) / rect.width));
      const duration = state.analysis.waveform_duration || state.activeProject?.video?.duration || 1;
      const t = ratio * duration;
      const hit = (state.analysis.segments || []).find((s) => t >= s.start && t <= s.end);
      if (hit) {
        playSegment(hit);
      } else {
        $("video-player").currentTime = t;
      }
    });

    // Video player segment stop & playhead update
    const player = $("video-player");
    player.addEventListener("timeupdate", () => {
      if (state.playingSegment && $("chk-loop-segment").checked) {
        if (player.currentTime >= state.playingSegment.end) {
          player.pause();
          state.playingSegment = null;
        }
      }
      if (state.activeTab === "curate") drawWaveform();
    });

    window.addEventListener("resize", () => {
      if (state.activeTab === "curate") drawWaveform();
    });

    // VRAM Manager modal
    $("btn-vram-modal").addEventListener("click", openVramModal);
    $("btn-close-vram").addEventListener("click", closeVramModal);
    $("modal-vram").addEventListener("click", (e) => {
      if (e.target.id === "modal-vram") closeVramModal();
    });
    $("btn-vram-refresh").addEventListener("click", refreshAiMemory);
    $("btn-vram-unload-all").addEventListener("click", async () => {
      const btn = $("btn-vram-unload-all");
      const orig = btn.textContent;
      btn.disabled = true;
      btn.textContent = "Descarregando modelos...";
      try {
        const res = await api("/api/system/ai-memory/unload", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ target: "all" }),
        });
        state.aiMemory = res.status;
        updateVramBadge();
        renderVramModal();
        toast("Todos os modelos de IA foram descarregados da VRAM!", "ok");
      } catch (err) {
        toast(err.message, "error");
      } finally {
        btn.textContent = orig;
        btn.disabled = (state.aiMemory?.total_loaded_count || 0) === 0;
      }
    });

    // Subtitles / Transcription interactions
    $("transcribe-form").addEventListener("submit", submitTranscribe);
    $("btn-save-transcript").addEventListener("click", saveTranscriptEdits);
    $("btn-sub-to-flow2").addEventListener("click", () => {
      if ($("f2-subtitle-mode").value === "none") {
        $("f2-subtitle-mode").value = "burn";
        updateFlow2Visibility();
      }
      switchTab("flow2");
    });

    // Flow 2 form interactions
    const updateFlow2Visibility = (ev = null) => {
      const mode = document.querySelector('input[name="export_mode"]:checked')?.value || "montage";
      const isMontage = mode === "montage";
      const isFull = mode === "full_video";
      const isCrossfade = isMontage && $("f2-transition").value === "crossfade";
      $("montage-options").classList.toggle("hidden", !isMontage);
      $("crossfade-dur-wrap").classList.toggle("hidden", !isCrossfade);
      $("f2-crossfade-sec").disabled = !isCrossfade;

      $("f2-full-video-notice")?.classList.toggle("hidden", !isFull);
      $("selection-queue")?.classList.toggle("dimmed", isFull);

      // If user explicitly chooses full_video and already has a transcript, pre-select burn subtitles
      if (isFull && ev?.target?.name === "export_mode" && $("f2-subtitle-mode").value === "none" && state.transcript?.segments?.length) {
        $("f2-subtitle-mode").value = "burn";
      }

      const isBurn = $("f2-subtitle-mode").value === "burn";
      $("f2-sub-font-wrap").classList.toggle("hidden", !isBurn);
    };
    document.querySelectorAll('input[name="export_mode"]').forEach((r) => r.addEventListener("change", updateFlow2Visibility));
    $("f2-transition").addEventListener("change", updateFlow2Visibility);
    $("f2-subtitle-mode").addEventListener("change", updateFlow2Visibility);
    $("f2-sub-font-size").addEventListener("input", (e) => ($("f2-sub-font-val").textContent = e.target.value));
    updateFlow2Visibility();

    $("flow2-form").addEventListener("submit", submitFlow2);
    $("btn-f2-goto-soundtrack").addEventListener("click", () => switchTab("soundtrack"));

    // Stage 5: Soundtrack / Music Library interactions
    document.querySelectorAll(".music-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.musicTab;
        document.querySelectorAll(".music-tab").forEach((b) => b.classList.toggle("active", b === btn));
        ["curated", "search", "url", "local"].forEach((k) => {
          $(`music-pane-${k}`).classList.toggle("hidden", k !== target);
        });
      });
    });

    $("music-search-form").addEventListener("submit", submitMusicSearch);
    $("music-url-form").addEventListener("submit", submitMusicUrl);
    $("btn-browse-local-audio").addEventListener("click", () => openNewProjectModal("audio"));
    $("input-music-upload").addEventListener("change", handleMusicUpload);

    $("st-target-video").addEventListener("change", (e) => {
      state.selectedTargetVideoPath = e.target.value || "";
    });

    const updateSoundtrackMixVisibility = (ev = null) => {
      const mixMode = document.querySelector('input[name="st_mix_mode"]:checked')?.value || "mix";
      const isReplace = mixMode === "replace";
      $("st-orig-vol-wrap").classList.toggle("hidden", isReplace);
      $("st-fade-orig-wrap").classList.toggle("hidden", isReplace);
      if (ev?.target?.name === "st_mix_mode") {
        const musicVol = $("st-music-vol");
        const cur = parseFloat(musicVol.value) || 35;
        if (isReplace && cur <= 45) {
          musicVol.value = "100";
          $("st-music-vol-val").textContent = "100";
        } else if (!isReplace && cur >= 95) {
          musicVol.value = "35";
          $("st-music-vol-val").textContent = "35";
        }
      }
    };
    document.querySelectorAll('input[name="st_mix_mode"]').forEach((r) =>
      r.addEventListener("change", updateSoundtrackMixVisibility)
    );
    updateSoundtrackMixVisibility();

    $("st-music-vol").addEventListener("input", (e) => ($("st-music-vol-val").textContent = e.target.value));
    $("st-orig-vol").addEventListener("input", (e) => ($("st-orig-vol-val").textContent = e.target.value));
    $("st-fade-in").addEventListener("input", (e) => ($("st-fade-in-val").textContent = Number(e.target.value).toFixed(1)));
    $("st-fade-out").addEventListener("input", (e) => ($("st-fade-out-val").textContent = Number(e.target.value).toFixed(1)));
    $("soundtrack-form").addEventListener("submit", submitSoundtrack);
  }

  // ---------- Boot ----------
  async function init() {
    wireEvents();
    await loadSystemStatus();
    await loadProjects();
  }

  init();
})();
