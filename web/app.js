import { ArchitectureVisualizer } from '/visualizer.js';

const KIND_META = {
  llm: { label: '文本大模型 · LLM', offset: 1 },
  image: { label: '图像生成 · Image', offset: 2 },
  tts: { label: '语音合成 · TTS', offset: 3 },
  asr: { label: '语音识别 · ASR', offset: 4 },
  video: { label: '音视频生成 · Video', offset: 5 },
};

const PARAM_ENUMS = {
  ple_mode: ['auto', 'in_ram', 'ssd', 'off'],
  quantize: [4, 8, 'none'],
  text_encoder_policy: ['resident', 'unload_after_encode', 'ssd_layer_stream'],
  transcript_mode: ['clean', 'verbatim'],
  compute_mode: ['metal4_nax_int8', 'mps_fp16'],
  residency: ['resident', 'staged', 'adaptive_block_stream'],
};

const state = {
  tab: 'dashboard',
  system: null,
  models: [],
  chatHistory: [],
  chatImageDataUrl: null,
  chatAbort: null,
  asrAudioFile: null,
  asrRecorder: null,
  asrChunks: [],
  modalRefreshFn: null,
  openParamPanels: new Set(),
};

const visualizer = new ArchitectureVisualizer();

function fmtGiB(bytes, digits = 1) {
  if (bytes === null || bytes === undefined) return '—';
  return `${(bytes / (1024 ** 3)).toFixed(digits)} GB`;
}

function escapeHtml(str) {
  return String(str ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function toast(message, kind = 'ok') {
  const container = document.getElementById('toast-container');
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => el.remove(), 3600);
}

async function apiJson(url, opts = {}) {
  const resp = await fetch(url, opts);
  const text = await resp.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { raw: text };
  }
  if (!resp.ok) {
    const msg = data?.error?.message || data?.message || text || `HTTP ${resp.status}`;
    throw new Error(msg);
  }
  return data;
}

function activeModelForKind(kind) {
  return state.models.find((m) => m.kind === kind && m.status?.state === 'running') || null;
}

function slotStatusForKind(kind) {
  const active = state.models.find(
    (m) => m.kind === kind && m.status?.state && m.status.state !== 'stopped'
  );
  return active?.status?.state || 'stopped';
}

/* ==================== Polling & Rendering ==================== */

async function refreshSystemAndModels(forceRenderCards = false) {
  try {
    const [sys, modResp] = await Promise.all([
      apiJson('/api/system'),
      apiJson('/api/models'),
    ]);
    const prevRunning = state.tab !== 'dashboard' ? activeModelForKind(state.tab)?.id : null;
    state.system = sys;
    state.models = modResp.models || [];
    renderTopTelemetry();
    if (state.tab === 'dashboard' || forceRenderCards) {
      renderDashboardCards();
    }
    if (state.tab !== 'dashboard') {
      const nowRunning = activeModelForKind(state.tab)?.id || null;
      syncWorkbenchHeaderAndCapabilities(state.tab);
      if (nowRunning !== prevRunning) {
        if (nowRunning) {
          visualizer.attach(state.tab);
        } else {
          visualizer.setOffline(state.tab);
        }
      }
    }
  } catch (err) {
    console.warn('refresh failed', err);
  }
}

function renderTopTelemetry() {
  const sys = state.system;
  if (!sys) return;

  document.getElementById('mock-badge').classList.toggle('hidden', !sys.mock_workers);
  document.getElementById('tele-chip').textContent = sys.chip_name || sys.gpu_name || 'Apple Silicon';

  const naxEl = document.getElementById('tele-nax');
  naxEl.innerHTML = sys.has_metal4_nax
    ? 'Metal 4 NAX <span class="tele-ok">✓</span>'
    : 'Metal 4 NAX <span class="tele-warn">✗ (MPS)</span>';

  document.getElementById('tele-wired').textContent =
    `Wired ${fmtGiB(sys.committed_wired_bytes, 1)} / ${fmtGiB(sys.metal_wired_cap_bytes, 0)}`;
  document.getElementById('tele-ram').textContent =
    `可用 ${fmtGiB(sys.effective_available_bytes, 1)} / ${fmtGiB(sys.total_ram_bytes, 0)}`;

  // Dynamic ports and live status dots on tabs
  for (const [kind, meta] of Object.entries(KIND_META)) {
    const portEl = document.querySelector(`[data-kind-port="${kind}"]`);
    if (portEl) portEl.textContent = String((sys.serve_port || 9000) + meta.offset);
    const dotEl = document.querySelector(`[data-kind-dot="${kind}"]`);
    if (dotEl) {
      dotEl.className = `status-dot ${slotStatusForKind(kind)}`;
    }
  }

  // Dashboard overview meters
  document.getElementById('sys-memory-detail').textContent =
    `${sys.chip_name} · 安全余量 ${fmtGiB(sys.safety_margin_bytes, 1)} · 活跃 Worker 实占 RSS ${fmtGiB(sys.live_workers_rss_bytes, 2)}`;

  const lanIps = sys.lan_ips && sys.lan_ips.length ? sys.lan_ips : ['127.0.0.1'];
  document.getElementById('lan-ip-pill').textContent = `http://${lanIps[0]}:${sys.serve_port}`;
  document.getElementById('lan-ip-pill').title = lanIps.map((ip) => `http://${ip}:${sys.serve_port}`).join('\n');

  const ramPct = sys.total_ram_bytes > 0
    ? Math.min(100, (sys.committed_ram_bytes / sys.total_ram_bytes) * 100)
    : 0;
  document.getElementById('meter-ram-label').textContent =
    `${fmtGiB(sys.committed_ram_bytes, 1)} / 可用 ${fmtGiB(sys.effective_available_bytes, 1)}`;
  document.getElementById('meter-ram-bar').style.width = `${ramPct.toFixed(1)}%`;

  const wiredPct = sys.metal_wired_cap_bytes > 0
    ? Math.min(100, (sys.committed_wired_bytes / sys.metal_wired_cap_bytes) * 100)
    : 0;
  document.getElementById('meter-wired-label').textContent =
    `${fmtGiB(sys.committed_wired_bytes, 1)} / ${fmtGiB(sys.metal_wired_cap_bytes, 1)}`;
  document.getElementById('meter-wired-bar').style.width = `${wiredPct.toFixed(1)}%`;
}

function buildCapabilityBadges(m) {
  const c = m.capabilities || {};
  const tags = [];
  if (m.kind === 'llm') {
    tags.push({ label: 'Chat', on: c.chat });
    tags.push({ label: 'Vision', on: c.vision_input && !m.effective_params?.language_only });
  } else if (m.kind === 'image') {
    tags.push({ label: '文生图', on: c.txt2img });
    tags.push({ label: '图生图', on: c.img2img });
  } else if (m.kind === 'tts') {
    tags.push({ label: 'TTS', on: c.tts });
    tags.push({ label: '克隆需 ref_text', on: c.voice_clone_requires_ref_text });
  } else if (m.kind === 'asr') {
    tags.push({ label: 'ASR', on: c.asr });
    tags.push({ label: '词时间戳', on: c.word_timestamps });
  } else if (m.kind === 'video') {
    tags.push({ label: 'T2AV', on: c.t2av });
    tags.push({ label: 'FL2VA', on: c.fl2va });
    tags.push({ label: 'Ref2VA', on: c.ref2va });
  }
  return tags
    .map((t) => `<span class="badge ${t.on ? 'badge-cyan' : 'badge-off'}">${t.label}</span>`)
    .join('');
}

function buildStatusBadge(status) {
  const st = status?.state || 'stopped';
  if (st === 'running') {
    return `<span class="badge badge-emerald">运行中 · PID ${status.pid} · :${status.port}</span>`;
  }
  if (st === 'starting') {
    return `<span class="badge badge-amber">启动中 · PID ${status.pid}</span>`;
  }
  if (st === 'crashed') {
    const detail = status.signal != null ? `SIG ${status.signal}` : `exit ${status.exit_code ?? '?'}`;
    return `<span class="badge badge-rose">已崩溃 (${detail})</span>`;
  }
  return '<span class="badge">已停止</span>';
}

function renderParamInput(modelId, key, val) {
  const enumOpts = PARAM_ENUMS[key];
  const idAttr = `param-${escapeHtml(modelId)}-${escapeHtml(key)}`;
  if (enumOpts) {
    const opts = enumOpts
      .map((opt) => `<option value="${escapeHtml(opt)}" ${String(val) === String(opt) ? 'selected' : ''}>${escapeHtml(opt)}</option>`)
      .join('');
    return `<label>${escapeHtml(key)}<select data-param-key="${escapeHtml(key)}" data-param-type="${typeof val}" id="${idAttr}">${opts}</select></label>`;
  }
  if (typeof val === 'boolean') {
    return `<label class="checkbox-label" style="padding-top:6px"><input type="checkbox" data-param-key="${escapeHtml(key)}" data-param-type="boolean" ${val ? 'checked' : ''} /><span>${escapeHtml(key)}</span></label>`;
  }
  if (typeof val === 'number') {
    return `<label>${escapeHtml(key)}<input type="number" step="any" data-param-key="${escapeHtml(key)}" data-param-type="number" value="${val}" /></label>`;
  }
  return `<label>${escapeHtml(key)}<input type="text" data-param-key="${escapeHtml(key)}" data-param-type="string" value="${escapeHtml(val ?? '')}" /></label>`;
}

function renderDashboardCards() {
  const container = document.getElementById('models-container');
  // Preserve focus: don't re-render while user is actively editing an input inside a params form
  if (container.contains(document.activeElement) && ['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) {
    return;
  }

  if (!state.models.length) {
    container.innerHTML = '<div class="overview-card">未扫描到模型目录，请检查 `--models-dir` 配置或点击右上角重新扫描。</div>';
    return;
  }

  const sectionsHtml = Object.entries(KIND_META)
    .map(([kind, meta]) => {
      const group = state.models.filter((m) => m.kind === kind);
      if (!group.length) return '';
      const port = (state.system?.serve_port || 9000) + meta.offset;
      const cardsHtml = group.map((m) => renderModelCard(m)).join('');
      return `
        <div class="modality-group">
          <div class="modality-group-head">
            <div class="modality-group-title">
              <span class="status-dot ${slotStatusForKind(kind)}"></span>
              <span>${meta.label}</span>
              <span class="badge mono">:${port}</span>
            </div>
            <span class="field-hint">${group.length} 个模型 · 同模态单实例互斥</span>
          </div>
          <div class="model-grid">${cardsHtml}</div>
        </div>`;
    })
    .join('');

  container.innerHTML = sectionsHtml;
  wireModelCardHandlers(container);
}

function renderModelCard(m) {
  const st = m.status?.state || 'stopped';
  const isRunning = st === 'running' || st === 'starting';
  const b = m.budget;
  const paramsObj = m.effective_params && typeof m.effective_params === 'object' ? m.effective_params : {};
  const paramEntries = Object.entries(paramsObj);
  const isOpen = state.openParamPanels.has(m.id);

  const crashHtml =
    st === 'crashed'
      ? `<div class="crash-banner">
           <strong>Worker 异常退出</strong>（code=${m.status.exit_code ?? 'null'}, signal=${m.status.signal ?? 'null'}）
           ${m.status.stderr_tail ? `<div class="mono" style="margin-top:4px;white-space:pre-wrap">${escapeHtml(m.status.stderr_tail.slice(-260))}</div>` : ''}
         </div>`
      : '';

  const compatHtml = !m.compatible
    ? `<div class="warn-banner">${escapeHtml(m.incompatibility_reason || '硬件内存不足，无法运行此配置')}</div>`
    : '';

  const occupiedHtml = m.slot_occupied_by
    ? `<div class="info-banner">端口 :${m.port} 当前由 <code>${escapeHtml(m.slot_occupied_by)}</code> 占用，启动前需先停止原模型。</div>`
    : '';

  const paramsFormHtml = paramEntries.length
    ? `<details class="params-details" data-params-details="${escapeHtml(m.id)}" ${isOpen ? 'open' : ''}>
         <summary>运行参数配置 (${paramEntries.length})</summary>
         <form class="params-form" data-params-form="${escapeHtml(m.id)}">
           <div class="params-form-grid">
             ${paramEntries.map(([k, v]) => renderParamInput(m.id, k, v)).join('')}
           </div>
           <div style="margin-top:9px;display:flex;justify-content:flex-end">
             <button type="submit" class="btn btn-secondary btn-xs">保存参数</button>
           </div>
         </form>
       </details>`
    : '';

  return `
    <article class="model-card state-${st}">
      <div class="model-card-head">
        <div>
          <div class="model-name">${escapeHtml(m.name)}</div>
          <div class="model-meta">
            <span class="badge mono">${escapeHtml(typeof m.arch === 'string' ? m.arch : JSON.stringify(m.arch))}</span>
            ${buildCapabilityBadges(m)}
            <span class="field-hint mono">磁盘 ${fmtGiB(m.disk_bytes, 1)}</span>
          </div>
        </div>
        ${buildStatusBadge(m.status)}
      </div>

      <div class="budget-strip mono">
        <div>
          <div class="budget-cell-label">常驻权重</div>
          <div class="budget-cell-val">${b ? fmtGiB(b.resident_weights_bytes, 1) : '—'}</div>
        </div>
        <div>
          <div class="budget-cell-label">运行工作集</div>
          <div class="budget-cell-val">${b ? fmtGiB(b.runtime_workspace_bytes, 1) : '—'}</div>
        </div>
        <div>
          <div class="budget-cell-label">Metal Wired</div>
          <div class="budget-cell-val">${b ? fmtGiB(b.metal_wired_bytes, 1) : '—'}</div>
        </div>
        <div>
          <div class="budget-cell-label">${m.rss_bytes ? '实时 RSS' : 'RAM 硬上限'}</div>
          <div class="budget-cell-val">${m.rss_bytes ? fmtGiB(m.rss_bytes, 2) : b ? fmtGiB(b.hard_ram_cap_bytes, 1) : '—'}</div>
        </div>
      </div>

      ${compatHtml}
      ${occupiedHtml}
      ${crashHtml}
      ${paramsFormHtml}

      <div class="card-actions">
        <div class="card-actions-group">
          ${
            isRunning
              ? `<button class="btn btn-danger btn-sm" data-stop-model="${escapeHtml(m.id)}">停止</button>
                 <button class="btn btn-primary btn-sm" data-open-tab="${escapeHtml(m.kind)}">进入工作台</button>`
              : `<button class="btn btn-primary btn-sm" data-start-model="${escapeHtml(m.id)}" ${!m.compatible ? 'disabled' : ''}>启动</button>`
          }
        </div>
        <div class="card-actions-group">
          <button class="btn btn-ghost btn-sm" data-logs-model="${escapeHtml(m.id)}">日志</button>
          <button class="btn btn-ghost btn-sm" data-example-model="${escapeHtml(m.id)}">OpenAI 示例</button>
        </div>
      </div>
    </article>`;
}

function wireModelCardHandlers(container) {
  container.querySelectorAll('[data-params-details]').forEach((el) => {
    el.addEventListener('toggle', () => {
      const id = el.dataset.paramsDetails;
      if (el.open) state.openParamPanels.add(id);
      else state.openParamPanels.delete(id);
    });
  });

  container.querySelectorAll('[data-start-model]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const id = btn.dataset.startModel;
      btn.disabled = true;
      btn.textContent = '启动中...';
      try {
        await apiJson(`/api/models/${encodeURIComponent(id)}/start`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: '{}',
        });
        toast(`已启动 ${id}`);
        await refreshSystemAndModels(true);
      } catch (err) {
        toast(`启动失败: ${err.message}`, 'err');
        await refreshSystemAndModels(true);
      }
    });
  });

  container.querySelectorAll('[data-stop-model]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const id = btn.dataset.stopModel;
      btn.disabled = true;
      btn.textContent = '停止中...';
      try {
        await apiJson(`/api/models/${encodeURIComponent(id)}/stop`, { method: 'POST' });
        toast(`已停止 ${id}`);
        await refreshSystemAndModels(true);
      } catch (err) {
        toast(`停止失败: ${err.message}`, 'err');
        await refreshSystemAndModels(true);
      }
    });
  });

  container.querySelectorAll('[data-open-tab]').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.openTab));
  });

  container.querySelectorAll('[data-logs-model]').forEach((btn) => {
    btn.addEventListener('click', () => openLogsModal(btn.dataset.logsModel));
  });

  container.querySelectorAll('[data-example-model]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const m = state.models.find((x) => x.id === btn.dataset.exampleModel);
      if (!m) return;
      const text = [
        `# 直连 Worker Base URL`,
        m.openai_example.direct_base_url,
        ``,
        `# 经由控制面反代 Base URL`,
        m.openai_example.proxy_base_url,
        ``,
        `# cURL 调用示例`,
        m.openai_example.curl,
      ].join('\n');
      openModal(`OpenAI 调用示例 · ${m.name}`, text, { copyable: true });
    });
  });

  container.querySelectorAll('[data-params-form]').forEach((form) => {
    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const id = form.dataset.paramsForm;
      const payload = {};
      form.querySelectorAll('[data-param-key]').forEach((input) => {
        const key = input.dataset.paramKey;
        const origType = input.dataset.paramType;
        if (input.type === 'checkbox') {
          payload[key] = input.checked;
        } else if (origType === 'number' || input.type === 'number') {
          const num = Number(input.value);
          payload[key] = Number.isNaN(num) ? input.value : num;
        } else if (input.value === 'null' || input.value === '') {
          payload[key] = null;
        } else if (input.tagName === 'SELECT' && !Number.isNaN(Number(input.value))) {
          payload[key] = Number(input.value);
        } else {
          payload[key] = input.value;
        }
      });
      try {
        await apiJson(`/api/models/${encodeURIComponent(id)}/params`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        toast(`已保存 ${id} 参数`);
        await refreshSystemAndModels(true);
      } catch (err) {
        toast(`保存参数失败: ${err.message}`, 'err');
      }
    });
  });
}

/* ==================== Tab Switching ==================== */

function switchTab(tab) {
  state.tab = tab;
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.tab === tab);
  });

  const isDash = tab === 'dashboard';
  document.getElementById('view-dashboard').classList.toggle('active', isDash);
  document.getElementById('view-workbench').classList.toggle('active', !isDash);

  if (isDash) {
    visualizer.detach();
    renderDashboardCards();
    return;
  }

  for (const kind of Object.keys(KIND_META)) {
    document.getElementById(`studio-${kind}`).classList.toggle('hidden', kind !== tab);
  }

  syncWorkbenchHeaderAndCapabilities(tab);
  const running = activeModelForKind(tab);
  if (running) {
    visualizer.attach(tab);
  } else {
    visualizer.setOffline(tab);
  }
}

function syncWorkbenchHeaderAndCapabilities(kind) {
  const running = activeModelForKind(kind);
  const banner = document.getElementById('workbench-offline-banner');
  const labelEl = document.getElementById(`${kind}-active-model`);

  if (running) {
    banner.classList.add('hidden');
    if (labelEl) labelEl.textContent = `运行中: ${running.name} (:${running.port})`;
  } else {
    banner.classList.remove('hidden');
    const candidate = state.models.find((m) => m.kind === kind && m.compatible);
    document.getElementById('offline-banner-title').textContent = `${KIND_META[kind].label} 尚未运行`;
    document.getElementById('offline-banner-desc').textContent = candidate
      ? `可一键启动兼容模型：${candidate.name}`
      : '请先返回控制台查看该模态模型。';
    const quickBtn = document.getElementById('btn-quick-start');
    quickBtn.classList.toggle('hidden', !candidate);
    quickBtn.dataset.modelId = candidate ? candidate.id : '';
    if (labelEl) labelEl.textContent = '未运行';
  }

  // Modality-specific capability gating
  if (kind === 'llm') {
    const allowVision = Boolean(
      running?.capabilities?.vision_input && !running?.effective_params?.language_only
    );
    document.getElementById('chat-vision-wrap').classList.toggle('hidden', !allowVision);
  } else if (kind === 'tts') {
    const asrOnline = Boolean(activeModelForKind('asr'));
    const hint = document.getElementById('tts-asr-hint');
    hint.textContent = asrOnline
      ? 'ASR Worker 当前在线：上传参考音频且 ref_text 留空时，代理将自动调用 ASR 转写并回填。'
      : '提示：ASR Worker 未运行；上传参考音频时请手动填写 ref_text（或先在控制台启动 ASR）。';
  } else if (kind === 'asr') {
    const allowTs = Boolean(running?.capabilities?.word_timestamps ?? true);
    document.getElementById('asr-ts-wrap').classList.toggle('hidden', !allowTs);
  } else if (kind === 'video') {
    const fl2va = Boolean(running?.capabilities?.fl2va);
    const ref2va = Boolean(running?.capabilities?.ref2va);
    document.getElementById('vid-fl2va-group').classList.toggle('hidden', !fl2va);
    document.getElementById('vid-ref2va-group').classList.toggle('hidden', !ref2va);
    const notice = document.getElementById('vid-cap-notice');
    if (!running) {
      notice.textContent = '启动视频模型后将按其真实权重 capabilities 开放首尾帧/参考条件。';
    } else if (!fl2va && !ref2va) {
      notice.textContent = '当前权重仅支持 T2AV 文生音视频（未检测到 transformer_ref，FL2VA/Ref2VA 已自动门控关闭）。';
    } else {
      notice.textContent = `已解锁扩展能力：${[fl2va ? 'FL2VA 首尾帧' : '', ref2va ? 'Ref2VA 参考图/音' : ''].filter(Boolean).join(' · ')}`;
    }
  }
}

/* ==================== Modal ==================== */

function openModal(title, text, { copyable = false, onRefresh = null } = {}) {
  document.getElementById('modal-title').textContent = title;
  document.getElementById('modal-body').textContent = text;
  document.getElementById('modal-copy-btn').classList.toggle('hidden', !copyable);
  document.getElementById('modal-refresh-btn').classList.toggle('hidden', !onRefresh);
  state.modalRefreshFn = onRefresh;
  document.getElementById('modal-backdrop').classList.remove('hidden');
}

function closeModal() {
  document.getElementById('modal-backdrop').classList.add('hidden');
  state.modalRefreshFn = null;
}

async function openLogsModal(modelId) {
  const load = async () => {
    try {
      const data = await apiJson(`/api/models/${encodeURIComponent(modelId)}/logs?tail=300`);
      const text = data.lines?.length ? data.lines.join('\n') : '(暂无日志输出)';
      openModal(`Worker 日志 · ${modelId}`, text, { copyable: true, onRefresh: load });
    } catch (err) {
      toast(`读取日志失败: ${err.message}`, 'err');
    }
  };
  await load();
}

/* ==================== Helper: File to Base64 ==================== */

function fileToDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

function stripDataUrlPrefix(dataUrl) {
  const idx = dataUrl.indexOf(',');
  return idx >= 0 ? dataUrl.slice(idx + 1) : dataUrl;
}

/* ==================== Studio 1: LLM Chat ==================== */

function renderChatMessages() {
  const box = document.getElementById('chat-messages');
  if (!state.chatHistory.length) {
    box.innerHTML = '<div class="chat-empty">发送消息开始多轮流式对话（支持推理过程折叠与可选图像输入）。</div>';
    return;
  }
  box.innerHTML = state.chatHistory
    .map((m) => {
      const reasoningHtml = m.reasoning
        ? `<details class="chat-reasoning" open><summary>思考过程</summary><div>${escapeHtml(m.reasoning)}</div></details>`
        : '';
      const imgHtml = m.imageUrl
        ? `<img src="${m.imageUrl}" style="max-width:220px;border-radius:6px;display:block;margin-bottom:6px" />`
        : '';
      return `
        <div class="chat-msg ${m.role}">
          <div class="chat-msg-role">${m.role === 'user' ? '你' : 'rumlx LLM'}</div>
          ${reasoningHtml}
          ${imgHtml}
          <div>${escapeHtml(m.content || '')}</div>
        </div>`;
    })
    .join('');
  box.scrollTop = box.scrollHeight;
}

async function sendChatMessage() {
  const input = document.getElementById('chat-input');
  const text = input.value.trim();
  if (!text && !state.chatImageDataUrl) return;
  const active = activeModelForKind('llm');
  if (!active) {
    toast('请先启动 LLM 模型', 'err');
    return;
  }

  const userMsg = { role: 'user', content: text, imageUrl: state.chatImageDataUrl };
  state.chatHistory.push(userMsg);
  input.value = '';
  clearChatAttachment();

  const assistantMsg = { role: 'assistant', content: '', reasoning: '' };
  state.chatHistory.push(assistantMsg);
  renderChatMessages();

  const messagesPayload = [];
  const sysPrompt = document.getElementById('chat-system').value.trim();
  if (sysPrompt) messagesPayload.push({ role: 'system', content: sysPrompt });
  for (const m of state.chatHistory.slice(0, -1)) {
    if (m.imageUrl) {
      messagesPayload.push({
        role: m.role,
        content: [
          { type: 'text', text: m.content },
          { type: 'image_url', image_url: { url: m.imageUrl } },
        ],
      });
    } else {
      messagesPayload.push({ role: m.role, content: m.content });
    }
  }

  const sendBtn = document.getElementById('chat-send-btn');
  const stopBtn = document.getElementById('chat-stop-btn');
  sendBtn.disabled = true;
  stopBtn.classList.remove('hidden');
  state.chatAbort = new AbortController();

  try {
    const resp = await fetch('/proxy/llm/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: state.chatAbort.signal,
      body: JSON.stringify({
        model: active.id,
        stream: true,
        messages: messagesPayload,
        temperature: Number(document.getElementById('chat-temp').value) || 0.7,
        top_p: Number(document.getElementById('chat-top-p').value) || 0.9,
        max_tokens: Number(document.getElementById('chat-max-tokens').value) || 1024,
      }),
    });
    if (!resp.ok) {
      throw new Error(await resp.text());
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';
      for (const raw of lines) {
        const line = raw.trim();
        if (!line.startsWith('data:')) continue;
        const payload = line.slice(5).trim();
        if (!payload || payload === '[DONE]') continue;
        try {
          const chunk = JSON.parse(payload);
          const delta = chunk.choices?.[0]?.delta;
          if (delta?.reasoning_content) {
            assistantMsg.reasoning += delta.reasoning_content;
          }
          if (delta?.content) {
            assistantMsg.content += delta.content;
          }
          renderChatMessages();
        } catch {
          // ignore partial
        }
      }
    }
  } catch (err) {
    if (err.name !== 'AbortError') {
      assistantMsg.content += `\n[错误: ${err.message}]`;
      renderChatMessages();
    }
  } finally {
    state.chatAbort = null;
    sendBtn.disabled = false;
    stopBtn.classList.add('hidden');
  }
}

function clearChatAttachment() {
  state.chatImageDataUrl = null;
  document.getElementById('chat-image-input').value = '';
  document.getElementById('chat-image-preview-bar').classList.add('hidden');
}

/* ==================== Studio 2: Image ==================== */

function startProgressPoller(kind, boxId, stageId, pctId, barId) {
  const box = document.getElementById(boxId);
  box.classList.remove('hidden');
  const timer = setInterval(async () => {
    try {
      const p = await apiJson(`/proxy/${kind}/api/progress`);
      const pct = Math.round((p.fraction || 0) * 100);
      document.getElementById(stageId).textContent = p.message || p.stage || '处理中...';
      document.getElementById(pctId).textContent = `${pct}% (${p.step}/${p.total_steps})`;
      document.getElementById(barId).style.width = `${pct}%`;
    } catch {
      // ignore transient
    }
  }, 250);
  return () => clearInterval(timer);
}

async function generateImage() {
  const active = activeModelForKind('image');
  if (!active) return toast('请先启动图像模型', 'err');
  const prompt = document.getElementById('img-prompt').value.trim();
  if (!prompt) return toast('请输入提示词', 'err');

  const body = {
    model: active.id,
    prompt,
    negative_prompt: document.getElementById('img-neg-prompt').value.trim() || undefined,
    width: Number(document.getElementById('img-width').value) || 1024,
    height: Number(document.getElementById('img-height').value) || 1024,
    steps: Number(document.getElementById('img-steps').value) || 4,
    guidance: Number(document.getElementById('img-guidance').value) || 1.0,
  };
  const seedVal = document.getElementById('img-seed').value.trim();
  if (seedVal !== '') body.seed = Number(seedVal);

  const refFile = document.getElementById('img-ref-file').files?.[0];
  if (refFile) {
    body.image_b64 = stripDataUrlPrefix(await fileToDataUrl(refFile));
    body.image_strength = Number(document.getElementById('img-strength').value) || 0.65;
  }

  const genBtn = document.getElementById('img-generate-btn');
  const cancelBtn = document.getElementById('img-cancel-btn');
  genBtn.disabled = true;
  cancelBtn.classList.remove('hidden');
  const stopPoll = startProgressPoller('image', 'img-progress-box', 'img-progress-stage', 'img-progress-pct', 'img-progress-bar');

  const t0 = performance.now();
  try {
    const res = await apiJson('/proxy/image/v1/images/generations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const b64 = res.data?.[0]?.b64_json;
    if (!b64) throw new Error('返回中缺少 b64_json');
    const url = `data:image/png;base64,${b64}`;
    document.getElementById('img-output').src = url;
    document.getElementById('img-download-link').href = url;
    document.getElementById('img-result-meta').textContent =
      `${body.width}×${body.height} · ${body.steps} steps · ${((performance.now() - t0) / 1000).toFixed(2)}s`;
    document.getElementById('img-result-box').classList.remove('hidden');
  } catch (err) {
    toast(`生成失败: ${err.message}`, 'err');
  } finally {
    stopPoll();
    genBtn.disabled = false;
    cancelBtn.classList.add('hidden');
  }
}

/* ==================== Studio 3: TTS ==================== */

async function generateTts() {
  const active = activeModelForKind('tts');
  if (!active) return toast('请先启动 TTS 模型', 'err');
  const text = document.getElementById('tts-text').value.trim();
  if (!text) return toast('请输入合成文本', 'err');

  const errBox = document.getElementById('tts-error-box');
  const autoBox = document.getElementById('tts-auto-ref-notice');
  errBox.classList.add('hidden');
  autoBox.classList.add('hidden');

  const refFile = document.getElementById('tts-ref-audio').files?.[0];
  const refText = document.getElementById('tts-ref-text').value.trim();
  const format = document.getElementById('tts-format').value;

  const genBtn = document.getElementById('tts-generate-btn');
  const cancelBtn = document.getElementById('tts-cancel-btn');
  genBtn.disabled = true;
  cancelBtn.classList.remove('hidden');

  const t0 = performance.now();
  try {
    let resp;
    if (refFile) {
      const form = new FormData();
      form.append('model', active.id);
      form.append('input', text);
      form.append('speed', document.getElementById('tts-speed').value || '1.0');
      form.append('temperature', document.getElementById('tts-temp').value || '0.7');
      form.append('response_format', format);
      form.append('ref_audio', refFile, refFile.name);
      if (refText) form.append('ref_text', refText);
      resp = await fetch('/proxy/tts/v1/audio/speech', { method: 'POST', body: form });
    } else {
      resp = await fetch('/proxy/tts/v1/audio/speech', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: active.id,
          input: text,
          speed: Number(document.getElementById('tts-speed').value) || 1.0,
          temperature: Number(document.getElementById('tts-temp').value) || 0.7,
          response_format: format,
        }),
      });
    }

    if (!resp.ok) {
      const txt = await resp.text();
      let msg = txt;
      try { msg = JSON.parse(txt)?.error?.message || txt; } catch {}
      throw new Error(msg);
    }

    const autoRefHeader = resp.headers.get('x-rumlx-auto-ref-text');
    if (autoRefHeader) {
      const decoded = decodeURIComponent(autoRefHeader);
      document.getElementById('tts-ref-text').value = decoded;
      autoBox.textContent = `已由 ASR 自动转写并回填 ref_text：「${decoded}」`;
      autoBox.classList.remove('hidden');
    }

    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const player = document.getElementById('tts-audio-player');
    player.src = url;
    document.getElementById('tts-download-link').href = url;
    document.getElementById('tts-result-meta').textContent =
      `${(blob.size / 1024).toFixed(1)} KiB · ${((performance.now() - t0) / 1000).toFixed(2)}s`;
    document.getElementById('tts-result-box').classList.remove('hidden');
    player.play().catch(() => {});
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove('hidden');
  } finally {
    genBtn.disabled = false;
    cancelBtn.classList.add('hidden');
  }
}

/* ==================== Studio 4: ASR ==================== */

async function runAsr() {
  const active = activeModelForKind('asr');
  if (!active) return toast('请先启动 ASR 模型', 'err');
  if (!state.asrAudioFile) return toast('请先上传或录制音频', 'err');

  const errBox = document.getElementById('asr-error-box');
  errBox.classList.add('hidden');
  const btn = document.getElementById('asr-run-btn');
  btn.disabled = true;
  btn.textContent = '转写中...';

  try {
    const form = new FormData();
    form.append('file', state.asrAudioFile, state.asrAudioFile.name || 'recording.webm');
    form.append('model', active.id);
    form.append('language', document.getElementById('asr-language').value);
    form.append('transcript_mode', document.getElementById('asr-mode').value);
    if (document.getElementById('asr-word-ts').checked) {
      form.append('timestamp_granularities[]', 'word');
    }

    const res = await apiJson('/proxy/asr/v1/audio/transcriptions', {
      method: 'POST',
      body: form,
    });

    document.getElementById('asr-text-output').textContent = res.text || '(空)';
    const wordsEl = document.getElementById('asr-words-output');
    if (Array.isArray(res.words) && res.words.length) {
      wordsEl.innerHTML = res.words
        .map((w) => `<div class="word-chip">${escapeHtml(w.word)}<span>${Number(w.start).toFixed(2)}-${Number(w.end).toFixed(2)}s</span></div>`)
        .join('');
    } else {
      wordsEl.innerHTML = '';
    }
    document.getElementById('asr-result-box').classList.remove('hidden');
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove('hidden');
  } finally {
    btn.disabled = false;
    btn.textContent = '开始转写';
  }
}

async function toggleMicRecording() {
  const btn = document.getElementById('asr-record-btn');
  if (state.asrRecorder && state.asrRecorder.state === 'recording') {
    state.asrRecorder.stop();
    btn.textContent = '开始录音';
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    state.asrChunks = [];
    const rec = new MediaRecorder(stream);
    rec.ondataavailable = (e) => {
      if (e.data.size > 0) state.asrChunks.push(e.data);
    };
    rec.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());
      const blob = new Blob(state.asrChunks, { type: rec.mimeType || 'audio/webm' });
      state.asrAudioFile = new File([blob], 'mic-recording.webm', { type: blob.type });
      document.getElementById('asr-file-name').textContent = `录音完成 (${(blob.size / 1024).toFixed(1)} KiB)`;
    };
    state.asrRecorder = rec;
    rec.start();
    btn.textContent = '停止录音';
  } catch (err) {
    toast(`无法访问麦克风: ${err.message}`, 'err');
  }
}

/* ==================== Studio 5: Video ==================== */

async function generateVideo() {
  const active = activeModelForKind('video');
  if (!active) return toast('请先启动视频模型', 'err');
  const prompt = document.getElementById('vid-prompt').value.trim();
  if (!prompt) return toast('请输入视频提示词', 'err');

  const errBox = document.getElementById('vid-error-box');
  errBox.classList.add('hidden');

  const payload = {
    model: active.id,
    prompt,
    width: Number(document.getElementById('vid-width').value) || 768,
    height: Number(document.getElementById('vid-height').value) || 448,
    num_frames: Number(document.getElementById('vid-frames').value) || 49,
    steps: Number(document.getElementById('vid-steps').value) || 4,
    fps: Number(document.getElementById('vid-fps').value) || 16,
  };
  const seedVal = document.getElementById('vid-seed').value.trim();
  if (seedVal !== '') payload.seed = Number(seedVal);

  if (active.capabilities?.fl2va) {
    const f1 = document.getElementById('vid-first-frame').files?.[0];
    const f2 = document.getElementById('vid-last-frame').files?.[0];
    if (f1) payload.first_frame = stripDataUrlPrefix(await fileToDataUrl(f1));
    if (f2) payload.last_frame = stripDataUrlPrefix(await fileToDataUrl(f2));
  }
  if (active.capabilities?.ref2va) {
    const ri = document.getElementById('vid-ref-image').files?.[0];
    const ra = document.getElementById('vid-ref-audio').files?.[0];
    if (ri) payload.reference_image = stripDataUrlPrefix(await fileToDataUrl(ri));
    if (ra) payload.reference_audio = stripDataUrlPrefix(await fileToDataUrl(ra));
  }

  const genBtn = document.getElementById('vid-generate-btn');
  const cancelBtn = document.getElementById('vid-cancel-btn');
  genBtn.disabled = true;
  cancelBtn.classList.remove('hidden');
  const stopPoll = startProgressPoller('video', 'vid-progress-box', 'vid-progress-stage', 'vid-progress-pct', 'vid-progress-bar');

  const t0 = performance.now();
  try {
    const resp = await fetch('/proxy/video/v1/videos/generations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      const txt = await resp.text();
      let msg = txt;
      try { msg = JSON.parse(txt)?.error?.message || txt; } catch {}
      throw new Error(msg);
    }

    const ct = resp.headers.get('content-type') || '';
    let videoUrl;
    if (ct.includes('video/mp4')) {
      const blob = await resp.blob();
      videoUrl = URL.createObjectURL(blob);
    } else {
      const data = await resp.json();
      const b64 = data.b64_mp4 || data.data?.[0]?.b64_mp4 || data.data?.[0]?.b64_json;
      if (!b64) throw new Error('返回中不包含 MP4 数据');
      videoUrl = `data:video/mp4;base64,${b64}`;
    }

    const player = document.getElementById('vid-player');
    player.src = videoUrl;
    document.getElementById('vid-download-link').href = videoUrl;
    document.getElementById('vid-result-meta').textContent =
      `${payload.width}×${payload.height} · ${payload.num_frames}f · ${((performance.now() - t0) / 1000).toFixed(2)}s`;
    document.getElementById('vid-result-box').classList.remove('hidden');
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove('hidden');
  } finally {
    stopPoll();
    genBtn.disabled = false;
    cancelBtn.classList.add('hidden');
  }
}

/* ==================== Bootstrap ==================== */

function bindEvents() {
  document.getElementById('tab-nav').addEventListener('click', (e) => {
    const btn = e.target.closest('.tab-btn');
    if (btn) switchTab(btn.dataset.tab);
  });

  document.getElementById('btn-rescan').addEventListener('click', async () => {
    try {
      await apiJson('/api/models/rescan', { method: 'POST' });
      toast('已重新扫描模型目录');
      await refreshSystemAndModels(true);
    } catch (err) {
      toast(`扫描失败: ${err.message}`, 'err');
    }
  });

  document.getElementById('btn-goto-dashboard').addEventListener('click', () => switchTab('dashboard'));
  document.getElementById('btn-quick-start').addEventListener('click', async (e) => {
    const id = e.currentTarget.dataset.modelId;
    if (!id) return;
    e.currentTarget.disabled = true;
    try {
      await apiJson(`/api/models/${encodeURIComponent(id)}/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: '{}',
      });
      toast(`已启动 ${id}`);
      await refreshSystemAndModels(true);
    } catch (err) {
      toast(`启动失败: ${err.message}`, 'err');
    } finally {
      e.currentTarget.disabled = false;
    }
  });

  // Chat controls
  document.getElementById('chat-send-btn').addEventListener('click', sendChatMessage);
  document.getElementById('chat-stop-btn').addEventListener('click', () => {
    if (state.chatAbort) state.chatAbort.abort();
  });
  document.getElementById('chat-clear-btn').addEventListener('click', () => {
    state.chatHistory = [];
    renderChatMessages();
  });
  document.getElementById('chat-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendChatMessage();
    }
  });
  document.getElementById('chat-image-input').addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    state.chatImageDataUrl = await fileToDataUrl(file);
    document.getElementById('chat-image-thumb').src = state.chatImageDataUrl;
    document.getElementById('chat-image-name').textContent = file.name;
    document.getElementById('chat-image-preview-bar').classList.remove('hidden');
  });
  document.getElementById('chat-image-remove').addEventListener('click', clearChatAttachment);

  // Image controls
  document.getElementById('img-strength').addEventListener('input', (e) => {
    document.getElementById('img-strength-val').textContent = e.target.value;
  });
  document.getElementById('img-generate-btn').addEventListener('click', generateImage);
  document.getElementById('img-cancel-btn').addEventListener('click', () => {
    fetch('/proxy/image/api/cancel', { method: 'POST' }).catch(() => {});
  });

  // TTS controls
  document.getElementById('tts-generate-btn').addEventListener('click', generateTts);
  document.getElementById('tts-cancel-btn').addEventListener('click', () => {
    fetch('/proxy/tts/api/cancel', { method: 'POST' }).catch(() => {});
  });

  // ASR controls
  const dropzone = document.getElementById('asr-dropzone');
  document.getElementById('asr-file-input').addEventListener('change', (e) => {
    const file = e.target.files?.[0];
    if (file) {
      state.asrAudioFile = file;
      document.getElementById('asr-file-name').textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KiB)`;
    }
  });
  dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
  });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    const file = e.dataTransfer.files?.[0];
    if (file) {
      state.asrAudioFile = file;
      document.getElementById('asr-file-name').textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KiB)`;
    }
  });
  document.getElementById('asr-record-btn').addEventListener('click', toggleMicRecording);
  document.getElementById('asr-run-btn').addEventListener('click', runAsr);

  // Video controls
  document.getElementById('vid-generate-btn').addEventListener('click', generateVideo);
  document.getElementById('vid-cancel-btn').addEventListener('click', () => {
    fetch('/proxy/video/api/cancel', { method: 'POST' }).catch(() => {});
  });

  // Modal controls
  document.getElementById('modal-close-btn').addEventListener('click', closeModal);
  document.getElementById('modal-backdrop').addEventListener('click', (e) => {
    if (e.target.id === 'modal-backdrop') closeModal();
  });
  document.getElementById('modal-copy-btn').addEventListener('click', async () => {
    const text = document.getElementById('modal-body').textContent;
    try {
      await navigator.clipboard.writeText(text);
      toast('已复制到剪贴板');
    } catch {
      toast('复制失败', 'err');
    }
  });
  document.getElementById('modal-refresh-btn').addEventListener('click', () => {
    if (state.modalRefreshFn) state.modalRefreshFn();
  });
}

bindEvents();
refreshSystemAndModels(true);
setInterval(() => refreshSystemAndModels(false), 2500);
