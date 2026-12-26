import { ArchitectureVisualizer } from '/visualizer.js';

const KIND_META = {
  llm: { label: '文本大模型 · LLM', offset: 1 },
  image: { label: '图像生成 · Image', offset: 2 },
  tts: { label: '语音合成 · TTS', offset: 3 },
  asr: { label: '语音识别 · ASR', offset: 4 },
  video: { label: '音视频生成 · Video', offset: 5 },
  restore: { label: '视频修复 · Restore', offset: 6 },
};

const PARAM_ENUMS = {};

const state = {
  tab: 'dashboard',
  system: null,
  models: [],
  chatHistory: [],
  chatImageDataUrl: null,
  chatAbort: null,
  chatRequestId: null,
  asrAudioFile: null,
  asrRecording: null,
  ttsPlayUrl: null,
  ttsDownloadUrl: null,
  videoDefaultsKey: null,
  restoreDefaultsKey: null,
  restoreActiveJobId: null,
  restoreCancelPending: false,
  restoreSubmitSeq: 0,
  restoreSubmitting: false,
  restorePollTimer: null,
  restoreLastDir: '',
  fsBrowserParent: null,
  modalRefreshFn: null,
  openParamPanels: new Set(),
};

const TARGET_ASR_SAMPLE_RATE = 16000;

const MIC_CAPTURE_WORKLET_CODE = `
class RumlxPcmCaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (input && input.length > 0 && input[0].length > 0) {
      const frames = input[0].length;
      const mono = new Float32Array(frames);
      const chCount = input.length;
      if (chCount === 1) {
        mono.set(input[0]);
      } else {
        for (let c = 0; c < chCount; c++) {
          const ch = input[c];
          for (let i = 0; i < frames; i++) mono[i] += ch[i];
        }
        const inv = 1 / chCount;
        for (let i = 0; i < frames; i++) mono[i] *= inv;
      }
      this.port.postMessage(mono, [mono.buffer]);
    }
    return true;
  }
}
registerProcessor('rumlx-pcm-capture', RumlxPcmCaptureProcessor);
`;

function parseFiniteNumber(raw, fallback) {
  if (raw === null || raw === undefined) return fallback;
  const trimmed = String(raw).trim();
  if (trimmed === '') return fallback;
  const v = Number(trimmed);
  return Number.isFinite(v) ? v : fallback;
}

function parsePositiveNumber(raw, fallback) {
  const v = parseFiniteNumber(raw, fallback);
  return Number.isFinite(v) && v > 0 ? v : fallback;
}

function isFishDrama3(model) {
  const arch = typeof model?.arch === 'string' ? model.arch.toLowerCase() : '';
  return arch === 'fish_drama3' || arch === 'fishdrama3';
}

function hasWavRiffHeader(bytes) {
  return (
    bytes.byteLength >= 12 &&
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46 &&
    bytes[8] === 0x57 &&
    bytes[9] === 0x41 &&
    bytes[10] === 0x56 &&
    bytes[11] === 0x45
  );
}

function writeWavHeader(view, dataByteLength, sampleRate, numChannels = 1) {
  const writeAscii = (offset, str) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };
  const bitsPerSample = 16;
  const blockAlign = numChannels * (bitsPerSample / 8);
  const byteRate = sampleRate * blockAlign;

  writeAscii(0, 'RIFF');
  view.setUint32(4, 36 + dataByteLength, true);
  writeAscii(8, 'WAVE');
  writeAscii(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitsPerSample, true);
  writeAscii(36, 'data');
  view.setUint32(40, dataByteLength, true);
}

function wrapPcm16AsWav(pcmBytes, sampleRate, numChannels = 1) {
  const frameBytes = numChannels * 2;
  const alignedLen = pcmBytes.byteLength - (pcmBytes.byteLength % frameBytes);
  const wav = new Uint8Array(44 + alignedLen);
  const view = new DataView(wav.buffer, wav.byteOffset, wav.byteLength);
  writeWavHeader(view, alignedLen, sampleRate, numChannels);
  wav.set(pcmBytes.subarray(0, alignedLen), 44);
  return wav;
}

function concatFloat32Chunks(chunks) {
  let total = 0;
  for (const c of chunks) total += c.length;
  const out = new Float32Array(total);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out;
}

function downsampleMonoFloat32(samples, inputRate, targetRate = TARGET_ASR_SAMPLE_RATE) {
  if (!samples.length || !inputRate || inputRate === targetRate) {
    return samples;
  }
  if (inputRate < targetRate) {
    const ratio = inputRate / targetRate;
    const outLen = Math.max(1, Math.round(samples.length / ratio));
    const out = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const pos = i * ratio;
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const s0 = samples[Math.min(idx, samples.length - 1)];
      const s1 = samples[Math.min(idx + 1, samples.length - 1)];
      out[i] = s0 + (s1 - s0) * frac;
    }
    return out;
  }
  const ratio = inputRate / targetRate;
  const outLen = Math.max(1, Math.floor(samples.length / ratio));
  const out = new Float32Array(outLen);
  let offset = 0;
  for (let i = 0; i < outLen; i++) {
    const nextOffset = Math.min(samples.length, Math.round((i + 1) * ratio));
    let sum = 0;
    let count = 0;
    for (let j = offset; j < nextOffset; j++) {
      sum += samples[j];
      count++;
    }
    out[i] = count > 0 ? sum / count : samples[Math.min(offset, samples.length - 1)];
    offset = nextOffset;
  }
  return out;
}

function encodeFloat32ToWav(samples, sampleRate = TARGET_ASR_SAMPLE_RATE) {
  const dataByteLength = samples.length * 2;
  const wav = new Uint8Array(44 + dataByteLength);
  const view = new DataView(wav.buffer, wav.byteOffset, wav.byteLength);
  writeWavHeader(view, dataByteLength, sampleRate, 1);
  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    const int16 = clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff);
    view.setInt16(44 + i * 2, Math.max(-32768, Math.min(32767, int16)), true);
  }
  return wav;
}

function applyVideoDefaultsFromModel(model) {
  const eff = model?.effective_params || model?.default_params || {};
  const setPositive = (id, val) => {
    const el = document.getElementById(id);
    const num = Number(val);
    if (el && Number.isFinite(num) && num > 0) {
      el.value = String(num);
    }
  };
  if (eff.width !== undefined) setPositive('vid-width', eff.width);
  if (eff.height !== undefined) setPositive('vid-height', eff.height);
  if (eff.num_frames !== undefined) setPositive('vid-frames', eff.num_frames);
  if (eff.steps !== undefined) setPositive('vid-steps', eff.steps);
  if (eff.fps !== undefined) setPositive('vid-fps', eff.fps);
}

function applyRestoreDefaultsFromModel(model) {
  const eff = model?.effective_params || model?.default_params || {};
  const setSelect = (id, val) => {
    const el = document.getElementById(id);
    if (!el || val === undefined || val === null) return;
    const strVal = String(val);
    if (Array.from(el.options).some((opt) => opt.value === strVal)) {
      el.value = strVal;
    }
  };
  const setNum = (id, val) => {
    const el = document.getElementById(id);
    const num = Number(val);
    if (el && Number.isFinite(num)) {
      el.value = String(num);
    }
  };
  const setCheck = (id, val) => {
    const el = document.getElementById(id);
    if (el && typeof val === 'boolean') {
      el.checked = val;
    }
  };
  if (eff.resolution_mode !== undefined) setSelect('restore-resolution', eff.resolution_mode);
  if (eff.decoder !== undefined) setSelect('restore-decoder', eff.decoder);
  if (eff.step_cache_mode !== undefined) setSelect('restore-step-cache', eff.step_cache_mode);
  if (eff.steps !== undefined) setNum('restore-steps', eff.steps);
  if (eff.cfg_scale !== undefined) setNum('restore-cfg-scale', eff.cfg_scale);
  if (eff.seed !== undefined) setNum('restore-seed', eff.seed);
  if (eff.noise_scale !== undefined) setNum('restore-noise-scale', eff.noise_scale);
  if (eff.cfg_cache !== undefined) setCheck('restore-cfg-cache', eff.cfg_cache);
  if (eff.shared_noise !== undefined) setCheck('restore-shared-noise', eff.shared_noise);
  updateRestoreOutputPreview();
}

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
    const msg = data?.error?.message || text || `HTTP ${resp.status}`;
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

function hydrateSystemMetadata(sys) {
  if (!sys || typeof sys !== 'object') return;
  if (sys.param_enums && typeof sys.param_enums === 'object') {
    for (const [key, values] of Object.entries(sys.param_enums)) {
      if (Array.isArray(values) && values.length > 0) {
        PARAM_ENUMS[key] = values;
      }
    }
  }
  if (Array.isArray(sys.modalities)) {
    for (const mod of sys.modalities) {
      if (!mod || !mod.kind) continue;
      const existing = KIND_META[mod.kind] || {};
      const serverLabel = typeof mod.label === 'string' && mod.label ? mod.label : null;
      KIND_META[mod.kind] = {
        ...existing,
        label: existing.label || serverLabel || mod.kind,
        serverLabel: serverLabel || existing.serverLabel || mod.kind,
        badge: mod.badge || existing.badge,
        offset: Number.isInteger(mod.port_offset) ? mod.port_offset : existing.offset,
        defaultPort: Number.isInteger(mod.default_port) ? mod.default_port : existing.defaultPort,
        endpoint: mod.primary_endpoint || existing.endpoint,
        localOnly: Boolean(mod.local_only),
      };
    }
  }
}

function controlPlanePort() {
  if (state.system?.serve_port) return state.system.serve_port;
  if (window.location.port) return window.location.port;
  return window.location.protocol === 'https:' ? 443 : 9000;
}

function localLoopbackUrl() {
  return `http://127.0.0.1:${controlPlanePort()}`;
}

function restoreWorkerPort() {
  return Number(controlPlanePort()) + (KIND_META.restore?.offset ?? 6);
}

async function refreshSystemAndModels(forceRenderCards = false) {
  try {
    const [sys, modResp] = await Promise.all([
      apiJson('/api/system'),
      apiJson('/api/models'),
    ]);
    const prevRunning = state.tab !== 'dashboard' ? activeModelForKind(state.tab)?.id : null;
    state.system = sys;
    hydrateSystemMetadata(sys);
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
  const basePort = Number(sys.serve_port || window.location.port || 9000);
  for (const [kind, meta] of Object.entries(KIND_META)) {
    const portEl = document.querySelector(`[data-kind-port="${kind}"]`);
    if (portEl) portEl.textContent = String(basePort + meta.offset);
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
  } else if (m.kind === 'restore') {
    tags.push({ label: '视频修复', on: Boolean(c.video_restore) });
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
      const port = Number(state.system?.serve_port || window.location.port || 9000) + meta.offset;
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
        } else if (
          input.tagName === 'SELECT' &&
          Array.isArray(PARAM_ENUMS[key]) &&
          PARAM_ENUMS[key].some((o) => typeof o === 'number') &&
          !Number.isNaN(Number(input.value))
        ) {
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

  if (tab === 'video') {
    // Force re-alignment to the active worker's effective_params when opening/switching to Video.
    state.videoDefaultsKey = null;
  } else if (tab === 'restore') {
    state.restoreDefaultsKey = null;
    updateRestoreLocalOnlyHint();
    updateRestoreOutputPreview();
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
    const chatMaxInput = document.getElementById('chat-max-tokens');
    if (chatMaxInput) {
      const ctx = running?.effective_params?.max_context;
      chatMaxInput.placeholder = ctx ? `自动 (≤${ctx})` : '自动 (随上下文)';
    }
  } else if (kind === 'tts') {
    const asrOnline = Boolean(activeModelForKind('asr'));
    const hint = document.getElementById('tts-asr-hint');
    hint.textContent = asrOnline
      ? 'ASR Worker 当前在线：上传参考音频且 ref_text 留空时，代理将自动调用 ASR 转写并回填。'
      : '提示：ASR Worker 未运行；上传参考音频时请手动填写 ref_text（或先在控制台启动 ASR）。';
    const ttsTarget = running || state.models.find((m) => m.kind === 'tts') || null;
    const speedInput = document.getElementById('tts-speed');
    if (speedInput) {
      if (isFishDrama3(ttsTarget)) {
        speedInput.value = '1.0';
        speedInput.disabled = true;
        speedInput.title = 'Fish Audio Drama 3 不支持调速，已固定为 1.0';
      } else {
        speedInput.disabled = false;
        speedInput.title = '';
      }
    }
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
      notice.textContent = '启动视频模型后将按其真实 capabilities 开放支持的能力。';
    } else if (!fl2va && !ref2va) {
      notice.textContent = '当前模型仅开放 T2AV 文生音视频（FL2VA 首尾帧 / Ref2VA 参考条件管线尚未启用，已门控关闭以防静默丢输入）。';
    } else {
      notice.textContent = `已解锁扩展能力：${[fl2va ? 'FL2VA 首尾帧' : '', ref2va ? 'Ref2VA 参考图/音' : ''].filter(Boolean).join(' · ')}`;
    }

    const videoSource = running || state.models.find((m) => m.kind === 'video') || null;
    const videoKey = videoSource
      ? `${running ? 'run' : 'idle'}:${videoSource.id}:${running?.status?.pid ?? ''}:${JSON.stringify(videoSource.effective_params || {})}`
      : null;
    if (videoSource && videoKey !== state.videoDefaultsKey) {
      applyVideoDefaultsFromModel(videoSource);
      state.videoDefaultsKey = videoKey;
    }
  } else if (kind === 'restore') {
    const restoreSource = running || state.models.find((m) => m.kind === 'restore') || null;
    const restoreKey = restoreSource
      ? `${running ? 'run' : 'idle'}:${restoreSource.id}:${running?.status?.pid ?? ''}:${JSON.stringify(restoreSource.effective_params || {})}`
      : null;
    if (restoreSource && restoreKey !== state.restoreDefaultsKey) {
      applyRestoreDefaultsFromModel(restoreSource);
      state.restoreDefaultsKey = restoreKey;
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

let chatRenderRafId = null;

function scheduleRenderChatMessages() {
  if (chatRenderRafId !== null) return;
  if (typeof requestAnimationFrame !== 'function') {
    renderChatMessages();
    return;
  }
  chatRenderRafId = requestAnimationFrame(() => {
    chatRenderRafId = null;
    renderChatMessages();
  });
}

function renderChatMessages() {
  if (chatRenderRafId !== null && typeof cancelAnimationFrame === 'function') {
    cancelAnimationFrame(chatRenderRafId);
    chatRenderRafId = null;
  }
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
      const noticeHtml = m.notice
        ? `<div class="chat-msg-notice ${m.notice.kind === 'err' ? 'err' : 'warn'}">${escapeHtml(m.notice.text)}</div>`
        : '';
      return `
        <div class="chat-msg ${m.role}">
          <div class="chat-msg-role">${m.role === 'user' ? '你' : 'rumlx LLM'}</div>
          ${reasoningHtml}
          ${imgHtml}
          <div>${escapeHtml(m.content || '')}</div>
          ${noticeHtml}
        </div>`;
    })
    .join('');
  box.scrollTop = box.scrollHeight;
}

function processChatSsePayload(payload, streamState, onRequestId) {
  if (payload === '[DONE]') {
    streamState.sawDone = true;
    return;
  }
  let chunk;
  try {
    chunk = JSON.parse(payload);
  } catch (e) {
    streamState.parseErrorCount += 1;
    console.warn('Invalid chat SSE payload', e);
    return;
  }
  if (chunk.id && !streamState.requestId) {
    streamState.requestId = chunk.id;
    if (onRequestId) onRequestId(chunk.id);
  }
  if (chunk.error) {
    streamState.streamError = chunk.error.message || (typeof chunk.error === 'object' ? JSON.stringify(chunk.error) : String(chunk.error));
  }
  const choice = chunk.choices?.[0];
  const delta = choice?.delta;
  if (delta?.reasoning_content) {
    streamState.assistantMsg.reasoning += delta.reasoning_content;
  }
  if (delta?.content) {
    streamState.assistantMsg.content += delta.content;
  }
  if (typeof choice?.finish_reason === 'string' && choice.finish_reason) {
    streamState.finishReason = choice.finish_reason;
  }
}

function finalizeChatStreamState(streamState) {
  if (streamState.streamError) {
    streamState.assistantMsg.notice = {
      kind: 'err',
      text: `生成中断 (服务端错误): ${streamState.streamError}`,
    };
  } else if (streamState.finishReason === 'length') {
    streamState.assistantMsg.notice = {
      kind: 'warn',
      text: '已达到最大生成 Token 限制 (finish_reason: length)，回复被截断；可调大或留空 Max Tokens 后重试。',
    };
  } else if (streamState.finishReason === 'content_filter') {
    streamState.assistantMsg.notice = {
      kind: 'warn',
      text: '生成因内容过滤提前结束 (finish_reason: content_filter)。',
    };
  } else if (streamState.finishReason === 'cancelled') {
    streamState.assistantMsg.notice = {
      kind: 'warn',
      text: '生成已取消。',
    };
  } else if (!streamState.sawDone && !streamState.finishReason) {
    streamState.assistantMsg.notice = {
      kind: 'err',
      text: '流式连接在完成前意外断开（未收到 [DONE] / finish_reason），内容可能不完整。',
    };
  }
}

async function consumeChatSseStream(reader, streamState, onRender, onRequestId) {
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { value, done } = await reader.read();
    buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = done ? '' : (lines.pop() || '');
    for (const raw of lines) {
      const line = raw.trim();
      if (!line.startsWith('data:')) continue;
      const payload = line.slice(5).trim();
      if (!payload) continue;
      processChatSsePayload(payload, streamState, onRequestId);
    }
    if (onRender) onRender();
    if (done) break;
  }
}

function stopChatGeneration() {
  const reqId = state.chatRequestId;
  const ctrl = state.chatAbort;
  if (reqId) {
    fetch(`/proxy/llm/api/cancel/${encodeURIComponent(reqId)}`, { method: 'POST' }).catch(() => {});
  } else if (ctrl) {
    fetch('/proxy/llm/api/cancel', { method: 'POST' }).catch(() => {});
  }
  if (ctrl) ctrl.abort();
}

async function sendChatMessage() {
  if (state.chatAbort) return;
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

  const rawMaxTokens = document.getElementById('chat-max-tokens').value.trim();
  const explicitMaxTokens = rawMaxTokens === '' ? null : parsePositiveNumber(rawMaxTokens, null);
  const reqBody = {
    model: active.id,
    stream: true,
    messages: messagesPayload,
    temperature: parseFiniteNumber(document.getElementById('chat-temp').value, 0.7),
    top_p: parseFiniteNumber(document.getElementById('chat-top-p').value, 0.9),
  };
  if (explicitMaxTokens !== null) {
    reqBody.max_tokens = Math.max(1, Math.round(explicitMaxTokens));
  }

  const sendBtn = document.getElementById('chat-send-btn');
  const stopBtn = document.getElementById('chat-stop-btn');
  const localAbort = new AbortController();
  state.chatAbort = localAbort;
  state.chatRequestId = null;
  sendBtn.disabled = true;
  stopBtn.classList.remove('hidden');

  const streamState = {
    assistantMsg,
    requestId: null,
    sawDone: false,
    finishReason: null,
    streamError: null,
    parseErrorCount: 0,
  };

  try {
    const resp = await fetch('/proxy/llm/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: localAbort.signal,
      body: JSON.stringify(reqBody),
    });
    if (!resp.ok) {
      throw new Error(await resp.text());
    }

    await consumeChatSseStream(
      resp.body.getReader(),
      streamState,
      scheduleRenderChatMessages,
      (reqId) => {
        if (state.chatAbort === localAbort) state.chatRequestId = reqId;
      }
    );
    if (!localAbort.signal.aborted) {
      finalizeChatStreamState(streamState);
      renderChatMessages();
    }
  } catch (err) {
    if (err.name !== 'AbortError' && !localAbort.signal.aborted) {
      assistantMsg.content += `\n[错误: ${err.message}]`;
      renderChatMessages();
    }
  } finally {
    if (state.chatAbort === localAbort) {
      state.chatAbort = null;
      state.chatRequestId = null;
      sendBtn.disabled = false;
      stopBtn.classList.add('hidden');
    }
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
    width: parsePositiveNumber(document.getElementById('img-width').value, 1024),
    height: parsePositiveNumber(document.getElementById('img-height').value, 1024),
    steps: parsePositiveNumber(document.getElementById('img-steps').value, 4),
    guidance: parseFiniteNumber(document.getElementById('img-guidance').value, 1.0),
  };
  const seedVal = document.getElementById('img-seed').value.trim();
  if (seedVal !== '') body.seed = Number(seedVal);

  const refFile = document.getElementById('img-ref-file').files?.[0];
  if (refFile) {
    body.image_b64 = stripDataUrlPrefix(await fileToDataUrl(refFile));
    body.image_strength = parseFiniteNumber(document.getElementById('img-strength').value, 0.65);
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
  const isPcm = format === 'pcm';
  const speedVal = isFishDrama3(active)
    ? 1.0
    : parsePositiveNumber(document.getElementById('tts-speed').value, 1.0);
  const tempVal = parseFiniteNumber(document.getElementById('tts-temp').value, 0.7);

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
      form.append('speed', String(speedVal));
      form.append('temperature', String(tempVal));
      form.append('response_format', format);
      if (isPcm) form.append('stream', 'true');
      form.append('ref_audio', refFile, refFile.name);
      if (refText) form.append('ref_text', refText);
      resp = await fetch('/proxy/tts/v1/audio/speech', { method: 'POST', body: form });
    } else {
      const jsonPayload = {
        model: active.id,
        input: text,
        speed: speedVal,
        temperature: tempVal,
        response_format: format,
      };
      if (isPcm) jsonPayload.stream = true;
      resp = await fetch('/proxy/tts/v1/audio/speech', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(jsonPayload),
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

    const rawBytes = new Uint8Array(await resp.arrayBuffer());
    const respContentType = (resp.headers.get('content-type') || '').toLowerCase();
    const srHeader = Number(resp.headers.get('x-audio-sample-rate'));
    const sampleRate = Number.isFinite(srHeader) && srHeader > 0 ? Math.round(srHeader) : 44100;
    const isRawPcm = (isPcm || respContentType.includes('audio/pcm')) && !hasWavRiffHeader(rawBytes);

    if (state.ttsPlayUrl) {
      URL.revokeObjectURL(state.ttsPlayUrl);
      state.ttsPlayUrl = null;
    }
    if (state.ttsDownloadUrl) {
      URL.revokeObjectURL(state.ttsDownloadUrl);
      state.ttsDownloadUrl = null;
    }

    const player = document.getElementById('tts-audio-player');
    const dlLink = document.getElementById('tts-download-link');

    if (isRawPcm) {
      const wavBytes = wrapPcm16AsWav(rawBytes, sampleRate, 1);
      const playBlob = new Blob([wavBytes], { type: 'audio/wav' });
      const pcmBlob = new Blob([rawBytes], { type: 'audio/pcm' });
      state.ttsPlayUrl = URL.createObjectURL(playBlob);
      state.ttsDownloadUrl = URL.createObjectURL(pcmBlob);
      player.src = state.ttsPlayUrl;
      dlLink.href = state.ttsDownloadUrl;
      dlLink.download = 'rumlx-speech.pcm';
      dlLink.textContent = '下载 PCM';
    } else {
      const wavBlob = new Blob([rawBytes], { type: 'audio/wav' });
      state.ttsPlayUrl = URL.createObjectURL(wavBlob);
      player.src = state.ttsPlayUrl;
      dlLink.href = state.ttsPlayUrl;
      dlLink.download = 'rumlx-speech.wav';
      dlLink.textContent = '下载 WAV';
    }

    const formatTag = isRawPcm ? `PCM16 ${sampleRate} Hz · ` : '';
    document.getElementById('tts-result-meta').textContent =
      `${formatTag}${(rawBytes.byteLength / 1024).toFixed(1)} KiB · ${((performance.now() - t0) / 1000).toFixed(2)}s`;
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
    form.append('file', state.asrAudioFile, state.asrAudioFile.name || 'mic-recording.wav');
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
  if (state.asrRecording) {
    const rec = state.asrRecording;
    state.asrRecording = null;
    btn.textContent = '开始录音';
    try {
      rec.source.disconnect();
      rec.processor.disconnect();
      rec.muteGain.disconnect();
    } catch {
      // ignore disconnect errors
    }
    rec.stream.getTracks().forEach((t) => t.stop());
    if (rec.workletUrl) {
      URL.revokeObjectURL(rec.workletUrl);
    }
    try {
      await rec.audioCtx.close();
    } catch {
      // ignore close errors
    }

    const monoRaw = concatFloat32Chunks(rec.chunks);
    const pcm16k = downsampleMonoFloat32(monoRaw, rec.sampleRate, TARGET_ASR_SAMPLE_RATE);
    if (!pcm16k.length) {
      toast('未采集到有效音频，请重试', 'err');
      document.getElementById('asr-file-name').textContent = '未选择音频';
      return;
    }

    const wavBytes = encodeFloat32ToWav(pcm16k, TARGET_ASR_SAMPLE_RATE);
    const blob = new Blob([wavBytes], { type: 'audio/wav' });
    state.asrAudioFile = new File([blob], 'mic-recording.wav', { type: 'audio/wav' });
    const durationSecs = pcm16k.length / TARGET_ASR_SAMPLE_RATE;
    document.getElementById('asr-file-name').textContent =
      `mic-recording.wav (${durationSecs.toFixed(1)}s · 16 kHz · ${(blob.size / 1024).toFixed(1)} KiB)`;
    return;
  }

  let stream = null;
  let audioCtx = null;
  let workletUrl = null;
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx || !navigator.mediaDevices?.getUserMedia) {
      throw new Error('当前浏览器不支持 AudioContext 麦克风录音');
    }
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioCtx = new AudioCtx();
    if (audioCtx.state === 'suspended') {
      await audioCtx.resume();
    }

    const source = audioCtx.createMediaStreamSource(stream);
    const muteGain = audioCtx.createGain();
    muteGain.gain.value = 0;
    const chunks = [];

    let processor = null;
    if (audioCtx.audioWorklet && typeof AudioWorkletNode !== 'undefined') {
      try {
        const modBlob = new Blob([MIC_CAPTURE_WORKLET_CODE], { type: 'application/javascript' });
        workletUrl = URL.createObjectURL(modBlob);
        await audioCtx.audioWorklet.addModule(workletUrl);
        processor = new AudioWorkletNode(audioCtx, 'rumlx-pcm-capture', {
          numberOfInputs: 1,
          numberOfOutputs: 1,
          channelCount: 1,
        });
        processor.port.onmessage = (ev) => {
          if (ev.data instanceof Float32Array && ev.data.length > 0) {
            chunks.push(ev.data);
          }
        };
      } catch {
        if (workletUrl) {
          URL.revokeObjectURL(workletUrl);
          workletUrl = null;
        }
        processor = null;
      }
    }

    if (!processor) {
      // Cross-browser fallback (Chrome / Firefox / Safari) when AudioWorklet is unavailable.
      const scriptNode = audioCtx.createScriptProcessor(4096, 1, 1);
      scriptNode.onaudioprocess = (ev) => {
        const inBuf = ev.inputBuffer;
        const frames = inBuf.length;
        const chCount = inBuf.numberOfChannels;
        if (frames <= 0 || chCount <= 0) return;
        const mono = new Float32Array(frames);
        if (chCount === 1) {
          mono.set(inBuf.getChannelData(0));
        } else {
          for (let c = 0; c < chCount; c++) {
            const ch = inBuf.getChannelData(c);
            for (let i = 0; i < frames; i++) mono[i] += ch[i];
          }
          const inv = 1 / chCount;
          for (let i = 0; i < frames; i++) mono[i] *= inv;
        }
        chunks.push(mono);
      };
      processor = scriptNode;
    }

    source.connect(processor);
    processor.connect(muteGain);
    muteGain.connect(audioCtx.destination);

    state.asrRecording = {
      stream,
      audioCtx,
      source,
      processor,
      muteGain,
      workletUrl,
      chunks,
      sampleRate: audioCtx.sampleRate,
    };
    btn.textContent = '停止录音';
    document.getElementById('asr-file-name').textContent =
      `录音中 (PCM ${audioCtx.sampleRate} Hz → 16 kHz RIFF WAV)...`;
  } catch (err) {
    if (workletUrl) URL.revokeObjectURL(workletUrl);
    if (stream) stream.getTracks().forEach((t) => t.stop());
    if (audioCtx) audioCtx.close().catch(() => {});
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

  const eff = active.effective_params || {};
  const fallbackWidth = parsePositiveNumber(eff.width, 768);
  const fallbackHeight = parsePositiveNumber(eff.height, 448);
  const fallbackFrames = parsePositiveNumber(eff.num_frames, 49);
  const fallbackSteps = parsePositiveNumber(eff.steps, 4);
  const fallbackFps = parsePositiveNumber(eff.fps, 24);

  const payload = {
    model: active.id,
    prompt,
    width: parsePositiveNumber(document.getElementById('vid-width').value, fallbackWidth),
    height: parsePositiveNumber(document.getElementById('vid-height').value, fallbackHeight),
    num_frames: parsePositiveNumber(document.getElementById('vid-frames').value, fallbackFrames),
    steps: parsePositiveNumber(document.getElementById('vid-steps').value, fallbackSteps),
    fps: parsePositiveNumber(document.getElementById('vid-fps').value, fallbackFps),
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

/* ==================== Studio 6: Video Restore (:9006) ==================== */

const RESTORE_STAGE_LABELS = {
  queued: '排队初始化',
  probing: '探测视频元数据 (ffprobe)',
  ffmpeg_decode: 'FFmpeg 流式解码',
  decode: 'FFmpeg 流式解码',
  vae_encode: '3D Causal VAE 编码',
  nadit_3b: 'NaDiT-3B 扩散修复',
  diffusion: 'NaDiT-3B 扩散修复',
  vae_decode: '3D Causal VAE 解码',
  ffmpeg_encode: 'FFmpeg 编码与音频封装',
  encode: 'FFmpeg 编码与音频封装',
  finalizing: '原子提交输出文件',
  completed: '修复完成',
  cancelled: '任务已取消',
  failed: '任务失败',
};

function isLocalLoopbackBrowserHost() {
  const host = (window.location.hostname || '').toLowerCase();
  return host === '127.0.0.1' || host === 'localhost' || host === '::1' || host === '[::1]';
}

function showRestoreLocalOnlyBanner(show) {
  const banner = document.getElementById('restore-local-only-banner');
  const msgEl = document.getElementById('restore-local-only-msg');
  if (!banner || !msgEl) return;
  msgEl.innerHTML = `请在本机通过 <code>${escapeHtml(localLoopbackUrl())}</code> 打开以使用本地视频修复。`;
  banner.classList.toggle('hidden', !show);
}

function updateRestoreLocalOnlyHint() {
  if (!isLocalLoopbackBrowserHost()) {
    showRestoreLocalOnlyBanner(true);
  }
}

function isLocalOnlyHttpError(status, data) {
  if (status !== 403) return false;
  const code = data?.error?.code;
  return code === 'local_only' || code === 'forbidden_origin';
}

function basenameOfPath(p) {
  const cleaned = String(p || '').replace(/\/+$/, '');
  const idx = cleaned.lastIndexOf('/');
  return idx >= 0 ? cleaned.slice(idx + 1) : cleaned;
}

function dirnameOfPath(p) {
  const cleaned = String(p || '').replace(/\/+$/, '');
  const idx = cleaned.lastIndexOf('/');
  if (idx < 0) return '';
  return idx === 0 ? '/' : cleaned.slice(0, idx);
}

function computeSameDirRestorePreview(inputPath) {
  const trimmed = String(inputPath || '').trim();
  if (!trimmed) return null;
  const name = basenameOfPath(trimmed);
  if (!name) return null;
  const dotIdx = name.lastIndexOf('.');
  const stem = dotIdx > 0 ? name.slice(0, dotIdx) : name;
  const dir = dirnameOfPath(trimmed);
  if (!dir) return `${stem}_slp.mp4`;
  return dir === '/' ? `/${stem}_slp.mp4` : `${dir}/${stem}_slp.mp4`;
}

function updateRestoreOutputPreview() {
  const previewEl = document.getElementById('restore-output-preview');
  const pathInput = document.getElementById('restore-input-path');
  const resSelect = document.getElementById('restore-resolution');
  if (!previewEl || !pathInput) return;

  const inputPath = pathInput.value.trim();
  const outPath = computeSameDirRestorePreview(inputPath);
  const resMode = resSelect?.value || 'auto';
  const resHint =
    resMode === 'auto'
      ? '分辨率：自动（≤480→480p，>480→720p）'
      : `分辨率：显式 ${resMode}p`;

  if (!outPath) {
    previewEl.textContent = `请先选择本地视频；输出将自动写入同目录 <stem>_slp.mp4（绝不覆盖原文件，重名自动顺延序号） · ${resHint}`;
  } else {
    previewEl.textContent = `将输出至同目录（不覆盖原文件）：${outPath}（若已存在自动顺延 _slp_1.mp4） · ${resHint}`;
  }
}

function formatBytesHuman(bytes) {
  if (bytes === null || bytes === undefined || Number.isNaN(bytes)) return '';
  const n = Number(bytes);
  if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(2)} GiB`;
  if (n >= 1024 ** 2) return `${(n / 1024 ** 2).toFixed(1)} MiB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${n} B`;
}

function formatRestoreTimings(timings) {
  if (!timings || typeof timings !== 'object') return '';
  const parts = [];
  if (typeof timings.decode_ms === 'number') parts.push(`Decode ${(timings.decode_ms / 1000).toFixed(2)}s`);
  if (typeof timings.vae_encode_ms === 'number') parts.push(`VAE-Enc ${(timings.vae_encode_ms / 1000).toFixed(2)}s`);
  if (typeof timings.dit_ms === 'number') parts.push(`NaDiT ${(timings.dit_ms / 1000).toFixed(2)}s`);
  if (typeof timings.vae_decode_ms === 'number') parts.push(`VAE-Dec ${(timings.vae_decode_ms / 1000).toFixed(2)}s`);
  if (typeof timings.encode_ms === 'number') parts.push(`Encode ${(timings.encode_ms / 1000).toFixed(2)}s`);
  if (typeof timings.total_ms === 'number') parts.push(`Total ${(timings.total_ms / 1000).toFixed(2)}s`);
  if (typeof timings.cache_hit_steps === 'number' && typeof timings.total_diffusion_steps === 'number' && timings.total_diffusion_steps > 0) {
    parts.push(`Cache ${timings.cache_hit_steps}/${timings.total_diffusion_steps}`);
  }
  if (typeof timings.peak_memory_bytes === 'number' && timings.peak_memory_bytes > 0) {
    parts.push(`Peak ${formatBytesHuman(timings.peak_memory_bytes)}`);
  }
  return parts.join(' · ');
}

async function fetchJsonWithStatus(url, opts = {}) {
  const resp = await fetch(url, opts);
  const text = await resp.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { raw: text };
  }
  return { status: resp.status, ok: resp.ok, data, text };
}

async function pickLocalVideo() {
  const btn = document.getElementById('restore-pick-btn');
  const errBox = document.getElementById('restore-error-box');
  errBox.classList.add('hidden');
  btn.disabled = true;
  btn.textContent = '正在打开 Finder...';

  try {
    const res = await fetchJsonWithStatus('/api/fs/pick-video', { method: 'POST' });
    if (isLocalOnlyHttpError(res.status, res.data)) {
      showRestoreLocalOnlyBanner(true);
      toast('本地文件选择仅限本机 127.0.0.1 访问', 'err');
      return;
    }
    if (res.status === 409 && res.data?.error?.code === 'gui_unavailable') {
      toast('当前无 GUI 会话，已自动切换内置目录浏览器');
      await openFsBrowser(state.restoreLastDir);
      return;
    }
    if (!res.ok) {
      throw new Error(res.data?.error?.message || `HTTP ${res.status}`);
    }
    showRestoreLocalOnlyBanner(false);
    if (res.data?.cancelled) {
      return;
    }
    if (res.data?.path) {
      setSelectedRestoreInputPath(res.data.path);
      toast(`已选择: ${basenameOfPath(res.data.path)}`);
    }
  } catch (err) {
    errBox.textContent = `选择本地视频失败: ${err.message}`;
    errBox.classList.remove('hidden');
  } finally {
    btn.disabled = false;
    btn.textContent = '选择本地视频 (Finder)';
  }
}

function setSelectedRestoreInputPath(absPath) {
  const input = document.getElementById('restore-input-path');
  if (input) input.value = absPath;
  const parent = dirnameOfPath(absPath);
  if (parent) state.restoreLastDir = parent;
  updateRestoreOutputPreview();
}

async function openFsBrowser(initialDir = '') {
  document.getElementById('fs-browser-backdrop').classList.remove('hidden');
  await loadFsDirectory(initialDir);
}

function closeFsBrowser() {
  document.getElementById('fs-browser-backdrop').classList.add('hidden');
}

async function loadFsDirectory(dir = '') {
  const errEl = document.getElementById('fs-browser-error');
  const listEl = document.getElementById('fs-entries-list');
  const dirInput = document.getElementById('fs-dir-input');
  const upBtn = document.getElementById('fs-up-btn');
  errEl.classList.add('hidden');
  listEl.innerHTML = '<div class="field-hint">正在加载目录...</div>';

  const query = dir ? `?dir=${encodeURIComponent(dir)}` : '';
  try {
    const res = await fetchJsonWithStatus(`/api/fs/list${query}`);
    if (isLocalOnlyHttpError(res.status, res.data)) {
      showRestoreLocalOnlyBanner(true);
      errEl.textContent = `请在本机通过 ${localLoopbackUrl()} 打开以浏览本地目录 (403 local_only)`;
      errEl.classList.remove('hidden');
      listEl.innerHTML = '';
      return;
    }
    if (!res.ok) {
      throw new Error(res.data?.error?.message || `HTTP ${res.status}`);
    }
    showRestoreLocalOnlyBanner(false);
    const currentDir = res.data?.dir || dir || '/';
    state.restoreLastDir = currentDir;
    state.fsBrowserParent = res.data?.parent || null;
    dirInput.value = currentDir;
    upBtn.disabled = !state.fsBrowserParent;

    const entries = Array.isArray(res.data?.entries) ? res.data.entries : [];
    if (!entries.length) {
      listEl.innerHTML = '<div class="field-hint">此目录下没有子目录或支持的视频文件（.mp4/.mov/.mkv/.avi/.webm/.m4v/.ts）。</div>';
      return;
    }

    listEl.innerHTML = entries
      .map((entry) => {
        const icon = entry.is_dir ? '📁' : '🎬';
        const meta = entry.is_dir ? '目录' : formatBytesHuman(entry.size_bytes);
        return `
          <button
            type="button"
            class="btn btn-secondary btn-sm"
            data-fs-path="${escapeHtml(entry.path)}"
            data-fs-dir="${entry.is_dir ? '1' : '0'}"
            style="justify-content:space-between;width:100%;text-align:left"
          >
            <span class="mono" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${icon} ${escapeHtml(entry.name)}</span>
            <span class="field-hint mono" style="flex-shrink:0">${escapeHtml(meta)}</span>
          </button>`;
      })
      .join('');

    listEl.querySelectorAll('[data-fs-path]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const targetPath = btn.dataset.fsPath;
        if (btn.dataset.fsDir === '1') {
          loadFsDirectory(targetPath);
        } else {
          setSelectedRestoreInputPath(targetPath);
          closeFsBrowser();
          toast(`已选择: ${basenameOfPath(targetPath)}`);
        }
      });
    });
  } catch (err) {
    errEl.textContent = err.message;
    errEl.classList.remove('hidden');
    listEl.innerHTML = '';
  }
}

function stopRestorePolling() {
  if (state.restorePollTimer) {
    clearInterval(state.restorePollTimer);
    state.restorePollTimer = null;
  }
}

function resetRestoreUiState(startBtn, cancelBtn) {
  stopRestorePolling();
  state.restoreActiveJobId = null;
  state.restoreCancelPending = false;
  state.restoreSubmitting = false;
  startBtn.disabled = false;
  cancelBtn.disabled = false;
  cancelBtn.classList.add('hidden');
}

async function startRestoreJob() {
  const active = activeModelForKind('restore');
  if (!active) return toast(`请先启动视频修复模型 (:${restoreWorkerPort()})`, 'err');

  const inputPath = document.getElementById('restore-input-path').value.trim();
  if (!inputPath) return toast('请先选择或输入本地视频路径', 'err');

  const errBox = document.getElementById('restore-error-box');
  const progressBox = document.getElementById('restore-progress-box');
  const stageEl = document.getElementById('restore-progress-stage');
  const pctEl = document.getElementById('restore-progress-pct');
  const barEl = document.getElementById('restore-progress-bar');
  const timingsEl = document.getElementById('restore-stage-timings');
  const startBtn = document.getElementById('restore-start-btn');
  const cancelBtn = document.getElementById('restore-cancel-btn');

  errBox.classList.add('hidden');
  stopRestorePolling();

  const mySeq = (state.restoreSubmitSeq || 0) + 1;
  state.restoreSubmitSeq = mySeq;
  state.restoreActiveJobId = null;
  state.restoreCancelPending = false;
  state.restoreSubmitting = true;

  // Strictly adhere to `HttpRestoreJobRequest` (`#[serde(deny_unknown_fields)]`):
  // NEVER send `output_path`, `overwrite`, or `model`.
  const payload = {
    input_path: inputPath,
    resolution_mode: document.getElementById('restore-resolution').value || 'auto',
    decoder: document.getElementById('restore-decoder').value || 'vae_decoder_bf16.safetensors',
    step_cache_mode: document.getElementById('restore-step-cache').value || 'tea_cache',
    steps: Math.max(1, Math.round(parsePositiveNumber(document.getElementById('restore-steps').value, 50))),
    cfg_scale: parseFiniteNumber(document.getElementById('restore-cfg-scale').value, 7.5),
    cfg_cache: Boolean(document.getElementById('restore-cfg-cache').checked),
    seed: Math.max(0, Math.round(parseFiniteNumber(document.getElementById('restore-seed').value, 42))),
    noise_scale: parseFiniteNumber(document.getElementById('restore-noise-scale').value, 0.25),
    shared_noise: Boolean(document.getElementById('restore-shared-noise').checked),
  };

  startBtn.disabled = true;
  cancelBtn.disabled = false;
  cancelBtn.classList.remove('hidden');
  progressBox.classList.remove('hidden');
  stageEl.textContent = '正在提交视频修复任务...';
  pctEl.textContent = '0%';
  barEl.style.width = '0%';
  timingsEl.textContent = '';

  const t0 = performance.now();
  try {
    const res = await fetchJsonWithStatus('/proxy/restore/v1/restore/jobs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });

    if (state.restoreSubmitSeq !== mySeq) {
      return;
    }
    state.restoreSubmitting = false;

    if (isLocalOnlyHttpError(res.status, res.data)) {
      showRestoreLocalOnlyBanner(true);
      throw new Error(`请在本机通过 ${localLoopbackUrl()} 打开以使用本地视频修复 (403 local_only)`);
    }
    if (res.status === 429) {
      throw new Error(`视频修复 Worker (:${restoreWorkerPort()}) 正在执行其他任务（单槽互斥），请等待完成或先取消当前任务。`);
    }
    if (!res.ok) {
      const msg = res.data?.error?.message || res.text || `HTTP ${res.status}`;
      throw new Error(msg);
    }

    showRestoreLocalOnlyBanner(false);
    const jobId = res.data?.job_id || res.data?.id;
    const initialOutPath = res.data?.output_path || computeSameDirRestorePreview(inputPath);
    if (!jobId) {
      throw new Error('Worker 响应缺少 job_id');
    }

    const shouldCancelImmediately = state.restoreCancelPending && state.restoreSubmitSeq === mySeq;
    state.restoreCancelPending = false;
    state.restoreActiveJobId = jobId;
    stageEl.textContent = `任务已启动 (${jobId.slice(0, 8)}) · 目标 ${basenameOfPath(initialOutPath)}`;

    if (shouldCancelImmediately) {
      cancelBtn.disabled = true;
      stageEl.textContent = `正在取消任务 (${jobId.slice(0, 8)})...`;
      try {
        await sendScopedRestoreCancel(jobId);
      } catch (cancelErr) {
        toast(`取消请求失败: ${cancelErr.message}`, 'err');
      } finally {
        if (state.restoreActiveJobId === jobId && state.restoreSubmitSeq === mySeq) {
          cancelBtn.disabled = false;
        }
      }
    }

    const pollOnce = async () => {
      if (state.restoreActiveJobId !== jobId || state.restoreSubmitSeq !== mySeq) return;
      try {
        const pollRes = await fetchJsonWithStatus(
          `/proxy/restore/v1/restore/jobs/${encodeURIComponent(jobId)}`
        );
        if (state.restoreActiveJobId !== jobId || state.restoreSubmitSeq !== mySeq) return;
        if (isLocalOnlyHttpError(pollRes.status, pollRes.data)) {
          showRestoreLocalOnlyBanner(true);
          resetRestoreUiState(startBtn, cancelBtn);
          errBox.textContent = `请在本机通过 ${localLoopbackUrl()} 打开以使用本地视频修复 (403 local_only)`;
          errBox.classList.remove('hidden');
          return;
        }
        if (!pollRes.ok) {
          throw new Error(pollRes.data?.error?.message || `HTTP ${pollRes.status}`);
        }

        const job = pollRes.data || {};
        const elapsedSec = ((performance.now() - t0) / 1000).toFixed(1);
        const progressVal = Number.isFinite(Number(job.progress)) ? Number(job.progress) : 0;
        const pct = Math.max(0, Math.min(100, Math.round(progressVal * 100)));
        const stageKey = String(job.stage || job.status || 'running');
        const stageLabel = RESTORE_STAGE_LABELS[stageKey] || stageKey;
        const timings = job.timings || job.stage_timings || null;
        const timingsLine = formatRestoreTimings(timings);

        stageEl.textContent = `${stageLabel}${job.message ? ` · ${job.message}` : ''}`;
        pctEl.textContent = `${pct}% · ${elapsedSec}s`;
        barEl.style.width = `${pct}%`;
        if (timingsLine) {
          timingsEl.textContent = timingsLine;
        }

        if (job.status === 'completed') {
          resetRestoreUiState(startBtn, cancelBtn);
          barEl.style.width = '100%';
          pctEl.textContent = `100% · ${elapsedSec}s`;
          stageEl.textContent = '视频修复完成';

          const finalOutputPath = job.output_path || initialOutPath;
          renderRestoreComparison(inputPath, finalOutputPath, timings, elapsedSec);
          toast(`修复完成: ${basenameOfPath(finalOutputPath)}`);
        } else if (job.status === 'cancelled') {
          resetRestoreUiState(startBtn, cancelBtn);
          stageEl.textContent = '任务已取消';
          toast('视频修复任务已取消');
        } else if (job.status === 'failed') {
          resetRestoreUiState(startBtn, cancelBtn);
          stageEl.textContent = '任务失败';
          errBox.textContent = job.error || `视频修复执行失败，请查看 :${restoreWorkerPort()} Worker 日志。`;
          errBox.classList.remove('hidden');
        }
      } catch (pollErr) {
        console.warn('restore job poll error', pollErr);
      }
    };

    await pollOnce();
    if (state.restoreActiveJobId === jobId && state.restoreSubmitSeq === mySeq) {
      state.restorePollTimer = setInterval(pollOnce, 500);
    }
  } catch (err) {
    if (state.restoreSubmitSeq !== mySeq) {
      return;
    }
    resetRestoreUiState(startBtn, cancelBtn);
    progressBox.classList.add('hidden');
    errBox.textContent = err.message;
    errBox.classList.remove('hidden');
  }
}

async function sendScopedRestoreCancel(jobId) {
  const res = await fetchJsonWithStatus(
    `/proxy/restore/v1/restore/jobs/${encodeURIComponent(jobId)}/cancel`,
    { method: 'POST' }
  );
  if (isLocalOnlyHttpError(res.status, res.data)) {
    showRestoreLocalOnlyBanner(true);
    toast('取消本地修复任务仅限本机 127.0.0.1 访问', 'err');
    return;
  }
  if (!res.ok) {
    const msg = res.data?.error?.message || res.text || `HTTP ${res.status}`;
    throw new Error(msg);
  }
  if (res.data?.cancelled === false) {
    toast('任务已进入最终提交或已结束，无法取消', 'err');
  } else {
    toast('已发送取消请求');
  }
}

async function cancelRestoreJob() {
  const jobId = state.restoreActiveJobId;
  const cancelBtn = document.getElementById('restore-cancel-btn');
  if (!jobId) {
    if (state.restoreSubmitting) {
      state.restoreCancelPending = true;
      cancelBtn.disabled = true;
      const stageEl = document.getElementById('restore-progress-stage');
      if (stageEl) stageEl.textContent = '等待任务创建完成后自动取消...';
      toast('已标记取消：任务创建后将立即取消该任务');
    }
    return;
  }
  cancelBtn.disabled = true;
  try {
    await sendScopedRestoreCancel(jobId);
  } catch (err) {
    toast(`取消请求失败: ${err.message}`, 'err');
  } finally {
    if (state.restoreActiveJobId === jobId) {
      cancelBtn.disabled = false;
    }
  }
}

function renderRestoreComparison(inputPath, outputPath, timings, elapsedSec) {
  const box = document.getElementById('restore-result-box');
  const outLabel = document.getElementById('restore-output-path-label');
  const metaEl = document.getElementById('restore-result-meta');
  const origVideo = document.getElementById('restore-orig-video');
  const outVideo = document.getElementById('restore-out-video');
  const origNameEl = document.getElementById('restore-orig-name');
  const outNameEl = document.getElementById('restore-out-name');

  const cacheBust = Date.now();
  outLabel.textContent = `输出文件：${outputPath}`;
  const timingsLine = formatRestoreTimings(timings);
  metaEl.textContent = timingsLine || `总耗时 ${elapsedSec}s`;

  origNameEl.textContent = basenameOfPath(inputPath);
  outNameEl.textContent = basenameOfPath(outputPath);
  origVideo.src = `/api/fs/video?path=${encodeURIComponent(inputPath)}`;
  outVideo.src = `/api/fs/video?path=${encodeURIComponent(outputPath)}&t=${cacheBust}`;
  box.classList.remove('hidden');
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
  document.getElementById('chat-stop-btn').addEventListener('click', stopChatGeneration);
  document.getElementById('chat-clear-btn').addEventListener('click', () => {
    stopChatGeneration();
    state.chatHistory = [];
    renderChatMessages();
  });
  document.getElementById('chat-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (!state.chatAbort) sendChatMessage();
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

  // Restore controls (:9006)
  document.getElementById('restore-input-path').addEventListener('input', updateRestoreOutputPreview);
  document.getElementById('restore-resolution').addEventListener('change', updateRestoreOutputPreview);
  document.getElementById('restore-pick-btn').addEventListener('click', pickLocalVideo);
  document.getElementById('restore-browse-btn').addEventListener('click', () => {
    openFsBrowser(state.restoreLastDir);
  });
  document.getElementById('restore-start-btn').addEventListener('click', startRestoreJob);
  document.getElementById('restore-cancel-btn').addEventListener('click', cancelRestoreJob);

  // Local directory browser modal controls
  document.getElementById('fs-close-btn').addEventListener('click', closeFsBrowser);
  document.getElementById('fs-browser-backdrop').addEventListener('click', (e) => {
    if (e.target.id === 'fs-browser-backdrop') closeFsBrowser();
  });
  document.getElementById('fs-up-btn').addEventListener('click', () => {
    if (state.fsBrowserParent) loadFsDirectory(state.fsBrowserParent);
  });
  document.getElementById('fs-volumes-btn').addEventListener('click', () => loadFsDirectory('/Volumes'));
  document.getElementById('fs-default-btn').addEventListener('click', () => loadFsDirectory(''));
  document.getElementById('fs-go-btn').addEventListener('click', () => {
    const dir = document.getElementById('fs-dir-input').value.trim();
    loadFsDirectory(dir);
  });
  document.getElementById('fs-dir-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      loadFsDirectory(e.currentTarget.value.trim());
    }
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
