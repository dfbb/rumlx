// Zero-overhead static architecture DAG + live activation counter & MoE expert heatmap visualizer.
// Strictly displays activation counts and MoE expert histograms — zero per-layer GPU timing.

const TYPE_COLORS = {
  gated_deltanet: { fill: '#102438', stroke: '#38bdf8', badge: '#38bdf8' },
  full_attn_qsa: { fill: '#1d193a', stroke: '#a78bfa', badge: '#a78bfa' },
  full_attn: { fill: '#1d193a', stroke: '#a78bfa', badge: '#a78bfa' },
  dit_block: { fill: '#112a24', stroke: '#34d399', badge: '#34d399' },
  dit: { fill: '#112a24', stroke: '#34d399', badge: '#34d399' },
  media_io: { fill: '#122436', stroke: '#38bdf8', badge: '#38bdf8' },
  conformer: { fill: '#132838', stroke: '#38bdf8', badge: '#38bdf8' },
  decoder: { fill: '#221b38', stroke: '#c084fc', badge: '#c084fc' },
  tower: { fill: '#2a2213', stroke: '#fbbf24', badge: '#fbbf24' },
  vae: { fill: '#28182a', stroke: '#f472b6', badge: '#f472b6' },
  default: { fill: '#171f2e', stroke: '#3b4c6b', badge: '#94a3b8' },
};

function fmtNum(n) {
  if (n === null || n === undefined || Number.isNaN(n)) return '—';
  return Number(n).toLocaleString('zh-CN');
}

function fmtFloat(n, digits = 1, suffix = '') {
  if (n === null || n === undefined || Number.isNaN(n)) return '—';
  return `${Number(n).toFixed(digits)}${suffix}`;
}

function fmtPct(n) {
  if (n === null || n === undefined || Number.isNaN(n)) return '—';
  const v = Number(n) <= 1.0 ? Number(n) * 100 : Number(n);
  return `${v.toFixed(1)}%`;
}

export class ArchitectureVisualizer {
  constructor() {
    this.kind = null;
    this.graph = null;
    this.nodeMap = new Map();
    this.nodeCounts = [];
    this.expertCounts = {}; // nodeId -> number[]
    this.selectedMoeNodeId = null;
    this.eventSource = null;
    this.hotTimers = new Map();

    this.sseStatusEl = document.getElementById('viz-sse-status');
    this.statsGridEl = document.getElementById('viz-stats-grid');
    this.graphTitleEl = document.getElementById('viz-graph-title');
    this.dagContainerEl = document.getElementById('viz-dag-container');
    this.resetBtn = document.getElementById('viz-reset-btn');

    this.moePanelEl = document.getElementById('viz-moe-panel');
    this.moeTitleEl = document.getElementById('viz-moe-title');
    this.moeCanvas = document.getElementById('viz-moe-canvas');
    this.moeHoverEl = document.getElementById('viz-moe-hover');
    this.moeTopkEl = document.getElementById('viz-moe-topk');
    this.moeCloseBtn = document.getElementById('viz-moe-close');

    this.resetBtn.addEventListener('click', () => this.resetCounts());
    this.moeCloseBtn.addEventListener('click', () => {
      this.selectedMoeNodeId = null;
      this.moePanelEl.classList.add('hidden');
      this.updateSelectedNodeStyle();
    });

    this.moeCanvas.addEventListener('mousemove', (e) => this.handleHeatmapHover(e));
    this.moeCanvas.addEventListener('mouseleave', () => {
      this.moeHoverEl.textContent = '悬停单元格查看专家调用次数';
    });
  }

  detach() {
    if (this.eventSource) {
      this.eventSource.close();
      this.eventSource = null;
    }
    for (const timer of this.hotTimers.values()) {
      clearTimeout(timer);
    }
    this.hotTimers.clear();
    this.kind = null;
    this.graph = null;
    this.nodeMap.clear();
    this.nodeCounts = [];
    this.expertCounts = {};
    this.selectedMoeNodeId = null;
    this.moePanelEl.classList.add('hidden');
    this.setSseState('未连接', false);
  }

  setOffline(kind) {
    this.detach();
    this.kind = kind;
    this.renderStats(kind, {});
    this.graphTitleEl.textContent = '静态模型结构 DAG';
    this.dagContainerEl.innerHTML =
      '<div class="dag-empty">当前模态 Worker 未运行；启动后自动加载静态架构图并订阅 4 Hz 激活计数流。</div>';
  }

  async attach(kind) {
    this.detach();
    this.kind = kind;
    this.renderStats(kind, {});
    this.setSseState('连接中...', false);
    this.dagContainerEl.innerHTML = '<div class="dag-empty">正在加载静态结构图...</div>';

    try {
      const resp = await fetch(`/proxy/${kind}/api/graph`);
      if (!resp.ok) {
        if (kind === 'restore' && resp.status === 403) {
          const port = window.location.port || (window.location.protocol === 'https:' ? '443' : '9000');
          throw new Error(`local_only: 请在本机通过 http://127.0.0.1:${port} 打开以查看本地视频修复监控与架构图`);
        }
        throw new Error(`HTTP ${resp.status}`);
      }
      const graph = await resp.json();
      if (this.kind !== kind) return; // Tab switched during fetch
      this.graph = graph;
      this.nodeMap.clear();
      for (const n of graph.nodes || []) {
        this.nodeMap.set(n.id, n);
      }
      this.graphTitleEl.textContent = `${graph.model_id || kind} · ${graph.arch || ''} (${(graph.nodes || []).length} 节点)`;
      this.renderDagSvg(graph);
    } catch (err) {
      if (this.kind !== kind) return;
      this.setSseState('图加载失败', false);
      this.dagContainerEl.innerHTML = `<div class="dag-empty">无法读取 /api/graph: ${err.message}</div>`;
      return;
    }

    this.connectSse(kind);
  }

  connectSse(kind) {
    if (this.eventSource) {
      this.eventSource.close();
      this.eventSource = null;
    }
    const es = new EventSource(`/proxy/${kind}/api/trace/stream`);
    this.eventSource = es;

    es.onopen = () => {
      if (this.eventSource !== es) return;
      this.setSseState('4 Hz SSE 实时中', true);
    };

    es.onmessage = (msg) => {
      if (this.eventSource !== es) return;
      try {
        const ev = JSON.parse(msg.data);
        this.applyTraceEvent(ev);
      } catch (e) {
        console.warn('trace SSE parse error', e);
      }
    };

    es.onerror = () => {
      if (this.eventSource !== es) return;
      this.setSseState('SSE 重连中...', false);
    };
  }

  setSseState(label, isLive) {
    this.sseStatusEl.textContent = label;
    this.sseStatusEl.classList.toggle('live', Boolean(isLive));
  }

  async resetCounts() {
    if (!this.kind) return;
    try {
      await fetch(`/proxy/${this.kind}/api/trace/reset`, { method: 'POST' });
    } catch (err) {
      console.warn('reset trace failed', err);
    }
  }

  applyTraceEvent(ev) {
    if (ev.stats) {
      this.renderStats(this.kind, ev.stats);
    }

    if (Array.isArray(ev.node_counts)) {
      this.nodeCounts = ev.node_counts;
    }

    if (ev.kind === 'snapshot' || ev.kind === 'reset') {
      this.expertCounts = {};
      if (ev.expert_counts) {
        for (const [nodeId, arr] of Object.entries(ev.expert_counts)) {
          this.expertCounts[Number(nodeId)] = arr.slice();
        }
      }
    } else if (ev.kind === 'delta' && ev.expert_deltas) {
      for (const [nodeIdStr, deltas] of Object.entries(ev.expert_deltas)) {
        const nodeId = Number(nodeIdStr);
        const node = this.nodeMap.get(nodeId);
        const totalExperts = node?.num_experts || 256;
        if (!this.expertCounts[nodeId]) {
          this.expertCounts[nodeId] = new Array(totalExperts).fill(0);
        }
        const hist = this.expertCounts[nodeId];
        for (const [expIdStr, delta] of Object.entries(deltas)) {
          const idx = Number(expIdStr);
          if (idx >= 0 && idx < hist.length) {
            hist[idx] = (hist[idx] || 0) + Number(delta);
          }
        }
      }
    }

    // Update cumulative activation count labels on SVG nodes
    for (let i = 0; i < this.nodeCounts.length; i++) {
      const countEl = document.getElementById(`dag-count-${i}`);
      if (countEl) {
        countEl.textContent = fmtNum(this.nodeCounts[i]);
      }
    }

    // Flash active nodes on incremental delta
    if (ev.kind === 'delta' && ev.node_deltas) {
      for (const [nodeIdStr, delta] of Object.entries(ev.node_deltas)) {
        if (Number(delta) > 0) {
          this.flashNode(Number(nodeIdStr));
        }
      }
    }

    if (this.selectedMoeNodeId !== null) {
      this.renderMoeInspector(this.selectedMoeNodeId);
    }
  }

  flashNode(nodeId) {
    const group = document.getElementById(`dag-node-${nodeId}`);
    if (!group) return;
    group.classList.add('hot');
    if (this.hotTimers.has(nodeId)) {
      clearTimeout(this.hotTimers.get(nodeId));
    }
    const t = setTimeout(() => {
      group.classList.remove('hot');
      this.hotTimers.delete(nodeId);
    }, 360);
    this.hotTimers.set(nodeId, t);
  }

  renderStats(kind, stats = {}) {
    let items = [];
    if (kind === 'llm') {
      items = [
        { label: 'Decode 速度', value: fmtFloat(stats.decode_tok_s, 1, ' tok/s') },
        { label: 'Prefill 速度', value: fmtFloat(stats.prefill_tok_s, 0, ' tok/s') },
        { label: 'TTFT', value: fmtFloat(stats.ttft_ms, 0, ' ms') },
        { label: '总 Token', value: fmtNum(stats.total_tokens || 0) },
        { label: 'MTP 接受率', value: fmtPct(stats.mtp_acceptance_rate) },
        { label: 'Prefix 命中率', value: fmtPct(stats.prefix_cache_hit_rate) },
      ];
    } else if (kind === 'image') {
      items = [
        { label: '去噪步速', value: fmtFloat(stats.steps_per_sec, 2, ' step/s') },
        { label: '最近耗时', value: fmtFloat(stats.last_generation_secs, 2, ' s/图') },
        { label: '累计出图', value: fmtNum(stats.total_images || 0) },
        { label: '完成请求', value: fmtNum(stats.requests_completed || 0) },
      ];
    } else if (kind === 'tts' || kind === 'asr') {
      items = [
        { label: '实时率 (RTF)', value: fmtFloat(stats.rtf, 3) },
        { label: '音频倍速', value: fmtFloat(stats.audio_speedup, 1, '×') },
        { label: '累计音频时长', value: fmtFloat(stats.total_audio_secs || 0, 1, ' s') },
        { label: '完成请求', value: fmtNum(stats.requests_completed || 0) },
      ];
    } else if (kind === 'video') {
      items = [
        { label: '单条耗时', value: fmtFloat(stats.sec_per_clip, 1, ' s/clip') },
        { label: 'DiT 步耗', value: fmtFloat(stats.sec_per_dit_step, 2, ' s/step') },
        { label: '有效 FPS', value: fmtFloat(stats.effective_fps, 2, ' fps') },
        { label: '累计出片', value: fmtNum(stats.total_clips || 0) },
      ];
    } else if (kind === 'restore') {
      items = [
        { label: '单片耗时', value: fmtFloat(stats.sec_per_clip ?? stats.last_generation_secs, 1, ' s') },
        { label: 'NaDiT 步耗', value: fmtFloat(stats.sec_per_dit_step, 2, ' s/step') },
        { label: '有效 FPS', value: fmtFloat(stats.effective_fps, 2, ' fps') },
        { label: '累计修复', value: fmtNum(stats.total_clips || stats.requests_completed || 0) },
      ];
    } else {
      items = [{ label: '请求数', value: fmtNum(stats.requests_completed || 0) }];
    }

    this.statsGridEl.innerHTML = items
      .map(
        (it) => `
        <div class="kpi-card">
          <div class="kpi-label">${it.label}</div>
          <div class="kpi-value mono">${it.value}</div>
        </div>`
      )
      .join('');
  }

  renderDagSvg(graph) {
    const nodes = graph.nodes || [];
    const edges = graph.edges || [];
    if (!nodes.length) {
      this.dagContainerEl.innerHTML = '<div class="dag-empty">模型未提供节点图定义</div>';
      return;
    }

    const ns = 'http://www.w3.org/2000/svg';
    const nodeW = 360;
    const nodeH = 34;
    const gapY = 12;
    const padX = 18;
    const padY = 14;
    const totalW = nodeW + padX * 2;
    const totalH = padY * 2 + nodes.length * nodeH + Math.max(0, nodes.length - 1) * gapY;

    const positions = new Map();
    nodes.forEach((n, idx) => {
      positions.set(n.id, {
        x: padX,
        y: padY + idx * (nodeH + gapY),
        w: nodeW,
        h: nodeH,
      });
    });

    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('class', 'dag-svg');
    svg.setAttribute('viewBox', `0 0 ${totalW} ${totalH}`);
    svg.setAttribute('height', String(totalH));

    // Defs arrow marker
    const defs = document.createElementNS(ns, 'defs');
    const marker = document.createElementNS(ns, 'marker');
    marker.setAttribute('id', 'dag-arrow');
    marker.setAttribute('viewBox', '0 0 10 10');
    marker.setAttribute('refX', '8');
    marker.setAttribute('refY', '5');
    marker.setAttribute('markerWidth', '5');
    marker.setAttribute('markerHeight', '5');
    marker.setAttribute('orient', 'auto-start-reverse');
    const arrowPath = document.createElementNS(ns, 'path');
    arrowPath.setAttribute('d', 'M 0 1 L 10 5 L 0 9 z');
    arrowPath.setAttribute('fill', '#475569');
    marker.appendChild(arrowPath);
    defs.appendChild(marker);
    svg.appendChild(defs);

    // Draw edges
    const edgesGroup = document.createElementNS(ns, 'g');
    for (const e of edges) {
      const a = positions.get(e.from);
      const b = positions.get(e.to);
      if (!a || !b) continue;
      const x1 = a.x + a.w / 2;
      const y1 = a.y + a.h;
      const x2 = b.x + b.w / 2;
      const y2 = b.y;
      const path = document.createElementNS(ns, 'path');
      if (Math.abs(y2 - y1) <= gapY + 4) {
        path.setAttribute('d', `M ${x1} ${y1} L ${x2} ${y2}`);
      } else {
        const sideX = padX + nodeW + 10;
        path.setAttribute('d', `M ${a.x + a.w} ${a.y + a.h / 2} C ${sideX} ${a.y + a.h / 2}, ${sideX} ${b.y + b.h / 2}, ${b.x + b.w} ${b.y + b.h / 2}`);
      }
      path.setAttribute('stroke', '#3b4c6b');
      path.setAttribute('stroke-width', '1.2');
      path.setAttribute('fill', 'none');
      path.setAttribute('marker-end', 'url(#dag-arrow)');
      edgesGroup.appendChild(path);
    }
    svg.appendChild(edgesGroup);

    // Draw nodes
    const nodesGroup = document.createElementNS(ns, 'g');
    let firstMoeNodeId = null;
    for (const n of nodes) {
      const pos = positions.get(n.id);
      const theme = TYPE_COLORS[n.layer_type] || TYPE_COLORS.default;
      const hasMoe = Boolean(n.num_experts && n.num_experts > 0);
      if (hasMoe && firstMoeNodeId === null) firstMoeNodeId = n.id;

      const g = document.createElementNS(ns, 'g');
      g.setAttribute('id', `dag-node-${n.id}`);
      g.setAttribute('class', `dag-node${hasMoe ? ' clickable' : ''}`);

      const rect = document.createElementNS(ns, 'rect');
      rect.setAttribute('class', 'dag-node-rect');
      rect.setAttribute('x', String(pos.x));
      rect.setAttribute('y', String(pos.y));
      rect.setAttribute('width', String(pos.w));
      rect.setAttribute('height', String(pos.h));
      rect.setAttribute('rx', '7');
      rect.setAttribute('fill', theme.fill);
      rect.setAttribute('stroke', theme.stroke);
      g.appendChild(rect);

      // Left stage indicator bar
      const stripe = document.createElementNS(ns, 'rect');
      stripe.setAttribute('x', String(pos.x));
      stripe.setAttribute('y', String(pos.y));
      stripe.setAttribute('width', '4');
      stripe.setAttribute('height', String(pos.h));
      stripe.setAttribute('rx', '2');
      stripe.setAttribute('fill', theme.badge);
      g.appendChild(stripe);

      // Node label
      const label = document.createElementNS(ns, 'text');
      label.setAttribute('x', String(pos.x + 12));
      label.setAttribute('y', String(pos.y + 21));
      label.setAttribute('fill', '#e6edf7');
      label.setAttribute('font-size', '12');
      label.setAttribute('font-weight', '500');
      label.textContent = n.label;
      g.appendChild(label);

      // MoE tag if applicable
      if (hasMoe) {
        const moeBg = document.createElementNS(ns, 'rect');
        moeBg.setAttribute('x', String(pos.x + pos.w - 134));
        moeBg.setAttribute('y', String(pos.y + 7));
        moeBg.setAttribute('width', '66');
        moeBg.setAttribute('height', '20');
        moeBg.setAttribute('rx', '10');
        moeBg.setAttribute('fill', 'rgba(251, 191, 36, 0.16)');
        moeBg.setAttribute('stroke', 'rgba(251, 191, 36, 0.45)');
        g.appendChild(moeBg);

        const moeTxt = document.createElementNS(ns, 'text');
        moeTxt.setAttribute('x', String(pos.x + pos.w - 101));
        moeTxt.setAttribute('y', String(pos.y + 20.5));
        moeTxt.setAttribute('text-anchor', 'middle');
        moeTxt.setAttribute('fill', '#fbbf24');
        moeTxt.setAttribute('font-size', '10.5');
        moeTxt.setAttribute('font-family', 'ui-monospace, monospace');
        moeTxt.textContent = `MoE ${n.num_experts}`;
        g.appendChild(moeTxt);

        g.addEventListener('click', () => {
          this.selectedMoeNodeId = n.id;
          this.moePanelEl.classList.remove('hidden');
          this.updateSelectedNodeStyle();
          this.renderMoeInspector(n.id);
        });
      }

      // Cumulative activation count pill (never timing!)
      const cntBg = document.createElementNS(ns, 'rect');
      cntBg.setAttribute('x', String(pos.x + pos.w - 60));
      cntBg.setAttribute('y', String(pos.y + 7));
      cntBg.setAttribute('width', '50');
      cntBg.setAttribute('height', '20');
      cntBg.setAttribute('rx', '10');
      cntBg.setAttribute('fill', '#0b0e14');
      cntBg.setAttribute('stroke', '#334361');
      g.appendChild(cntBg);

      const cntTxt = document.createElementNS(ns, 'text');
      cntTxt.setAttribute('id', `dag-count-${n.id}`);
      cntTxt.setAttribute('x', String(pos.x + pos.w - 35));
      cntTxt.setAttribute('y', String(pos.y + 20.5));
      cntTxt.setAttribute('text-anchor', 'middle');
      cntTxt.setAttribute('fill', '#38bdf8');
      cntTxt.setAttribute('font-size', '11');
      cntTxt.setAttribute('font-family', 'ui-monospace, monospace');
      cntTxt.textContent = '0';
      g.appendChild(cntTxt);

      nodesGroup.appendChild(g);
    }

    svg.appendChild(nodesGroup);
    this.dagContainerEl.innerHTML = '';
    this.dagContainerEl.appendChild(svg);

    // Auto-select the first MoE layer if one exists so users immediately see the expert panel available.
    if (firstMoeNodeId !== null) {
      this.selectedMoeNodeId = firstMoeNodeId;
      this.moePanelEl.classList.remove('hidden');
      this.updateSelectedNodeStyle();
      this.renderMoeInspector(firstMoeNodeId);
    }
  }

  updateSelectedNodeStyle() {
    this.dagContainerEl.querySelectorAll('.dag-node.selected').forEach((el) => {
      el.classList.remove('selected');
    });
    if (this.selectedMoeNodeId !== null) {
      const el = document.getElementById(`dag-node-${this.selectedMoeNodeId}`);
      if (el) el.classList.add('selected');
    }
  }

  renderMoeInspector(nodeId) {
    const node = this.nodeMap.get(nodeId);
    if (!node) return;
    const totalExperts = node.num_experts || 256;
    const counts = this.expertCounts[nodeId] || new Array(totalExperts).fill(0);
    const maxVal = counts.reduce((m, v) => (v > m ? v : m), 0);
    const totalCalls = counts.reduce((s, v) => s + v, 0);

    this.moeTitleEl.textContent = `${node.label} · ${totalExperts} 专家 (Top-${node.top_k || 8} · 累计 ${fmtNum(totalCalls)} 次)`;

    // Draw 2D grid heatmap (16x16 for 256 experts)
    const cols = Math.ceil(Math.sqrt(totalExperts));
    const rows = Math.ceil(totalExperts / cols);
    const cw = this.moeCanvas.width;
    const ch = this.moeCanvas.height;
    const cellW = cw / cols;
    const cellH = ch / rows;
    const ctx = this.moeCanvas.getContext('2d');
    ctx.clearRect(0, 0, cw, ch);

    for (let i = 0; i < totalExperts; i++) {
      const col = i % cols;
      const row = Math.floor(i / cols);
      const val = counts[i] || 0;
      const ratio = maxVal > 0 ? val / maxVal : 0;

      if (val === 0) {
        ctx.fillStyle = '#111827';
      } else {
        // Interpolate deep cyan -> bright emerald -> amber peak
        const r = Math.round(14 + ratio * 235);
        const g = Math.round(116 + ratio * 110);
        const b = Math.round(180 + (1 - ratio) * 68);
        ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
      }
      ctx.fillRect(
        Math.floor(col * cellW) + 1,
        Math.floor(row * cellH) + 1,
        Math.max(1, Math.ceil(cellW) - 1),
        Math.max(1, Math.ceil(cellH) - 1)
      );
    }

    // Render Top-10 experts bar chart
    const ranked = counts
      .map((count, idx) => ({ idx, count }))
      .filter((x) => x.count > 0)
      .sort((a, b) => b.count - a.count)
      .slice(0, 10);

    if (!ranked.length) {
      this.moeTopkEl.innerHTML = '<div class="field-hint">尚无专家激活记录（开始推理后实时更新）</div>';
      return;
    }

    this.moeTopkEl.innerHTML = ranked
      .map(({ idx, count }) => {
        const pct = maxVal > 0 ? Math.max(4, (count / maxVal) * 100) : 0;
        return `
          <div class="moe-bar-row mono">
            <span>#${String(idx).padStart(3, '0')}</span>
            <div class="moe-bar-track"><div class="moe-bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
            <span style="text-align:right">${fmtNum(count)}</span>
          </div>`;
      })
      .join('');
  }

  handleHeatmapHover(e) {
    if (this.selectedMoeNodeId === null) return;
    const node = this.nodeMap.get(this.selectedMoeNodeId);
    if (!node) return;
    const totalExperts = node.num_experts || 256;
    const cols = Math.ceil(Math.sqrt(totalExperts));
    const rows = Math.ceil(totalExperts / cols);
    const rect = this.moeCanvas.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * cols;
    const y = ((e.clientY - rect.top) / rect.height) * rows;
    const idx = Math.floor(y) * cols + Math.floor(x);
    if (idx >= 0 && idx < totalExperts) {
      const counts = this.expertCounts[this.selectedMoeNodeId] || [];
      const val = counts[idx] || 0;
      this.moeHoverEl.textContent = `Expert #${idx}: ${fmtNum(val)} 次调用`;
    }
  }
}
