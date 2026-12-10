'use strict';

const APP_NAME = '启元·无人机航拍图搜图平台';
const ROUTE_LABEL = {
  dashboard: '态势总览', workstation: '影像定位', gallery: '影像资源',
  batch: '批量作业', records: '定位档案', lab: '精度实验室',
  deliverables: '成果中心', console: '运行控制台', account: '账号设置',
};

const state = {
  user: null, csrf: '', route: '', worker: null, publicMode: false,
  galleries: [], searchFile: null, currentSearch: null, canvas: null,
  pollTimer: null, batchTimer: null, labTimer: null, clockTimer: null,
  recordIds: [], reviewId: null, reviewIndex: -1, reviewDraftStatus: 'pending',
};

const $ = (sel, root) => (root || document).querySelector(sel);
const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));
const icon = (name, cls) => `<svg class="icon ${cls || ''}"><use href="#i-${name}"/></svg>`;
const esc = (value) => String(value == null ? '' : value)
  .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
  .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
const fmtTime = (iso) => (iso ? String(iso).replace('T', ' ').slice(0, 19) : '—');
const fmtMs = (ms) => {
  if (ms == null || ms === '') return '—';
  return ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(2)} s`;
};
const pct = (value, digits) => value == null ? '—' : `${(value * 100).toFixed(digits == null ? 1 : digits)}%`;
const statusMeta = {
  queued: ['排队中', 'tag'], running: ['执行中', 'tag-amber'],
  succeeded: ['已完成', 'tag-ok'], failed: ['失败', 'tag-danger'],
  partial: ['部分成功', 'tag-amber'], interrupted: ['已中断', 'tag-danger'],
};
function statusTag(status) {
  const meta = statusMeta[status] || [status || '未知', 'tag'];
  return `<span class="tag ${meta[1]}">${esc(meta[0])}</span>`;
}
function reviewTag(status) {
  if (status === 'confirmed') return '<span class="review-pill review-confirmed">● 匹配确认</span>';
  if (status === 'doubt') return '<span class="review-pill review-doubt">● 匹配存疑</span>';
  return '<span class="review-pill review-pending">○ 待复核</span>';
}
function loading(text) {
  return `<div class="loading-block"><span class="spinner"></span>${esc(text || '加载中')}</div>`;
}
function emptyState(iconName, title, text) {
  return `<div class="empty">${icon(iconName)}<h3>${esc(title)}</h3><p>${esc(text || '')}</p></div>`;
}

function prefersReducedMotion() {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

function counterMarkup(value, digits, suffix) {
  if (value == null || value === '' || Number.isNaN(Number(value))) return '—';
  const places = digits == null ? 0 : digits;
  const tail = suffix || '';
  return `<span class="countup" data-count="${Number(value)}" data-decimals="${places}" data-suffix="${esc(tail)}">${Number(value).toFixed(places)}${esc(tail)}</span>`;
}

function animateCounters(root) {
  $$('[data-count]', root).forEach((el) => {
    const target = Number(el.dataset.count);
    if (!Number.isFinite(target)) return;
    const places = Number(el.dataset.decimals || 0);
    const suffix = el.dataset.suffix || '';
    if (prefersReducedMotion()) {
      el.textContent = `${target.toFixed(places)}${suffix}`;
      return;
    }
    const started = performance.now();
    const duration = 820 + Math.min(420, Math.abs(target) * 2);
    const tick = (now) => {
      const progress = Math.min(1, (now - started) / duration);
      const eased = 1 - Math.pow(1 - progress, 3);
      el.textContent = `${(target * eased).toFixed(places)}${suffix}`;
      if (progress < 1) requestAnimationFrame(tick);
    };
    el.textContent = `${(0).toFixed(places)}${suffix}`;
    requestAnimationFrame(tick);
  });
}

function activateMotion(root) {
  if (!root) return;
  root.classList.remove('anim-enter');
  void root.offsetWidth;
  root.classList.add('anim-enter');
  animateCounters(root);
}

let progressTimer = null;
function startRouteProgress() {
  const el = $('#route-progress');
  if (!el) return;
  clearTimeout(progressTimer);
  el.classList.add('is-active');
  el.style.transform = 'scaleX(0.16)';
  progressTimer = setTimeout(() => { el.style.transform = 'scaleX(0.72)'; }, 90);
}
function finishRouteProgress() {
  const el = $('#route-progress');
  if (!el) return;
  clearTimeout(progressTimer);
  el.style.transform = 'scaleX(1)';
  progressTimer = setTimeout(() => {
    el.classList.remove('is-active');
    el.style.transform = 'scaleX(0)';
  }, 260);
}

async function api(path, options) {
  const opts = Object.assign({ credentials: 'same-origin' }, options || {});
  opts.headers = Object.assign({}, opts.headers);
  if (opts.body && !(opts.body instanceof FormData) && typeof opts.body !== 'string') {
    opts.body = JSON.stringify(opts.body);
    opts.headers['Content-Type'] = 'application/json';
  }
  const method = (opts.method || 'GET').toUpperCase();
  if (method !== 'GET' && state.csrf) opts.headers['X-CSRF-Token'] = state.csrf;
  const response = await fetch(path, opts);
  const type = response.headers.get('content-type') || '';
  let data = null;
  if (type.includes('application/json')) data = await response.json();
  else data = await response.text();
  if (response.status === 401) {
    showLogin();
    throw new Error('会话已过期');
  }
  if (!response.ok) {
    const message = data && data.detail ? data.detail : `请求失败 (${response.status})`;
    const error = new Error(message);
    error.status = response.status;
    error.data = data;
    throw error;
  }
  return data;
}

let toastTimer = null;
function toast(message, kind) {
  const el = $('#toast');
  el.textContent = message;
  el.className = 'toast' + (kind === 'error' ? ' toast-error' : kind === 'warn' ? ' toast-warn' : '');
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 4200);
}

function openModal(title, html) {
  $('#modal-title').textContent = title;
  $('#modal-body').innerHTML = html;
  $('#modal').hidden = false;
}
function closeModal() {
  $('#modal').hidden = true;
  $('#modal-body').innerHTML = '';
}

function showLogin() {
  $('#app-shell').hidden = true;
  $('#login-screen').hidden = false;
  $('#boot').hidden = true;
  const registerMode = location.pathname === '/register';
  switchAuthMode(registerMode ? 'register' : 'login');
  const input = registerMode ? $('#register-username') : $('#login-username');
  if (input && !input.value) input.focus();
}
function showApp() {
  $('#login-screen').hidden = true;
  $('#app-shell').hidden = false;
  $('#boot').hidden = true;
  $('#user-name').textContent = state.user.display_name || state.user.username;
  $('#user-role').textContent = state.user.role === 'admin' ? '管理员' : '操作员';
  const consoleButton = document.querySelector('#mainnav button[data-route="console"]');
  if (consoleButton) consoleButton.hidden = state.user.role !== 'admin';
}

function startClock() {
  if (state.clockTimer) return;
  state.clockTimer = setInterval(updateStatusbar, 1000);
}
function workerText() {
  const w = state.worker;
  if (!w) return ['检测中', ''];
  if (w.state === 'offline') return ['离线', 'is-offline'];
  if (w.state === 'running' || w.state === 'preparing' || w.state === 'evaluating') return ['执行中', 'is-busy'];
  if (w.state === 'error' || w.state === 'stale') return ['异常', 'is-offline'];
  return ['在线', 'is-online'];
}
function updateStatusbar() {
  const [text, cls] = workerText();
  const chip = $('#worker-chip');
  if (chip) {
    chip.className = 'worker-chip ' + cls;
    chip.querySelector('span').textContent = `Worker ${text}`;
  }
  const env = $('#env-tag');
  if (env) env.textContent = state.publicMode ? '公网模式' : '本地模式';
  const now = new Date();
  const time = now.toLocaleString('zh-CN', { hour12: false });
  const left = $('#status-left');
  const right = $('#status-right');
  if (left) left.textContent = `${APP_NAME} V1.0 · ${ROUTE_LABEL[state.route] || '工作站'}`;
  if (right) right.textContent = `${state.publicMode ? 'PUBLIC' : 'LOCAL'} · Worker ${text} · ${time}`;
}

function clearTimers() {
  if (state.pollTimer) { clearInterval(state.pollTimer); state.pollTimer = null; }
  if (state.batchTimer) { clearTimeout(state.batchTimer); state.batchTimer = null; }
  if (state.labTimer) { clearInterval(state.labTimer); state.labTimer = null; }
}

async function routeFromHash() {
  const raw = (location.hash || '#/dashboard').replace(/^#\/?/, '');
  const route = ROUTE_LABEL[raw] ? raw : 'dashboard';
  state.route = route;
  document.body.dataset.route = route;
  $$('#mainnav button').forEach((button) => {
    button.classList.toggle('active', button.dataset.route === route);
  });
  clearTimers();
  const view = $('#view');
  view.className = route === 'workstation' ? 'view view--flush' : 'view';
  view.classList.remove('anim-enter');
  startRouteProgress();
  try {
    await renderRoute(route);
  } catch (error) {
    if (state.route !== route) return;
    view.innerHTML = `<div class="page"><div class="empty">${icon('alert')}<h3>页面加载失败</h3><p>${esc(error.message)}</p></div></div>`;
  } finally {
    if (state.route === route) {
      finishRouteProgress();
      activateMotion(view);
    }
  }
  updateStatusbar();
}

async function renderRoute(route) {
  if (route === 'dashboard') return renderDashboard();
  if (route === 'workstation') return renderWorkstation();
  if (route === 'gallery') return renderGallery();
  if (route === 'batch') return renderBatch();
  if (route === 'records') return renderRecords();
  if (route === 'lab') return renderLab();
  if (route === 'deliverables') return renderDeliverables();
  if (route === 'console') return renderConsole();
  if (route === 'account') return renderAccount();
}

/* ---------------------------------------------------------------- dashboard */

async function renderDashboard() {
  const view = $('#view');
  view.innerHTML = loading('加载态势数据');
  const data = await api('/api/dashboard');
  if (state.route !== 'dashboard') return;
  state.worker = data.worker;
  state.publicMode = data.public_mode;
  $$('#mainnav button').forEach((button) => {
    if (button.dataset.route === 'console') button.hidden = state.publicMode;
  });
  updateStatusbar();
  const counts = data.counts;
  const galleries = data.galleries || [];
  const galleryRows = galleries.length ? galleries.map((g) => `
    <tr>
      <td class="mono">${esc(g.gallery_id)}</td>
      <td class="mono">v${esc(g.version)}</td>
      <td class="num">${g.image_count}</td>
      <td>${g.visibility === 'public' ? '<span class="tag tag-accent">公网</span>' : '<span class="tag">本地</span>'}</td>
      <td class="num">${fmtTime(g.created_at)}</td>
    </tr>`).join('') : '<tr class="empty-row"><td colspan="5">暂无图库</td></tr>';
  const recentRows = (data.recent || []).length ? data.recent.map((row) => `
    <tr class="clickable" data-action="open-record" data-id="${esc(row.id)}">
      <td class="num">${fmtTime(row.created_at)}</td>
      <td class="mono">${esc(row.query_name)}</td>
      <td>${statusTag(row.status)}</td>
      <td class="num">${row.image_id == null ? '—' : esc(row.image_id)}</td>
      <td class="num">${row.score == null ? '—' : Number(row.score).toFixed(4)}</td>
      <td class="num">${fmtMs(row.elapsed_ms)}</td>
    </tr>`).join('') : '<tr class="empty-row"><td colspan="6">尚无检索记录</td></tr>';
  const engine = data.engine;
  view.innerHTML = `
  <div class="page">
    <div class="section-title">
      <div>
        <h1>态势总览</h1>
        <p>影像资源、检索任务与引擎状态；数字全部取自当前数据库。</p>
      </div>
      <div class="actions">
        <button class="btn btn-primary" data-route="workstation">${icon('target')}进入定位工作站</button>
      </div>
    </div>
    <div class="stat-grid">
      <div class="stat-card"><div class="stat-label">图库影像</div><div class="stat-value">${counterMarkup(counts.images)}<small>张</small></div><div class="stat-foot">${galleries.length} 个图库版本</div></div>
      <div class="stat-card"><div class="stat-label">今日检索</div><div class="stat-value">${counterMarkup(counts.searches_today)}<small>次</small></div><div class="stat-foot">累计 ${counts.searches_total} 次</div></div>
      <div class="stat-card"><div class="stat-label">执行中任务</div><div class="stat-value">${counterMarkup(counts.pending_jobs)}<small>个</small></div><div class="stat-foot">成功 ${counts.succeeded} · 失败 ${counts.failed}</div></div>
      <div class="stat-card"><div class="stat-label">平均耗时</div><div class="stat-value">${counts.avg_elapsed_ms == null ? '—' : counterMarkup(counts.avg_elapsed_ms / 1000, 2)}<small>s</small></div><div class="stat-foot">成功单图检索，含引擎全库扫描</div></div>
    </div>
    <div class="engine-strip">
      <div class="es-item"><span>引擎</span><strong>${esc(engine.name)}</strong></div>
      <div class="es-item"><span>流程</span><strong>锚点 → 模板 → 精匹配</strong></div>
      <div class="es-item"><span>索引</span><strong>按图库版本全库扫描</strong></div>
      <div class="es-item"><span>分数口径</span><strong>Top-1 相似度 · 非概率</strong></div>
      <div class="es-item"><span>Worker</span><strong>${esc((data.worker && data.worker.state) || 'unknown')}${data.worker && data.worker.age_seconds != null ? ` · ${data.worker.age_seconds}s` : ''}</strong></div>
    </div>
    <div class="cols-2">
      <section class="panel">
        <div class="panel-head"><h2>${icon('clock')}最近检索</h2><button class="btn-link" data-route="records">查看全部档案</button></div>
        <div style="overflow:auto">
          <table class="data">
            <thead><tr><th>时间</th><th>查询图</th><th>状态</th><th>来源图号</th><th>分数</th><th>耗时</th></tr></thead>
            <tbody>${recentRows}</tbody>
          </table>
        </div>
      </section>
      <div style="display:flex;flex-direction:column;gap:10px">
        <section class="panel">
          <div class="panel-head"><h2>${icon('grid')}快捷入口</h2></div>
          <div class="panel-body">
            <div class="quick-actions">
              <button class="quick-action" data-route="gallery"><span class="qa-icon">${icon('layers')}</span><span><strong>影像资源</strong><small>版本、缩略图与导入</small></span></button>
              <button class="quick-action" data-route="workstation"><span class="qa-icon">${icon('target')}</span><span><strong>单图定位</strong><small>上传图块并执行真实检索</small></span></button>
              <button class="quick-action" data-route="batch"><span class="qa-icon">${icon('stack')}</span><span><strong>批量作业</strong><small>ZIP 上传与队列执行</small></span></button>
              <button class="quick-action" data-route="lab"><span class="qa-icon">${icon('gauge')}</span><span><strong>精度实验室</strong><small>val 评测口径与结果</small></span></button>
            </div>
          </div>
        </section>
        <section class="panel">
          <div class="panel-head"><h2>${icon('layers')}图库版本</h2><span class="tag">${galleries.length}</span></div>
          <div style="overflow:auto">
            <table class="data">
              <thead><tr><th>图库</th><th>版本</th><th>影像</th><th>可见性</th><th>创建</th></tr></thead>
              <tbody>${galleryRows}</tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  </div>`;
}

/* ---------------------------------------------------------------- workstation */

async function loadGalleries() {
  if (state.galleries.length) return state.galleries;
  const data = await api('/api/gallery/versions');
  state.galleries = data.versions || [];
  return state.galleries;
}

async function renderWorkstation() {
  const view = $('#view');
  view.innerHTML = loading('初始化定位工作站');
  const versions = await loadGalleries();
  if (state.route !== 'workstation') return;
  const preferred = versions.find((item) => item.gallery_id === 'gv-001')
    || versions.find((item) => item.visibility === 'private') || versions[0];
  if (!state.gallery || !versions.some((item) => item.gallery_id === state.gallery)) {
    state.gallery = preferred ? preferred.gallery_id : '';
  }
  const options = versions.map((item) =>
    `<option value="${esc(item.gallery_id)}" ${item.gallery_id === state.gallery ? 'selected' : ''}>${esc(item.gallery_id)} · v${item.version} · ${item.image_count} 张${item.visibility === 'public' ? ' · 公网演示' : ''}</option>`).join('');
  view.innerHTML = `
  <div class="ws">
    <section class="ws-col ws-left">
      <div class="ws-col-head"><h2>${icon('upload')}查询控制</h2><span class="idx">01 / INPUT</span></div>
      <div class="ws-col-body">
        <label class="dropzone" id="dropzone">
          ${icon('upload')}
          <strong>拖入或选择查询图块</strong>
          <span>JPG / PNG / BMP · 建议 128×128 · 最大 8 MB</span>
          <input type="file" id="query-file" accept=".jpg,.jpeg,.png,.bmp">
        </label>
        <div id="query-preview"></div>
        <div class="ws-field">
          <label class="field"><span>图库版本</span>
            <select id="gallery-select">${options || '<option value="">无可用图库</option>'}</select>
          </label>
        </div>
        <div class="ws-field">
          <label class="field"><span>候选数量</span>
            <select id="topk-select"><option value="5">Top-5（引擎固定输出）</option></select>
          </label>
        </div>
        <div class="ws-run"><button class="btn btn-primary" id="run-search" ${versions.length ? '' : 'disabled'}>${icon('search')}开始定位</button></div>
        <div class="ws-status" id="ws-status">
          <div class="status-line"><span class="dot"></span><strong>等待查询图块</strong></div>
          <div class="status-sub">上传图块后由独立 Worker 执行固定命令</div>
        </div>
        <div class="ws-meta">
          <dl class="kv">
            <dt>引擎</dt><dd>稀疏锚点 + 模板匹配</dd>
            <dt>运行设备</dt><dd>GPU/CPU · 单 Worker</dd>
            <dt>定位输出</dt><dd>[x, y, 128, 128]</dd>
            <dt>坐标基准</dt><dd>来源原图像素</dd>
          </dl>
        </div>
      </div>
    </section>
    <section class="ws-col ws-center">
      <div class="ws-toolbar">
        <div class="tb-group">
          <button class="tb-btn" id="btn-zoom-out" title="缩小">${icon('zoom-out')}</button>
          <span class="tb-zoom" id="zoom-label">100%</span>
          <button class="tb-btn" id="btn-zoom-in" title="放大">${icon('zoom-in')}</button>
          <button class="tb-btn" id="btn-fit" title="适应窗口">${icon('fit')}</button>
          <button class="tb-btn" id="btn-actual" title="1:1 原始像素">1:1</button>
        </div>
        <div class="tb-title" id="canvas-title">NO SOURCE IMAGE</div>
        <div class="tb-group">
          <button class="tb-btn active" id="btn-box" title="定位框显隐">${icon('box')}框</button>
          <button class="tb-btn" id="btn-cross" title="十字线">${icon('target')}线</button>
        </div>
      </div>
      <div class="canvas-wrap" id="canvas-wrap">
        <div class="canvas-grid"></div>
        <div class="canvas-empty" id="canvas-empty">
          <div class="ce-frame"></div>
          <strong>等待定位结果</strong>
          <span>查询图块将在大图上显示来源与原始像素定位框</span>
        </div>
        <div class="canvas-stage" id="canvas-stage" hidden></div>
        <div class="canvas-hud" id="canvas-hud">
          <div><span class="hud-key">IMG</span> —</div>
          <div><span class="hud-key">X</span> — <span class="hud-key">Y</span> —</div>
          <div><span class="hud-key">ZOOM</span> 100%</div>
        </div>
        <div class="canvas-note" id="canvas-note" hidden></div>
      </div>
      <div class="result-bar">
        <div class="rb"><span>来源图号</span><strong id="rb-image">—</strong></div>
        <div class="rb"><span>定位框</span><strong id="rb-bbox">—</strong></div>
        <div class="rb"><span>分数</span><strong id="rb-score" class="accent">—</strong></div>
        <div class="rb"><span>耗时</span><strong id="rb-elapsed">—</strong></div>
        <div class="rb"><span>候选</span><strong id="rb-candidates">—</strong></div>
        <div class="rb"><span>图库</span><strong id="rb-gallery">—</strong></div>
      </div>
    </section>
    <aside class="ws-col ws-right">
      <div class="ws-col-head"><h2>${icon('layers')}候选分析</h2><span class="idx">03 / TOP-5</span></div>
      <div class="ws-col-body flush" style="overflow:auto;flex:1 1 auto">
        <div class="cand-list" id="cand-list">
          <div class="empty" style="margin:10px">${icon('layers')}<h3>暂无候选</h3><p>执行检索后显示 Top-5</p></div>
        </div>
      </div>
      <div class="crop-panel" id="crop-panel">
        <h3>局部裁剪比对</h3>
        <div class="crop-rows">
          <div class="crop-row"><span class="cr-label">查询图块</span><div class="cr-img query" id="crop-query"></div></div>
          <div class="crop-row"><span class="cr-label">定位区域</span><div class="cr-img" id="crop-source"></div></div>
        </div>
        <div class="crop-note" id="crop-note">定位后从来源原图按 bbox 实际裁剪</div>
      </div>
    </aside>
  </div>`;
  bindWorkstation();
}

function bindWorkstation() {
  const dropzone = $('#dropzone');
  const fileInput = $('#query-file');
  const gallerySelect = $('#gallery-select');
  const runButton = $('#run-search');
  if (gallerySelect) {
    gallerySelect.addEventListener('change', () => { state.gallery = gallerySelect.value; });
  }
  fileInput.addEventListener('change', () => {
    const file = fileInput.files && fileInput.files[0];
    if (file) setQueryFile(file);
  });
  ['dragenter', 'dragover'].forEach((name) => dropzone.addEventListener(name, (event) => {
    event.preventDefault(); dropzone.classList.add('dragover');
  }));
  ['dragleave', 'drop'].forEach((name) => dropzone.addEventListener(name, (event) => {
    event.preventDefault(); dropzone.classList.remove('dragover');
  }));
  dropzone.addEventListener('drop', (event) => {
    const file = event.dataTransfer.files && event.dataTransfer.files[0];
    if (file) setQueryFile(file);
  });
  runButton.addEventListener('click', startSearch);

  $('#btn-zoom-in').addEventListener('click', () => zoomCanvas(1.25));
  $('#btn-zoom-out').addEventListener('click', () => zoomCanvas(0.8));
  $('#btn-fit').addEventListener('click', () => fitCanvas());
  $('#btn-actual').addEventListener('click', () => {
    if (state.canvas) { state.canvas.zoom = 1; state.canvas.fitMode = false; centerOnBox(); applyCanvas(); }
  });
  $('#btn-box').addEventListener('click', () => {
    if (!state.canvas) return;
    state.canvas.showBox = !state.canvas.showBox;
    $('#btn-box').classList.toggle('active', state.canvas.showBox);
    updateCanvasOverlays();
  });
  $('#btn-cross').addEventListener('click', () => {
    if (!state.canvas) return;
    state.canvas.showCross = !state.canvas.showCross;
    $('#btn-cross').classList.toggle('active', state.canvas.showCross);
    updateCanvasOverlays();
  });
  bindCanvasPointer();
  window.addEventListener('resize', onCanvasResize);
}

function setQueryFile(file) {
  if (file.size > 8 * 1024 * 1024) { toast('查询图不得超过 8 MB', 'error'); return; }
  if (!/\.(jpe?g|png|bmp)$/i.test(file.name)) { toast('仅支持 JPG / PNG / BMP', 'error'); return; }
  state.searchFile = file;
  state.currentSearch = null;
  const url = URL.createObjectURL(file);
  $('#query-preview').innerHTML = `
    <div class="query-preview">
      <img src="${url}" alt="查询图预览">
      <div class="qp-meta"><span>${esc(file.name)}</span><span>${(file.size / 1024).toFixed(0)} KB</span></div>
    </div>`;
  const status = $('#ws-status');
  if (status) {
    status.innerHTML = `<div class="status-line"><span class="dot dot-accent"></span><strong>已选择查询图块</strong></div>
      <div class="status-sub">${esc(file.name)} · 等待执行</div>`;
  }
}

async function startSearch() {
  if (!state.searchFile) { toast('请先选择查询图块'); return; }
  if (!state.gallery) { toast('没有可用图库', 'error'); return; }
  const button = $('#run-search');
  button.disabled = true;
  button.innerHTML = '<span class="spinner"></span>提交中';
  const ws = $('.ws');
  if (ws) ws.classList.add('is-running');
  const status = $('#ws-status');
  status.innerHTML = '<div class="status-line"><span class="spinner"></span><strong>提交检索任务</strong></div><div class="status-sub">创建 SQLite 任务并唤醒 Worker</div>';
  try {
    const form = new FormData();
    form.append('file', state.searchFile);
    form.append('gallery_id', state.gallery);
    const created = await api('/api/search', { method: 'POST', body: form });
    state.currentSearch = created;
    const startedAt = Date.now();
    status.innerHTML = `<div class="status-line"><span class="spinner"></span><strong>引擎执行中</strong></div>
      <div class="status-sub">任务 ${esc(created.job_id)} · 图库全库扫描</div>`;
    state.pollTimer = setInterval(async () => {
      if (state.route !== 'workstation') { clearInterval(state.pollTimer); return; }
      try {
        const job = await api(`/api/jobs/${created.job_id}`);
        const elapsed = ((Date.now() - startedAt) / 1000).toFixed(1);
        if (job.status === 'queued' || job.status === 'running') {
          status.innerHTML = `<div class="status-line"><span class="spinner"></span><strong>${job.status === 'queued' ? '排队等待' : '引擎执行中'}</strong></div>
            <div class="status-sub">任务 ${esc(job.id)} · 已用时 ${elapsed}s · 全库扫描</div>`;
          return;
        }
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        if (ws) ws.classList.remove('is-running');
        button.disabled = false;
        button.innerHTML = `${icon('search')}开始定位`;
        if (job.status === 'succeeded' || job.status === 'partial') {
          const item = job.items[0];
          if (item && item.status === 'succeeded') {
            showSearchResult(item, job);
          } else {
            status.innerHTML = `<div class="status-line"><span class="dot dot-danger"></span><strong>未获得定位结果</strong></div>
              <div class="status-sub">${esc(item && item.error ? item.error : '引擎返回失败')}</div>`;
            toast('检索未成功，请查看任务状态', 'error');
          }
        } else {
          status.innerHTML = `<div class="status-line"><span class="dot dot-danger"></span><strong>任务失败</strong></div>
            <div class="status-sub">${esc(job.error || job.status)}</div>`;
          toast(job.error || '检索任务失败', 'error');
        }
      } catch (error) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        if (ws) ws.classList.remove('is-running');
        button.disabled = false;
        button.innerHTML = `${icon('search')}开始定位`;
        toast(error.message, 'error');
      }
    }, 800);
  } catch (error) {
    if (ws) ws.classList.remove('is-running');
    button.disabled = false;
    button.innerHTML = `${icon('search')}开始定位`;
    status.innerHTML = `<div class="status-line"><span class="dot dot-danger"></span><strong>提交失败</strong></div><div class="status-sub">${esc(error.message)}</div>`;
    toast(error.message, 'error');
  }
}

function showSearchResult(item, job) {
  const status = $('#ws-status');
  status.innerHTML = `<div class="status-line"><span class="dot dot-ok"></span><strong>定位完成</strong></div>
    <div class="status-sub">来源图号 ${item.image_id} · 分数 ${item.score == null ? '—' : Number(item.score).toFixed(4)} · ${fmtMs(item.elapsed_ms)}</div>
    ${item.degraded ? '<div class="status-sub" style="color:var(--amber)">引擎降级结果：分数 0.0，定位框为兜底值</div>' : ''}`;
  const gallery = state.galleries.find((g) => g.gallery_id === job.gallery_id);
  $('#rb-gallery').textContent = gallery ? `${gallery.gallery_id} · v${gallery.version}` : job.gallery_id;
  $('#rb-image').textContent = item.image_id;
  $('#rb-bbox').textContent = item.bbox ? item.bbox.join(', ') : '—';
  $('#rb-score').textContent = item.score == null ? '未提供' : Number(item.score).toFixed(4);
  $('#rb-elapsed').textContent = item.elapsed_ms == null ? '—' : fmtMs(item.elapsed_ms);
  $('#rb-candidates').textContent = item.ranking ? `${item.ranking.length} 个` : '—';
  renderCandidates(item);
  const candidates = item.candidates || [];
  const top = candidates.find((c) => c.image);
  if (!top) {
    $('#ws-status').innerHTML = '<div class="status-line"><span class="dot dot-danger"></span><strong>图库影像不可用</strong></div><div class="status-sub">候选元数据缺失</div>';
    return;
  }
  state.activeCandidate = top;
  mountCanvas(top.image, item.bbox, true);
  updateCropPanel(top, item.bbox);
  updateCandidateActive();
}

function renderCandidates(item) {
  const list = $('#cand-list');
  const candidates = item.candidates || [];
  if (!candidates.length) {
    list.innerHTML = `<div class="empty" style="margin:10px">${icon('layers')}<h3>无候选</h3><p>引擎未返回候选</p></div>`;
    return;
  }
  list.innerHTML = candidates.map((cand) => {
    const image = cand.image;
    const dims = image ? `${image.width}×${image.height}` : '影像缺失';
    const isTop = cand.rank === 1;
    return `<button class="cand ${isTop ? 'active' : ''}" data-cand-rank="${cand.rank}">
      <span class="cand-rank">${String(cand.rank).padStart(2, '0')}</span>
      ${image ? `<img src="${esc(image.thumb_url)}" alt="候选 ${cand.rank}" loading="lazy">` : '<span style="width:62px;height:44px;background:var(--bg-deep);border:1px solid var(--line)"></span>'}
      <span>
        <span class="cand-name">#${esc(cand.image_id)} · ${esc(image ? image.file_name : '—')}</span>
        <span class="cand-sub">${dims}${isTop ? ` <span class="tag tag-accent" style="height:16px;font-size:9px">TOP-1 定位</span>` : ` <span class="dot"></span> 无 grounding`}</span>
      </span>
    </button>`;
  }).join('');
  const images = candidates.map((c) => c.image).filter(Boolean);
  const byRank = {};
  candidates.forEach((cand) => { byRank[cand.rank] = cand; });
  state.candidateIndex = byRank;
  activateMotion(list);
  $$('#cand-list .cand').forEach((button) => {
    button.addEventListener('click', () => {
      const rank = Number(button.dataset.candRank);
      const cand = state.candidateIndex[rank];
      if (!cand || !cand.image) return;
      state.activeCandidate = cand;
      const bbox = rank === 1 ? item.bbox : null;
      mountCanvas(cand.image, bbox, rank === 1);
      updateCropPanel(cand, bbox);
      updateCandidateActive();
    });
  });
}

function updateCandidateActive() {
  const active = state.activeCandidate;
  $$('#cand-list .cand').forEach((button) => {
    button.classList.toggle('active', active && Number(button.dataset.candRank) === active.rank);
  });
}

function updateCropPanel(cand, bbox) {
  const queryEl = $('#crop-query');
  const sourceEl = $('#crop-source');
  const note = $('#crop-note');
  if (!queryEl || !sourceEl) return;
  const search = state.currentSearch;
  const queryUrl = search && search.query ? search.query.url : null;
  if (queryUrl) {
    queryEl.style.backgroundImage = `url("${queryUrl}")`;
  }
  if (cand && cand.image && bbox) {
    const scale = Math.max(1.0, (sourceEl.clientWidth || 170) / 128);
    sourceEl.style.backgroundImage = `url("${cand.image.image_url}")`;
    sourceEl.style.backgroundSize = `${cand.image.width * scale}px ${cand.image.height * scale}px`;
    sourceEl.style.backgroundPosition = `-${bbox[0] * scale}px -${bbox[1] * scale}px`;
    if (note) note.textContent = `来源原图按 bbox 实际裁剪 · 显示倍率 ${scale.toFixed(2)}×`;
  } else {
    sourceEl.style.backgroundImage = 'none';
    if (note) note.textContent = '该候选没有 grounding 输出，不补造定位框或裁剪';
  }
}

function mountCanvas(imageMeta, bbox, allowBox) {
  const stage = $('#canvas-stage');
  const empty = $('#canvas-empty');
  const wrap = $('#canvas-wrap');
  empty.hidden = true;
  stage.hidden = false;
  const boxHtml = allowBox && bbox
    ? `<div class="bbox" id="bbox" style="left:${bbox[0]}px;top:${bbox[1]}px;width:${bbox[2]}px;height:${bbox[3]}px"></div>`
    : '';
  const crossHtml = allowBox && bbox
    ? `<div class="crosshair" id="cross-v" style="left:${bbox[0] + bbox[2] / 2}px"></div>
       <div class="crosshair horizontal" id="cross-h" style="top:${bbox[1] + bbox[3] / 2}px"></div>`
    : '';
  stage.innerHTML = `<img id="stage-img" src="${esc(imageMeta.image_url)}" alt="来源影像">${boxHtml}${crossHtml}`;
  stage.style.width = `${imageMeta.width}px`;
  stage.style.height = `${imageMeta.height}px`;
  $('#canvas-title').textContent = `IMG #${imageMeta.image_id} / ${imageMeta.width}×${imageMeta.height}`;
  $('#canvas-note').hidden = allowBox && bbox;
  if (!allowBox) {
    $('#canvas-note').hidden = false;
    $('#canvas-note').textContent = '该候选未提供 grounding：仅展示来源影像与排名，不绘制定位框';
  }
  const img = $('#stage-img');
  state.canvas = {
    img, meta: imageMeta, bbox: allowBox ? bbox : null, allowBox,
    zoom: 1, panX: 0, panY: 0, fitMode: true, showBox: true,
    showCross: $('#btn-cross').classList.contains('active'),
  };
  if (!img.complete) {
    state.canvas.naturalW = imageMeta.width;
    state.canvas.naturalH = imageMeta.height;
    fitCanvas();
    if (bbox) { state.canvas.zoom = Math.max(state.canvas.zoom, 0.85); centerOnBox(); applyCanvas(); }
  }
  if (img.complete && img.naturalWidth) {
    state.canvas.naturalW = img.naturalWidth;
    state.canvas.naturalH = img.naturalHeight;
    fitCanvas();
    if (bbox) { state.canvas.zoom = Math.max(state.canvas.zoom, 0.85); centerOnBox(); applyCanvas(); }
  } else {
    img.addEventListener('load', () => {
      state.canvas.naturalW = img.naturalWidth || imageMeta.width;
      state.canvas.naturalH = img.naturalHeight || imageMeta.height;
      fitCanvas();
      if (bbox) { state.canvas.zoom = Math.max(state.canvas.zoom, 0.85); centerOnBox(); applyCanvas(); }
    }, { once: true });
  }
  updateCanvasOverlays();
}

function applyCanvas() {
  const c = state.canvas;
  if (!c) return;
  const stage = $('#canvas-stage');
  stage.style.transform = `translate(${c.panX}px, ${c.panY}px) scale(${c.zoom})`;
  $('#zoom-label').textContent = `${Math.round(c.zoom * 100)}%`;
  updateHud();
  updateCanvasOverlays();
}

function fitCanvas() {
  const c = state.canvas;
  if (!c) return;
  const wrap = $('#canvas-wrap');
  const width = c.naturalW || c.meta.width;
  const height = c.naturalH || c.meta.height;
  const availableW = Math.max(120, wrap.clientWidth - 44);
  const availableH = Math.max(120, wrap.clientHeight - 44);
  c.zoom = Math.min(availableW / width, availableH / height, 1.6);
  c.zoom = Math.max(c.zoom, 0.02);
  c.fitMode = true;
  c.panX = (wrap.clientWidth - width * c.zoom) / 2;
  c.panY = (wrap.clientHeight - height * c.zoom) / 2;
  applyCanvas();
}

function zoomCanvas(factor) {
  const c = state.canvas;
  if (!c) return;
  const wrap = $('#canvas-wrap');
  zoomAt(wrap.clientWidth / 2, wrap.clientHeight / 2, c.zoom * factor);
}

function zoomAt(px, py, targetZoom) {
  const c = state.canvas;
  if (!c) return;
  const zoom = Math.min(12, Math.max(0.02, targetZoom));
  const sx = (px - c.panX) / c.zoom;
  const sy = (py - c.panY) / c.zoom;
  c.zoom = zoom;
  c.panX = px - sx * zoom;
  c.panY = py - sy * zoom;
  c.fitMode = false;
  applyCanvas();
}

function centerOnBox() {
  const c = state.canvas;
  if (!c) return;
  const wrap = $('#canvas-wrap');
  if (c.bbox) {
    const cx = c.bbox[0] + c.bbox[2] / 2;
    const cy = c.bbox[1] + c.bbox[3] / 2;
    c.panX = wrap.clientWidth / 2 - cx * c.zoom;
    c.panY = wrap.clientHeight / 2 - cy * c.zoom;
  } else {
    fitCanvas();
  }
}

function updateCanvasOverlays() {
  const c = state.canvas;
  if (!c) return;
  const box = $('#bbox');
  if (box) box.style.display = c.showBox ? 'block' : 'none';
  const v = $('#cross-v');
  const h = $('#cross-h');
  if (v) v.style.display = c.showCross ? 'block' : 'none';
  if (h) h.style.display = c.showCross ? 'block' : 'none';
  updateHud();
}

function updateHud() {
  const c = state.canvas;
  const hud = $('#canvas-hud');
  if (!c || !hud) return;
  const width = c.naturalW || c.meta.width;
  const height = c.naturalH || c.meta.height;
  const centerX = c.bbox ? Math.round(c.bbox[0] + c.bbox[2] / 2) : Math.round(width / 2);
  const centerY = c.bbox ? Math.round(c.bbox[1] + c.bbox[3] / 2) : Math.round(height / 2);
  hud.innerHTML = `
    <div><span class="hud-key">IMG</span> #${esc(c.meta.image_id)} · ${width}×${height}</div>
    <div><span class="hud-key">CENTER</span> ${centerX}, ${centerY}</div>
    <div><span class="hud-key">ZOOM</span> ${Math.round(c.zoom * 100)}% · <span class="hud-key">PX</span> ${c.bbox ? '128×128' : '—'}</div>`;
}

function bindCanvasPointer() {
  const wrap = $('#canvas-wrap');
  let dragging = false;
  let startX = 0;
  let startY = 0;
  let originX = 0;
  let originY = 0;
  wrap.addEventListener('wheel', (event) => {
    const c = state.canvas;
    if (!c) return;
    event.preventDefault();
    const rect = wrap.getBoundingClientRect();
    const factor = Math.exp(-event.deltaY * 0.0014);
    zoomAt(event.clientX - rect.left, event.clientY - rect.top, c.zoom * factor);
  }, { passive: false });
  wrap.addEventListener('pointerdown', (event) => {
    if (!state.canvas || event.button !== 0) return;
    dragging = true;
    wrap.classList.add('dragging');
    startX = event.clientX; startY = event.clientY;
    originX = state.canvas.panX; originY = state.canvas.panY;
    wrap.setPointerCapture(event.pointerId);
  });
  wrap.addEventListener('pointermove', (event) => {
    if (!state.canvas) return;
    if (dragging) {
      state.canvas.panX = originX + (event.clientX - startX);
      state.canvas.panY = originY + (event.clientY - startY);
      state.canvas.fitMode = false;
      applyCanvas();
    }
  });
  const stop = () => { dragging = false; wrap.classList.remove('dragging'); };
  wrap.addEventListener('pointerup', stop);
  wrap.addEventListener('pointercancel', stop);
  wrap.addEventListener('pointerleave', stop);
}

function onCanvasResize() {
  if (state.route === 'workstation' && state.canvas && state.canvas.fitMode) fitCanvas();
}

/* ---------------------------------------------------------------- gallery */

async function renderGallery() {
  const view = $('#view');
  view.innerHTML = loading('加载影像资源');
  const versions = await loadGalleries();
  if (state.route !== 'gallery') return;
  if (!state.gallery || !versions.some((v) => v.gallery_id === state.gallery)) {
    const preferred = versions.find((v) => v.gallery_id === 'gv-001') || versions[0];
    state.gallery = preferred ? preferred.gallery_id : '';
  }
  view.innerHTML = `
  <div class="page">
    <div class="section-title">
      <div><h1>影像资源</h1><p>版本化航拍影像图库；缩略图由导入时生成，检索使用原图。</p></div>
      <div class="actions">
        ${state.user.role === 'admin' && !state.publicMode
          ? `<button class="btn btn-primary" id="gallery-import">${icon('upload')}导入影像</button>` : ''}
        <span class="tag">${versions.length} 个版本</span>
      </div>
    </div>
    <div class="gallery-toolbar">
      <label class="field"><span>图库</span><select id="gallery-picker">${versions.map((v) => `<option value="${esc(v.gallery_id)}" ${v.gallery_id === state.gallery ? 'selected' : ''}>${esc(v.gallery_id)} · v${v.version}</option>`).join('')}</select></label>
      <input class="input" id="gallery-q" placeholder="按文件名筛选" style="width:200px">
      <button class="btn" id="gallery-refresh">${icon('refresh')}刷新</button>
      <span class="tag" id="gallery-count">—</span>
    </div>
    <div id="gallery-body">${loading('读取影像清单')}</div>
  </div>`;
  const picker = $('#gallery-picker');
  picker.addEventListener('change', () => { state.gallery = picker.value; loadGalleryPage(1); });
  $('#gallery-refresh').addEventListener('click', () => loadGalleryPage(1));
  $('#gallery-q').addEventListener('keydown', (event) => { if (event.key === 'Enter') loadGalleryPage(1); });
  const importButton = $('#gallery-import');
  if (importButton) importButton.addEventListener('click', openGalleryImport);
  loadGalleryPage(1);
}

function openGalleryImport() {
  openModal('导入影像图库', `
    <form id="gallery-import-form" style="max-width:560px">
      <div class="page-note" style="margin-bottom:14px">${icon('alert')}
        ZIP 内仅接受 JPG/PNG/BMP 影像，单次至少 5 张（引擎检索下限）、最多 500 张；
        归档路径穿越、符号链接、重复文件名/重复影像与超限文件。
        导入完成后生成独立图库版本，不覆盖现有图库。</div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px">
        <label class="field"><span>图库 ID（可留空自动生成）</span>
          <input id="import-gallery-id" placeholder="gv-import-20261207" pattern="[a-z][a-z0-9-]{2,39}">
        </label>
        <label class="field"><span>可见性</span>
          <select id="import-visibility">
            <option value="private">本地私有</option>
            <option value="public">公网演示（合成/授权影像）</option>
          </select>
        </label>
      </div>
      <label class="field" style="margin-top:12px"><span>备注（来源/批次）</span>
        <input id="import-note" placeholder="例如：2026-12-07 航拍样例批次">
      </label>
      <label class="field" style="margin-top:12px"><span>影像 ZIP</span>
        <input type="file" id="import-zip" accept=".zip" required>
      </label>
      <p id="gallery-import-status" class="form-error" style="margin-top:10px"></p>
      <div style="display:flex;gap:8px;margin-top:14px">
        <button class="btn btn-primary" type="submit" id="gallery-import-submit">${icon('upload')}开始导入</button>
        <button class="btn" type="button" data-action="modal-close">取消</button>
      </div>
    </form>`);
  $('#gallery-import-form').addEventListener('submit', async (event) => {
    event.preventDefault();
    const fileInput = $('#import-zip');
    const file = fileInput.files && fileInput.files[0];
    const statusBox = $('#gallery-import-status');
    const button = $('#gallery-import-submit');
    if (!file) { statusBox.textContent = '请选择 ZIP 文件'; return; }
    button.disabled = true;
    button.innerHTML = '<span class="spinner"></span>校验并导入';
    statusBox.textContent = '正在校验 ZIP 与逐张影像，请勿关闭窗口…';
    try {
      const form = new FormData();
      form.append('file', file);
      form.append('gallery_id', $('#import-gallery-id').value.trim());
      form.append('note', $('#import-note').value.trim());
      form.append('visibility', $('#import-visibility').value);
      const created = await api('/api/gallery/import', { method: 'POST', body: form });
      closeModal();
      toast(`图库 ${created.gallery_id} 导入完成：${created.image_count} 张`);
      state.galleries = [];
      const versions = await loadGalleries();
      if (versions.some((item) => item.gallery_id === created.gallery_id)) {
        state.gallery = created.gallery_id;
      }
      renderGallery();
    } catch (error) {
      statusBox.textContent = error.message;
      button.disabled = false;
      button.innerHTML = `${icon('upload')}开始导入`;
    }
  });
}

async function loadGalleryPage(page) {
  const body = $('#gallery-body');
  if (!body) return;
  const query = ($('#gallery-q') || {}).value || '';
  const data = await api(`/api/gallery?gallery_id=${encodeURIComponent(state.gallery)}&page=${page}&size=9&q=${encodeURIComponent(query)}`);
  if (state.route !== 'gallery') return;
  $('#gallery-count').textContent = `${data.total} 张 · ${data.gallery.visibility === 'public' ? '公网演示' : '本地'}`;
  const cards = data.images.map((image, index) => `
    <button class="image-card" data-action="open-image" data-gallery="${esc(image.gallery_id || state.gallery)}" data-image="${image.image_id}">
      <div class="ic-thumb"><img data-src="${esc(image.thumb_url)}" loading="${index < 4 ? 'eager' : 'lazy'}" fetchpriority="${index < 4 ? 'high' : 'auto'}" decoding="async" alt="影像 ${image.image_id}"><span class="ic-id">#${image.image_id}</span></div>
      <div class="ic-body">
        <div class="ic-name">${esc(image.file_name)}</div>
        <div class="ic-meta"><span>${image.width}×${image.height}</span><span>${esc(image.sha256 || '')}</span></div>
      </div>
    </button>`).join('');
  body.innerHTML = data.images.length ? `<div class="gallery-grid">${cards}</div>` : emptyState('layers', '没有匹配的影像', '调整筛选条件或切换图库版本');
  $$('.image-card img', body).forEach((img) => {
    const thumb = img.closest('.ic-thumb');
    const mark = () => {
      img.classList.add('is-loaded');
      if (thumb) thumb.classList.add('is-loaded');
    };
    img._markLoaded = mark;
  });
  const images = $$('.image-card img', body);
  let cursor = 0;
  const loadNext = () => {
    if (cursor >= images.length) return;
    const img = images[cursor++];
    const src = img.dataset.src;
    if (!src) { loadNext(); return; }
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      setTimeout(loadNext, 50);
    };
    img.onload = () => {
      if (img._markLoaded) img._markLoaded();
      finish();
    };
    img.onerror = () => {
      if (img.dataset.retried) { finish(); return; }
      img.dataset.retried = '1';
      setTimeout(() => {
        img.src = src + (src.includes('?') ? '&' : '?') + 'retry=' + Date.now();
      }, 500);
    };
    img.src = src;
    setTimeout(() => { if (!settled) finish(); }, 9000);
  };
  loadNext();
  loadNext();
  loadNext();
  loadNext();
  const pages = Math.max(1, Math.ceil(data.total / data.size));
  const pager = document.createElement('div');
  pager.className = 'pager';
  pager.innerHTML = `<span class="pg-info">第 ${data.page} / ${pages} 页 · 共 ${data.total} 张</span>
    <span class="pg-btns"><button class="btn btn-sm" id="gallery-prev" ${data.page <= 1 ? 'disabled' : ''}>上一页</button>
    <button class="btn btn-sm" id="gallery-next" ${data.page >= pages ? 'disabled' : ''}>下一页</button></span>`;
  body.appendChild(pager);
  const prev = $('#gallery-prev'); const next = $('#gallery-next');
  if (prev) prev.addEventListener('click', () => loadGalleryPage(data.page - 1));
  if (next) next.addEventListener('click', () => loadGalleryPage(data.page + 1));
  $$('.image-card', body).forEach((card) => {
    card.addEventListener('click', () => openImageModal(card.dataset.gallery, Number(card.dataset.image)));
  });
}

async function openImageModal(galleryId, imageId) {
  try {
    const data = await api(`/api/gallery?gallery_id=${encodeURIComponent(galleryId)}&page=1&size=96&q=`);
    const image = data.images.find((item) => item.image_id === imageId);
    if (!image) { toast('影像不存在', 'error'); return; }
    openModal(`影像 #${image.image_id}`, `
      <div style="display:grid;grid-template-columns:minmax(0,1.5fr) minmax(240px,0.6fr);gap:16px">
        <div style="border:1px solid var(--line);background:var(--bg-deep)">
          <img src="${esc(image.image_url)}" style="display:block;width:100%;max-height:64vh;object-fit:contain" alt="影像">
        </div>
        <div>
          <dl class="kv">
            <dt>图库</dt><dd>${esc(data.gallery.gallery_id)} · v${data.gallery.version}</dd>
            <dt>影像 ID</dt><dd>${image.image_id}</dd>
            <dt>文件名</dt><dd>${esc(image.file_name)}</dd>
            <dt>尺寸</dt><dd>${image.width} × ${image.height}</dd>
            <dt>SHA-256</dt><dd>${esc(image.sha256)}…</dd>
            <dt>可见性</dt><dd>${data.gallery.visibility === 'public' ? '公网演示图库' : '本地图库'}</dd>
          </dl>
          <div class="page-note" style="margin-top:14px">${icon('alert')}影像为图库原始文件；定位框坐标以此原图像素为基准。</div>
        </div>
      </div>`);
  } catch (error) {
    toast(error.message, 'error');
  }
}

/* ---------------------------------------------------------------- batch */

async function renderBatch() {
  const view = $('#view');
  view.innerHTML = loading('加载批量作业');
  const versions = await loadGalleries();
  if (state.route !== 'batch') return;
  if (!state.gallery || !versions.some((v) => v.gallery_id === state.gallery)) {
    state.gallery = versions[0] ? versions[0].gallery_id : '';
  }
  view.innerHTML = `
  <div class="page">
    <div class="section-title">
      <div><h1>批量作业</h1><p>ZIP 内每张图块一条任务；独立 Worker 顺序执行，进度取自真实终态条目。</p></div>
      <div class="actions"><span class="tag">上限 ${state.batchLimit || 200} 条</span></div>
    </div>
    <div class="batch-upload">
      <section class="panel">
        <div class="panel-head"><h2>${icon('stack')}上传查询 ZIP</h2><span class="tag">JPG / PNG / BMP</span></div>
        <div class="panel-body">
          <label class="batch-drop" id="batch-drop">
            ${icon('stack')}
            <strong id="batch-file-label">拖入或选择 ZIP 压缩包</strong>
            <span>单张 ≤ 8 MB · 解压总量与条目数受限 · 拒绝路径穿越与符号链接</span>
            <input type="file" id="batch-file" accept=".zip" style="display:none">
          </label>
          <div style="display:flex;gap:8px;margin-top:10px;align-items:center;flex-wrap:wrap">
            <button class="btn btn-primary" id="batch-submit" disabled>${icon('upload')}开始批量作业</button>
            <span class="small muted" id="batch-selected">未选择文件</span>
          </div>
        </div>
      </section>
      <section class="panel">
        <div class="panel-head"><h2>${icon('cpu')}执行边界</h2></div>
        <div class="panel-body">
          <dl class="kv">
            <dt>任务入口</dt><dd>SQLite 队列</dd>
            <dt>执行者</dt><dd>独立 Worker 进程</dd>
            <dt>引擎参数</dt><dd>固定模板，网页不可改</dd>
            <dt>进度口径</dt><dd>已终态条目 / 总数</dd>
            <dt>失败处理</dt><dd>保留逐条原因</dd>
          </dl>
          <div class="page-note" style="margin-top:12px">${icon('alert')}批量任务与单图检索共用同一执行边界；进度不模拟百分比。</div>
        </div>
      </section>
    </div>
    <section class="panel">
      <div class="panel-head"><h2>${icon('clock')}任务列表</h2><button class="btn-link" id="batch-refresh">刷新</button></div>
      <div id="batch-list">${loading('读取任务')}</div>
    </section>
  </div>`;
  const fileInput = $('#batch-file');
  $('#batch-drop').addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', () => {
    const file = fileInput.files && fileInput.files[0];
    if (!file) return;
    state.batchFile = file;
    $('#batch-file-label').textContent = file.name;
    $('#batch-selected').textContent = `${file.name} · ${(file.size / 1024 / 1024).toFixed(2)} MB`;
    $('#batch-submit').disabled = false;
  });
  $('#batch-submit').addEventListener('click', submitBatch);
  $('#batch-refresh').addEventListener('click', loadJobs);
  loadJobs();
}

async function submitBatch() {
  if (!state.batchFile) return;
  const button = $('#batch-submit');
  button.disabled = true;
  button.innerHTML = '<span class="spinner"></span>上传中';
  try {
    const form = new FormData();
    form.append('file', state.batchFile);
    form.append('gallery_id', state.gallery);
    const created = await api('/api/jobs/batch', { method: 'POST', body: form });
    toast(`批量任务已创建：${created.total} 条查询`);
    state.batchFile = null;
    $('#batch-selected').textContent = '未选择文件';
    $('#batch-file-label').textContent = '拖入或选择 ZIP 压缩包';
    button.innerHTML = `${icon('upload')}开始批量作业`;
    loadJobs();
  } catch (error) {
    toast(error.message, 'error');
    button.disabled = false;
    button.innerHTML = `${icon('upload')}开始批量作业`;
  }
}

async function loadJobs() {
  if (state.route !== 'batch') return;
  const list = $('#batch-list');
  if (!list) return;
  try {
    const data = await api('/api/jobs?limit=30');
    const jobs = data.jobs || [];
    const active = jobs.some((job) => job.status === 'queued' || job.status === 'running');
    list.innerHTML = jobs.length ? `
      <table class="data">
        <thead><tr><th>任务</th><th>类型</th><th>状态</th><th>进度</th><th>成功 / 失败</th><th>创建</th><th></th></tr></thead>
        <tbody>${jobs.map((job) => `
          <tr class="clickable" data-action="open-job" data-id="${esc(job.id)}">
            <td class="mono">${esc(job.id)}</td>
            <td>${job.kind === 'batch' ? '批量' : job.kind === 'evaluation' ? '评测' : '单图'}</td>
            <td>${statusTag(job.status)}</td>
            <td><div style="display:flex;align-items:center;gap:8px"><div class="progress" style="flex:1"><i style="width:${job.progress}%"></i></div><span class="mono small">${job.progress}%</span></div></td>
            <td class="num">${job.done} / ${job.total} · ${job.failed} 失败</td>
            <td class="num">${fmtTime(job.created_at)}</td>
            <td class="num">${icon('chevron')}</td>
          </tr>`).join('')}</tbody>
      </table>` : emptyState('stack', '暂无批量任务', '上传 ZIP 创建第一条批量作业');
    if (active) {
      state.batchTimer = setTimeout(loadJobs, 1500);
    }
  } catch (error) {
    list.innerHTML = emptyState('alert', '任务列表加载失败', error.message);
  }
}

async function openJobModal(jobId) {
  try {
    const job = await api(`/api/jobs/${jobId}`);
    const rows = job.items.length ? job.items.map((item) => `
      <tr>
        <td class="mono">${item.seq}</td>
        <td class="mono">${esc(item.name)}</td>
        <td>${statusTag(item.status)}</td>
        <td class="num">${item.image_id == null ? '—' : item.image_id}</td>
        <td class="num">${item.score == null ? '—' : Number(item.score).toFixed(4)}</td>
        <td class="mono">${item.bbox ? item.bbox.join(', ') : '—'}</td>
        <td class="num">${item.elapsed_ms == null ? '—' : fmtMs(item.elapsed_ms)}</td>
        <td class="err">${esc(item.error || '')}</td>
      </tr>`).join('') : '<tr class="empty-row"><td colspan="8">无查询条目</td></tr>';
    openModal(`任务 ${job.id}`, `
      <dl class="kv" style="margin-bottom:12px">
        <dt>状态</dt><dd>${statusTag(job.status)}</dd>
        <dt>类型</dt><dd>${job.kind === 'batch' ? '批量作业' : job.kind}</dd>
        <dt>图库</dt><dd>${esc(job.gallery_id)}</dd>
        <dt>进度</dt><dd>${job.done} / ${job.total} · 失败 ${job.failed}</dd>
        <dt>创建</dt><dd>${fmtTime(job.created_at)}</dd>
        <dt>结束</dt><dd>${fmtTime(job.finished_at)}</dd>
        ${job.error ? `<dt>错误</dt><dd>${esc(job.error)}</dd>` : ''}
      </dl>
      <table class="data job-items">
        <thead><tr><th>#</th><th>查询图</th><th>状态</th><th>来源图</th><th>分数</th><th>定位框</th><th>耗时</th><th>错误</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`);
  } catch (error) {
    toast(error.message, 'error');
  }
}

/* ---------------------------------------------------------------- records */

async function renderRecords(page) {
  const current = page || 1;
  const view = $('#view');
  if (!view.dataset.records) {
    view.dataset.records = '1';
  }
  view.innerHTML = `
  <div class="page">
    <div class="section-title">
      <div><h1>定位档案</h1><p>每次检索的原始结果、复核结论与任务信息；复核不覆盖算法输出。</p></div>
      <div class="actions"><button class="btn" id="records-refresh">${icon('refresh')}刷新</button></div>
    </div>
    <div class="filter-bar">
      <select class="input" id="records-status">
        <option value="">全部状态</option>
        <option value="succeeded">已完成</option>
        <option value="failed">失败</option>
        <option value="running">执行中</option>
        <option value="queued">排队中</option>
      </select>
      <input class="input" id="records-q" placeholder="查询图名或检索 ID">
      <button class="btn" id="records-search">${icon('search')}筛选</button>
      <span class="tag" id="records-count">—</span>
      <span class="filter-sep"></span>
      <select class="input input-sm" id="records-bulk-status">
        <option value="confirmed">匹配确认</option>
        <option value="doubt">匹配存疑</option>
        <option value="pending">重置待复核</option>
      </select>
      <input class="input input-sm" id="records-bulk-note" placeholder="批量备注（可选）" maxlength="500">
      <button class="btn btn-sm" id="records-bulk-apply">批量应用</button>
      <span class="tag" id="records-bulk-count">选中 0</span>
    </div>
    <section class="panel"><div id="records-body">${loading('读取定位档案')}</div></section>
  </div>`;
  $('#records-refresh').addEventListener('click', () => loadRecords(current));
  $('#records-search').addEventListener('click', () => loadRecords(1));
  $('#records-q').addEventListener('keydown', (event) => { if (event.key === 'Enter') loadRecords(1); });
  loadRecords(current);
}

async function loadRecords(page) {
  const body = $('#records-body');
  if (!body) return;
  const status = $('#records-status').value;
  const query = $('#records-q').value;
  const data = await api(`/api/history?page=${page}&size=20&status=${encodeURIComponent(status)}&q=${encodeURIComponent(query)}`);
  if (state.route !== 'records') return;
  state.recordIds = data.searches.map((row) => row.id);
  const rows = data.searches.length ? data.searches.map((row) => `
    <tr class="clickable" data-action="open-record" data-id="${esc(row.id)}">
      <td class="check-cell"><input type="checkbox" data-select="${esc(row.id)}" aria-label="选择记录"></td>
      <td class="num">${fmtTime(row.created_at)}</td>
      <td class="mono">${esc(row.query_name)}</td>
      <td>${statusTag(row.status)}</td>
      <td class="num">${row.image_id == null ? '—' : row.image_id}</td>
      <td class="num">${row.score == null ? '—' : Number(row.score).toFixed(4)}</td>
      <td class="mono">${row.bbox ? row.bbox.join(',') : '—'}</td>
      <td class="num">${fmtMs(row.elapsed_ms)}</td>
      <td>${reviewTag(row.review_status)}</td>
    </tr>`).join('') : '<tr class="empty-row"><td colspan="9">暂无定位档案</td></tr>';
  body.innerHTML = `
    <table class="data">
      <thead><tr><th class="check-cell"><input type="checkbox" id="records-all" aria-label="全选"></th><th>时间</th><th>查询图</th><th>状态</th><th>来源图</th><th>分数</th><th>定位框</th><th>耗时</th><th>复核</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
    <div class="pager"><span class="pg-info">共 ${data.total} 条 · 第 ${data.page} 页</span>
      <span class="pg-btns">
        <button class="btn btn-sm" id="records-prev" ${data.page <= 1 ? 'disabled' : ''}>上一页</button>
        <button class="btn btn-sm" id="records-next" ${data.page * data.size >= data.total ? 'disabled' : ''}>下一页</button>
      </span>
    </div>`;
  const prev = $('#records-prev'); const next = $('#records-next');
  if (prev) prev.addEventListener('click', () => loadRecords(data.page - 1));
  if (next) next.addEventListener('click', () => loadRecords(data.page + 1));
  bindRecordSelection(data.page);
}

async function bindRecordSelection(page) {
  const boxes = $$('[data-select]');
  const all = $('#records-all');
  const count = $('#records-bulk-count');
  const sync = () => {
    const selected = boxes.filter((box) => box.checked).length;
    if (count) count.textContent = `选中 ${selected}`;
    if (all) {
      all.checked = boxes.length > 0 && selected === boxes.length;
      all.indeterminate = selected > 0 && selected < boxes.length;
    }
  };
  boxes.forEach((box) => {
    box.addEventListener('click', (event) => event.stopPropagation());
    box.addEventListener('change', sync);
  });
  if (all) {
    all.addEventListener('click', (event) => event.stopPropagation());
    all.addEventListener('change', () => {
      boxes.forEach((box) => { box.checked = all.checked; });
      sync();
    });
  }
  const apply = $('#records-bulk-apply');
  if (apply) {
    apply.addEventListener('click', async () => {
      const ids = boxes.filter((box) => box.checked).map((box) => box.dataset.select);
      if (!ids.length) { toast('请先勾选记录', 'warn'); return; }
      apply.disabled = true;
      try {
        const result = await api('/api/history/review-batch', { method: 'POST', body: {
          ids,
          status: $('#records-bulk-status').value,
          note: $('#records-bulk-note').value || '',
        } });
        toast(`已更新 ${result.updated} 条${result.skipped ? `，跳过 ${result.skipped} 条` : ''}`);
        loadRecords(page);
      } catch (error) {
        toast(error.message, 'error');
        apply.disabled = false;
      }
    });
  }
  sync();
}

async function openRecordModal(searchId) {
  try {
    const record = await api(`/api/history/${searchId}`);
    if (record.status !== 'succeeded') {
      openModal(`定位档案 ${record.id}`, `
        <dl class="kv"><dt>状态</dt><dd>${statusTag(record.status)}</dd>
        <dt>查询图</dt><dd>${esc(record.query_name)}</dd>
        <dt>错误</dt><dd>${esc(record.error || '—')}</dd></dl>`);
      return;
    }
    const candidates = (record.candidates || []).map((cand) => `
      <div class="cand ${cand.rank === 1 ? 'active' : ''}">
        <span class="cand-rank">${String(cand.rank).padStart(2, '0')}</span>
        ${cand.image ? `<img src="${esc(cand.image.thumb_url)}" alt="候选">` : ''}
        <span><span class="cand-name">#${cand.image_id} · ${esc(cand.image ? cand.image.file_name : '—')}</span>
        <span class="cand-sub">${cand.image ? `${cand.image.width}×${cand.image.height}` : '影像缺失'}</span></span>
      </div>`).join('');
    const top = (record.candidates || []).find((cand) => cand.image);
    const bboxOverlay = top && record.bbox ? (() => {
      const [x, y, w, h] = record.bbox;
      const boxW = top.image.width;
      const boxH = top.image.height;
      return `<div class="bbox" style="left:${(x / boxW) * 100}%;top:${(y / boxH) * 100}%;width:${(w / boxW) * 100}%;height:${(h / boxH) * 100}%"></div>`;
    })() : '';
    state.reviewRevision = record.review_revision || 0;
    state.reviewId = record.id;
    state.reviewDraftStatus = record.review_status || 'pending';
    state.reviewIndex = (state.recordIds || []).indexOf(record.id);
    openModal(`定位档案 ${record.id}`, `
      <div style="display:grid;grid-template-columns:minmax(0,1.35fr) minmax(300px,0.65fr);gap:14px">
        <div>
          <div style="border:1px solid var(--line);background:var(--bg-deep);position:relative;overflow:hidden">
            ${top ? `<img src="${esc(top.image.image_url)}" style="display:block;width:100%;height:auto" alt="来源影像">${bboxOverlay}` : ''}
          </div>
          <div class="result-bar" style="margin-top:0">
            <div class="rb"><span>来源图号</span><strong>${record.image_id}</strong></div>
            <div class="rb"><span>定位框</span><strong>${record.bbox ? record.bbox.join(', ') : '—'}</strong></div>
            <div class="rb"><span>分数</span><strong class="accent">${record.score == null ? '—' : Number(record.score).toFixed(4)}</strong></div>
            <div class="rb"><span>耗时</span><strong>${fmtMs(record.elapsed_ms)}</strong></div>
          </div>
        </div>
        <div>
          <dl class="kv">
            <dt>状态</dt><dd>${statusTag(record.status)}</dd>
            <dt>查询图</dt><dd>${esc(record.query_name)}</dd>
            <dt>图库</dt><dd>${esc(record.gallery_id)}</dd>
            <dt>Top-5</dt><dd>${(record.ranking || []).join(' · ')}</dd>
            <dt>降级</dt><dd>${record.degraded ? '是（分数 0.0）' : '否'}</dd>
            <dt>创建</dt><dd>${fmtTime(record.created_at)}</dd>
          </dl>
          <div style="margin-top:12px;font-size:11px;color:var(--muted)">候选</div>
          <div style="max-height:150px;overflow:auto;margin-top:6px">${candidates}</div>
          <div style="margin-top:14px;border-top:1px solid var(--line-soft);padding-top:12px">
            <div style="display:flex;gap:6px;flex-wrap:wrap">
              <button class="btn btn-sm ${record.review_status === 'confirmed' ? 'btn-primary' : ''}" data-review="confirmed" data-id="${esc(record.id)}">${icon('check')}匹配确认</button>
              <button class="btn btn-sm ${record.review_status === 'doubt' ? 'btn-primary' : ''}" data-review="doubt" data-id="${esc(record.id)}">${icon('alert')}匹配存疑</button>
              <button class="btn btn-sm" data-review="pending" data-id="${esc(record.id)}">重置待复核</button>
              <button class="btn btn-sm" id="export-record">导出当前条 JSON</button>
            </div>
            <textarea class="input" id="review-note" placeholder="复核备注（可选）" style="width:100%;height:58px;margin-top:8px;resize:vertical">${esc(record.review_note || '')}</textarea>
            <div class="small muted" style="margin-top:4px">当前：${reviewTag(record.review_status)} ${record.reviewed_at ? '· ' + fmtTime(record.reviewed_at) : ''} · 修订 ${record.review_revision || 0}</div>
            <div class="small muted" style="margin-top:4px">快捷键：← / → 切条 · 1 确认 · 2 存疑 · 3 待复核 · Enter 保存</div>
            <div id="review-history" class="review-history"><span class="muted">读取复核历史…</span></div>
          </div>
        </div>
      </div>`);
    $$('#modal-body [data-review]').forEach((button) => {
      button.addEventListener('click', () => {
        state.reviewDraftStatus = button.dataset.review;
        saveReview(button.dataset.id, button.dataset.review);
      });
    });
    $('#export-record').addEventListener('click', () => downloadJson(record, `record-${record.id}.json`));
    loadReviewHistory(record.id);
  } catch (error) {
    toast(error.message, 'error');
  }
}

async function saveReview(searchId, status) {
  const note = ($('#review-note') || {}).value || '';
  try {
    await api(`/api/history/${searchId}/review`, { method: 'POST', body: {
      status, note, revision: state.reviewRevision || 0,
    } });
    toast('复核结论已保存');
    closeModal();
    if (state.route === 'records') loadRecords(1);
    if (state.route === 'dashboard') renderDashboard();
  } catch (error) {
    if (error.status === 409) {
      toast('该记录已被他人更新，正在刷新', 'warn');
      openRecordModal(searchId);
      return;
    }
    toast(error.message, 'error');
  }
}

async function loadReviewHistory(searchId) {
  const box = $('#review-history');
  if (!box) return;
  try {
    const data = await api(`/api/history/${searchId}/reviews`);
    if (!document.body.contains(box)) return;
    const rows = (data.reviews || []).slice(0, 6);
    box.innerHTML = rows.length ? rows.map((row) => `
      <div class="review-event"><span>${fmtTime(row.ts)}</span><span>${esc(row.username || '—')}</span><span>${esc(row.detail || '')}</span></div>`).join('')
      : '<span class="muted">暂无复核历史</span>';
  } catch (error) {
    if (document.body.contains(box)) box.innerHTML = '<span class="muted">复核历史读取失败</span>';
  }
}

function downloadJson(data, filename) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/* ---------------------------------------------------------------- lab */

async function renderLab() {
  const view = $('#view');
  view.innerHTML = loading('读取精度评测');
  const data = await api('/api/accuracy');
  if (state.route !== 'lab') return;
  const canRun = state.user.role === 'admin';
  let body = '';
  if (data.status === 'completed') {
    const metrics = data.metrics || {};
    const rates = metrics.rates || {};
    body = `
      <div class="metric-grid">
        <div class="metric-card"><div class="m-label">R@1</div><div class="m-value">${counterMarkup(rates.r1 == null ? null : rates.r1 * 100, 1, '%')}</div><div class="m-foot">${metrics.hits ? metrics.hits.r1 : '—'} / ${metrics.queries || '—'} 查询</div></div>
        <div class="metric-card"><div class="m-label">R@5</div><div class="m-value">${counterMarkup(rates.r5 == null ? null : rates.r5 * 100, 1, '%')}</div><div class="m-foot">${metrics.hits ? metrics.hits.r5 : '—'} / ${metrics.queries || '—'} 查询</div></div>
        <div class="metric-card"><div class="m-label">Acc@0.5</div><div class="m-value">${counterMarkup(rates.acc50 == null ? null : rates.acc50 * 100, 1, '%')}</div><div class="m-foot">膨胀 3 倍框 IoU ≥ 0.5</div></div>
        <div class="metric-card"><div class="m-label">Acc@0.75</div><div class="m-value">${counterMarkup(rates.acc75 == null ? null : rates.acc75 * 100, 1, '%')}</div><div class="m-foot">膨胀 3 倍框 IoU ≥ 0.75</div></div>
      </div>
      <div class="cols-2" style="margin-top:10px">
        <section class="panel"><div class="panel-head"><h2>${icon('gauge')}评测口径</h2></div><div class="panel-body"><div class="lab-explain">
          <p><strong>数据：</strong>${esc(data.dataset)}</p>
          <p><strong>图库：</strong>${esc(data.gallery)}</p>
          <p><strong>指标：</strong>${esc(data.protocol)}</p>
          <p><strong>耗时：</strong>${data.seconds} 秒（本地真值重跑）</p>
          <p><strong>完成：</strong>${fmtTime(data.finished_at)}</p>
        </div></div></section>
        <section class="panel"><div class="panel-head"><h2>${icon('alert')}解读边界</h2></div><div class="panel-body"><div class="lab-explain">
          <p>该结果只代表官方 val 77 图库 / 296 查询子集，不与全量比赛成绩或其他图库直接比较。</p>
          <p>定位成功的判定同时要求来源图号正确；错误来源图不凭坐标重叠算定位成功。</p>
          <p>原始评测输出保存在私有报告目录，不通过公网接口暴露。</p>
        </div></div></section>
      </div>`;
  } else {
    body = emptyState('gauge', '尚未运行本地评测', data.protocol || '');
  }
  view.innerHTML = `
  <div class="page">
    <div class="section-title">
      <div><h1>精度实验室</h1><p>只在有合法真值、符合任务协议时计算指标；无真值不展示准确率。</p></div>
      <div class="actions">${canRun ? `<button class="btn btn-primary" id="run-eval">${icon('gauge')}运行 val 评测</button>` : '<span class="tag">需管理员</span>'}</div>
    </div>
    <div id="lab-status">${data.status === 'completed' ? '' : `<div class="page-note">${icon('alert')}当前无评测记录；单图检索的分数不是准确率。</div>`}</div>
    ${body}
  </div>`;
  const runButton = $('#run-eval');
  if (runButton) {
    runButton.addEventListener('click', async () => {
      runButton.disabled = true;
      runButton.innerHTML = '<span class="spinner"></span>提交评测';
      try {
        const job = await api('/api/accuracy/run', { method: 'POST', body: {} });
        toast('评测任务已提交');
        state.labTimer = setInterval(async () => {
          const status = await api(`/api/jobs/${job.job_id}`);
          const box = $('#lab-status');
          if (box) box.innerHTML = `<div class="ws-status"><div class="status-line"><span class="spinner"></span><strong>${status.status === 'queued' ? '排队中' : '评测执行中'}</strong></div><div class="status-sub">任务 ${esc(status.id)} · val 77 / 296</div></div>`;
          if (status.status === 'succeeded') {
            clearInterval(state.labTimer); state.labTimer = null;
            renderLab();
          } else if (status.status === 'failed' || status.status === 'interrupted') {
            clearInterval(state.labTimer); state.labTimer = null;
            toast(status.error || '评测失败', 'error');
            runButton.disabled = false;
            runButton.innerHTML = `${icon('gauge')}运行 val 评测`;
          }
        }, 1500);
      } catch (error) {
        toast(error.message, 'error');
        runButton.disabled = false;
        runButton.innerHTML = `${icon('gauge')}运行 val 评测`;
      }
    });
  }
}

/* ---------------------------------------------------------------- deliverables */

async function renderDeliverables() {
  const view = $('#view');
  view.innerHTML = loading('汇总成果');
  const [stats, history] = await Promise.all([api('/api/stats'), api('/api/history?page=1&size=8')]);
  if (state.route !== 'deliverables') return;
  const runtime = stats.runtime || {};
  const rows = (history.searches || []).length ? history.searches.map((row) => `
    <tr><td class="num">${fmtTime(row.created_at)}</td><td class="mono">${esc(row.query_name)}</td>
    <td>${statusTag(row.status)}</td><td class="num">${row.image_id == null ? '—' : row.image_id}</td>
    <td class="num">${row.score == null ? '—' : Number(row.score).toFixed(4)}</td><td>${reviewTag(row.review_status)}</td></tr>`).join('')
    : '<tr class="empty-row"><td colspan="6">暂无可导出的记录</td></tr>';
  view.innerHTML = `
  <div class="page">
    <div class="section-title">
      <div><h1>成果中心</h1><p>导出内容直接读取定位档案，不另造数据；PDF 为真实记录排版。</p></div>
      <div class="actions"><span class="tag">最近 ${history.total} 条档案</span></div>
    </div>
    <div class="stat-grid">
      <div class="stat-card"><div class="stat-label">档案总数</div><div class="stat-value">${counterMarkup(history.total)}<small>条</small></div><div class="stat-foot">含成功与失败</div></div>
      <div class="stat-card"><div class="stat-label">成功率</div><div class="stat-value">${counterMarkup(runtime.success_rate, 1, '%')}<small></small></div><div class="stat-foot">近 ${runtime.samples || 0} 次有耗时记录</div></div>
      <div class="stat-card"><div class="stat-label">P50 耗时</div><div class="stat-value">${counterMarkup(runtime.p50_ms == null ? null : runtime.p50_ms / 1000, 2)}<small>s</small></div><div class="stat-foot">成功记录</div></div>
      <div class="stat-card"><div class="stat-label">P95 耗时</div><div class="stat-value">${counterMarkup(runtime.p95_ms == null ? null : runtime.p95_ms / 1000, 2)}<small>s</small></div><div class="stat-foot">成功记录</div></div>
    </div>
    <div class="export-grid">
      <article class="export-card">
        <div class="ec-head">${icon('file')}<h3>CSV 档案</h3></div>
        <p>UTF-8 BOM，含图库、Top-5、定位框、分数、复核状态；防公式注入。</p>
        <button class="btn btn-primary" data-export="csv">${icon('download')}导出 CSV</button>
      </article>
      <article class="export-card">
        <div class="ec-head">${icon('terminal')}<h3>JSON 原始记录</h3></div>
        <p>完整结构化字段，便于回放与二次核对；分数为引擎原始值。</p>
        <button class="btn" data-export="json">${icon('download')}导出 JSON</button>
      </article>
      <article class="export-card">
        <div class="ec-head">${icon('file')}<h3>PDF 定位报告</h3></div>
        <p>按定位档案排版的表格报告（前 300 条）；中文字体已核实后启用。</p>
        <button class="btn" data-export="pdf">${icon('download')}导出 PDF</button>
      </article>
    </div>
    <section class="panel">
      <div class="panel-head"><h2>${icon('clock')}最近档案</h2><button class="btn-link" data-route="records">查看全部</button></div>
      <table class="data"><thead><tr><th>时间</th><th>查询图</th><th>状态</th><th>来源图</th><th>分数</th><th>复核</th></tr></thead><tbody>${rows}</tbody></table>
    </section>
  </div>`;
  $$('[data-export]').forEach((button) => {
    button.addEventListener('click', () => downloadReport(button.dataset.export, button));
  });
}

async function downloadReport(kind, button) {
  const paths = { csv: '/api/reports/searches.csv', json: '/api/reports/searches.json', pdf: '/api/reports/searches.pdf' };
  const names = { csv: 'qiyuan_searches.csv', json: 'qiyuan_searches.json', pdf: 'qiyuan_searches.pdf' };
  const original = button.innerHTML;
  button.disabled = true;
  button.innerHTML = '<span class="spinner"></span>生成中';
  try {
    const response = await fetch(paths[kind], { credentials: 'same-origin' });
    if (!response.ok) {
      let message = `导出失败 (${response.status})`;
      try { const data = await response.json(); message = data.detail || message; } catch (error) { /* ignore */ }
      throw new Error(message);
    }
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = names[kind];
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 3000);
    toast('导出已开始下载');
  } catch (error) {
    toast(error.message, 'error');
  } finally {
    button.disabled = false;
    button.innerHTML = original;
  }
}

/* ---------------------------------------------------------------- console */

async function renderAccount() {
  const view = $('#view');
  const user = state.user || {};
  view.innerHTML = `
  <div class="page page-narrow">
    <div class="section-title">
      <div><h1>账号设置</h1><p>账号信息、登录状态与口令修改；所有写操作需要 CSRF 校验。</p></div>
    </div>
    <div class="console-grid">
      <section class="panel">
        <div class="panel-head"><h2>${icon('user')}当前账号</h2></div>
        <div class="panel-body">
          <dl class="kv">
            <dt>登录名</dt><dd>${esc(user.username || '—')}</dd>
            <dt>显示名</dt><dd>${esc(user.display_name || '—')}</dd>
            <dt>角色</dt><dd>${user.role === 'admin' ? '管理员' : '操作员'}</dd>
            <dt>访问模式</dt><dd>${state.publicMode ? '公网演示' : '本地工作站'}</dd>
          </dl>
          ${user.role === 'admin' && !state.publicMode ? '<div style="margin-top:14px"><button class="btn" data-route="console">进入运行控制台</button></div>' : ''}
        </div>
      </section>
      <section class="panel">
        <div class="panel-head"><h2>${icon('shield')}修改口令</h2></div>
        <div class="panel-body">
          <form id="account-password-form" style="display:flex;flex-direction:column;gap:10px">
            <label class="field"><span>当前口令</span><input type="password" id="account-old-password" autocomplete="current-password" required></label>
            <label class="field"><span>新口令（至少 10 位）</span><input type="password" id="account-new-password" autocomplete="new-password" minlength="10" required></label>
            <button class="btn btn-primary" type="submit" style="align-self:flex-start">更新口令</button>
          </form>
          <p id="account-password-status" class="form-error" role="alert"></p>
        </div>
      </section>
    </div>
  </div>`;
  $('#account-password-form').addEventListener('submit', async (event) => {
    event.preventDefault();
    const status = $('#account-password-status');
    status.textContent = '';
    try {
      await api('/api/auth/change-password', { method: 'POST', body: {
        old_password: $('#account-old-password').value,
        new_password: $('#account-new-password').value,
      } });
      $('#account-old-password').value = '';
      $('#account-new-password').value = '';
      toast('口令已更新');
    } catch (error) {
      status.textContent = error.message;
    }
  });
}

async function renderConsole() {  const view = $('#view');
  if (state.user.role !== 'admin' || state.publicMode) {
    view.innerHTML = `<div class="page"><div class="empty">${icon('shield')}
      <h3>需要管理员权限</h3><p>运行控制台、账号管理与操作日志仅对本地管理员开放。</p></div></div>`;
    return;
  }
  view.innerHTML = loading('读取运行状态');
  const [system, logs, usersData] = await Promise.all([
    api('/api/system'), api('/api/logs?limit=120'),
    api('/api/users').catch(() => ({ users: [] })),
  ]);
  if (state.route !== 'console') return;
  state.worker = system.worker;
  updateStatusbar();
  const worker = system.worker || {};
  const app = system.app;
  const events = (logs.events || []).length ? logs.events.map((event) => `
    <div class="log-line"><span class="log-time">${fmtTime(event.ts)}</span><span class="log-user">${esc(event.username || '—')}</span><span class="log-detail">${esc(event.action)} · ${esc(event.detail || '')}</span></div>`).join('')
    : '<div class="log-line"><span class="log-time">—</span><span class="log-user">—</span><span class="log-detail">暂无操作日志</span></div>';
  const users = usersData.users || [];
  const accountRows = users.length ? users.map((account) => `
    <tr>
      <td class="num">${account.id}</td>
      <td class="mono">${esc(account.username)}</td>
      <td>${esc(account.display_name || '—')}</td>
      <td>${account.role === 'admin' ? '<span class="tag tag-accent">管理员</span>' : '<span class="tag">操作员</span>'}</td>
      <td>${account.is_active ? '<span class="tag tag-ok">启用</span>' : '<span class="tag tag-danger">已停用</span>'}</td>
      <td class="num">${account.last_login_at ? fmtTime(account.last_login_at) : '—'}</td>
      <td class="nowrap">
        <button class="btn btn-sm" data-user-toggle="${account.id}" ${account.id === state.user.id ? 'disabled' : ''}>${account.is_active ? '停用' : '启用'}</button>
        <button class="btn btn-sm" data-user-reset="${account.id}" data-username="${esc(account.username)}">重置口令</button>
        <button class="btn btn-sm" data-user-delete="${account.id}" data-username="${esc(account.username)}" ${account.id === state.user.id ? 'disabled' : ''}>删除</button>
      </td>
    </tr>`).join('') : '<tr class="empty-row"><td colspan="7">暂无账号</td></tr>';
  view.innerHTML = `
  <div class="page">
    <div class="section-title">
      <div><h1>运行控制台</h1><p>服务、Worker、账号权限与操作日志；仅管理员可查看。</p></div>
      <div class="actions"><span class="tag">${app.public_mode ? '公网请求' : '本地请求'}</span></div>
    </div>
    <div class="console-grid">
      <section class="panel">
        <div class="panel-head"><h2>${icon('cpu')}服务与 Worker</h2></div>
        <div class="panel-body">
          <dl class="kv">
            <dt>应用</dt><dd>${esc(app.name)}</dd>
            <dt>版本</dt><dd>${esc(app.version)}</dd>
            <dt>源站</dt><dd>${esc(app.host)}:${app.port}</dd>
            <dt>Cookie</dt><dd>${app.cookie_secure ? 'Secure' : '本地 HTTP（Secure 关闭）'}</dd>
            <dt>会话</dt><dd>${app.session_hours} 小时</dd>
            <dt>Worker</dt><dd>${esc(worker.state || 'unknown')} · ${esc(worker.detail || '')}</dd>
            <dt>Worker PID</dt><dd>${esc(worker.pid || '—')}</dd>
            <dt>心跳</dt><dd>${worker.updated_at ? fmtTime(worker.updated_at) : '—'}${worker.age_seconds != null ? ` · ${worker.age_seconds}s` : ''}</dd>
          </dl>
          <div style="height:12px"></div>
          <dl class="kv">
            <dt>数据目录</dt><dd>${esc(system.storage.data_root)}</dd>
            <dt>数据库</dt><dd>${esc(system.storage.db)}</dd>
            <dt>单图上限</dt><dd>${system.limits.max_upload_mb} MB</dd>
            <dt>批量上限</dt><dd>${system.limits.max_batch_zip_mb} MB / ${system.limits.max_batch_items} 条</dd>
            <dt>图库导入</dt><dd>单次 ${system.limits.max_gallery_images} 张 / ZIP ${system.limits.max_gallery_zip_mb} MB</dd>
            <dt>引擎超时</dt><dd>${system.limits.engine_timeout_seconds} 秒</dd>
          </dl>
          <div class="page-note" style="margin-top:12px">${icon('alert')}${esc(system.storage.note)}</div>
        </div>
      </section>
      <section class="panel">
        <div class="panel-head"><h2>${icon('shield')}账号安全</h2></div>
        <div class="panel-body">
          <form id="password-form" style="display:flex;flex-direction:column;gap:10px">
            <label class="field"><span>当前口令</span><input type="password" id="old-password" autocomplete="current-password"></label>
            <label class="field"><span>新口令（至少 10 位）</span><input type="password" id="new-password" autocomplete="new-password"></label>
            <button class="btn" type="submit" style="align-self:flex-start">更新口令</button>
          </form>
          <div style="height:14px"></div>
          <dl class="kv">
            <dt>引擎</dt><dd>${esc(system.engine.name)}</dd>
            <dt>参数</dt><dd>${esc(JSON.stringify(system.engine.params))}</dd>
            <dt>任务状态</dt><dd>${Object.entries(system.jobs || {}).map(([k, v]) => `${k}:${v}`).join(' · ') || '—'}</dd>
          </dl>
        </div>
      </section>
    </div>
    <section class="panel">
      <div class="panel-head">
        <h2>${icon('user')}账号管理</h2>
        <div class="actions"><button class="btn btn-sm btn-primary" id="create-account">${icon('user')}新建账号</button></div>
      </div>
      <table class="data account-table">
        <thead><tr><th>ID</th><th>账号</th><th>显示名</th><th>角色</th><th>状态</th><th>最近登录</th><th>操作</th></tr></thead>
        <tbody>${accountRows}</tbody>
      </table>
    </section>
    <section class="panel">
      <div class="panel-head"><h2>${icon('terminal')}操作日志</h2><span class="tag">最近 ${logs.events.length} 条</span></div>
      <div class="log-list">${events}</div>
    </section>
  </div>`;
  $('#password-form').addEventListener('submit', async (event) => {
    event.preventDefault();
    try {
      await api('/api/auth/change-password', { method: 'POST', body: {
        old_password: $('#old-password').value, new_password: $('#new-password').value,
      } });
      toast('口令已更新');
      $('#old-password').value = ''; $('#new-password').value = '';
    } catch (error) { toast(error.message, 'error'); }
  });
  $('#create-account').addEventListener('click', openCreateAccount);
  $$('[data-user-toggle]').forEach((button) => {
    button.addEventListener('click', async () => {
      try {
        await api(`/api/users/${button.dataset.userToggle}/toggle`, { method: 'PUT', body: {} });
        toast('账号状态已更新');
        renderConsole();
      } catch (error) { toast(error.message, 'error'); }
    });
  });
  $$('[data-user-reset]').forEach((button) => {
    button.addEventListener('click', () => openResetPassword(button.dataset.userReset, button.dataset.username));
  });
  $$('[data-user-delete]').forEach((button) => {
    button.addEventListener('click', async () => {
      if (!window.confirm(`删除账号 ${button.dataset.username}？历史记录与审计会保留，账号将无法登录。`)) return;
      try {
        await api(`/api/users/${button.dataset.userDelete}`, { method: 'DELETE' });
        toast('账号已删除（历史保留）');
        renderConsole();
      } catch (error) { toast(error.message, 'error'); }
    });
  });
}

function openCreateAccount() {
  openModal('新建账号', `
    <form id="create-account-form" style="max-width:460px">
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px">
        <label class="field"><span>账号</span><input id="new-username" required pattern="[A-Za-z0-9_.-]{3,32}" placeholder="operator01"></label>
        <label class="field"><span>显示名</span><input id="new-display" placeholder="航测操作员"></label>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:12px">
        <label class="field"><span>角色</span><select id="new-role"><option value="operator">操作员</option><option value="admin">管理员</option></select></label>
        <label class="field"><span>初始口令（≥10 位）</span><input id="new-password-account" type="password" minlength="10" required></label>
      </div>
      <p id="create-account-status" class="form-error"></p>
      <div style="display:flex;gap:8px;margin-top:14px">
        <button class="btn btn-primary" type="submit" id="create-account-submit">创建账号</button>
        <button class="btn" type="button" data-action="modal-close">取消</button>
      </div>
    </form>`);
  $('#create-account-form').addEventListener('submit', async (event) => {
    event.preventDefault();
    const button = $('#create-account-submit');
    button.disabled = true;
    button.innerHTML = '<span class="spinner"></span>创建中';
    try {
      await api('/api/users', { method: 'POST', body: {
        username: $('#new-username').value.trim(),
        display_name: $('#new-display').value.trim(),
        role: $('#new-role').value,
        password: $('#new-password-account').value,
      } });
      closeModal();
      toast('账号已创建');
      renderConsole();
    } catch (error) {
      $('#create-account-status').textContent = error.message;
      button.disabled = false;
      button.innerHTML = '创建账号';
    }
  });
}

function openResetPassword(userId, username) {
  openModal(`重置口令 · ${username}`, `
    <form id="reset-password-form" style="max-width:420px">
      <label class="field"><span>新口令（≥10 位）</span><input id="reset-password-input" type="password" minlength="10" required></label>
      <p id="reset-password-status" class="form-error"></p>
      <div style="display:flex;gap:8px;margin-top:14px">
        <button class="btn btn-primary" type="submit" id="reset-password-submit">保存新口令</button>
        <button class="btn" type="button" data-action="modal-close">取消</button>
      </div>
    </form>`);
  $('#reset-password-form').addEventListener('submit', async (event) => {
    event.preventDefault();
    try {
      await api(`/api/users/${userId}/reset-password`, { method: 'POST', body: {
        password: $('#reset-password-input').value,
      } });
      closeModal();
      toast('口令已重置');
    } catch (error) {
      $('#reset-password-status').textContent = error.message;
    }
  });
}

/* ---------------------------------------------------------------- boot */

function switchAuthMode(mode) {
  const register = mode === 'register';
  const loginForm = $('#login-form');
  const registerForm = $('#register-form');
  if (!loginForm || !registerForm) return;
  loginForm.hidden = register;
  registerForm.hidden = !register;
  $$('.auth-tab').forEach((tab) => {
    const active = tab.dataset.authMode === mode;
    tab.classList.toggle('active', active);
    tab.setAttribute('aria-selected', active ? 'true' : 'false');
  });
  const hint = $('#login-hint');
  if (hint) hint.textContent = register
    ? '自助注册 · 默认操作员权限 · 注册后自动登录'
    : '受控访问 · 操作留痕 · 请使用已分配账号登录';
  const errorBox = register ? $('#register-error') : $('#login-error');
  if (errorBox) errorBox.textContent = '';
  const input = register ? $('#register-username') : $('#login-username');
  if (input) input.focus();
}

async function handleRegister(event) {
  event.preventDefault();
  const button = $('#register-submit');
  const errorBox = $('#register-error');
  errorBox.textContent = '';
  const username = $('#register-username').value.trim();
  const displayName = $('#register-display-name').value.trim();
  const password = $('#register-password').value;
  const confirm = $('#register-confirm').value;
  if (!/^[A-Za-z0-9_.-]{3,32}$/.test(username)) {
    errorBox.textContent = '账号需为 3–32 位字母/数字/下划线/点/连字符';
    return;
  }
  if (password.length < 10) {
    errorBox.textContent = '口令至少 10 位';
    return;
  }
  if (password !== confirm) {
    errorBox.textContent = '两次输入的口令不一致';
    return;
  }
  button.disabled = true;
  button.innerHTML = '<span class="spinner"></span>正在注册';
  try {
    const data = await api('/api/auth/register', { method: 'POST', body: {
      username, display_name: displayName, password,
    } });
    state.user = data.user;
    state.csrf = data.csrf;
    state.publicMode = Boolean(data.public_mode);
    showApp();
    if (!location.hash) location.hash = '#/dashboard';
    await routeFromHash();
  } catch (error) {
    errorBox.textContent = error.message || '注册失败';
    button.disabled = false;
    button.innerHTML = '注册并登录';
  }
}

async function handleLogin(event) {
  event.preventDefault();
  const button = $('#login-submit');
  const errorBox = $('#login-error');
  errorBox.textContent = '';
  button.disabled = true;
  button.innerHTML = '<span class="spinner"></span>正在验证';
  try {
    const data = await api('/api/auth/login', { method: 'POST', body: {
      username: $('#login-username').value.trim(),
      password: $('#login-password').value,
    } });
    state.user = data.user;
    state.csrf = data.csrf;
    state.publicMode = Boolean(data.public_mode);
    showApp();
    if (!location.hash) location.hash = '#/dashboard';
    await routeFromHash();
  } catch (error) {
    errorBox.textContent = error.message || '登录失败';
    button.disabled = false;
    button.innerHTML = '进入工作站';
  }
}

async function logout() {
  try { await api('/api/auth/logout', { method: 'POST', body: {} }); } catch (error) { /* ignore */ }
  state.user = null;
  state.csrf = '';
  showLogin();
}

function bindGlobal() {
  $('#login-form').addEventListener('submit', handleLogin);
  $('#register-form').addEventListener('submit', handleRegister);
  $$('.auth-tab').forEach((tab) => {
    tab.addEventListener('click', () => switchAuthMode(tab.dataset.authMode));
  });
  $('#mainnav').addEventListener('click', (event) => {
    const button = event.target.closest('button[data-route]');
    if (button) location.hash = `#/${button.dataset.route}`;
  });
  document.addEventListener('click', (event) => {
    const routeButton = event.target.closest('[data-route]');
    if (routeButton && !event.target.closest('#mainnav')) {
      location.hash = `#/${routeButton.dataset.route}`;
      return;
    }
    const actionElement = event.target.closest('[data-action]');
    if (actionElement) {
      const action = actionElement.dataset.action;
      if (action === 'logout') logout();
      else if (action === 'modal-close') closeModal();
      else if (action === 'open-record') openRecordModal(actionElement.dataset.id);
      else if (action === 'open-job') openJobModal(actionElement.dataset.id);
      return;
    }
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !$('#modal').hidden) { closeModal(); return; }
    if ($('#modal').hidden || event.target.closest('input, textarea, select')) return;
    if (!state.reviewId) return;
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      const ids = state.recordIds || [];
      if (!ids.length || state.reviewIndex < 0) return;
      const next = state.reviewIndex + (event.key === 'ArrowRight' ? 1 : -1);
      if (next < 0 || next >= ids.length) return;
      event.preventDefault();
      openRecordModal(ids[next]);
      return;
    }
    const statusKey = { '1': 'confirmed', '2': 'doubt', '3': 'pending' }[event.key];
    if (statusKey) {
      event.preventDefault();
      state.reviewDraftStatus = statusKey;
      saveReview(state.reviewId, statusKey);
      return;
    }
    if (event.key === 'Enter') {
      event.preventDefault();
      saveReview(state.reviewId, state.reviewDraftStatus || 'pending');
    }
  });
  window.addEventListener('hashchange', routeFromHash);
}

async function boot() {
  bindGlobal();
  startClock();
  try {
    const data = await api('/api/auth/me');
    state.user = data.user;
    state.csrf = data.csrf;
    state.publicMode = Boolean(data.public_mode);
    showApp();
    if (!location.hash) location.hash = '#/dashboard';
    await routeFromHash();
  } catch (error) {
    showLogin();
  }
}

boot();
