import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';

const $ = (id) => document.getElementById(id);

const ui = {
  railBtns: Array.from(document.querySelectorAll('.rail-btn')),
  panels: {
    stage: $('panel-stage'),
    scenes: $('panel-scenes'),
    skills: $('panel-skills'),
    safety: $('panel-safety'),
    audit: $('panel-audit'),
    settings: $('panel-settings'),
  },
  railBtnScenes: $('rail-btn-scenes'),
  railBtnAdmin: $('rail-btn-admin'),
  rightDrawer: document.querySelector('.right-drawer'),
  adminView: $('admin-view'),
  adminOnlinePill: $('admin-online-pill'),
  adminStorePill: $('admin-store-pill'),
  adminSecBtns: Array.from(document.querySelectorAll('[data-admin-sec]')),
  adminDayBtns: Array.from(document.querySelectorAll('[data-admin-days]')),
  adminKindBtns: Array.from(document.querySelectorAll('[data-admin-kind]')),
  adminExcludeSelf: $('admin-exclude-self'),
  adminExcludeLabel: $('admin-exclude-label'),
  btnAdminRefresh: $('btn-admin-refresh'),
  adminStatusNote: $('admin-status-note'),
  adminError: $('admin-error'),
  adminSecUsage: $('admin-sec-usage'),
  adminSecActivity: $('admin-sec-activity'),
  adminKpis: $('admin-kpis'),
  adminUserFilter: $('admin-user-filter'),
  adminUserCount: $('admin-user-count'),
  adminUsersBody: $('admin-users-body'),
  adminUsersEmpty: $('admin-users-empty'),
  adminDailyCard: $('admin-daily-card'),
  adminDailyBody: $('admin-daily-body'),
  adminEventFilter: $('admin-event-filter'),
  btnAdminClearFilter: $('btn-admin-clear-filter'),
  adminEventCount: $('admin-event-count'),
  adminTopCard: $('admin-top-card'),
  adminTopBody: $('admin-top-body'),
  adminEventsBody: $('admin-events-body'),
  adminEventsEmpty: $('admin-events-empty'),
  drawerTitle: $('drawer-title'),
  drawerSubtitle: $('drawer-subtitle'),
  btnBackendLocal: $('btn-backend-local'),
  btnBackendGemini: $('btn-backend-gemini'),
  btnBackendVla: $('btn-backend-vla'),
  pipelineCard: $('pipeline-card'),
  pipelineLevel: $('pipeline-level'),
  pipelineCaption: $('pipeline-caption'),
  pipelineNote: $('pipeline-note'),
  pipelineTrack: $('pipeline-track'),
  btnPipelineToggle: $('btn-pipeline-toggle'),
  headcamCard: $('headcam-card'),
  headcamMeta: $('headcam-meta'),
  headcamImg: $('headcam-img'),
  headcamOverlay: $('headcam-overlay'),
  headcamFoot: $('headcam-foot'),
  stageSceneSec: $('stage-scene-sec'),
  stageSceneMeta: $('stage-scene-meta'),
  stageSceneSelect: $('stage-scene-select'),
  stagePromptChips: $('stage-prompt-chips'),
  scenesPanelNote: $('scenes-panel-note'),
  scenesDetailList: $('scenes-detail-list'),
  recPill: $('rec-pill'),
  recLabel: $('rec-label'),
  sessionTimer: $('session-timer'),
  statusPill: $('status-pill'),
  btnReset: $('btn-reset'),
  btnEstop: $('btn-estop'),
  stageViewport: $('stage-viewport'),
  stageCanvas: $('stage-canvas'),
  stageMjpeg: null,
  camBtns: Array.from(document.querySelectorAll('.cam-btn')),
  stageAlert: $('stage-alert'),
  stageAlertText: $('stage-alert-text'),
  btnAlertDismiss: $('btn-alert-dismiss'),
  estopResetRow: $('estop-reset-row'),
  estopOperator: $('estop-operator'),
  btnClearEstop: $('btn-clear-estop'),
  stageDistTag: $('stage-dist-tag'),
  btnPtt: $('btn-ptt'),
  pttLabel: $('ptt-label'),
  btnWake: $('btn-wake'),
  cmdForm: $('cmd-form'),
  cmdInput: $('cmd-input'),
  quickBtns: Array.from(document.querySelectorAll('.btn-quick')),
  lastCaption: $('last-caption'),
  tofGrid: $('tof-grid'),
  tofBadge: $('tof-badge'),
  tofZoneLabel: $('tof-zone-label'),
  btnObstacleToggle: $('btn-obstacle-toggle'),
  obstacleSlider: $('obstacle-slider'),
  obstacleVal: $('obstacle-val'),
  mVx: $('m-vx'),
  mWz: $('m-wz'),
  mTilt: $('m-tilt'),
  mMg: $('m-mg'),
  skillsChips: $('skills-chips'),
  previewWarningTag: $('preview-warning-tag'),
  skillsDetailList: $('skills-detail-list'),
  auditCompact: $('audit-list-compact'),
  auditFull: $('audit-list-full'),
  btnLedFault: $('btn-led-fault'),
  safetyBoundsTable: $('safety-bounds-table'),
  backendDisclosure: $('backend-disclosure'),
  btnTtsToggle: $('btn-tts-toggle'),
  btnSnapToggle: $('btn-snap-toggle'),
  btnRenderWebgl: $('btn-render-webgl'),
  btnRenderMjpeg: $('btn-render-mjpeg'),
  rendererNote: $('renderer-note'),
  btnCloseSession: $('btn-close-session'),
};

const appState = {
  ws: null,
  reconnectTimer: null,
  heartbeatTimer: null,
  mjpegRetryTimer: null,
  config: null,
  sceneMeta: null,
  lastState: null,
  audit: [],
  activeTab: 'stage',
  cameraMode: 'follow',
  rendererMode: 'webgl',
  ttsEnabled: false,
  snapEnabled: false,
  wakeEnabled: false,
  wakeRestartTimer: null,
  pttActive: false,
  pttPending: false,
  pttGen: 0,
  pttMode: null,
  obstacleDragging: false,
  tofCells: [],
  speechRec: null,
  wakeRec: null,
  audioCtx: null,
  audioStream: null,
  audioNode: null,
  audioGain: null,
  audioTimer: null,
  audioChunks: [],
  audioSampleRate: 16000,
  stageRafStarted: false,
  alertKind: null,
  scenarios: [],
  activeScenario: null,
  sceneProps: [],
  lastHeadCamSeq: 0,
  lastHeadCamKey: '',
  lastBackendRendered: null,
  lastScenePropsSeq: 0,
  lastPipeline: null,
  pipelineCollapsed: false,
  pendingPromptAfterScenario: null,
  me: { email: null, is_admin: false },
  admin: {
    section: 'usage',
    days: 30,
    excludeSelf: false,
    kind: 'all',
    userFilter: '',
    eventFilter: '',
    data: null,
    loading: false,
  },
};

function clearPendingPrompt() {
  appState.pendingPromptAfterScenario = null;
}

function isGeminiBackend(backendId) {
  return backendId === 'gemini_genai' || backendId === 'gemini_vla';
}

function syncSliderFill(val) {
  const min = parseFloat(ui.obstacleSlider.min) || 0.25;
  const max = parseFloat(ui.obstacleSlider.max) || 1.5;
  const pct = Math.max(0, Math.min(100, ((val - min) / (max - min)) * 100));
  ui.obstacleSlider.style.setProperty('--slider-pct', `${pct.toFixed(1)}%`);
}

// ---- Utility helpers ----

function fmtTime(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const mm = String(Math.floor(s / 60)).padStart(2, '0');
  const ss = String(s % 60).padStart(2, '0');
  return `${mm}:${ss}`;
}

function sendWs(payload) {
  if (appState.ws && appState.ws.readyState === WebSocket.OPEN) {
    appState.ws.send(JSON.stringify(payload));
    return true;
  }
  return false;
}

function fmtClockTs(ts) {
  if (typeof ts !== 'number' || !Number.isFinite(ts)) return '';
  const d = new Date(ts * 1000);
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  const ss = String(d.getSeconds()).padStart(2, '0');
  return `${hh}:${mm}:${ss}`;
}

function showAlert(text, { estop = false, kind = 'info' } = {}) {
  appState.alertKind = estop ? 'estop' : kind;
  ui.stageAlertText.textContent = text;
  ui.stageAlert.classList.remove('is-hidden');
  ui.estopResetRow.classList.toggle('is-hidden', !estop);
  if (ui.btnAlertDismiss) ui.btnAlertDismiss.classList.toggle('is-hidden', estop);
}

function hideAlert(onlyKind = null) {
  if (onlyKind && appState.alertKind !== onlyKind) return;
  appState.alertKind = null;
  ui.stageAlert.classList.add('is-hidden');
  ui.estopResetRow.classList.add('is-hidden');
}

function speakText(text) {
  if (!appState.ttsEnabled || !text || typeof window.speechSynthesis === 'undefined') {
    return;
  }
  try {
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.rate = 1.05;
    window.speechSynthesis.speak(u);
  } catch {
    // Browser speech synthesis may be unavailable in headless mode.
  }
}

function captureSnapshotB64() {
  if (!appState.snapEnabled) return null;
  try {
    let dataUrl = '';
    if (appState.rendererMode === 'webgl') {
      dataUrl = ui.stageCanvas.toDataURL('image/jpeg', 0.72);
    } else if (ui.stageMjpeg && ui.stageMjpeg.naturalWidth > 0 && ui.stageMjpeg.naturalHeight > 0) {
      const c = document.createElement('canvas');
      c.width = ui.stageMjpeg.naturalWidth;
      c.height = ui.stageMjpeg.naturalHeight;
      const ctx = c.getContext('2d');
      ctx.drawImage(ui.stageMjpeg, 0, 0);
      dataUrl = c.toDataURL('image/jpeg', 0.72);
    }
    const idx = dataUrl.indexOf(',');
    return idx >= 0 ? dataUrl.slice(idx + 1) : null;
  } catch {
    return null;
  }
}

// ---- 8x8 ToF crisp matrix ----

function initTofGrid() {
  ui.tofGrid.replaceChildren();
  appState.tofCells = [];
  for (let i = 0; i < 64; i += 1) {
    const cell = document.createElement('div');
    cell.className = 'tof-cell';
    ui.tofGrid.appendChild(cell);
    appState.tofCells.push(cell);
  }
}

function updateTofGrid(tof, minMm, band) {
  if (!tof || !Array.isArray(tof.distance_mm) || tof.distance_mm.length < 64) {
    ui.tofBadge.textContent = 'Clear';
    ui.tofZoneLabel.textContent = 'Clear';
    ui.tofZoneLabel.className = 'sec-meta';
    return;
  }
  const dist = tof.distance_mm;
  const stat = tof.status || [];
  let nearFieldMm = null;
  let minValidHit = Infinity;
  for (let i = 0; i < 64; i += 1) {
    const d = dist[i];
    if (stat[i] === 5 && d >= 1 && d <= 1800) {
      if (d < minValidHit) minValidHit = d;
    }
  }
  for (let i = 0; i < 64; i += 1) {
    const cell = appState.tofCells[i];
    const row = Math.floor(i / 8);
    const col = i % 8;
    const d = dist[i];
    if (stat[i] === 5 && d >= 1 && d <= 1800) {
      if (d < 50 && row >= 1 && row < 6 && col >= 1 && col < 7) {
        nearFieldMm = nearFieldMm == null ? d : Math.min(nearFieldMm, d);
      }
      // Combine absolute proximity with relative peak contrast so near-field hits keep
      // a sharp hot-cluster gradient against the dark slate grid instead of washing out.
      const absLin = Math.max(0, Math.min(1, 1 - (d - 60) / 860));
      const relPeak = Math.max(0, Math.min(1, 1 - (d - minValidHit) / 240));
      const prox = absLin * (0.28 + 0.72 * relPeak * relPeak);
      if (d <= 220) {
        const alpha = (0.14 + prox * 0.74).toFixed(2);
        cell.style.backgroundColor = `rgba(248, 250, 252, ${alpha})`;
      } else if (d < 450) {
        const alpha = (0.12 + prox * 0.66).toFixed(2);
        cell.style.backgroundColor = `rgba(226, 234, 244, ${alpha})`;
      } else {
        const alpha = (0.04 + prox * 0.34).toFixed(2);
        cell.style.backgroundColor = `rgba(166, 188, 212, ${alpha})`;
      }
    } else {
      cell.style.backgroundColor = 'transparent';
    }
  }
  const dispMm = nearFieldMm != null && (minMm == null || nearFieldMm < minMm) ? nearFieldMm : minMm;
  const effBand = nearFieldMm != null ? 'stop' : (band || 'clear');
  ui.tofBadge.textContent = dispMm != null ? `${dispMm} mm` : 'Clear';
  ui.tofZoneLabel.className = 'sec-meta';
  if (effBand === 'stop') {
    ui.tofZoneLabel.textContent = 'STOP';
    ui.tofZoneLabel.classList.add('is-stop');
  } else if (effBand === 'slow') {
    ui.tofZoneLabel.textContent = 'SLOW';
    ui.tofZoneLabel.classList.add('is-slow');
  } else {
    ui.tofZoneLabel.textContent = 'Clear';
  }
}

// ---- Audit & skills rendering (zero innerHTML) ----

function renderAudit() {
  ui.auditCompact.replaceChildren();
  const recent = appState.audit.slice(-3).reverse();
  for (const item of recent) {
    const li = document.createElement('li');
    li.className = `lvl-${item.level || 'info'}`;
    li.textContent = item.message;
    ui.auditCompact.appendChild(li);
  }

  ui.auditFull.replaceChildren();
  for (let i = appState.audit.length - 1; i >= 0; i -= 1) {
    const item = appState.audit[i];
    const li = document.createElement('li');
    li.className = `lvl-${item.level || 'info'}`;
    const tsStr = fmtClockTs(item.ts);
    if (tsStr) {
      const span = document.createElement('span');
      span.className = 'audit-ts';
      span.textContent = tsStr;
      li.appendChild(span);
    }
    li.appendChild(document.createTextNode(item.message));
    ui.auditFull.appendChild(li);
  }
}

function renderSkills(skills, activePolicy) {
  ui.skillsChips.replaceChildren();
  ui.skillsDetailList.replaceChildren();
  const hasPreview = skills.some((s) => s.preview_only);
  ui.previewWarningTag.classList.toggle('is-hidden', !hasPreview);

  for (const sk of skills) {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'skill-chip';
    if (sk.name === activePolicy) chip.classList.add('is-active');
    if (sk.preview_only) {
      chip.classList.add('is-preview');
      chip.title = `${sk.badge || 'UNAPPROVED · SIM ONLY'} — ${sk.description || sk.name}`;
      chip.textContent = `${sk.name} (SIM)`;
    } else {
      chip.title = sk.description || sk.name;
      chip.textContent = sk.name;
    }
    chip.addEventListener('click', () => {
      if (sk.name === 'walk') {
        sendWs({ op: 'stop' });
      } else {
        sendWs({ op: 'quick_skill', name: sk.name });
      }
    });
    ui.skillsChips.appendChild(chip);

    // Detail card for the Skills rail view
    const card = document.createElement('div');
    card.className = 'skill-card';
    const head = document.createElement('div');
    head.className = 'skill-card-head';
    const nameEl = document.createElement('span');
    nameEl.className = 'skill-card-name';
    nameEl.textContent = sk.name;
    head.appendChild(nameEl);
    if (sk.preview_only) {
      const badge = document.createElement('span');
      badge.className = 'sim-only-tag';
      badge.textContent = sk.badge || 'UNAPPROVED · SIM ONLY';
      head.appendChild(badge);
    }
    card.appendChild(head);
    const desc = document.createElement('div');
    desc.className = 'skill-card-desc';
    desc.textContent = sk.description || `${sk.kind} skill (${sk.entry_pose})`;
    card.appendChild(desc);
    const runBtn = document.createElement('button');
    runBtn.type = 'button';
    runBtn.className = 'btn-outline btn-sm';
    runBtn.textContent = sk.name === 'walk' ? 'Return to Walk' : `Run ${sk.name}`;
    runBtn.addEventListener('click', () => {
      if (sk.name === 'walk') sendWs({ op: 'stop' });
      else sendWs({ op: 'quick_skill', name: sk.name });
    });
    card.appendChild(runBtn);
    ui.skillsDetailList.appendChild(card);
  }
}

function renderSafetyBounds(cfg) {
  ui.safetyBoundsTable.replaceChildren();
  const lim = cfg.limits || {};
  const rows = [
    ['Velocity vx', `${lim.min_vx} to +${lim.max_vx} m/s`],
    ['Yaw rate ωz', `±${lim.max_wz} rad/s`],
    ['Watchdog', `${lim.watchdog_timeout_s} s dead-man`],
    ['ToF STOP / SLOW', `${lim.tof_stop_mm} / ${lim.tof_slow_mm} mm`],
    ['Session cap', `${lim.idle_timeout_s} s idle · ${lim.max_session_s} s max`],
    ['Velocity lease', `${lim.lease_default_s} s default · ${lim.lease_max_s} s max`],
  ];
  for (const [k, v] of rows) {
    const row = document.createElement('div');
    row.className = 'motion-row';
    const dt = document.createElement('dt');
    dt.textContent = k;
    const dd = document.createElement('dd');
    dd.textContent = v;
    row.append(dt, dd);
    ui.safetyBoundsTable.appendChild(row);
  }
}

function renderPipeline(snap) {
  if (!snap || !ui.pipelineTrack) return;
  appState.lastPipeline = snap;
  const wasHidden = ui.pipelineCard.classList.contains('is-hidden');
  ui.pipelineCard.classList.remove('is-hidden');
  const isVla = snap.backend === 'gemini_vla';
  ui.pipelineCard.classList.toggle('is-vla', isVla);
  if (wasHidden && stage3d) {
    requestAnimationFrame(() => stage3d.resize());
  }
  ui.pipelineLevel.textContent = `L${snap.level || 1} · ${snap.title || 'Local'}`;
  ui.pipelineCaption.textContent = snap.caption || '';
  if (snap.note) {
    ui.pipelineNote.textContent = snap.note;
  } else if (snap.input) {
    ui.pipelineNote.textContent = `"${snap.input}"`;
  } else {
    ui.pipelineNote.textContent = 'Idle';
  }

  ui.pipelineTrack.replaceChildren();
  const stages = Array.isArray(snap.stages) ? snap.stages : [];
  stages.forEach((st, idx) => {
    const li = document.createElement('li');
    li.className = `pipe-step st-${st.status || 'idle'}`;
    if (st.gate) li.classList.add('is-gate');

    const rail = document.createElement('div');
    rail.className = 'pipe-rail';
    const node = document.createElement('span');
    node.className = 'pipe-node';
    node.textContent = st.status === 'skipped' ? '–' : String(idx + 1);
    const line = document.createElement('span');
    line.className = 'pipe-line';
    line.setAttribute('aria-hidden', 'true');
    rail.append(node, line);

    const lbl = document.createElement('div');
    lbl.className = 'pipe-label';
    lbl.textContent = st.label || st.id;
    if (st.gate) {
      const tag = document.createElement('span');
      tag.className = 'pipe-gate-tag';
      tag.textContent = 'GATE';
      lbl.appendChild(tag);
    }

    const det = document.createElement('div');
    det.className = 'pipe-detail';
    const msStr = typeof st.elapsed_ms === 'number' && Number.isFinite(st.elapsed_ms)
      ? `${Math.round(st.elapsed_ms)} ms`
      : '';
    if (st.detail && msStr && !st.detail.includes('ms')) {
      det.textContent = `${msStr} · ${st.detail}`;
    } else {
      det.textContent = st.detail || msStr || (st.status === 'idle' ? 'ready' : st.status);
    }
    det.title = det.textContent;

    li.append(rail, lbl, det);
    ui.pipelineTrack.appendChild(li);
  });
}

function drawHeadCamOverlay(overlay) {
  if (!ui.headcamOverlay) return;
  const ctx = ui.headcamOverlay.getContext('2d');
  const w = ui.headcamOverlay.width;
  const h = ui.headcamOverlay.height;
  ctx.clearRect(0, 0, w, h);
  if (!overlay) return;

  if (Array.isArray(overlay.bbox_1000) && overlay.bbox_1000.length === 4) {
    const [x1, y1, x2, y2] = overlay.bbox_1000;
    const rx = (x1 / 1000) * w;
    const ry = (y1 / 1000) * h;
    const rw = Math.max(2, ((x2 - x1) / 1000) * w);
    const rh = Math.max(2, ((y2 - y1) / 1000) * h);
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 3.5;
    ctx.strokeRect(rx, ry, rw, rh);
    ctx.strokeStyle = '#e85d1a';
    ctx.lineWidth = 1.8;
    ctx.strokeRect(rx, ry, rw, rh);
  }
  if (typeof overlay.u_norm === 'number' && typeof overlay.v_bot_norm === 'number') {
    const cx = overlay.u_norm * w;
    const cy = overlay.v_bot_norm * h;
    ctx.beginPath();
    ctx.arc(cx, cy, 4.2, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff';
    ctx.fill();
    ctx.beginPath();
    ctx.arc(cx, cy, 2.5, 0, Math.PI * 2);
    ctx.fillStyle = '#e85d1a';
    ctx.fill();
  }
}

function updateHeadCam(overlay, backendId) {
  if (!ui.headcamCard) return;
  const show = backendId === 'gemini_vla' && Boolean(appState.config?.vla_configured);
  ui.headcamCard.classList.toggle('is-hidden', !show);
  if (!show) return;

  const ovKey = overlay ? JSON.stringify(overlay) : 'idle';
  if (ovKey === appState.lastHeadCamKey && ui.headcamImg.getAttribute('src')) return;
  appState.lastHeadCamKey = ovKey;

  const st = overlay?.status || 'idle';
  const active = st === 'starting' || st === 'tracking' || st === 'searching';
  ui.headcamCard.classList.toggle('is-active', active);

  const seq = typeof overlay?.head_cam_seq === 'number' ? overlay.head_cam_seq : 0;
  if (seq > 0 && seq !== appState.lastHeadCamSeq) {
    appState.lastHeadCamSeq = seq;
    ui.headcamImg.src = `/api/head_cam.jpg?seq=${seq}`;
  } else if (seq === 0 && !ui.headcamImg.getAttribute('src')) {
    ui.headcamImg.src = '/api/head_cam.jpg?seq=init';
  }

  if (typeof overlay?.latency_ms === 'number') {
    ui.headcamMeta.textContent = `${Math.round(overlay.latency_ms)} ms · c${overlay.cycle || 0}`;
  } else {
    ui.headcamMeta.textContent = st;
  }

  if (overlay?.target) {
    const parts = [overlay.target];
    if (typeof overlay.dist_m === 'number') {
      const bDeg = typeof overlay.bearing_deg === 'number'
        ? ` (${overlay.bearing_deg >= 0 ? '+' : ''}${overlay.bearing_deg.toFixed(0)}°)`
        : '';
      parts.push(`${overlay.dist_m.toFixed(2)} m${bDeg}`);
    } else if (st === 'arrived') {
      parts.push('arrived');
    } else if (st === 'searching') {
      parts.push('searching');
    }
    ui.headcamFoot.textContent = parts.join(' · ');
  } else {
    ui.headcamFoot.textContent = 'Ready for visual target';
  }
  drawHeadCamOverlay(overlay);
}

function runScenarioPrompt(scenarioId, promptText) {
  const curBackend = appState.lastState?.backend || appState.config?.active_backend || 'local_intent';
  if (scenarioId !== appState.activeScenario) {
    appState.pendingPromptAfterScenario = { scenarioId, text: promptText };
    if (!sendWs({ op: 'set_scenario', scenario_id: scenarioId, reset_robot: true })) {
      clearPendingPrompt();
    }
    return;
  }
  if (curBackend !== 'gemini_vla' && appState.config?.vla_configured && scenarioId !== 'open_stage') {
    appState.pendingPromptAfterScenario = { scenarioId, text: promptText };
    if (!sendWs({ op: 'set_backend', backend: 'gemini_vla' })) {
      clearPendingPrompt();
    }
    return;
  }
  clearPendingPrompt();
  submitUtterance(promptText, 'text');
}

function makePromptPill(scenarioId, pr) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'prompt-pill';
  btn.title = pr.text;
  btn.textContent = pr.label;
  btn.addEventListener('click', () => runScenarioPrompt(scenarioId, pr.text));
  return btn;
}

function makePromptChip(scenarioId, pr) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'prompt-chip';
  btn.title = pr.text;
  const lbl = document.createElement('span');
  lbl.textContent = pr.label;
  const tag = document.createElement('span');
  tag.className = 'prompt-chip-tag';
  tag.textContent = pr.uses_vla ? 'VLA' : 'Direct';
  btn.append(lbl, tag);
  btn.addEventListener('click', () => runScenarioPrompt(scenarioId, pr.text));
  return btn;
}

function renderScenarios() {
  const scenarios = appState.scenarios || [];
  const activeId = appState.activeScenario;
  const vlaReady = Boolean(appState.config?.vla_configured);
  if (ui.railBtnScenes) {
    ui.railBtnScenes.classList.toggle('is-hidden', !vlaReady);
  }
  if (!ui.scenesDetailList || !ui.stageSceneSelect || !ui.stagePromptChips) return;

  ui.stageSceneSelect.replaceChildren();
  ui.stagePromptChips.replaceChildren();
  ui.scenesDetailList.replaceChildren();

  if (!vlaReady || scenarios.length === 0) {
    ui.stageSceneSec.classList.add('is-hidden');
    return;
  }

  for (const sc of scenarios) {
    const opt = document.createElement('option');
    opt.value = sc.id;
    opt.textContent = sc.title;
    opt.selected = sc.id === activeId;
    ui.stageSceneSelect.appendChild(opt);

    if (sc.id === activeId) {
      if (ui.stageSceneMeta) {
        ui.stageSceneMeta.textContent = sc.props.length > 0 ? `${sc.props.length} props` : 'open';
      }
      for (const pr of sc.prompts || []) {
        ui.stagePromptChips.appendChild(makePromptPill(sc.id, pr));
      }
    }

    const card = document.createElement('div');
    card.className = 'scene-card';
    if (sc.id === activeId) card.classList.add('is-active');

    const head = document.createElement('div');
    head.className = 'scene-card-head';
    const title = document.createElement('span');
    title.className = 'scene-card-title';
    title.textContent = sc.title;
    const swatches = document.createElement('span');
    swatches.className = 'scene-swatches';
    for (const p of sc.props || []) {
      const sw = document.createElement('span');
      sw.className = `scene-swatch is-${p.shape}`;
      const r = Math.round((p.rgba[0] ?? 0.5) * 255);
      const g = Math.round((p.rgba[1] ?? 0.5) * 255);
      const b = Math.round((p.rgba[2] ?? 0.5) * 255);
      sw.style.backgroundColor = `rgb(${r}, ${g}, ${b})`;
      sw.title = `${p.color_name} ${p.shape}`;
      swatches.appendChild(sw);
    }
    head.append(title, swatches);

    const sub = document.createElement('div');
    sub.className = 'scene-card-sub';
    sub.textContent = sc.subtitle;

    const loadBtn = document.createElement('button');
    loadBtn.type = 'button';
    loadBtn.className = 'btn-outline btn-sm';
    loadBtn.textContent = sc.id === activeId ? 'Reset scene' : `Load ${sc.title}`;
    loadBtn.addEventListener('click', () => {
      clearPendingPrompt();
      sendWs({ op: 'set_scenario', scenario_id: sc.id, reset_robot: true });
    });

    const chips = document.createElement('div');
    chips.className = 'prompt-chips';
    for (const pr of sc.prompts || []) {
      chips.appendChild(makePromptChip(sc.id, pr));
    }

    card.append(head, sub, loadBtn, chips);
    ui.scenesDetailList.appendChild(card);
  }
}

function updateBackendUI(backendId) {
  const vlaReady = Boolean(appState.config?.vla_configured);
  const renderKey = `${backendId}|${vlaReady}`;
  if (renderKey !== appState.lastBackendRendered) {
    const prevBackend = appState.lastBackendRendered ? appState.lastBackendRendered.split('|')[0] : null;
    appState.lastBackendRendered = renderKey;
    const btns = [
      [ui.btnBackendLocal, 'local_intent'],
      [ui.btnBackendGemini, 'gemini_genai'],
      [ui.btnBackendVla, 'gemini_vla'],
    ];
    for (const [btn, id] of btns) {
      if (!btn) continue;
      const active = backendId === id;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }
    if (ui.btnBackendVla) {
      ui.btnBackendVla.title = vlaReady
        ? `Gemini + TPU v6e VLA (${appState.config?.vla_model || 'remote endpoint'})`
        : 'Start server with --vla-url and Gemini credentials to enable';
    }
    if (ui.stageSceneSec) {
      ui.stageSceneSec.classList.toggle('is-hidden', !(backendId === 'gemini_vla' && vlaReady));
    }
    if (ui.cmdInput) {
      if (backendId === 'gemini_vla') {
        ui.cmdInput.placeholder = 'Say or type... (e.g. "Walk to the orange ball and take a deep bow")';
      } else if (backendId === 'gemini_genai') {
        ui.cmdInput.placeholder = 'Say or type... (e.g. "Walk forward, turn left, then bow")';
      } else {
        ui.cmdInput.placeholder = 'Say or type a command... (e.g. "walk forward")';
      }
    }
    const backends = appState.config?.backends || [];
    const info = backends.find((b) => b.id === backendId);
    ui.backendDisclosure.textContent = info
      ? `${info.label}: ${info.detail}`
      : `Active backend: ${backendId}`;
    if (prevBackend && prevBackend !== backendId && stage3d && stage3d.ready && appState.cameraMode === 'follow') {
      stage3d.applyCameraPreset('follow', true);
    }
  }
  updateHeadCam(appState.lastState?.vla_overlay, backendId);
}

// ---- Three.js WebGL2 Daylight Model Studio Scene ----

class MicroduckStage3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.ready = false;
    this.bodies = [];
    this.mjRoot = new THREE.Group();
    this.mjRoot.rotation.x = -Math.PI / 2; // Exact MuJoCo Z-up -> Three.js Y-up
    this.robotTrackGroup = new THREE.Group(); // Tracks trunk XY & yaw on floor (z=0)
    this.obstacleMesh = null;
    this.obstacleHalf = [0.055, 0.065, 0.105];
    this.propsGroup = new THREE.Group();
    this.propsKey = '';
    this.dimLine = null;
    this.dimMidWorld = new THREE.Vector3();
    this.dimVisible = false;
    this.trunkPos = new THREE.Vector3(0, 0, 0.12);
    this.trunkYaw = 0;

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: true,
      preserveDrawingBuffer: true,
    });
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;

    this.scene = new THREE.Scene();

    this.camera = new THREE.PerspectiveCamera(37, 16 / 9, 0.02, 20);
    this.camera.position.set(0.72, 0.56, 0.92);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 0.25;
    this.controls.maxDistance = 3.2;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.target.set(0.14, 0.12, 0.0);
    this.controls.addEventListener('start', () => {
      if (appState.cameraMode !== 'orbit') setCameraMode('orbit', false);
    });

    // Studio daylight lighting
    const hemi = new THREE.HemisphereLight('#ffffff', '#cfd6de', 1.35);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight('#fffaf2', 1.75);
    key.position.set(1.2, 2.2, 1.4);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.camera.near = 0.2;
    key.shadow.camera.far = 6.0;
    const d = 1.6;
    key.shadow.camera.left = -d;
    key.shadow.camera.right = d;
    key.shadow.camera.top = d;
    key.shadow.camera.bottom = -d;
    key.shadow.bias = -0.0005;
    key.shadow.normalBias = 0.004;
    this.scene.add(key);

    const fill = new THREE.DirectionalLight('#dfe8f4', 0.55);
    fill.position.set(-1.3, 1.0, -0.9);
    this.scene.add(fill);

    // Transparent shadow-catching studio floor over luminous CSS cyclorama
    const floorGeo = new THREE.PlaneGeometry(14, 14);
    const floorMat = new THREE.ShadowMaterial({
      color: 0x1e2a38,
      opacity: 0.16,
    });
    const floor = new THREE.Mesh(floorGeo, floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = -0.0005;
    floor.receiveShadow = true;
    this.scene.add(floor);

    this.scene.add(this.mjRoot);
    this.mjRoot.add(this.robotTrackGroup);
    this._buildFloorRulersAndArcs();
    this._buildDimensionLine();
    this.resize();
  }

  _makeFloorLabel(text, colorHex, fontPx = 42) {
    const c = document.createElement('canvas');
    c.width = 256;
    c.height = 96;
    const ctx = c.getContext('2d');
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.font = `700 ${fontPx}px Cabin, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = colorHex;
    const lines = text.split('\n');
    const step = fontPx * 1.08;
    const y0 = c.height / 2 - ((lines.length - 1) * step) / 2;
    lines.forEach((line, idx) => ctx.fillText(line, c.width / 2, y0 + idx * step));
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    const mat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(0.16, 0.06), mat);
    mesh.position.z = 0.002;
    return mesh;
  }

  _buildFloorRulersAndArcs() {
    // Metric 10cm / 2cm floor axes in robot-local frame
    const tickPts = [];
    const extent = 0.72;
    tickPts.push(-extent, 0, 0.001, extent, 0, 0.001);
    tickPts.push(0, -extent, 0.001, 0, extent, 0.001);
    for (let cm = -70; cm <= 70; cm += 2) {
      const m = cm / 100;
      const len = cm % 10 === 0 ? 0.022 : 0.01;
      tickPts.push(m, -len, 0.001, m, len, 0.001);
      tickPts.push(-len, m, 0.001, len, m, 0.001);
    }
    const tickGeo = new THREE.BufferGeometry();
    tickGeo.setAttribute('position', new THREE.Float32BufferAttribute(tickPts, 3));
    const tickMat = new THREE.LineBasicMaterial({ color: '#9aa5b1', transparent: true, opacity: 0.7 });
    this.robotTrackGroup.add(new THREE.LineSegments(tickGeo, tickMat));

    // Forward 220 mm STOP (crimson) & 450 mm SLOW (orange) arcs
    const makeArc = (radius, colorHex, halfAngleRad, dashed = false) => {
      const segs = 48;
      const pts = [];
      for (let i = 0; i <= segs; i += 1) {
        const a = -halfAngleRad + (2 * halfAngleRad * i) / segs;
        pts.push(new THREE.Vector3(Math.cos(a) * radius, Math.sin(a) * radius, 0.002));
      }
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      const mat = dashed
        ? new THREE.LineDashedMaterial({ color: colorHex, dashSize: 0.018, gapSize: 0.012 })
        : new THREE.LineBasicMaterial({ color: colorHex });
      const line = new THREE.Line(geo, mat);
      if (dashed) line.computeLineDistances();
      return line;
    };

    // Inner solid forward cone + outer dashed flanking arc
    this.robotTrackGroup.add(makeArc(0.22, '#c92a2a', Math.PI * 0.24, false));
    this.robotTrackGroup.add(makeArc(0.22, '#c92a2a', Math.PI * 0.56, true));
    this.robotTrackGroup.add(makeArc(0.45, '#e85d1a', Math.PI * 0.28, false));
    this.robotTrackGroup.add(makeArc(0.45, '#e85d1a', Math.PI * 0.56, true));

    const stopLbl = this._makeFloorLabel('220 mm\nSTOP', '#c92a2a', 34);
    stopLbl.position.set(0.18, -0.21, 0.0025);
    this.robotTrackGroup.add(stopLbl);

    const slowLbl = this._makeFloorLabel('450 mm\nSLOW', '#c84b0e', 34);
    slowLbl.position.set(0.21, -0.31, 0.0025);
    this.robotTrackGroup.add(slowLbl);
  }

  _buildDimensionLine() {
    // 5 segments = 10 vertices: main shaft + 2 left arrowhead wings + 2 right arrowhead wings
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(30), 3));
    const mat = new THREE.LineBasicMaterial({ color: '#475569' });
    this.dimLine = new THREE.LineSegments(geo, mat);
    this.dimLine.visible = false;
    this.mjRoot.add(this.dimLine);
  }

  async loadScene(sceneMeta) {
    // Build 17 body groups
    this.bodies = [];
    for (let i = 0; i < sceneMeta.nbody; i += 1) {
      const grp = new THREE.Group();
      grp.name = sceneMeta.bodies[i]?.name || `body_${i}`;
      this.mjRoot.add(grp);
      this.bodies.push(grp);
    }

    // Fetch all unique meshes concurrently (binary MDM1 header + float32 verts + uint32 faces)
    const meshGeos = new Array(sceneMeta.nmesh).fill(null);
    await Promise.all(
      sceneMeta.meshes.map(async (m) => {
        const resp = await fetch(`/api/mesh/${m.id}.bin`);
        if (!resp.ok) throw new Error(`Mesh ${m.id} fetch failed (${resp.status})`);
        const buf = await resp.arrayBuffer();
        if (buf.byteLength < 16) throw new Error(`Mesh ${m.id} payload truncated`);
        const dv = new DataView(buf);
        if (
          dv.getUint8(0) !== 0x4d
          || dv.getUint8(1) !== 0x44
          || dv.getUint8(2) !== 0x4d
          || dv.getUint8(3) !== 0x31
        ) {
          throw new Error(`Mesh ${m.id} bad magic header`);
        }
        const nv = dv.getUint32(4, true);
        const nf = dv.getUint32(8, true);
        const expectedBytes = 16 + nv * 12 + nf * 12;
        if (buf.byteLength !== expectedBytes) {
          throw new Error(`Mesh ${m.id} byte length mismatch (${buf.byteLength} != ${expectedBytes})`);
        }
        const verts = new Float32Array(buf, 16, nv * 3);
        const faces = new Uint32Array(buf, 16 + nv * 12, nf * 3);
        const geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
        geo.setIndex(new THREE.BufferAttribute(faces, 1));
        geo.computeVertexNormals();
        meshGeos[m.id] = geo;
      }),
    );

    // Attach visual geoms to their parent MuJoCo bodies
    for (const g of sceneMeta.geoms) {
      const geo = meshGeos[g.mesh];
      if (!geo) continue;
      const color = new THREE.Color().setRGB(g.rgba[0], g.rgba[1], g.rgba[2], THREE.SRGBColorSpace);
      const mat = new THREE.MeshStandardMaterial({
        color,
        roughness: g.roughness ?? 0.55,
        metalness: g.metalness ?? 0.08,
        transparent: g.rgba[3] < 0.99,
        opacity: g.rgba[3],
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(g.pos[0], g.pos[1], g.pos[2]);
      // MuJoCo quaternion is (w, x, y, z); Three.js is (x, y, z, w)
      mesh.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      this.bodies[g.body]?.add(mesh);
    }

    // Movable terracotta obstacle block matching exact MuJoCo geom_size
    if (sceneMeta.obstacle_geom?.half_size) {
      this.obstacleHalf = sceneMeta.obstacle_geom.half_size;
    }
    const [hx, hy, hz] = this.obstacleHalf;
    const obsGeo = new THREE.BoxGeometry(hx * 2, hy * 2, hz * 2);
    const obsMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color('#db573b'),
      roughness: 0.48,
      metalness: 0.04,
    });
    this.obstacleMesh = new THREE.Mesh(obsGeo, obsMat);
    this.obstacleMesh.castShadow = true;
    this.obstacleMesh.receiveShadow = true;
    this.obstacleMesh.visible = false;
    this.mjRoot.add(this.obstacleMesh);
    this.mjRoot.add(this.propsGroup);
    this.ready = true;
    if (Array.isArray(appState.sceneProps) && appState.sceneProps.length > 0) {
      this.syncProps(appState.sceneProps);
    }
  }

  syncProps(props) {
    const list = Array.isArray(props) ? props : [];
    const key = JSON.stringify(list);
    if (key === this.propsKey) return;
    this.propsKey = key;
    while (this.propsGroup.children.length > 0) {
      const child = this.propsGroup.children[0];
      this.propsGroup.remove(child);
      if (child.geometry) child.geometry.dispose();
      if (child.material) child.material.dispose();
    }
    for (const p of list) {
      let geo = null;
      if (p.shape === 'sphere') {
        geo = new THREE.SphereGeometry(p.size[0], 24, 18);
      } else if (p.shape === 'box') {
        geo = new THREE.BoxGeometry(p.size[0] * 2, p.size[1] * 2, p.size[2] * 2);
      } else if (p.shape === 'cylinder') {
        geo = new THREE.CylinderGeometry(p.size[0], p.size[0], p.size[1] * 2, 24);
      } else {
        continue;
      }
      const color = new THREE.Color().setRGB(
        p.rgba[0],
        p.rgba[1],
        p.rgba[2],
        THREE.SRGBColorSpace,
      );
      const mat = new THREE.MeshStandardMaterial({
        color,
        roughness: 0.42,
        metalness: 0.04,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(p.pos[0], p.pos[1], p.pos[2]);
      if (p.shape === 'cylinder') {
        // Three.js CylinderGeometry is Y-up; mjRoot is Z-up.
        mesh.rotation.x = Math.PI / 2;
      }
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      this.propsGroup.add(mesh);
    }
  }

  applyState(st) {
    if (!this.ready || !Array.isArray(st.xpos) || !Array.isArray(st.xquat)) return;
    const n = Math.min(this.bodies.length, Math.floor(st.xpos.length / 3));
    for (let i = 0; i < n; i += 1) {
      const b = this.bodies[i];
      b.position.set(st.xpos[i * 3], st.xpos[i * 3 + 1], st.xpos[i * 3 + 2]);
      b.quaternion.set(
        st.xquat[i * 4 + 1],
        st.xquat[i * 4 + 2],
        st.xquat[i * 4 + 3],
        st.xquat[i * 4],
      );
    }
    // Track trunk_base (body 1) XY & yaw on floor with subtle deadband so idle micro-jitter never slides rulers
    if (n > 1) {
      const tx = st.xpos[3];
      const ty = st.xpos[4];
      const tz = st.xpos[5];
      this.trunkPos.set(tx, ty, tz);
      const q = new THREE.Quaternion(st.xquat[5], st.xquat[6], st.xquat[7], st.xquat[4]);
      const fwd = new THREE.Vector3(1, 0, 0).applyQuaternion(q);
      this.trunkYaw = Math.atan2(fwd.y, fwd.x);
      const curPos = this.robotTrackGroup.position;
      if (Math.hypot(tx - curPos.x, ty - curPos.y) > 0.003) {
        curPos.set(tx, ty, 0);
      }
      const dYaw = Math.atan2(
        Math.sin(this.trunkYaw - this.robotTrackGroup.rotation.z),
        Math.cos(this.trunkYaw - this.robotTrackGroup.rotation.z),
      );
      if (Math.abs(dYaw) > 0.015) {
        this.robotTrackGroup.rotation.z = this.trunkYaw;
      }
    }

    // Sync obstacle block and live clearance dimension line
    const obsX = st.obstacle_x_m;
    const obsY = typeof st.obstacle_y_m === 'number' ? st.obstacle_y_m : 0;
    if (this.obstacleMesh) {
      if (typeof obsX === 'number') {
        const [hx, , hz] = this.obstacleHalf;
        this.obstacleMesh.visible = true;
        this.obstacleMesh.position.set(obsX, obsY, hz);
        const tofX = Array.isArray(st.tof_origin) ? st.tof_origin[0] : this.trunkPos.x + 0.04;
        const tofY = Array.isArray(st.tof_origin) ? st.tof_origin[1] : this.trunkPos.y;
        const toObsX = obsX - tofX;
        const toObsY = obsY - tofY;
        const centerDist = Math.hypot(toObsX, toObsY);
        const faceDist = centerDist - hx;
        if (faceDist > 0.02 && centerDist > 1e-4) {
          const ux = toObsX / centerDist;
          const uy = toObsY / centerDist;
          const endX = obsX - ux * hx;
          const endY = obsY - uy * hx;
          const px = -uy;
          const py = ux;
          const aLen = Math.min(0.018, faceDist * 0.22);
          const aWid = aLen * 0.5;
          const posAttr = this.dimLine.geometry.getAttribute('position');
          // Shaft
          posAttr.setXYZ(0, tofX, tofY, 0.004);
          posAttr.setXYZ(1, endX, endY, 0.004);
          // Start arrowhead (pointing toward robot)
          posAttr.setXYZ(2, tofX, tofY, 0.004);
          posAttr.setXYZ(3, tofX + ux * aLen + px * aWid, tofY + uy * aLen + py * aWid, 0.004);
          posAttr.setXYZ(4, tofX, tofY, 0.004);
          posAttr.setXYZ(5, tofX + ux * aLen - px * aWid, tofY + uy * aLen - py * aWid, 0.004);
          // End arrowhead (pointing toward obstacle)
          posAttr.setXYZ(6, endX, endY, 0.004);
          posAttr.setXYZ(7, endX - ux * aLen + px * aWid, endY - uy * aLen + py * aWid, 0.004);
          posAttr.setXYZ(8, endX, endY, 0.004);
          posAttr.setXYZ(9, endX - ux * aLen - px * aWid, endY - uy * aLen - py * aWid, 0.004);
          posAttr.needsUpdate = true;
          this.dimLine.visible = true;
          this.dimVisible = true;
          // Convert midpoint from mjRoot (Z-up) to world (Y-up)
          this.dimMidWorld.set((tofX + endX) * 0.5, 0.005, -((tofY + endY) * 0.5));
          const mm = st.tof_min_mm != null ? st.tof_min_mm : Math.round(faceDist * 1000);
          ui.stageDistTag.textContent = `${mm} mm`;
        } else {
          this.dimLine.visible = false;
          this.dimVisible = false;
        }
      } else {
        this.obstacleMesh.visible = false;
        this.dimLine.visible = false;
        this.dimVisible = false;
      }
    }
  }

  applyCameraPreset(mode, snap = false) {
    // Convert trunkPos (MuJoCo X, Y, Z) -> Three.js (X, Z, -Y)
    const rx = this.trunkPos.x;
    const ry = Math.max(0.11, this.trunkPos.z);
    const rz = -this.trunkPos.y;
    const obsX = typeof appState.lastState?.obstacle_x_m === 'number' ? appState.lastState.obstacle_x_m : rx + 0.35;
    const midX = (rx + Math.min(obsX, rx + 0.62)) * 0.5;
    const desiredTarget = new THREE.Vector3(midX, 0.06, rz + 0.05);
    const desiredPos = new THREE.Vector3();

    if (mode === 'follow') {
      const hasProps = appState.lastState?.backend === 'gemini_vla' && appState.sceneProps.length > 0;
      if (hasProps) {
        desiredTarget.set(rx + 0.46, 0.08, rz);
        desiredPos.set(rx - 0.16, 0.84, rz + 1.52);
      } else {
        desiredPos.set(rx + 0.54, 0.56, rz + 1.08);
      }
    } else if (mode === 'front') {
      desiredTarget.set(rx, 0.13, rz);
      desiredPos.set(rx + 0.76, 0.24, rz + 0.04);
    } else if (mode === 'side') {
      desiredPos.set(midX, 0.22, rz + 0.94);
    } else {
      return;
    }

    const alpha = snap ? 1.0 : 0.12;
    this.controls.target.lerp(desiredTarget, alpha);
    this.camera.position.lerp(desiredPos, alpha);
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  renderFrame() {
    if (appState.cameraMode !== 'orbit') {
      this.applyCameraPreset(appState.cameraMode, false);
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);

    // Project live clearance badge onto 2D stage overlay
    if (this.dimVisible && appState.rendererMode === 'webgl') {
      const p = this.dimMidWorld.clone().project(this.camera);
      if (p.z < 1) {
        const w = this.canvas.clientWidth;
        const h = this.canvas.clientHeight;
        ui.stageDistTag.style.left = `${(p.x * 0.5 + 0.5) * w}px`;
        ui.stageDistTag.style.top = `${(-p.y * 0.5 + 0.5) * h}px`;
        ui.stageDistTag.classList.remove('is-hidden');
      } else {
        ui.stageDistTag.classList.add('is-hidden');
      }
    } else {
      ui.stageDistTag.classList.add('is-hidden');
    }
  }
}

let stage3d = null;
let stage3dPromise = null;

async function ensureStage3D() {
  if (stage3d) return stage3d;
  if (!appState.sceneMeta) throw new Error('Scene metadata unavailable');
  if (!stage3dPromise) {
    stage3dPromise = (async () => {
      const s = new MicroduckStage3D(ui.stageCanvas);
      await s.loadScene(appState.sceneMeta);
      stage3d = s;
      if (appState.lastState) {
        stage3d.applyState(appState.lastState);
        stage3d.applyCameraPreset(appState.cameraMode, true);
      }
      if (!appState.stageRafStarted) {
        appState.stageRafStarted = true;
        const tick = () => {
          if (appState.rendererMode === 'webgl' && stage3d) {
            stage3d.renderFrame();
          }
          window.requestAnimationFrame(tick);
        };
        window.requestAnimationFrame(tick);
      }
      return stage3d;
    })().catch((err) => {
      stage3dPromise = null;
      throw err;
    });
  }
  return stage3dPromise;
}

function setCameraMode(mode, snap = true) {
  if (appState.rendererMode === 'mjpeg' && mode === 'orbit') return;
  appState.cameraMode = mode;
  for (const btn of ui.camBtns) {
    btn.classList.toggle('is-active', btn.dataset.cam === mode);
  }
  if (stage3d && mode !== 'orbit') {
    stage3d.applyCameraPreset(mode, snap);
  }
  if (appState.rendererMode === 'mjpeg' && mode !== 'orbit') {
    sendWs({ op: 'set_camera', mode });
  }
}

function syncCameraButtonsForRenderer(mode) {
  for (const btn of ui.camBtns) {
    if (btn.dataset.cam === 'orbit') {
      const dis = mode === 'mjpeg';
      btn.disabled = dis;
      btn.title = dis ? 'Orbit drag requires Three.js WebGL2' : '';
    }
  }
  if (mode === 'mjpeg' && appState.cameraMode === 'orbit') {
    setCameraMode('follow', true);
  }
}

function pauseMjpegStream() {
  if (appState.mjpegRetryTimer) {
    clearTimeout(appState.mjpegRetryTimer);
    appState.mjpegRetryTimer = null;
  }
  if (ui.stageMjpeg && ui.stageMjpeg.hasAttribute('src')) {
    ui.stageMjpeg.removeAttribute('src');
  }
}

function syncMjpegStream() {
  if (appState.rendererMode !== 'mjpeg' || !ui.stageMjpeg) {
    pauseMjpegStream();
    return;
  }
  if (appState.activeTab === 'admin' || document.hidden) {
    pauseMjpegStream();
    return;
  }
  if (!ui.stageMjpeg.hasAttribute('src')) {
    ui.stageMjpeg.src = `/api/frame.mjpg?t=${Date.now()}`;
  }
}

async function setRendererMode(mode) {
  const m = mode === 'mjpeg' && appState.config?.mjpeg_available ? 'mjpeg' : 'webgl';
  if (m === 'webgl' && !stage3d) {
    ui.stageCanvas.classList.remove('is-hidden');
    try {
      await ensureStage3D();
    } catch (err) {
      ui.btnRenderWebgl.disabled = true;
      if (appState.config?.mjpeg_available) {
        await setRendererMode('mjpeg');
        showAlert(`WebGL2 unavailable (${err.message}); switched to server MJPEG fallback.`);
      } else {
        showAlert(`WebGL2 initialization failed: ${err.message}`);
      }
      return;
    }
  }
  appState.rendererMode = m;
  ui.btnRenderWebgl.classList.toggle('is-active', m === 'webgl');
  ui.btnRenderMjpeg.classList.toggle('is-active', m === 'mjpeg');
  syncCameraButtonsForRenderer(m);
  if (m === 'mjpeg') {
    ui.stageCanvas.classList.add('is-hidden');
    ui.stageDistTag.classList.add('is-hidden');
    if (!ui.stageMjpeg) {
      const img = document.createElement('img');
      img.id = 'stage-mjpeg';
      img.className = 'stage-mjpeg';
      img.alt = 'Server-side EGL simulation stream';
      img.addEventListener('error', () => {
        if (!img.hasAttribute('src')) return;
        if (appState.rendererMode !== 'mjpeg' || appState.activeTab === 'admin' || document.hidden) return;
        if (appState.mjpegRetryTimer) return;
        appState.mjpegRetryTimer = window.setTimeout(() => {
          appState.mjpegRetryTimer = null;
          if (ui.stageMjpeg === img && appState.rendererMode === 'mjpeg' && appState.activeTab !== 'admin' && !document.hidden) {
            img.src = `/api/frame.mjpg?t=${Date.now()}`;
          }
        }, 1500);
      });
      ui.stageCanvas.parentNode.insertBefore(img, ui.stageCanvas.nextSibling);
      ui.stageMjpeg = img;
    }
    syncMjpegStream();
    ui.rendererNote.textContent = 'Server-side no-shadow EGL MJPEG fallback (~10-13 fps; pauses when hidden).';
  } else {
    pauseMjpegStream();
    if (ui.stageMjpeg) {
      ui.stageMjpeg.remove();
      ui.stageMjpeg = null;
    }
    ui.stageCanvas.classList.remove('is-hidden');
    if (stage3d) stage3d.resize();
    ui.rendererNote.textContent = 'Browser GPU renders 39 MuJoCo meshes at 60 fps from streamed 17-body poses.';
  }
}

// ---- Voice input (Web Speech API for Local Intent + PCM16 WAV for Gemini) ----

const SpeechRecognitionCtor = window.SpeechRecognition || window.webkitSpeechRecognition || null;

function setPttVisual(active, mode = null) {
  appState.pttActive = active;
  appState.pttMode = active ? mode : null;
  ui.btnPtt.classList.toggle('is-listening', active);
  ui.pttLabel.textContent = active ? 'Listening...' : 'Push to Talk';
}

function cleanupGeminiAudioResources() {
  if (appState.audioTimer) {
    clearTimeout(appState.audioTimer);
    appState.audioTimer = null;
  }
  if (appState.audioNode) {
    try { appState.audioNode.disconnect(); } catch { /* ignore */ }
    appState.audioNode = null;
  }
  if (appState.audioGain) {
    try { appState.audioGain.disconnect(); } catch { /* ignore */ }
    appState.audioGain = null;
  }
  if (appState.audioStream) {
    appState.audioStream.getTracks().forEach((t) => t.stop());
    appState.audioStream = null;
  }
  if (appState.audioCtx) {
    const ctx = appState.audioCtx;
    appState.audioCtx = null;
    ctx.close().catch(() => {});
  }
}

function cancelActivePtt() {
  appState.pttGen += 1;
  appState.pttPending = false;
  if (appState.pttMode === 'gemini') {
    appState.audioChunks = [];
    cleanupGeminiAudioResources();
    setPttVisual(false);
  } else if (appState.pttMode === 'webspeech') {
    if (appState.speechRec) {
      try { appState.speechRec.abort(); } catch { /* ignore */ }
      appState.speechRec = null;
    }
    setPttVisual(false);
  }
}

function startWebSpeechPtt() {
  if (!SpeechRecognitionCtor) {
    showAlert('Browser Web Speech API unavailable — type a command below or switch to Gemini for raw mic audio.');
    ui.cmdInput.focus();
    return;
  }
  const rec = new SpeechRecognitionCtor();
  rec.lang = 'en-US';
  rec.interimResults = true;
  rec.maxAlternatives = 1;
  appState.speechRec = rec;

  let finalText = '';
  let heardSpeech = false;
  let hadError = false;
  rec.onresult = (ev) => {
    let interim = '';
    for (let i = ev.resultIndex; i < ev.results.length; i += 1) {
      const tr = ev.results[i][0]?.transcript || '';
      if (ev.results[i].isFinal) finalText += `${tr} `;
      else interim += tr;
    }
    const preview = (finalText + interim).trim();
    if (preview) {
      heardSpeech = true;
      ui.cmdInput.value = preview;
    }
  };
  rec.onerror = (ev) => {
    hadError = true;
    setPttVisual(false);
    appState.speechRec = null;
    if (ev.error !== 'aborted' && ev.error !== 'no-speech') {
      showAlert(`Microphone error: ${ev.error}. You can still type commands below.`);
    }
  };
  rec.onend = () => {
    setPttVisual(false);
    appState.speechRec = null;
    if (hadError || !heardSpeech) return;
    const text = (finalText || ui.cmdInput.value).trim();
    if (text) {
      submitUtterance(text, 'ptt');
      ui.cmdInput.value = '';
    }
  };
  try {
    setPttVisual(true, 'webspeech');
    rec.start();
  } catch (err) {
    setPttVisual(false);
    appState.speechRec = null;
    showAlert(`Could not start microphone: ${err.message}`);
  }
}

function stopWebSpeechPtt() {
  if (appState.speechRec) {
    try { appState.speechRec.stop(); } catch { /* ignore */ }
  }
}

function downsampleToInt16(floatSamples, inRate, outRate) {
  if (inRate === outRate) {
    const out = new Int16Array(floatSamples.length);
    for (let i = 0; i < floatSamples.length; i += 1) {
      const s = Math.max(-1, Math.min(1, floatSamples[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out;
  }
  const ratio = inRate / outRate;
  const outLen = Math.max(1, Math.floor(floatSamples.length / ratio));
  const out = new Int16Array(outLen);
  for (let i = 0; i < outLen; i += 1) {
    const start = Math.floor(i * ratio);
    const end = Math.min(floatSamples.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    let cnt = 0;
    for (let j = start; j < end; j += 1) { sum += floatSamples[j]; cnt += 1; }
    const s = Math.max(-1, Math.min(1, cnt ? sum / cnt : 0));
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return out;
}

function uint8ToBase64(bytes) {
  let bin = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

async function startGeminiAudioPtt() {
  if (appState.pttPending || appState.pttActive) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    showAlert('Microphone capture unavailable in this browser context — type a command below.');
    return;
  }
  const gen = ++appState.pttGen;
  appState.pttPending = true;
  let stream = null;
  let ctx = null;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    if (gen !== appState.pttGen || !isGeminiBackend(appState.lastState?.backend)) {
      stream.getTracks().forEach((t) => t.stop());
      if (gen === appState.pttGen) appState.pttPending = false;
      return;
    }
    ctx = new AudioContext();
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(4096, 1, 1);
    const gain = ctx.createGain();
    gain.gain.value = 0;
    appState.audioChunks = [];
    appState.audioSampleRate = ctx.sampleRate || 48000;
    proc.onaudioprocess = (ev) => {
      appState.audioChunks.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
    };
    src.connect(proc);
    proc.connect(gain);
    gain.connect(ctx.destination);
    appState.audioCtx = ctx;
    appState.audioStream = stream;
    appState.audioNode = proc;
    appState.audioGain = gain;
    appState.pttPending = false;
    setPttVisual(true, 'gemini');
    // Bound raw PCM capture below server's 2 MiB audio cap (60 s @ 16 kHz mono int16 = 1.92 MB).
    appState.audioTimer = window.setTimeout(() => {
      if (appState.pttMode === 'gemini') stopGeminiAudioPtt();
    }, 58000);
  } catch (err) {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    if (ctx) ctx.close().catch(() => {});
    if (gen !== appState.pttGen) return;
    appState.pttPending = false;
    cleanupGeminiAudioResources();
    setPttVisual(false);
    showAlert(`Microphone permission denied: ${err.message}`);
  }
}

async function stopGeminiAudioPtt() {
  setPttVisual(false);
  const chunks = appState.audioChunks;
  appState.audioChunks = [];
  cleanupGeminiAudioResources();

  const total = chunks.reduce((acc, a) => acc + a.length, 0);
  if (total < 400) return;
  const merged = new Float32Array(total);
  let off = 0;
  for (const c of chunks) { merged.set(c, off); off += c.length; }
  const pcm16 = downsampleToInt16(merged, appState.audioSampleRate, 16000);
  const bytes = new Uint8Array(pcm16.buffer);
  const payload = {
    op: 'audio_pcm',
    pcm16_b64: uint8ToBase64(bytes),
    sample_rate_hz: 16000,
  };
  const snap = captureSnapshotB64();
  if (snap) payload.snapshot_jpeg_b64 = snap;
  sendWs(payload);
}

function stopWakeListener() {
  appState.wakeEnabled = false;
  ui.btnWake.setAttribute('aria-pressed', 'false');
  if (appState.wakeRestartTimer) {
    clearTimeout(appState.wakeRestartTimer);
    appState.wakeRestartTimer = null;
  }
  if (appState.wakeRec) {
    try { appState.wakeRec.stop(); } catch { /* ignore */ }
    appState.wakeRec = null;
  }
}

function toggleWakeListener() {
  const next = !appState.wakeEnabled;
  if (next && !SpeechRecognitionCtor) {
    showAlert('Wake-word listening requires browser Web Speech API (Chrome/Edge on localhost).');
    return;
  }
  if (!next) {
    stopWakeListener();
    return;
  }
  appState.wakeEnabled = true;
  ui.btnWake.setAttribute('aria-pressed', 'true');
  const startContinuous = () => {
    appState.wakeRestartTimer = null;
    if (!appState.wakeEnabled) return;
    const rec = new SpeechRecognitionCtor();
    rec.lang = 'en-US';
    rec.continuous = true;
    rec.interimResults = false;
    rec.onresult = (ev) => {
      const last = ev.results[ev.results.length - 1];
      const text = (last?.[0]?.transcript || '').trim();
      if (text) submitUtterance(text, 'wake');
    };
    rec.onerror = (ev) => {
      if (ev.error === 'not-allowed' || ev.error === 'service-not-allowed' || ev.error === 'audio-capture') {
        stopWakeListener();
        showAlert(`Wake listener disabled (${ev.error}). Check browser microphone permission.`);
      }
    };
    rec.onend = () => {
      if (appState.wakeEnabled) {
        appState.wakeRestartTimer = window.setTimeout(startContinuous, 400);
      }
    };
    appState.wakeRec = rec;
    try {
      rec.start();
    } catch {
      stopWakeListener();
    }
  };
  startContinuous();
}

function submitUtterance(text, trigger = 'text') {
  const cleaned = text.trim();
  if (!cleaned) return;
  const payload = { op: 'utterance', text: cleaned, trigger };
  const snap = captureSnapshotB64();
  if (snap) payload.snapshot_jpeg_b64 = snap;
  sendWs(payload);
}

// ---- Live state update ----

let lastRenderedPolicy = null;

function handleStateMessage(st) {
  appState.lastState = st;
  if (stage3d) stage3d.applyState(st);

  // REC LED pill
  ui.recPill.className = 'rec-pill';
  if (st.led_fault) {
    ui.recPill.classList.add('is-fault');
    ui.recLabel.textContent = 'FAULT';
  } else if (st.rec_active) {
    ui.recPill.classList.add('is-live');
    ui.recLabel.textContent = 'REC';
  } else {
    ui.recPill.classList.add('is-off');
    ui.recLabel.textContent = 'OFF';
  }

  ui.sessionTimer.textContent = `${fmtTime(st.session_elapsed_s)} / ${fmtTime(st.session_max_s)}`;
  const hzDisp = Math.round(st.hz || 50);
  const postureDisp = st.estop ? 'E-STOP' : st.posture;
  ui.statusPill.textContent = `${hzDisp} Hz · ${postureDisp}`;
  ui.statusPill.className = 'status-pill';
  if (st.estop || st.posture === 'fallen') ui.statusPill.classList.add('is-danger');
  else if (st.led_fault) ui.statusPill.classList.add('is-warn');

  ui.btnEstop.classList.toggle('is-latched', Boolean(st.estop));
  if (st.estop) {
    clearPendingPrompt();
    showAlert(`E-STOP latched (${st.estop_reason || 'local_estop'}) — torque cut. Enter operator name to clear.`, { estop: true });
  } else if (appState.alertKind === 'estop') {
    hideAlert('estop');
  } else if (!st.led_fault && appState.alertKind === 'led_fault') {
    hideAlert('led_fault');
  }

  // Close-session button enabled only when session is open
  ui.btnCloseSession.disabled = !st.session_open;

  // Motion rows
  ui.mVx.textContent = `${Number(st.vx || 0).toFixed(2)} m/s`;
  ui.mWz.textContent = `${Number(st.wz || 0).toFixed(2)} rad/s`;
  ui.mTilt.textContent = `${Number(st.tilt_deg || 0).toFixed(1)}°`;
  ui.mMg.textContent = `${Number(st.mg_peak_a || 0).toFixed(2)} A`;

  // ToF matrix
  updateTofGrid(st.tof, st.tof_min_mm, st.tof_band);

  // Obstacle controls (don't fight user while dragging slider)
  const obsEnabled = typeof st.obstacle_x_m === 'number';
  ui.btnObstacleToggle.classList.toggle('is-on', obsEnabled);
  ui.btnObstacleToggle.setAttribute('aria-checked', String(obsEnabled));
  if (!appState.obstacleDragging) {
    if (obsEnabled) {
      const tx = Array.isArray(st.xpos) && st.xpos.length >= 5 ? st.xpos[3] : 0;
      const ty = Array.isArray(st.xpos) && st.xpos.length >= 5 ? st.xpos[4] : 0;
      const oy = typeof st.obstacle_y_m === 'number' ? st.obstacle_y_m : 0;
      const relDist = Math.max(0.25, Math.min(1.5, Math.hypot(st.obstacle_x_m - tx, oy - ty)));
      ui.obstacleSlider.value = relDist.toFixed(2);
      ui.obstacleVal.textContent = `${relDist.toFixed(2)} m`;
      syncSliderFill(relDist);
    } else {
      ui.obstacleVal.textContent = 'Off';
    }
  }
  ui.obstacleSlider.disabled = !obsEnabled;

  // LED fault toggle sync
  ui.btnLedFault.classList.toggle('is-on', Boolean(st.led_fault));
  ui.btnLedFault.setAttribute('aria-checked', String(Boolean(st.led_fault)));

  // Active backend & caption (with live sequential queue preview when active)
  updateBackendUI(st.backend);
  if (st.active_scenario && st.active_scenario !== appState.activeScenario) {
    appState.activeScenario = st.active_scenario;
    renderScenarios();
  }
  if (typeof st.scene_props_seq === 'number' && st.scene_props_seq > 0 && st.scene_props_seq !== appState.lastScenePropsSeq) {
    appState.lastScenePropsSeq = st.scene_props_seq;
    const scObj = (appState.scenarios || []).find((s) => s.id === st.active_scenario);
    if (scObj && Array.isArray(scObj.props)) {
      appState.sceneProps = scObj.props;
      if (stage3d && stage3d.ready) stage3d.syncProps(scObj.props);
    }
  }
  if (st.last_summary) {
    const qSteps = Array.isArray(st.queue_steps) ? st.queue_steps : [];
    const qSuffix = st.queue_remaining > 0 && qSteps.length > 0
      ? ` · next: ${qSteps.slice(0, 3).join(' → ')}${qSteps.length > 3 ? ` (+${qSteps.length - 3})` : ''}`
      : '';
    ui.lastCaption.textContent = `Last: ${st.last_summary}${qSuffix}`;
  }
  if (appState.config && st.policy !== lastRenderedPolicy) {
    lastRenderedPolicy = st.policy;
    renderSkills(appState.config.skills || [], st.policy);
  }
}

// ---- WebSocket connection ----

function connectWs() {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${window.location.host}/ws`);
  appState.ws = ws;

  ws.onopen = () => {
    hideAlert('disconnect');
    if (appState.rendererMode === 'mjpeg' && appState.cameraMode !== 'orbit') {
      sendWs({ op: 'set_camera', mode: appState.cameraMode });
    }
    if (appState.activeTab === 'admin' && appState.me.is_admin) {
      loadAdminTelemetry();
    }
    if (appState.heartbeatTimer) clearInterval(appState.heartbeatTimer);
    appState.heartbeatTimer = window.setInterval(() => {
      sendWs({ op: 'heartbeat' });
    }, 500);
  };

  ws.onmessage = (ev) => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch { return; }
    if (msg.type === 'state') {
      handleStateMessage(msg);
    } else if (msg.type === 'pipeline') {
      renderPipeline(msg);
    } else if (msg.type === 'scenario') {
      appState.activeScenario = msg.scenario_id || null;
      appState.sceneProps = Array.isArray(msg.scene_props) ? msg.scene_props : [];
      if (typeof appState.lastState?.scene_props_seq === 'number') {
        appState.lastScenePropsSeq = Math.max(appState.lastScenePropsSeq, appState.lastState.scene_props_seq);
      }
      if (stage3d && stage3d.ready) {
        stage3d.syncProps(appState.sceneProps);
        if (appState.cameraMode === 'follow') stage3d.applyCameraPreset('follow', true);
      }
      renderScenarios();
    } else if (msg.type === 'ack' && (msg.op === 'set_scenario' || msg.op === 'set_backend')) {
      const pending = appState.pendingPromptAfterScenario;
      if (pending) {
        if (!msg.ok) {
          clearPendingPrompt();
        } else if (msg.op === 'set_scenario' && msg.scenario_id === pending.scenarioId) {
          const curBackend = appState.lastState?.backend || appState.config?.active_backend;
          if (curBackend !== 'gemini_vla' && appState.config?.vla_configured && pending.scenarioId !== 'open_stage') {
            if (!sendWs({ op: 'set_backend', backend: 'gemini_vla' })) clearPendingPrompt();
          } else {
            clearPendingPrompt();
            submitUtterance(pending.text, 'text');
          }
        } else if (
          msg.op === 'set_backend'
          && msg.backend === 'gemini_vla'
          && (!msg.active_scenario || msg.active_scenario === pending.scenarioId)
        ) {
          clearPendingPrompt();
          submitUtterance(pending.text, 'text');
        } else {
          clearPendingPrompt();
        }
      }
    } else if (msg.type === 'audit' && msg.entry) {
      appState.audit.push(msg.entry);
      if (appState.audit.length > 200) appState.audit.shift();
      renderAudit();
    } else if (msg.type === 'turn_result') {
      if (msg.summary) {
        const qSteps = Array.isArray(msg.queued_steps) ? msg.queued_steps : [];
        const qSuffix = qSteps.length > 0
          ? ` · next: ${qSteps.slice(0, 3).join(' → ')}${qSteps.length > 3 ? ` (+${qSteps.length - 3})` : ''}`
          : '';
        ui.lastCaption.textContent = `Last: ${msg.summary}${qSuffix}`;
      }
      if (msg.ok) {
        if (appState.alertKind && appState.alertKind !== 'estop') hideAlert();
        if (msg.spoken_text) speakText(msg.spoken_text);
      } else if (msg.code === 'rec_led_error') {
        showAlert('REC LED fault active — session blocked fail-closed (0 bytes sent).', { kind: 'led_fault' });
      } else if (msg.code === 'estop') {
        showAlert('Command blocked: E-STOP is latched.', { estop: true });
      } else if (
        msg.code === 'backend_error'
        || msg.code === 'backend_open_failed'
        || msg.code === 'session_closed'
      ) {
        showAlert(msg.reason || 'Voice backend failed.', { kind: 'info' });
      } else if (msg.spoken_text) {
        speakText(msg.spoken_text);
      }
    } else if (msg.type === 'error') {
      clearPendingPrompt();
      showAlert(msg.message || 'Command rejected.', { kind: 'error' });
      window.setTimeout(() => {
        hideAlert('error');
      }, 4500);
    }
  };

  ws.onclose = () => {
    clearPendingPrompt();
    appState.lastScenePropsSeq = 0;
    if (appState.heartbeatTimer) {
      clearInterval(appState.heartbeatTimer);
      appState.heartbeatTimer = null;
    }
    showAlert('Disconnected from Microduck Live server — reconnecting...', { kind: 'disconnect' });
    appState.reconnectTimer = window.setTimeout(connectWs, 1200);
  };
}

// ---- Admin & telemetry view (/admin, admin-only) ----

function fmtRelative(iso) {
  if (!iso) return '—';
  const ms = Date.parse(iso);
  if (!Number.isFinite(ms)) return '—';
  const diff = Math.max(0, Math.round((Date.now() - ms) / 1000));
  if (diff < 60) return `${diff}s ago`;
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return `${Math.floor(diff / 86400)}d ago`;
}

function fmtUtcShort(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '—';
  return d.toISOString().replace('T', ' ').slice(0, 19) + ' UTC';
}

function adminKindLabel(kind) {
  const map = {
    command: 'Command',
    vla: 'VLA',
    scenario: 'Demo',
    skill: 'Skill',
    backend: 'Level',
    safety: 'Safety',
    visit: 'Visit',
  };
  return map[kind] || kind || 'Event';
}

function makeTd(text, className, title) {
  const td = document.createElement('td');
  if (className) td.className = className;
  if (title) td.title = title;
  td.textContent = text;
  return td;
}

function renderAdmin() {
  const data = appState.admin.data;
  const st = appState.admin;
  ui.adminSecUsage.classList.toggle('is-hidden', st.section !== 'usage');
  ui.adminSecActivity.classList.toggle('is-hidden', st.section !== 'activity');
  for (const b of ui.adminSecBtns) {
    const active = b.dataset.adminSec === st.section;
    b.classList.toggle('is-active', active);
    b.setAttribute('aria-pressed', String(active));
  }
  for (const b of ui.adminDayBtns) {
    const active = Number(b.dataset.adminDays) === st.days;
    b.classList.toggle('is-active', active);
    b.setAttribute('aria-pressed', String(active));
  }
  for (const b of ui.adminKindBtns) {
    const active = b.dataset.adminKind === st.kind;
    b.classList.toggle('is-active', active);
    b.setAttribute('aria-pressed', String(active));
  }
  if (!data) return;

  const totals = data.totals || {};
  const online = Array.isArray(data.live_users) ? data.live_users : [];
  const onlineCount = totals.online_now || 0;
  ui.adminOnlinePill.textContent = `${onlineCount} online`;
  ui.adminOnlinePill.classList.toggle('admin-badge-muted', onlineCount === 0);
  ui.adminOnlinePill.title = online.length
    ? online.map((u) => `${u.user} (${u.connections})`).join('\n')
    : 'No active WebSocket clients';
  const storeName = data.store === 'gcs' ? `GCS · ${data.retention_days || 90}d` : `${data.store || 'memory'}`;
  ui.adminStorePill.textContent = storeName;

  const secUsageBtn = $('btn-admin-sec-usage');
  const secActBtn = $('btn-admin-sec-activity');
  if (secUsageBtn) secUsageBtn.textContent = `Usage & users (${totals.unique_users || 0})`;
  const actTotal = (totals.commands || 0) + (totals.vla_runs || 0) + (totals.scenarios || 0) + (totals.skills || 0);
  if (secActBtn) secActBtn.textContent = `Commands & demos (${actTotal})`;

  // KPI cards
  const vlaRate = totals.vla_runs > 0
    ? `${Math.round((100 * (totals.vla_arrived || 0)) / totals.vla_runs)}% arrived`
    : 'no runs yet';
  const vlaLat = typeof totals.vla_median_ms === 'number' ? ` · ${totals.vla_median_ms} ms med` : '';
    const nSc = totals.scenarios || 0;
    const nSk = totals.skills || 0;
    const scLbl = nSc === 1 ? 'scene' : 'scenes';
    const skLbl = nSk === 1 ? 'skill' : 'skills';
    const kpis = [
    [`Unique users (${data.days}d)`, String(totals.unique_users || 0), `${totals.active_24h || 0} in 24h · ${totals.active_7d || 0} in 7d`],
    ['Visits / logins', String(totals.visits || 0), `${totals.total_events || 0} total logged events`],
    ['Commands', String(totals.commands || 0), `L1 ${totals.commands_l1 || 0} · L2 ${totals.commands_l2 || 0} · L3 ${totals.commands_l3 || 0}`],
    ['VLA approaches', String(totals.vla_runs || 0), `${vlaRate}${vlaLat}`],
    ['Demos & skills', String(nSc + nSk), `${nSc} ${scLbl} · ${nSk} ${skLbl} · ${totals.estops || 0} E-STOP`],
  ];
  ui.adminKpis.replaceChildren();
  for (const [label, val, sub] of kpis) {
    const card = document.createElement('div');
    card.className = 'admin-kpi';
    const l = document.createElement('span');
    l.className = 'admin-kpi-label';
    l.textContent = label;
    const v = document.createElement('strong');
    v.className = 'admin-kpi-val';
    v.textContent = val;
    const s = document.createElement('span');
    s.className = 'admin-kpi-sub';
    s.textContent = sub;
    card.append(l, v, s);
    ui.adminKpis.appendChild(card);
  }

  // Users table
  const uq = st.userFilter.trim().toLowerCase();
  const users = (data.users || []).filter((u) => {
    if (!uq) return true;
    const hay = `${u.user} ${(u.recent_actions || []).join(' ')}`.toLowerCase();
    return hay.includes(uq);
  });
  ui.adminUserCount.textContent = `${users.length} ${users.length === 1 ? 'user' : 'users'}`;
  ui.adminUsersBody.replaceChildren();
  ui.adminUsersEmpty.classList.toggle('is-hidden', users.length > 0);
  for (const u of users) {
    const tr = document.createElement('tr');
    tr.className = 'is-clickable';
    tr.title = `View activity from ${u.user}`;
    tr.addEventListener('click', () => {
      st.kind = 'all';
      st.eventFilter = u.user;
      st.section = 'activity';
      if (ui.adminEventFilter) ui.adminEventFilter.value = u.user;
      renderAdmin();
    });
    const tdUser = document.createElement('td');
    tdUser.className = 'admin-mono';
    if (u.online) {
      const dot = document.createElement('span');
      dot.className = 'admin-online-dot';
      dot.title = 'Currently connected';
      tdUser.appendChild(dot);
    }
    tdUser.appendChild(document.createTextNode(u.user));
    tr.append(
      tdUser,
      makeTd(`${u.active_days} ${u.active_days === 1 ? 'day' : 'days'}`, 'admin-muted'),
      makeTd(fmtRelative(u.last_seen), 'admin-muted', fmtUtcShort(u.last_seen)),
      makeTd(String(u.visits || 0), 'num'),
      makeTd(String(u.commands || 0), 'num'),
      makeTd(String(u.vla_runs || 0), 'num'),
      makeTd(String(u.scenarios || 0), 'num'),
    );
    const tdAct = document.createElement('td');
    const acts = u.recent_actions || [];
    if (acts.length) {
      const wrap = document.createElement('div');
      wrap.className = 'admin-pills';
      for (const a of acts.slice(0, 3)) {
        const pill = document.createElement('span');
        pill.className = 'admin-pill';
        pill.textContent = a;
        pill.title = a;
        wrap.appendChild(pill);
      }
      tdAct.appendChild(wrap);
    } else {
      tdAct.className = 'admin-muted';
      tdAct.textContent = '—';
    }
    tr.appendChild(tdAct);
    ui.adminUsersBody.appendChild(tr);
  }

  // Daily table
  const daily = data.daily || [];
  ui.adminDailyCard.classList.toggle('is-hidden', daily.length === 0);
  ui.adminDailyBody.replaceChildren();
  for (const d of daily) {
    const tr = document.createElement('tr');
    tr.append(
      makeTd(d.date, 'admin-mono'),
      makeTd(String(d.unique_users || 0), 'num'),
      makeTd(String(d.visits || 0), 'num'),
      makeTd(String(d.commands || 0), 'num'),
      makeTd(String(d.vla_runs || 0), 'num'),
      makeTd(String(d.scenarios || 0), 'num'),
      makeTd(String(d.skills || 0), 'num'),
      makeTd(String(d.events || 0), 'num admin-muted'),
    );
    ui.adminDailyBody.appendChild(tr);
  }

  // Activity stream & top actions
  const eq = st.eventFilter.trim().toLowerCase();
  ui.btnAdminClearFilter.classList.toggle('is-hidden', !eq);
  const events = (data.recent_events || []).filter((e) => {
    if (st.kind !== 'all' && e.kind !== st.kind) return false;
    if (!eq) return true;
    const hay = `${e.user} ${e.text} ${JSON.stringify(e.meta || {})}`.toLowerCase();
    return hay.includes(eq);
  });
  ui.adminEventCount.textContent = `${events.length} ${events.length === 1 ? 'event' : 'events'}`;

  const top = (data.top_actions || []).filter((t) => {
    if (st.kind !== 'all' && t.kind !== st.kind) return false;
    if (!eq) return true;
    return String(t.text || '').toLowerCase().includes(eq);
  });
  ui.adminTopCard.classList.toggle('is-hidden', top.length === 0);
  ui.adminTopBody.replaceChildren();
  for (const t of top) {
    const tr = document.createElement('tr');
    const tdKind = document.createElement('td');
    const badge = document.createElement('span');
    badge.className = `admin-kind k-${t.kind}`;
    badge.textContent = adminKindLabel(t.kind);
    tdKind.appendChild(badge);
    tr.append(
      makeTd(t.text, ''),
      tdKind,
      makeTd(String(t.count || 0), 'num'),
      makeTd(String(t.unique_users || 0), 'num'),
      makeTd(fmtRelative(t.last_at), 'admin-muted', fmtUtcShort(t.last_at)),
    );
    ui.adminTopBody.appendChild(tr);
  }

  ui.adminEventsBody.replaceChildren();
  ui.adminEventsEmpty.classList.toggle('is-hidden', events.length > 0);
  for (const e of events) {
    const tr = document.createElement('tr');
    const tdKind = document.createElement('td');
    const badge = document.createElement('span');
    badge.className = `admin-kind k-${e.kind}`;
    badge.textContent = adminKindLabel(e.kind);
    tdKind.appendChild(badge);

    const tdDet = document.createElement('td');
    const txt = document.createElement('div');
    txt.textContent = e.text || '—';
    tdDet.appendChild(txt);
    const meta = e.meta || {};
    const chips = [];
    if (meta.backend) chips.push(meta.backend === 'gemini_vla' ? 'L3' : meta.backend === 'gemini_genai' ? 'L2' : 'L1');
    if (meta.scenario) chips.push(meta.scenario);
    if (meta.outcome) chips.push(meta.outcome);
    if (typeof meta.cycles === 'number' && meta.cycles > 0) chips.push(`${meta.cycles}c`);
    if (typeof meta.median_vlm_ms === 'number') chips.push(`${meta.median_vlm_ms} ms`);
    if (typeof meta.latency_ms === 'number') chips.push(`${Math.round(meta.latency_ms)} ms`);
    if (meta.follow_up_skill) chips.push(`→ ${meta.follow_up_skill}`);
    if (Array.isArray(meta.tools) && meta.tools.length) chips.push(meta.tools.join(', '));
    if (chips.length) {
      const mr = document.createElement('div');
      mr.className = 'admin-meta-row';
      for (const c of chips) {
        const sp = document.createElement('span');
        sp.className = 'admin-pill';
        sp.textContent = c;
        mr.appendChild(sp);
      }
      tdDet.appendChild(mr);
    }

    const okVal = meta.ok;
    const statusTxt = okVal === false || meta.outcome === 'error' || meta.outcome === 'timeout' || meta.action === 'estop'
      ? (meta.outcome || meta.action || 'blocked')
      : (meta.outcome || 'ok');
    tr.append(
      makeTd(fmtRelative(e.at), 'admin-muted', fmtUtcShort(e.at)),
      makeTd(e.user || 'anonymous', 'admin-mono'),
      tdKind,
      tdDet,
      makeTd(statusTxt, 'admin-muted'),
    );
    ui.adminEventsBody.appendChild(tr);
  }
}

async function loadAdminTelemetry() {
  if (!appState.me.is_admin || appState.admin.loading) return;
  appState.admin.loading = true;
  ui.btnAdminRefresh.disabled = true;
  ui.adminStatusNote.textContent = 'Loading…';
  ui.adminError.classList.add('is-hidden');
  try {
    const qs = new URLSearchParams({
      days: String(appState.admin.days),
      exclude_self: appState.admin.excludeSelf ? 'true' : 'false',
    });
    const resp = await fetch(`/api/admin/telemetry?${qs.toString()}`);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    appState.admin.data = await resp.json();
    ui.adminStatusNote.textContent = `Updated ${new Date().toLocaleTimeString()}`;
    renderAdmin();
  } catch (err) {
    ui.adminError.textContent = `Failed to load telemetry (${err.message}).`;
    ui.adminError.classList.remove('is-hidden');
    ui.adminStatusNote.textContent = '';
  } finally {
    appState.admin.loading = false;
    ui.btnAdminRefresh.disabled = false;
  }
}

// ---- Wire DOM controls ----

function switchTab(tab, { pushHistory = true } = {}) {
  if (tab === 'admin' && !appState.me.is_admin) {
    tab = 'stage';
  }
  const prevTab = appState.activeTab;
  appState.activeTab = tab;
  const isAdminTab = tab === 'admin';
  const titles = {
    stage: 'Telemetry & Control',
    scenes: 'Demo Scenarios',
    skills: 'Skills Bank',
    safety: 'Safety Supervisor',
    audit: 'Audit Log',
    settings: 'Console Settings',
    admin: 'Admin & Telemetry',
  };
  ui.drawerTitle.textContent = titles[tab] || 'Telemetry & Control';
  for (const btn of ui.railBtns) {
    const active = btn.dataset.tab === tab;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-pressed', String(active));
  }
  for (const [k, el] of Object.entries(ui.panels)) {
    el.classList.toggle('is-hidden', k !== tab);
  }
  if (ui.adminView) {
    ui.adminView.classList.toggle('is-hidden', !isAdminTab);
    ui.stageViewport.classList.toggle('is-hidden', isAdminTab);
    if (ui.rightDrawer) ui.rightDrawer.classList.toggle('is-hidden', isAdminTab);
  }
  if (pushHistory && window.history?.pushState) {
    const targetPath = isAdminTab ? '/admin' : '/';
    if (window.location.pathname !== targetPath) {
      window.history.pushState({ tab }, '', targetPath);
    }
  }
  if (isAdminTab) {
    pauseMjpegStream();
    loadAdminTelemetry();
  } else {
    syncMjpegStream();
    if (prevTab === 'admin' && stage3d) {
      requestAnimationFrame(() => stage3d.resize());
    }
  }
}

function bindEvents() {
  for (const btn of ui.railBtns) {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  }
  for (const btn of ui.adminSecBtns) {
    btn.addEventListener('click', () => {
      appState.admin.section = btn.dataset.adminSec;
      renderAdmin();
    });
  }
  for (const btn of ui.adminDayBtns) {
    btn.addEventListener('click', () => {
      appState.admin.days = Number(btn.dataset.adminDays) || 30;
      loadAdminTelemetry();
    });
  }
  for (const btn of ui.adminKindBtns) {
    btn.addEventListener('click', () => {
      appState.admin.kind = btn.dataset.adminKind || 'all';
      renderAdmin();
    });
  }
  if (ui.adminExcludeSelf) {
    ui.adminExcludeSelf.addEventListener('change', () => {
      appState.admin.excludeSelf = Boolean(ui.adminExcludeSelf.checked);
      loadAdminTelemetry();
    });
  }
  if (ui.btnAdminRefresh) {
    ui.btnAdminRefresh.addEventListener('click', () => loadAdminTelemetry());
  }
  if (ui.adminUserFilter) {
    ui.adminUserFilter.addEventListener('input', () => {
      appState.admin.userFilter = ui.adminUserFilter.value;
      renderAdmin();
    });
  }
  if (ui.adminEventFilter) {
    ui.adminEventFilter.addEventListener('input', () => {
      appState.admin.eventFilter = ui.adminEventFilter.value;
      renderAdmin();
    });
  }
  if (ui.btnAdminClearFilter) {
    ui.btnAdminClearFilter.addEventListener('click', () => {
      appState.admin.eventFilter = '';
      if (ui.adminEventFilter) ui.adminEventFilter.value = '';
      renderAdmin();
    });
  }
  window.addEventListener('popstate', () => {
    const isAdminPath = window.location.pathname === '/admin' || window.location.pathname === '/admin/';
    switchTab(isAdminPath && appState.me.is_admin ? 'admin' : 'stage', { pushHistory: false });
  });
  document.addEventListener('visibilitychange', () => syncMjpegStream());
  window.addEventListener('pagehide', () => pauseMjpegStream());

  ui.btnBackendLocal.addEventListener('click', () => {
    clearPendingPrompt();
    cancelActivePtt();
    sendWs({ op: 'set_backend', backend: 'local_intent' });
  });
  ui.btnBackendGemini.addEventListener('click', () => {
    clearPendingPrompt();
    cancelActivePtt();
    sendWs({ op: 'set_backend', backend: 'gemini_genai' });
  });
  if (ui.btnBackendVla) {
    ui.btnBackendVla.addEventListener('click', () => {
      clearPendingPrompt();
      cancelActivePtt();
      sendWs({ op: 'set_backend', backend: 'gemini_vla' });
    });
  }
  if (ui.btnPipelineToggle) {
    ui.btnPipelineToggle.addEventListener('click', () => {
      appState.pipelineCollapsed = !appState.pipelineCollapsed;
      ui.pipelineCard.classList.toggle('is-collapsed', appState.pipelineCollapsed);
      ui.btnPipelineToggle.setAttribute('aria-expanded', String(!appState.pipelineCollapsed));
      if (stage3d) requestAnimationFrame(() => stage3d.resize());
    });
  }
  if (ui.stageSceneSelect) {
    ui.stageSceneSelect.addEventListener('change', () => {
      clearPendingPrompt();
      const scId = ui.stageSceneSelect.value;
      if (scId) sendWs({ op: 'set_scenario', scenario_id: scId, reset_robot: true });
    });
  }

  if (ui.btnAlertDismiss) {
    ui.btnAlertDismiss.addEventListener('click', () => {
      if (appState.alertKind !== 'estop') hideAlert();
    });
  }

  ui.btnReset.addEventListener('click', () => { clearPendingPrompt(); sendWs({ op: 'reset_sim' }); });
  ui.btnEstop.addEventListener('click', () => { clearPendingPrompt(); sendWs({ op: 'estop', reason: 'ui_button' }); });
  ui.btnClearEstop.addEventListener('click', () => {
    const op = ui.estopOperator.value.trim();
    if (!op) {
      ui.estopOperator.focus();
      return;
    }
    sendWs({ op: 'reset_estop', operator: op, reset_pose: true });
    ui.estopOperator.value = '';
  });

  window.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape') {
      clearPendingPrompt();
      sendWs({ op: 'estop', reason: 'esc_hotkey' });
    }
  });

  for (const btn of ui.camBtns) {
    btn.addEventListener('click', () => setCameraMode(btn.dataset.cam, true));
  }

  // Push to Talk (click-toggle so both laptop trackpads and mic tests work smoothly)
  ui.btnPtt.addEventListener('click', () => {
    if (appState.pttPending) return;
    const isGemini = isGeminiBackend(appState.lastState?.backend);
    if (!appState.pttActive) {
      if (isGemini) startGeminiAudioPtt();
      else startWebSpeechPtt();
    } else if (appState.pttMode === 'gemini') {
      stopGeminiAudioPtt();
    } else {
      stopWebSpeechPtt();
    }
  });

  ui.btnWake.addEventListener('click', toggleWakeListener);

  ui.cmdForm.addEventListener('submit', (ev) => {
    ev.preventDefault();
    const val = ui.cmdInput.value.trim();
    if (!val) return;
    clearPendingPrompt();
    submitUtterance(val, 'text');
    ui.cmdInput.value = '';
  });

  for (const btn of ui.quickBtns) {
    btn.addEventListener('click', () => {
      clearPendingPrompt();
      if (btn.dataset.op === 'stop') sendWs({ op: 'stop' });
      else if (btn.dataset.skill) sendWs({ op: 'quick_skill', name: btn.dataset.skill });
      else if (btn.dataset.cmd) submitUtterance(btn.dataset.cmd, 'ptt');
    });
  }

  ui.btnObstacleToggle.addEventListener('click', () => {
    const currentlyOn = ui.btnObstacleToggle.classList.contains('is-on');
    const xVal = parseFloat(ui.obstacleSlider.value) || 0.58;
    sendWs({ op: 'set_obstacle', enabled: !currentlyOn, x_m: xVal, relative: true });
  });

  ui.obstacleSlider.addEventListener('pointerdown', () => { appState.obstacleDragging = true; });
  ui.obstacleSlider.addEventListener('pointerup', () => { appState.obstacleDragging = false; });
  ui.obstacleSlider.addEventListener('input', () => {
    const xVal = parseFloat(ui.obstacleSlider.value);
    ui.obstacleVal.textContent = `${xVal.toFixed(2)} m`;
    syncSliderFill(xVal);
    sendWs({ op: 'set_obstacle', enabled: true, x_m: xVal, relative: true });
  });
  ui.obstacleSlider.addEventListener('change', () => {
    appState.obstacleDragging = false;
    const xVal = parseFloat(ui.obstacleSlider.value);
    sendWs({ op: 'set_obstacle', enabled: true, x_m: xVal, relative: true });
  });

  ui.btnLedFault.addEventListener('click', () => {
    const currentlyOn = ui.btnLedFault.classList.contains('is-on');
    sendWs({ op: 'set_led_fault', enabled: !currentlyOn });
  });

  ui.btnTtsToggle.addEventListener('click', () => {
    appState.ttsEnabled = !appState.ttsEnabled;
    ui.btnTtsToggle.classList.toggle('is-on', appState.ttsEnabled);
    ui.btnTtsToggle.setAttribute('aria-checked', String(appState.ttsEnabled));
  });

  ui.btnSnapToggle.addEventListener('click', () => {
    appState.snapEnabled = !appState.snapEnabled;
    ui.btnSnapToggle.classList.toggle('is-on', appState.snapEnabled);
    ui.btnSnapToggle.setAttribute('aria-checked', String(appState.snapEnabled));
  });

  ui.btnRenderWebgl.addEventListener('click', () => setRendererMode('webgl'));
  ui.btnRenderMjpeg.addEventListener('click', () => setRendererMode('mjpeg'));
  ui.btnCloseSession.addEventListener('click', () => sendWs({ op: 'close_session' }));

  window.addEventListener('resize', () => {
    if (stage3d) stage3d.resize();
  });
  if (typeof ResizeObserver !== 'undefined' && ui.stageCanvas?.parentElement) {
    new ResizeObserver(() => {
      if (stage3d) stage3d.resize();
    }).observe(ui.stageCanvas.parentElement);
  }
  window.addEventListener('pagehide', () => {
    cancelActivePtt();
    stopWakeListener();
  });
}

// ---- Boot ----

async function boot() {
  initTofGrid();
  bindEvents();

  const resp = await fetch('/api/scene');
  if (!resp.ok) {
    showAlert(`Failed to load /api/scene (${resp.status})`);
    return;
  }
  const data = await resp.json();
  appState.sceneMeta = data.scene;
  appState.config = data.config;
  appState.audit = data.config.audit || [];
  appState.scenarios = Array.isArray(data.config.scenarios) ? data.config.scenarios : [];
  appState.activeScenario = data.config.active_scenario || null;
  appState.sceneProps = Array.isArray(data.config.scene_props) ? data.config.scene_props : [];
  if (data.me && typeof data.me === 'object') {
    appState.me = { email: data.me.email || null, is_admin: Boolean(data.me.is_admin) };
  }
  if (ui.railBtnAdmin) {
    ui.railBtnAdmin.classList.toggle('is-hidden', !appState.me.is_admin);
  }
  if (ui.adminExcludeLabel && appState.me.email) {
    ui.adminExcludeLabel.textContent = `Hide my own activity (${appState.me.email})`;
  }

  ui.drawerSubtitle.textContent = data.config.robot_label || 'Microduck-01';
  if (!data.config.mjpeg_available) {
    ui.btnRenderMjpeg.disabled = true;
  }
  renderSafetyBounds(data.config);
  renderSkills(data.config.skills || [], data.state?.policy || 'walk');
  renderAudit();
  renderScenarios();
  if (data.config.pipeline) renderPipeline(data.config.pipeline);
  updateBackendUI(data.config.active_backend || 'local_intent');

  if (data.state) {
    handleStateMessage(data.state);
  }
  syncSliderFill(parseFloat(ui.obstacleSlider.value) || 0.58);
  const params = new URLSearchParams(window.location.search);
  const wantRenderer = params.get('renderer') || data.config.default_renderer || 'webgl';
  await setRendererMode(wantRenderer);
  if (stage3d && stage3d.ready && appState.cameraMode === 'follow') {
    stage3d.applyCameraPreset('follow', true);
  }
  connectWs();
  const isAdminPath = window.location.pathname === '/admin' || window.location.pathname === '/admin/';
  if (isAdminPath && appState.me.is_admin) {
    switchTab('admin', { pushHistory: false });
  }
}

boot().catch((err) => {
  showAlert(`Startup error: ${err.message}`);
});
