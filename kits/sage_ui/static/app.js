
'use strict';

const $ = (id) => document.getElementById(id);

const S = {
  scene: null,
  floor: null,
  pose: null,
  path: [],
  goal: null,
  mode: '—',
  autonomy: 'proposed',
  objects: new Map(),
  moving: new Map(),
  draft: null,
  proposal: null,
  stats: {},
  source: 'live',
};


async function send(type, payload = {}) {
  try {
    await fetch('/cmd', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(Object.assign({ type }, payload)),
    });
  } catch (e) {
    log('note', 'command failed: ' + e.message);
  }
}

function connect() {
  const es = new EventSource('/events');
  es.onopen = () => $('conn').classList.add('ok');
  es.onerror = () => $('conn').classList.remove('ok');
  es.onmessage = (ev) => {
    let m;
    try { m = JSON.parse(ev.data); } catch { return; }
    handle(m);
  };
}

function handle(m) {
  switch (m.type) {
    case 'hello':
      S.source = m.source || 'live';
      $('source').textContent = (m.source === 'replay' ? 'replay' : 'live sim')
        + (m.scenario ? ' · ' + m.scenario.length + ' rooms' : '');
      if (m.autonomy) setAutonomyUI(m.autonomy);
      break;
    case 'scene':   onScene(m); break;
    case 'state':   onState(m); break;
    case 'pov':     showFrame($('pov'), m.png, m.mime); break;
    case 'topdown':
      showFrame($('topdown'), m.png, m.mime);
      $('tdHint').textContent = { overview: 'whole scene', top: 'top-down',
                                  follow: 'behind the robot' }[m.view] || m.view;
      break;
    case 'proposal': onProposal(m); break;
    case 'event':    onEvent(m); break;
    case 'bye':      $('source').textContent = 'disconnected'; break;
  }
}

function showFrame(img, png, mime) {

  img.src = 'data:image/' + (mime || 'png') + ';base64,' + png;
  if (img.parentElement) img.parentElement.classList.add('live');
}


function onScene(m) {
  S.scene = m;
  S.objects = new Map();
  for (const o of m.objects || []) S.objects.set(o.uid, o);
  S.floor = buildFloor(m.grid);
  fitCanvas();
}


function buildFloor(g) {
  if (!g || !g.occ) return null;
  let bytes;
  try {
    const bin = atob(g.occ);
    bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  } catch { return null; }

  const c = document.createElement('canvas');
  c.width = g.nx; c.height = g.ny;
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(g.nx, g.ny);
  const bits = new Uint8Array(g.nx * g.ny);
  const free = [0x30, 0x38, 0x4a, 255];
  for (let r = 0; r < g.ny; r++) {
    for (let col = 0; col < g.nx; col++) {
      const i = r * g.nx + col;
      const occupied = (bytes[i >> 3] >> (7 - (i & 7))) & 1;
      bits[i] = occupied;

      const p = ((g.ny - 1 - r) * g.nx + col) * 4;
      if (occupied) { img.data[p + 3] = 0; }
      else { img.data[p] = free[0]; img.data[p + 1] = free[1];
             img.data[p + 2] = free[2]; img.data[p + 3] = 255; }
    }
  }
  ctx.putImageData(img, 0, 0);
  return { canvas: c, bits, ...g };
}

function onState(m) {
  S.pose = m.pose;
  S.mode = m.mode;
  S.path = m.path || [];
  S.goal = m.goal;
  S.stats = m.stats || {};
  if (m.autonomy && m.autonomy !== S.autonomy) setAutonomyUI(m.autonomy);
  renderPhase(m.mode);
  if (m.view) $('selView').value = m.view;
  $('mode').textContent = m.mode;
  $('clock').textContent = (m.elapsed ?? 0).toFixed(1) + 's';
  renderStatus(m);
  $('btnUndo').disabled = !(m.undo_depth > 0);
  renderStats();
}


function onProposal(m) {
  S.proposal = m;
  const box = $('proposal');
  box.classList.remove('empty');
  const movable = (m.items || []).filter((i) => i.movable);
  const stuck = (m.items || []).filter((i) => !i.movable);


  const deletes = (m.items || []).filter((i) => !i.movable && m.allow_remove);

  let html = '';
  if (m.items.length >= 8) {
    html += `<div class="prop-warn">The robot wants to move ${m.items.length}
             objects at once. Check this is sensible before approving.</div>`;
  }
  if (deletes.length) {
    const total = deletes.reduce((n, i) => n + (i.removal?.count || 1), 0);
    html += `<div class="prop-danger"><b>${deletes.length}</b> object${
      deletes.length > 1 ? 's have' : ' has'} nowhere to go and would be
      <b>deleted from the scene</b>`
      + (total > deletes.length
         ? `, taking <b>${total}</b> items with them in total` : '')
      + `. Deletion cannot be undone. Tick only what you mean to destroy.</div>`;
  }
  for (const it of m.items) {
    const willDelete = !it.movable && m.allow_remove;
    const dist = it.to
      ? Math.hypot(it.to[0] - it.from[0], it.to[1] - it.from[1]).toFixed(2) + ' m'
      : 'nowhere to put it';
    const cls = it.movable ? '' : (willDelete ? 'remove' : 'nospot');


    const attrs = it.movable ? (m.manual ? '' : 'checked')
                : willDelete ? `data-rm="1" data-rm-count="${it.removal?.count || 1}"`
                : 'disabled';
    const action = it.movable ? 'move ' + dist
                 : willDelete ? 'DELETE \u2014 ' + dist
                 : dist;


    let extra = '';
    if (willDelete && it.removal) {
      const rm = it.removal;
      const bits = [];
      if (rm.promoted && rm.root) {
        bits.push(`destroys the <b>${esc(rm.root)}</b> it stands on`);
      }
      if (rm.count > 1) {
        bits.push(`<b>${rm.count}</b> items in total: `
                  + rm.names.map((n) => esc(n)).join(', ')
                  + (rm.count > rm.names.length ? '…' : ''));
      }
      if (bits.length) extra = `<span class="rm">${bits.join(' · ')}</span>`;
    }
    const n = m.items.indexOf(it) + 1;
    html += `
      <label class="prop-item ${cls}" data-uid="${esc(it.uid || it.id)}">
        <input type="checkbox" value="${esc(it.id)}" ${attrs}>
        <span>
          <span class="nm"><i class="tag">${n}</i>${esc(it.name)}
            <span class="at">at ${it.from[0].toFixed(1)}, ${it.from[1].toFixed(1)}</span>
          </span>
          <span class="rs">${esc(it.reason || 'no reason given')}</span>
          <span class="mv">${action}</span>
          ${extra}
        </span>
      </label>`;
  }
  html += `<div class="prop-actions">
      <button id="btnApprove" class="primary">${m.manual ? 'Move selected' : 'Approve'}</button>
      <button id="btnReject">Reject</button>
    </div>`;
  box.innerHTML = html;
  $('propHint').textContent =
    (m.manual ? 'pick what may be moved · ' : '')
    + `${movable.length} movable`
    + (deletes.length ? `, ${deletes.length} to delete`
       : stuck.length ? `, ${stuck.length} stuck` : '');


  box.querySelectorAll('.prop-item').forEach((el) => {
    el.addEventListener('mouseenter', () => { S.focusUid = el.dataset.uid; });
    el.addEventListener('mouseleave', () => { S.focusUid = null; });
  });

  $('btnApprove').onclick = () => {
    const checked = [...box.querySelectorAll('input:checked')];
    const ids = checked.filter((i) => !i.dataset.rm).map((i) => i.value);
    const remove_ids = checked.filter((i) => i.dataset.rm).map((i) => i.value);


    const btn = $('btnApprove');
    if (remove_ids.length && btn.dataset.armed !== '1') {
      const names = checked.filter((i) => i.dataset.rm)
        .map((i) => i.closest('.prop-item').querySelector('.nm').textContent);
      btn.dataset.armed = '1';
      btn.classList.add('arm');
      const tot = checked.filter((i) => i.dataset.rm)
        .reduce((n, i) => n + (parseInt(i.dataset.rmCount || '1', 10)), 0);
      btn.textContent = tot > names.length
        ? `Delete ${tot} items — click again`
        : `Delete ${names.join(', ')} — click again`;
      $('propHint').textContent = 'deletion cannot be undone';
      clearTimeout(btn._t);
      btn._t = setTimeout(() => {
        btn.dataset.armed = '0';
        btn.classList.remove('arm');
        btn.textContent = m.manual ? 'Move selected' : 'Approve';
      }, 6000);
      return;
    }
    clearTimeout(btn._t);
    send('approve', { clear_id: m.clear_id, ids, remove_ids });
    clearProposal(`approved ${ids.length}`
                  + (remove_ids.length ? `, deleted ${remove_ids.length}` : ''));
  };
  $('btnReject').onclick = () => {
    send('reject', { clear_id: m.clear_id });
    clearProposal('rejected');
  };
}

function clearProposal(note) {
  S.proposal = null;
  const box = $('proposal');
  box.classList.add('empty');
  box.textContent = 'The robot has not asked to move anything.';
  $('propHint').textContent = note || 'nothing pending';


  S._phase = null;
}


const BLOCK_HELP = {
  'nothing identified to move':
    'The model could not name anything else worth moving here.',
  'moving things is not helping':
    'The last two moves left the robot no closer. It stopped rather than '
    + 'keep shuffling furniture.',
  'no path after rejection':
    'You rejected the move, so the route stays blocked.',
};

function renderPhase(mode) {
  if (mode === S._phase) return;
  S._phase = mode;
  const box = $('proposal');
  if (mode === 'CLEAR') {
    if (S.proposal) return;
    box.classList.add('empty');
    box.textContent = 'Working on it — carrying out the change, then looking '
                    + 'for a route again…';
    $('propHint').textContent = 'working';
    return;
  }
  if (mode === 'BLOCKED') {
    const why = S.blockedReason || '';
    const help = BLOCK_HELP[why]
      || (why.startsWith('gave up after')
          ? 'It tried several times without getting closer and stopped.'
          : why ? `Reported: ${why}.` : '');
    box.classList.remove('empty');
    box.innerHTML =
      `<div class="prop-stuck"><b>The robot is stuck.</b> ${esc(help)}`
      + ` It will not keep trying on its own.<br><br>`
      + `Pick a different destination, or <b>Undo last move</b> to put things`
      + ` back.</div>`;
    $('propHint').textContent = 'stuck';
    return;
  }
  if (mode === 'ARRIVED') {
    box.classList.add('empty');
    box.textContent = 'Arrived.';
    $('propHint').textContent = 'done';
    return;
  }
  if (!S.proposal) clearProposal();
}


function onEvent(m) {
  switch (m.kind) {
    case 'moved':
      S.moving.set(m.uid, { t: performance.now(), from: m.from, to: m.to });
      const o = S.objects.get(m.uid);
      if (o && m.to) { o.x = m.to[0]; o.y = m.to[1]; }
      log('moved', `moved <b>${esc(m.name || m.uid)}</b>`);
      break;
    case 'removed':  log('moved', `removed <b>${esc(m.uid)}</b> (+${m.n - 1} on top)`); break;
    case 'undone':   log('note', `put <b>${esc(m.uid)}</b> back`); break;
    case 'arrived':  log('arrived', `<b>arrived</b> at ${m.x}, ${m.y}`); clearProposal(); break;
    case 'blocked':
      S.blockedReason = m.reason || '';
      S._phase = null;
      log('blocked', `<b>blocked</b>: ${esc(m.reason || '')}`);
      break;
    case 'goal':     log('note', `goal set (${m.source})`); break;
    case 'vlm_started': log('note', `asking the model (call ${m.call})…`); break;
    case 'vlm_done': log('note', `model named ${m.n} object(s), ${m.movable} movable`); break;
    case 'fall':     log('blocked', `<b>fell</b> — recovery ${m.n}`); break;
    case 'rejected': clearProposal('rejected'); break;
    default:         if (m.text) log('note', esc(m.text));
  }
}

function log(cls, html) {
  const ul = $('log');
  const li = document.createElement('li');
  li.className = cls;
  li.innerHTML = `<span class="muted">${new Date().toLocaleTimeString()}</span> ${html}`;
  ul.prepend(li);
  while (ul.children.length > 120) ul.lastChild.remove();
}

const MODE_TONE = {
  FOLLOW: 'good', ARRIVED: 'good', PLAN: '', IDLE: '', WARMUP: '',
  CLEAR: 'warn', AWAIT: 'warn', BLOCKED: 'bad',
};

function renderStats() {
  const s = S.stats;
  const cells = [
    ['moved', s.moved ?? 0, (s.moved ?? 0) ? 'hot' : ''],
    ['deleted', s.removed ?? 0, (s.removed ?? 0) ? 'gone' : ''],
    ['vlm', s.vlm_calls ?? 0, ''],
    ['ok', s.approved ?? 0, ''],
    ['no', s.rejected ?? 0, ''],
    ['undone', s.undone ?? 0, ''],
    ['arrived', s.arrived ?? 0, ''],
  ];
  $('stats').innerHTML = cells
    .map(([k, v, c]) => `<span class="s ${c}"><b>${v}</b>${k}</span>`).join('');
}

function renderStatus(m) {
  const el = $('sbMode');
  el.textContent = m.mode || '—';
  el.className = 'sb-mode ' + (MODE_TONE[m.mode] ?? '');
  const p = m.pose || {};
  let where = `at ${(p.x ?? 0).toFixed(1)}, ${(p.y ?? 0).toFixed(1)}`;
  if (m.goal) {
    const d = Math.hypot(m.goal.x - (p.x ?? 0), m.goal.y - (p.y ?? 0));
    where += `  ·  ${d.toFixed(1)} m to go`;
    if (m.user_path) where += '  ·  your route';
  } else {
    where += '  ·  no destination';
  }
  where += `  ·  ${(m.elapsed ?? 0).toFixed(0)}s`;
  $('sbWhere').textContent = where;
}

const esc = (s) => String(s ?? '').replace(/[&<>"']/g,
  (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));


const cv = $('map');
const ctx = cv.getContext('2d');
let VIEW = { s: 1, ox: 0, oy: 0 };

function fitCanvas() {
  const r = cv.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  cv.width = Math.max(1, Math.floor(r.width * dpr));
  cv.height = Math.max(1, Math.floor(r.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (!S.scene) return;
  const b = S.scene.bounds;
  const pad = 18;
  const s = Math.min((r.width - 2 * pad) / (b.maxx - b.minx),
                     (r.height - 2 * pad) / (b.maxy - b.miny));
  VIEW = {
    s,
    ox: pad + (r.width - 2 * pad - (b.maxx - b.minx) * s) / 2 - b.minx * s,
    oy: r.height - pad - (r.height - 2 * pad - (b.maxy - b.miny) * s) / 2 + b.miny * s,
  };
}

const w2sx = (x) => x * VIEW.s + VIEW.ox;
const w2sy = (y) => VIEW.oy - y * VIEW.s;
function s2w(px, py) {
  return { x: (px - VIEW.ox) / VIEW.s, y: (VIEW.oy - py) / VIEW.s };
}

function draw() {
  const r = cv.getBoundingClientRect();
  ctx.clearRect(0, 0, r.width, r.height);
  if (!S.scene) {
    ctx.fillStyle = '#6b7183';
    ctx.font = '13px system-ui';
    ctx.fillText('waiting for the scene…', 16, 26);
    requestAnimationFrame(draw);
    return;
  }


  if (S.floor) {
    const g = S.floor;
    ctx.imageSmoothingEnabled = false;
    ctx.globalAlpha = 0.95;
    ctx.drawImage(g.canvas, w2sx(g.minx), w2sy(g.miny + g.ny * g.res),
                  g.nx * g.res * VIEW.s, g.ny * g.res * VIEW.s);
    ctx.globalAlpha = 1;
  }


  ctx.strokeStyle = '#3c4454';
  ctx.lineWidth = 1.5;
  for (const room of S.scene.rooms || []) {
    if (!room.hull || room.hull.length < 3) continue;
    ctx.beginPath();
    room.hull.forEach((p, i) => (i ? ctx.lineTo(w2sx(p[0]), w2sy(p[1]))
                                   : ctx.moveTo(w2sx(p[0]), w2sy(p[1]))));
    ctx.closePath();
    ctx.stroke();
  }


  const now = performance.now();
  const pend = new Set((S.proposal?.items || []).map((i) => i.uid));
  const labels = [];
  const marks = [];
  for (const o of S.objects.values()) {
    const mv = S.moving.get(o.uid);
    const fresh = mv && now - mv.t < 2500;
    const bw = Math.max(0.12, o.w || o.r * 2) * VIEW.s;
    const bl = Math.max(0.12, o.l || o.r * 2) * VIEW.s;
    const cx = w2sx(o.x), cy = w2sy(o.y);
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(-(o.yaw || 0));
    ctx.beginPath();
    ctx.rect(-bw / 2, -bl / 2, bw, bl);
    ctx.fillStyle = pend.has(o.uid) ? 'rgba(255,176,32,.32)'
                  : fresh ? 'rgba(61,220,132,.32)' : 'rgba(150,160,180,.20)';
    ctx.fill();
    ctx.strokeStyle = pend.has(o.uid) ? '#ffb020'
                    : fresh ? '#3ddc84' : 'rgba(150,160,180,.55)';
    ctx.lineWidth = pend.has(o.uid) ? 2 : 1;
    ctx.stroke();
    ctx.restore();

    if (o.name && Math.min(bw, bl) >= 11) {
      labels.push({ x: cx, y: cy, t: o.name,
                    c: pend.has(o.uid) ? '#ffd27a' : fresh ? '#9df0c2' : '#aab2c4' });
    }


    const pi = (S.proposal?.items || []).findIndex((i) => i.uid === o.uid);
    if (pi >= 0) {
      const half = Math.max(bw, bl) / 2;
      marks.push({ x: cx + half + 9, y: cy - half - 2, n: pi + 1,
                   hot: S.focusUid === o.uid });
    }
    if (S.focusUid && S.focusUid === o.uid) {
      ctx.save();
      ctx.translate(cx, cy); ctx.rotate(-(o.yaw || 0));
      ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(-bw / 2 - 4, -bl / 2 - 4, bw + 8, bl + 8);
      ctx.setLineDash([]);
      ctx.restore();
    }

    if (fresh && mv.from) {
      ctx.beginPath();
      ctx.moveTo(w2sx(mv.from[0]), w2sy(mv.from[1]));
      ctx.lineTo(w2sx(o.x), w2sy(o.y));
      ctx.strokeStyle = 'rgba(61,220,132,.5)';
      ctx.setLineDash([4, 4]); ctx.lineWidth = 1.5; ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  ctx.font = '10px ui-sans-serif, system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  for (const L of labels) {
    ctx.lineWidth = 3;
    ctx.strokeStyle = 'rgba(12,14,19,.85)';
    ctx.strokeText(L.t, L.x, L.y);
    ctx.fillStyle = L.c;
    ctx.fillText(L.t, L.x, L.y);
  }
  for (const mk of marks) {
    ctx.beginPath();
    ctx.arc(mk.x, mk.y, mk.hot ? 10 : 8, 0, Math.PI * 2);
    ctx.fillStyle = mk.hot ? '#ffffff' : '#ffb020';
    ctx.fill();
    ctx.fillStyle = '#17202c';
    ctx.font = 'bold 11px ui-sans-serif, system-ui, sans-serif';
    ctx.fillText(String(mk.n), mk.x, mk.y + 0.5);
  }
  ctx.textAlign = 'start';
  ctx.textBaseline = 'alphabetic';
  ctx.lineWidth = 1;


  for (const it of S.proposal?.items || []) {
    if (!it.to) continue;
    ctx.beginPath();
    ctx.moveTo(w2sx(it.from[0]), w2sy(it.from[1]));
    ctx.lineTo(w2sx(it.to[0]), w2sy(it.to[1]));
    ctx.strokeStyle = 'rgba(255,176,32,.7)';
    ctx.setLineDash([5, 4]); ctx.lineWidth = 1.5; ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.arc(w2sx(it.to[0]), w2sy(it.to[1]), 4, 0, Math.PI * 2);
    ctx.strokeStyle = '#ffb020'; ctx.stroke();
  }


  if (S.path.length > 1) {
    ctx.beginPath();
    S.path.forEach((p, i) => (i ? ctx.lineTo(w2sx(p[0]), w2sy(p[1]))
                                : ctx.moveTo(w2sx(p[0]), w2sy(p[1]))));
    ctx.strokeStyle = '#4da3ff'; ctx.lineWidth = 2; ctx.stroke();
  }


  if (S.draft && S.draft.length > 1) {
    ctx.beginPath();
    S.draft.forEach((p, i) => (i ? ctx.lineTo(p.px, p.py) : ctx.moveTo(p.px, p.py)));
    ctx.strokeStyle = '#8fd0ff'; ctx.lineWidth = 2.5;
    ctx.setLineDash([6, 4]); ctx.stroke(); ctx.setLineDash([]);
  }


  const pg = S.pending_goal;
  if (pg) {
    const last = pg.kind === 'path' ? pg.points[pg.points.length - 1] : pg;
    if (pg.kind === 'path' && pg.points.length > 1) {
      ctx.beginPath();
      pg.points.forEach((p, i) => (i ? ctx.lineTo(w2sx(p.x), w2sy(p.y))
                                     : ctx.moveTo(w2sx(p.x), w2sy(p.y))));
      ctx.strokeStyle = 'rgba(143,208,255,.8)'; ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]); ctx.stroke(); ctx.setLineDash([]);
    }
    const gx = w2sx(last.x), gy = w2sy(last.y);
    ctx.beginPath();
    ctx.arc(gx, gy, 9 + 2 * Math.sin(performance.now() / 260), 0, Math.PI * 2);
    ctx.strokeStyle = '#8fd0ff'; ctx.lineWidth = 2;
    ctx.setLineDash([3, 3]); ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath(); ctx.arc(gx, gy, 2.5, 0, Math.PI * 2);
    ctx.fillStyle = '#8fd0ff'; ctx.fill();
  }


  if (S.goal) {
    const gx = w2sx(S.goal.x), gy = w2sy(S.goal.y);
    ctx.beginPath(); ctx.arc(gx, gy, 7, 0, Math.PI * 2);
    ctx.strokeStyle = '#3ddc84'; ctx.lineWidth = 2; ctx.stroke();
    ctx.beginPath(); ctx.moveTo(gx - 10, gy); ctx.lineTo(gx + 10, gy);
    ctx.moveTo(gx, gy - 10); ctx.lineTo(gx, gy + 10);
    ctx.strokeStyle = 'rgba(61,220,132,.6)'; ctx.lineWidth = 1; ctx.stroke();
  }


  if (S.pose) {
    const x = w2sx(S.pose.x), y = w2sy(S.pose.y);
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(-S.pose.yaw);
    ctx.beginPath();
    ctx.moveTo(11, 0); ctx.lineTo(-7, 7); ctx.lineTo(-4, 0); ctx.lineTo(-7, -7);
    ctx.closePath();
    ctx.fillStyle = '#4da3ff'; ctx.fill();
    ctx.restore();
    ctx.beginPath(); ctx.arc(x, y, 13, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(77,163,255,.35)'; ctx.lineWidth = 1; ctx.stroke();
  }

  drawHover(r);
  drawLegend(r);
  requestAnimationFrame(draw);
}


const LEGEND = [
  ['robot',  '#4da3ff', 'Robot'],
  ['box',    '#96a0b4', 'Furniture'],
  ['box',    '#ffb020', 'Robot wants to move this'],
  ['box',    '#3ddc84', 'Just moved'],
  ['goal',   '#3ddc84', 'Destination'],
  ['line',   '#4da3ff', 'Planned route'],
];
let legendOpen = true;
let legendBox = null;

function drawLegend(r) {
  ctx.save();
  ctx.font = '11px ui-sans-serif, system-ui, sans-serif';
  const pad = 9, lh = 15, sw = 16;
  const title = legendOpen ? 'Legend  \u2013' : 'Legend  +';
  const rows = legendOpen ? LEGEND : [];
  let wMax = ctx.measureText(title).width;
  rows.forEach((L) => { wMax = Math.max(wMax, sw + ctx.measureText(L[2]).width); });
  const bw = wMax + pad * 2;
  const bh = pad * 2 + lh * (rows.length + 1) - (legendOpen ? 2 : 4);
  const bx = 10, by = r.height - bh - 10;
  legendBox = { x: bx, y: by, w: bw, h: bh };

  ctx.fillStyle = 'rgba(16,19,26,.88)';
  ctx.strokeStyle = '#2a2f3c'; ctx.lineWidth = 1;
  roundRect(bx, by, bw, bh, 8); ctx.fill(); ctx.stroke();

  ctx.fillStyle = '#9aa1b1';
  ctx.textBaseline = 'middle';
  ctx.fillText(title, bx + pad, by + pad + 5);

  rows.forEach((L, i) => {
    const cy = by + pad + lh * (i + 1) + 5;
    const cx = bx + pad + 6;
    ctx.strokeStyle = L[1]; ctx.fillStyle = L[1]; ctx.lineWidth = 1.5;
    if (L[0] === 'box') {
      ctx.beginPath(); ctx.rect(cx - 6, cy - 4, 12, 8);
      ctx.globalAlpha = .3; ctx.fill(); ctx.globalAlpha = 1; ctx.stroke();
    } else if (L[0] === 'robot') {
      ctx.save(); ctx.translate(cx, cy);
      ctx.beginPath(); ctx.moveTo(6, 0); ctx.lineTo(-4, 4);
      ctx.lineTo(-2, 0); ctx.lineTo(-4, -4); ctx.closePath();
      ctx.fill(); ctx.restore();
    } else if (L[0] === 'goal') {
      ctx.beginPath(); ctx.arc(cx, cy, 4, 0, Math.PI * 2); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(cx - 6, cy); ctx.lineTo(cx + 6, cy);
      ctx.moveTo(cx, cy - 6); ctx.lineTo(cx, cy + 6);
      ctx.globalAlpha = .6; ctx.stroke(); ctx.globalAlpha = 1;
    } else {
      ctx.beginPath(); ctx.moveTo(cx - 6, cy); ctx.lineTo(cx + 6, cy);
      ctx.lineWidth = 2; ctx.stroke();
    }
    ctx.fillStyle = '#9aa1b1';
    ctx.fillText(L[2], bx + pad + sw, cy);
  });
  ctx.restore();
}

function roundRect(x, y, w, h, rad) {
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

function drawHover(r) {
  const o = S.hover;
  if (!o) return;
  const px = w2sx(o.x), py = w2sy(o.y);
  const rr = Math.max(2.5, o.r * VIEW.s);
  ctx.save();
  ctx.beginPath(); ctx.arc(px, py, rr + 3, 0, Math.PI * 2);
  ctx.strokeStyle = '#e7e9ee'; ctx.lineWidth = 1; ctx.stroke();
  ctx.font = '11px ui-sans-serif, system-ui, sans-serif';
  ctx.textBaseline = 'middle';
  const label = `${o.name}  ${o.x.toFixed(1)}, ${o.y.toFixed(1)}`;
  const desc = wrapText(o.desc || '', 34, 2);
  ctx.font = 'bold 11px ui-sans-serif, system-ui, sans-serif';
  let tw = ctx.measureText(label).width;
  ctx.font = '11px ui-sans-serif, system-ui, sans-serif';
  desc.forEach((d) => { tw = Math.max(tw, ctx.measureText(d).width); });
  tw += 12;
  const th = 18 + desc.length * 13;
  let tx = px + rr + 7, ty = py - 9;
  if (tx + tw > r.width) tx = px - rr - 7 - tw;
  if (tx < 0) tx = 0;
  if (ty + th > r.height) ty = r.height - th;
  if (ty < 0) ty = 0;
  ctx.fillStyle = 'rgba(16,19,26,.95)'; ctx.strokeStyle = '#3a4152';
  roundRect(tx, ty, tw, th, 5); ctx.fill(); ctx.stroke();
  ctx.fillStyle = '#e7e9ee';
  ctx.font = 'bold 11px ui-sans-serif, system-ui, sans-serif';
  ctx.fillText(label, tx + 6, ty + 9);
  ctx.font = '11px ui-sans-serif, system-ui, sans-serif';
  ctx.fillStyle = '#9aa1b1';
  desc.forEach((d, i) => ctx.fillText(d, tx + 6, ty + 22 + i * 13));
  ctx.restore();
}

function wrapText(str, perLine, maxLines) {
  if (!str) return [];
  const words = str.split(/\s+/);
  const lines = [];
  let cur = '';
  for (const w of words) {
    if ((cur + ' ' + w).trim().length > perLine) {
      lines.push(cur.trim());
      cur = w;
      if (lines.length === maxLines) break;
    } else cur = (cur + ' ' + w).trim();
  }
  if (lines.length < maxLines && cur) lines.push(cur.trim());
  if (lines.length === maxLines && words.join(' ').length > lines.join(' ').length)
    lines[maxLines - 1] = lines[maxLines - 1].replace(/.{2}$/, '\u2026');
  return lines;
}

function objectAt(px, py) {
  if (!S.scene) return null;
  let best = null, bestD = 1e9;
  for (const o of S.objects.values()) {
    const dx = px - w2sx(o.x), dy = py - w2sy(o.y);
    const a = -(o.yaw || 0);
    const lx = dx * Math.cos(a) + dy * Math.sin(a);
    const ly = -dx * Math.sin(a) + dy * Math.cos(a);
    const hw = Math.max(5, (o.w || o.r * 2) * VIEW.s / 2) + 3;
    const hl = Math.max(5, (o.l || o.r * 2) * VIEW.s / 2) + 3;
    if (Math.abs(lx) > hw || Math.abs(ly) > hl) continue;
    const d = Math.hypot(dx, dy);
    if (d < bestD) { best = o; bestD = d; }
  }
  return best;
}


let dragging = false, dragMoved = false;

cv.addEventListener('pointerleave', () => { S.hover = null; });

cv.addEventListener('pointerdown', (e) => {
  if (!S.scene) return;
  const r = cv.getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  if (legendBox && mx >= legendBox.x && mx <= legendBox.x + legendBox.w
      && my >= legendBox.y && my <= legendBox.y + legendBox.h) {
    legendOpen = !legendOpen;
    return;
  }
  dragging = true; dragMoved = false;
  S.draft = [{ px: e.clientX - r.left, py: e.clientY - r.top }];
  cv.setPointerCapture(e.pointerId);
});

cv.addEventListener('pointermove', (e) => {
  const rr = cv.getBoundingClientRect();
  if (!dragging) {
    const mx = e.clientX - rr.left, my = e.clientY - rr.top;
    S.hover = objectAt(mx, my);
    const onLegend = legendBox && mx >= legendBox.x && mx <= legendBox.x + legendBox.w
                     && my >= legendBox.y && my <= legendBox.y + legendBox.h;
    cv.style.cursor = onLegend ? 'pointer' : (S.hover ? 'help' : 'crosshair');
    return;
  }
  const r = cv.getBoundingClientRect();
  const p = { px: e.clientX - r.left, py: e.clientY - r.top };
  const last = S.draft[S.draft.length - 1];
  if (Math.hypot(p.px - last.px, p.py - last.py) < 3) return;
  S.draft.push(p);
  if (S.draft.length > 3) dragMoved = true;
});

cv.addEventListener('pointerup', (e) => {
  if (!dragging) return;
  dragging = false;
  const pts = S.draft || [];
  S.draft = null;
  if (!pts.length) return;
  if (!dragMoved) {
    const w = s2w(pts[0].px, pts[0].py);
    armGoal({ kind: 'goal', x: +w.x.toFixed(3), y: +w.y.toFixed(3) });
  } else {
    const world = pts.map((p) => {
      const w = s2w(p.px, p.py);
      return { x: +w.x.toFixed(3), y: +w.y.toFixed(3) };
    });
    armGoal({ kind: 'path', points: world });
  }
});


function armGoal(p) {
  S.pending_goal = p;
  const bar = $('goalBar');
  const last = p.kind === 'path' ? p.points[p.points.length - 1] : p;
  const d = S.pose ? Math.hypot(last.x - S.pose.x, last.y - S.pose.y) : null;
  $('goalText').innerHTML = p.kind === 'path'
    ? `Route of <b>${p.points.length}</b> points, ending
       <b>${last.x.toFixed(1)}, ${last.y.toFixed(1)}</b>`
       + (d !== null ? ` · ${d.toFixed(1)} m away` : '')
    : `Send the robot to <b>${p.x.toFixed(1)}, ${p.y.toFixed(1)}</b>`
       + (d !== null ? ` · ${d.toFixed(1)} m away` : '')
       + (goalIsBlocked(p) ? ' · <i>that spot is occupied</i>' : '');
  bar.hidden = false;
  $('btnGo').focus();
}

function goalIsBlocked(p) {
  const g = S.floor;
  if (!g || !g.bits) return false;
  const c = Math.floor((p.x - g.minx) / g.res);
  const r = Math.floor((p.y - g.miny) / g.res);
  if (c < 0 || r < 0 || c >= g.nx || r >= g.ny) return true;
  return !!g.bits[r * g.nx + c];
}

function cancelGoal() {
  S.pending_goal = null;
  $('goalBar').hidden = true;
}

function commitGoal() {
  const p = S.pending_goal;
  if (!p) return;
  if (p.kind === 'path') send('set_path', { points: p.points });
  else send('set_goal', { x: p.x, y: p.y });
  cancelGoal();
}

document.addEventListener('keydown', (e) => {
  if (!S.pending_goal) return;
  if (e.key === 'Escape') { cancelGoal(); e.preventDefault(); }
  if (e.key === 'Enter') { commitGoal(); e.preventDefault(); }
});

$('btnStop').onclick = () => send('stop');
$('btnUndo').onclick = () => send('undo');
$('btnGo').onclick = commitGoal;
$('btnCancelGoal').onclick = cancelGoal;
$('btnClear').onclick = () => { S.draft = null; cancelGoal(); send('stop'); };
$('selView').onchange = (e) => send('set_view', { view: e.target.value });

document.querySelectorAll('input[name=aut]').forEach((el) => {
  el.onchange = () => { S.autonomy = el.value; send('set_autonomy', { level: el.value }); };
});
function setAutonomyUI(level) {
  S.autonomy = level;
  const el = document.querySelector(`input[name=aut][value="${level}"]`);
  if (el) el.checked = true;
}

window.addEventListener('resize', fitCanvas);
new ResizeObserver(fitCanvas).observe(cv);
setInterval(() => send('ping'), 20000);

fitCanvas();
connect();
requestAnimationFrame(draw);
