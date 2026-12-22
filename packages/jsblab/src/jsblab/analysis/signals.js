// VIS-019–026. Live version of the jsblab signal workspace prototype.
// Signal metadata is never inserted as markup. Only numeric plot coordinates
// and palette constants are used to construct SVG paths.
'use strict';
const $ = x => document.getElementById(x);
const el = (tag, cls, text) => {
  let t = document.createElement(tag);
  if (cls) t.className = cls;
  if (text !== undefined) t.textContent = text;
  return t
};
const palette =
    ['#1767cb', '#d66313', '#00877e', '#8055bc', '#d54165', '#4a7926'];
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const fmt = v => !Number.isFinite(v) ? '—' :
    v === 0                          ? '0' :
    Math.abs(v) < 0.0001             ? v.toExponential(2) :
                                       String(+v.toPrecision(6));
const ts = v => v.toFixed(hi - lo < 1 ? 4 : 2);
function notice(msg) {
  $('msg').textContent = msg;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => $('msg').textContent = '', 3800)
}
function idx(t) {
  let a = 0, b = N - 1;
  while (a < b) {
    let m = (a + b) >> 1;
    if (T[m] < t)
      a = m + 1;
    else
      b = m
  }
  return a && t - T[a - 1] < T[a] - t ? a - 1 : a
}
function setLock(v) {
  lock = v;
  $('mode').textContent = v ? 'Unlock cursor' : 'Lock cursor';
  $('mode').setAttribute('aria-pressed', String(v))
}

const T = [], S = new Map(), cell = new Map();
const openGroups = new Set(['Attitude', 'Position and velocity', 'Targets']);
const rlGroups = new Set([
  'Targets', 'Observations', 'Actions', 'Processed actions', 'Clipping',
  'Reward', 'Reward rates', 'Metrics'
]);
const groupLabel = group => rlGroups.has(group) ? 'RL ' + group : group;
let N = 0, rows = [[]], active = 0, cursor = 0, lo = 0, hi = 1;
let lock = false, drag = null, noticeTimer, sequence = 0, hovering = false;
let comparisons = [], customLayout = false;
let resets = new Set();

function defaultLayout() {
  if (!S.size) return;
  customLayout = false;
  const find =
      name => [...S.values()]
                  .find(d => d.group !== 'Observations' && d.name === name)
                  ?.id;
  rows = comparisons.length ?
      comparisons.map(pair => [pair.target, pair.feedback]) :
      [['Roll', 'Pitch'], ['Height above NED origin'], ['True airspeed']]
          .map(names => names.map(find).filter(id => id !== undefined))
          .filter(row => row.length);
  if (!rows.length) rows = [[0]];
  active = 0;
  render();
}
function tree() {
  const query = $('search').value.toLowerCase().trim(), box = $('tree'),
        prev = box.scrollTop;
  box.replaceChildren();
  cell.clear();
  const groups = new Map();
  // Keep each channel in its original group. Search reveals the related
  // channels without adding aliases or a second signal tree.
  const rlOnly = query === 'rl';
  const matches = d => rlOnly ? rlGroups.has(d.group) :
      [groupLabel(d.group), d.name, d.unit].join(' ').toLowerCase().includes(query);
  const related = new Set();
  if (query && !rlOnly) {
    for (const pair of comparisons) {
      const ids =
          [pair.target, pair.feedback, pair.error].filter(id => S.has(id));
      if (pair.title.toLowerCase().includes(query) ||
          ids.some(id => matches(S.get(id))))
        ids.forEach(id => related.add(id));
    }
  }
  for (const d of S.values()) {
    if (query && !related.has(d.id) && !matches(d)) continue;
    if (!groups.has(d.group)) groups.set(d.group, []);
    groups.get(d.group).push(d)
  }
  for (const [name, list] of groups) {
    const wrap = el('details'), sum = el('summary', null, groupLabel(name));
    sum.append(el('small', null, list.length));
    wrap.append(sum);
    wrap.open = !!query || openGroups.has(name);
    wrap.ontoggle = () => {
      if (!query && wrap.isConnected) {
        if (wrap.open)
          openGroups.add(name);
        else
          openGroups.delete(name)
      }
    };
    for (const d of list) {
      const b =
          el('button', 'item' + (rows[active].includes(d.id) ? ' on' : ''));
      b.title = [d.name, d.unit, groupLabel(d.group)].filter(Boolean).join(' · ');
      b.draggable = true;
      b.ondragstart = e => {
        e.dataTransfer.setData('text/plain', String(d.id));
        e.dataTransfer.effectAllowed = 'copy'
      };
      b.onclick = () => add(d.id, active);
      let v = el('b', null, fmt(d.v[cursor]));
      cell.set(d.id, v);
      const label = el('span', null, d.name);
      if (d.unit) label.append(el('small', null, d.unit));
      b.append(el('i', null, '⠿'), label, v);
      wrap.append(b)
    }
    box.append(wrap)
  }
  if (!groups.size) box.append(el('div', 'tips', 'No matching signals'));
  box.scrollTop = prev
}
function add(id, k) {
  if (!S.has(id)) return;
  document.querySelector('aside').classList.remove('open');
  let a = rows[k];
  if (a && a.includes(id)) {
    notice('Already on this chart');
    return
  }
  if (a && a.length && S.get(a[0]).unit !== S.get(id).unit) {
    notice('Different units. Added a new chart.');
    k = rows.length
  }
  if (k === rows.length) rows.push([]);
  customLayout = true;
  rows[k].push(id);
  active = k;
  render();
  document.querySelector('.focus').scrollIntoView({block: 'nearest'})
}
function drop(target, k) {
  target.ondragover = e => {
    e.preventDefault();
    target.classList.add('over')
  };
  target.ondragleave = e => {
    if (!target.contains(e.relatedTarget)) target.classList.remove('over')
  };
  target.ondrop = e => {
    e.preventDefault();
    target.classList.remove('over');
    let id = e.dataTransfer.getData('text/plain');
    if (/^\d+$/.test(id)) add(+id, k)
  }
}
function focusLane(k) {
  if (k !== active) {
    active = k;
    document.querySelectorAll('.lane').forEach(
        (item, i) => item.classList.toggle('focus', i === k));
    tree()
  }
}
let graphs = [];
function render() {
  if (!N) return;
  tree();
  graphs = [];
  const stack = $('stack');
  stack.querySelectorAll('.lane').forEach(a => a.remove());
  rows.forEach((ids, k) => {
    let lane = el('div', 'lane' + (k === active ? ' focus' : '')),
        header = el('div', 'head');
    lane.append(header);
    stack.append(lane);
    drop(lane, k);
    lane.onpointerdown = () => focusLane(k);
    header.append(el('span', 'idx', String(k + 1).padStart(2, '0')));
    const pair = comparisons.find(
        p => ids.includes(p.target) && ids.includes(p.feedback));
    let keys = [];
    ids.forEach((id, i) => {
      let d = S.get(id), tag = el('span', 'key'), v = el('b'),
          rm = el('button', null, '×');
      tag.style.color = palette[i % palette.length];
      tag.classList.toggle('target', d.group === 'Targets');
      tag.title = groupLabel(d.group) + ' · ' + d.name;
      rm.title = 'Remove ' + d.name;
      rm.onclick = () => {
        customLayout = true;
        ids.splice(i, 1);
        render()
      };
      tag.append(el('i'), el('span', null, d.name), v, rm);
      keys.push(v);
      header.append(tag)
    });
    // Show the task's own signed error at the shared cursor. A third curve
    // would compress the scale of the two values being compared.
    let errorLabel;
    if (pair && S.has(pair.error) && !ids.includes(pair.error)) {
      errorLabel = el('b', 'error-value');
      header.append(errorLabel);
    }
    const del = el('button', null, '✕');
    del.title = 'Close chart';
    del.onclick = () => {
      customLayout = true;
      rows.splice(k, 1);
      if (!rows.length) rows.push([]);
      active = Math.min(k, rows.length - 1);
      render()
    };
    header.append(
        el('span', 'unit', ids.length ? S.get(ids[0]).unit : ''), del);
    if (!ids.length) {
      lane.append(
          el('div', 'empty', 'Drop a signal here or pick one from the list'));
      return
    }
    const plot = el('div', 'plot');
    lane.append(plot);
    graphs.push({plot, keys, ids, errorLabel, error: S.get(pair?.error)});
    bind(plot, k)
  });
  drop($('new'), rows.length);
  redraw()
}

function redraw() {
  if (!N || document.body.dataset.view === 'scene') return;
  const x = t => (t - lo) / (hi - lo) * 1000;
  const a = Math.max(0, idx(lo) - 1), b = Math.min(N - 1, idx(hi) + 1);
  $('period').textContent = ts(lo) + ' – ' + ts(hi) + ' s';
  for (const g of graphs) {
    const {plot, ids} = g;
    plot.replaceChildren();
    let min = Infinity, max = -Infinity;
    for (const id of ids) {
      const v = S.get(id).v;
      for (let i = a; i <= b; i++)
        if (Number.isFinite(v[i])) {
          min = Math.min(min, v[i]);
          max = Math.max(max, v[i])
        }
    }
    if (!Number.isFinite(min)) {
      min = 0;
      max = 1
    }
    const pad = (max - min) * .08 || Math.abs(min) * .05 || 1;
    min -= pad;
    max += pad;
    g.y = v => 100 - (v - min) / (max - min) * 100;
    let svg =
        '<svg viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true">';
    const count = clamp(Math.floor(plot.clientWidth / 85), 2, 5);
    for (let i = 0; i <= count; i++) {
      const pos = i / count;
      svg += '<path d="M' + pos * 1000 +
          ' 0V100" stroke="#e4eaf0" vector-effect="non-scaling-stroke"/>';
      let label = el('span', 'x', ts(lo + pos * (hi - lo)));
      label.style.left = pos * 100 + '%';
      plot.append(label)
    }
    for (let i = 0; i < 3; i++) {
      const v = max - (max - min) * i / 2, y = g.y(v);
      svg += '<path d="M0 ' + y +
          'H1000" stroke="#dce5ed" vector-effect="non-scaling-stroke"/>';
      let label = el('span', 'y', fmt(v));
      label.style.top = y + '%';
      plot.append(label)
    }
    for (const i of resets) {
      if (T[i] < lo || T[i] > hi) continue;
      svg += '<path d="M' + x(T[i]) +
          ' 0V100" stroke="#b45309" stroke-dasharray="4 3" vector-effect="non-scaling-stroke"><title>Episode reset</title></path>';
    }
    g.dots = [];
    let targets = '';
    ids.forEach((id, j) => {
      const d = S.get(id), color = palette[j % palette.length];
      let path = '', move = true;
      for (let i = a; i <= b; i++) {
        if (!Number.isFinite(d.v[i])) {
          move = true;
          continue
        }
        path += (move || resets.has(i) ? 'M' : 'L') + x(T[i]).toFixed(2) + ' ' +
            g.y(d.v[i]).toFixed(3);
        move = false;
      }
      const line = '<path d="' + path + '" stroke="' + color +
          '" stroke-linejoin="round" fill="none" stroke-width="2" vector-effect="non-scaling-stroke"/>';
      if (d.group === 'Targets')
        targets += '<g stroke-dasharray="7 5">' + line + '</g>';
      else
        svg += line;
      let dot = el('div', 'dot');
      dot.style.color = color;
      dot.style.background = color;
      g.dots.push(dot)
    });
    plot.insertAdjacentHTML('afterbegin', svg + targets + '</svg>');
    g.hair = el('div', 'hair');
    plot.append(g.hair, ...g.dots)
  }
  paint()
}

function paint() {
  if (!N) return;
  $('stamp').textContent = ts(T[cursor]) + ' s';
  for (const [id, node] of cell) node.textContent = fmt(S.get(id).v[cursor]);
  for (const g of graphs) {
    if (!g.hair) continue;
    if (g.errorLabel)
      g.errorLabel.textContent = g.error.name + ' ' + fmt(g.error.v[cursor]);
    const pos = (T[cursor] - lo) / (hi - lo),
          off = pos < -.000001 || pos > 1.000001;
    g.hair.hidden = off;
    g.hair.style.left = pos * 100 + '%';
    g.ids.forEach((id, i) => {
      const value = S.get(id).v[cursor], dot = g.dots[i];
      g.keys[i].textContent = fmt(value);
      dot.hidden = off || !Number.isFinite(value);
      if (!dot.hidden) {
        dot.style.left = pos * 100 + '%';
        dot.style.top = g.y(value) + '%'
      }
    });
  }
}
function range(start, span) {
  const all = Math.max(T[N - 1] - T[0], .001);
  span = clamp(span, Math.min(all, 2 * all / Math.max(N - 1, 1)), all);
  lo = clamp(start, T[0], T[0] + all - span);
  hi = lo + span;
  redraw()
}
function liveWindow() {
  if (!N) return;
  const span = Number($('span').value);
  lo = span ? Math.max(T[0], T[N - 1] - span) : T[0];
  hi = Math.max(T[N - 1], lo + Math.min(span || 1, 1));
  redraw()
}
function zoom(factor, p) {
  if (N < 2) return;
  $('follow').checked = false;
  const width = hi - lo;
  range(lo + p * width * (1 - factor), factor * width)
}
function bind(p, k) {
  const ratio = e =>
      clamp((e.clientX - p.getBoundingClientRect().left) / p.clientWidth, 0, 1);
  p.onwheel = e => {
    e.preventDefault();
    zoom(e.deltaY > 0 ? 1.28 : 1 / 1.28, ratio(e))
  };
  p.onpointerdown = e => {
    if (e.button !== 0) return;
    focusLane(k);
    p.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, start: lo, pan: false }
  };
  p.onpointermove = e => {
    if (drag) {
      let dx = e.clientX - drag.x;
      if (Math.abs(dx) > 3) drag.pan = true;
      if (drag.pan) {
        $('follow').checked = false;
        p.classList.add('dragging');
        range(drag.start - dx / p.clientWidth * (hi - lo), hi - lo)
      }
    } else if (!lock) {
      hovering = true;
      cursor = idx(lo + ratio(e) * (hi - lo));
      paint()
    }
  };
  p.onpointerup = e => {
    if (drag && !drag.pan) {
      cursor = idx(lo + ratio(e) * (hi - lo));
      setLock(!lock);
      paint()
    }
    drag = null;
    p.classList.remove('dragging')
  };
  p.onpointercancel = () => {
    drag = null;
    p.classList.remove('dragging')
  };
  p.onpointerleave = () => {
    hovering = false;
    if (!lock) {
      cursor = N - 1;
      paint()
    }
  };
  p.ondblclick = () => {
    setLock(false);
    $('fit').click()
  }
}

$('mode').onclick = () => {
  setLock(!lock);
  if (!lock) {
    cursor = N - 1;
    paint()
  }
};
$('search').oninput = tree;
$('toggle').onclick = () =>
    document.querySelector('aside').classList.toggle('open');
$('fit').onclick = () => {
  $('span').value = '0';
  $('follow').checked = true;
  liveWindow()
};
$('span').onchange = () => {
  $('follow').checked = true;
  liveWindow()
};
$('follow').onchange = () => {
  if ($('follow').checked) liveWindow()
};
$('add').onclick = $('new').onclick = () => {
  if (!N) return;
  customLayout = true;
  rows.push([]);
  active = rows.length - 1;
  render();
  $('stack').scrollTop = $('stack').scrollHeight
};
$('reset').onclick = defaultLayout;

// A manual popover places our own HTML above dock clipping without moving
// Viser's canvas or depending on its React component names.
const viewer = parent.document;
const host = window.frameElement.parentElement;
const layout = viewer.createElement('style');
host.append(layout);
host.style.cssText =
    'position:fixed;inset:0;width:100vw;border:0;padding:0;margin:0;overflow:hidden;max-width:none;max-height:none;z-index:10000';
if (host.showPopover) host.showPopover();
const header = document.querySelector('nav');
const divider = $('divider');
let fraction = 0.5;
function resizeWorkspace() {
  const page = document.body.dataset.view;
  const split = page === 'split';
  const top = header.offsetHeight + 'px';
  const left = split ? Math.round(parent.innerWidth * fraction) : 0;
  const side = split ? parent.innerWidth - left : 0;
  host.style.height = page === 'scene' ? top : '100dvh';
  // Leave the entire header visible. Clip the lower left out of the overlay
  // so camera gestures and Playback clicks reach Viser underneath.
  host.style.clipPath = split ? `polygon(0 0, 100% 0, 100% 100%, ${
                                    left}px 100%, ${left}px ${top}, 0 ${top})` :
                                'none';
  $('workspace').style.marginLeft = left + 'px';
  // The stylesheet belongs to this widget and is removed with it.
  layout.textContent =
      'body:has(#jsblab-live) { box-sizing:border-box; padding-top:' + top +
      '; padding-right:' + side + 'px; }';
  divider.setAttribute('aria-valuenow', Math.round(fraction * 100));
}
function switchView(page) {
  document.body.dataset.view = page;
  document.querySelectorAll('#tabs button')
      .forEach(
          button => button.setAttribute(
              'aria-current', button.dataset.view === page ? 'page' : 'false'));
  if (page === 'split')
    resizeSplit(fraction);
  else
    resizeWorkspace();
  if (page !== 'scene') requestAnimationFrame(redraw);
}
function resizeSplit(value) {
  const minLeft = clamp(420 / parent.innerWidth, 0.2, 0.4);
  const maxLeft = 1 - clamp(310 / parent.innerWidth, 0.2, 0.4);
  fraction = clamp(value, minLeft, maxLeft);
  divider.setAttribute('aria-valuemin', Math.round(minLeft * 100));
  divider.setAttribute('aria-valuemax', Math.round(maxLeft * 100));
  resizeWorkspace();
}
let grip = 0;
divider.onpointerdown = event => {
  if (event.button !== 0) return;
  grip = event.clientX - divider.getBoundingClientRect().left;
  divider.setPointerCapture(event.pointerId);
};
divider.onpointermove = event => {
  if (!divider.hasPointerCapture(event.pointerId)) return;
  resizeSplit((event.clientX - grip) / parent.innerWidth);
};
divider.ondblclick = () => resizeSplit(0.5);
divider.onkeydown = event => {
  if (event.key === 'ArrowLeft')
    resizeSplit(fraction - 0.02);
  else if (event.key === 'ArrowRight')
    resizeSplit(fraction + 0.02);
  else if (event.key === 'Enter')
    resizeSplit(0.5);
  else
    return;
  event.preventDefault();
};
document.querySelectorAll('#tabs button')
    .forEach(button => button.onclick = () => switchView(button.dataset.view));
const chartResize = new ResizeObserver(redraw);
chartResize.observe($('app'));
function onViewerResize() {
  if (document.body.dataset.view === 'split') resizeSplit(fraction);
}
parent.addEventListener('resize', onViewerResize);
switchView('scene');

function receive(packet) {
  $('status').textContent = packet.paused ? 'Paused' : '● Live';
  $('status').classList.remove('stale');
  $('session').textContent =
      'Env ' + packet.env + ' · Episode ' + packet.episode;
  if (!packet.rows.length) return;
  const first = !S.size, oldSize = S.size;
  const selected = T[cursor];
  if (packet.replace) {
    T.length = 0;
    for (const d of S.values()) d.v.length = 0;
    setLock(false);
    hovering = false;
    drag = null;
    $('follow').checked = true
  }
  // Server columns are append-only. Earlier rows lack newly available terms.
  packet.columns.forEach(([group, name, unit], id) => {
    if (!S.has(id))
      S.set(id, {id, group, name, unit, v: Array(T.length).fill(null)})
  });
  for (const [, time, values] of packet.rows) {
    T.push(time);
    for (const d of S.values()) d.v.push(values[d.id] ?? null);
  }
  const excess = T.length - packet.capacity;
  if (excess > 0) {
    T.splice(0, excess);
    for (const d of S.values()) d.v.splice(0, excess)
  }
  N = T.length;
  sequence = packet.sequence;
  resets = new Set(packet.resets.map(seq => seq - packet.first));
  if (lock && selected < T[0]) setLock(false);
  cursor = (lock || hovering) && selected !== undefined ? idx(selected) : N - 1;
  $('source').textContent = 'Window ' + N + ' / ' + packet.capacity +
      ' · Sample ' + sequence +
      ' · Latest ' + T[N - 1].toFixed(3) + ' s';
  $('total').textContent = S.size + ' channels';
  const newPair = packet.comparisons.length !== comparisons.length;
  comparisons = packet.comparisons;
  if (first || (newPair && !customLayout))
    defaultLayout();
  else if (S.size !== oldSize)
    render();
  if ($('follow').checked)
    liveWindow();
  else
    range(lo, hi - lo);
}
// Viser coalesces GUI updates. Read only the changed blocks and wait for
// matching sequence numbers if metadata and data arrive in different frames.
let lastSeen = performance.now();
function readFeed() {
  const meta = viewer.getElementById('jsblab-meta');
  if (!meta) return;
  const packet = JSON.parse(meta.textContent);
  packet.replace = sequence < packet.first || sequence > packet.sequence;
  let next = packet.replace ? packet.first : sequence + 1;
  packet.rows = [];
  while (next <= packet.sequence) {
    const slot = Math.floor((next - 1) / packet.size) % packet.slots;
    const node = viewer.getElementById('jsblab-block-' + slot);
    if (!node) return;
    const before = next;
    for (const row of JSON.parse(node.textContent)) {
      if (row[0] === next && next <= packet.sequence) {
        packet.rows.push(row);
        next++;
      }
    }
    if (before === next) return;
  }
  receive(packet);
  lastSeen = performance.now();
}
let scheduled = false;
function scheduleRead() {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => {
    scheduled = false;
    readFeed();
  });
}
const changes = new MutationObserver(records => {
  for (const change of records) {
    for (const node of change.addedNodes) {
      if (node.id?.startsWith('jsblab-')) {
        scheduleRead();
        return;
      }
    }
  }
});
changes.observe(viewer.body, {childList: true, subtree: true});
window.addEventListener('pagehide', () => {
  changes.disconnect();
  chartResize.disconnect();
  parent.removeEventListener('resize', onViewerResize);
}, {once: true});
scheduleRead();
setInterval(() => {
  if (performance.now() - lastSeen > 6500) {
    $('status').textContent = 'Waiting for Viser';
    $('status').classList.add('stale');
  }
}, 2000);
