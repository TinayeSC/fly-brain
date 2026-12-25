// Replays recorded trials of the wiring benchmark, or follows a run in progress at #live.
// Data comes from benchmark/run.py: scene.json, results.json, <task>-<trial>-<kind>.json, map-<task>-<kind>.json
{
const $ = id => document.getElementById(id);
const LIVE = location.hash === '#live';
const STILL = matchMedia('(prefers-reduced-motion: reduce)').matches;
const KINDS = ['real', 'regions', 'random'];
const NAME = {real: 'Real wiring', regions: 'Shuffled, same regions', random: 'Shuffled, fully random'};
const ABOUT = {real: 'as measured in one fly', regions: 'right class and side, wrong cells', random: 'any cell to any cell'};
const INK = {real: '#5ff0e0', regions: '#ff8a7a', random: '#8e9bab'};
const TITLE = {side: 'Which side?', order: 'Which came first?', motion: 'Growing or shrinking?'};
const ASK = {
  side: '<b>A shadow looms on one side.</b> Can a readout tell left from right by watching only the neurons that leave the brain?',
  order: '<b>Two shadows, one on each side, one after the other.</b> Which came first?',
  motion: '<b>One shadow, either growing or the same thing played backwards.</b> The total is equal, only the timing differs.'};
const SPEEDS = [[1, 'Real time'], [.25, '¼ speed'], [.08, 'Slow']];
const TRAIL = 7;                                   // steps a spike stays visible

const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const words = s => new Uint16Array(bytes(s).buffer);
const get = f => fetch('data/' + f + '.json').then(r => { if (!r.ok) throw Error(f + ' ' + r.status); return r.json(); });
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
const pct = x => Math.round(x * 100) + '%';

let scene, results, task = 'side', trial, pick = 0, T = 0, playing = !STILL, speed = .25, map = false, yaw = 0, drag = null, turn = 0;
let live = null, gl, prog, loc, buffers = {}, dirty = true;
const cache = new Map(), maps = {};

const load = (t, i) => {
  const key = t + '-' + i;
  if (!cache.has(key)) {
    const p = Promise.all(KINDS.map(k => get(`${key}-${k}`).then(([d]) => {
      let at = 0; d.spikes = words(d.spikes);
      d.start = [0, ...d.frames.map(n => at += n)];
      return d;
    })));
    p.catch(() => cache.delete(key));
    cache.set(key, p);
    if (cache.size > 24) cache.delete(cache.keys().next().value);
  }
  return cache.get(key);
};

// ---- drawing the brains ----
const VERT = `attribute vec3 p;attribute float role,glow,know;uniform vec2 turn;uniform vec3 fit;uniform float px,mapOn;varying vec4 c;
void main(){float x=p.x*turn.x+p.y*turn.y;gl_Position=vec4(x*fit.x,p.z*fit.y+fit.z,0.,1.);
bool inL=role==1.,inR=role==2.,dn=role>=3.,gf=role==4.;
vec3 hue=inL?vec3(1.,.75,.3):inR?vec3(.7,.58,1.):dn?vec3(.55,1.,.95):vec3(.25,.55,.72);
float k=glow,size=1.3,a=.13;
if(mapOn>.5){k=clamp((know-3.5)/9.,0.,1.);hue=inL?vec3(1.,.75,.3):inR?vec3(.7,.58,1.):vec3(.5,1.,.92);a=.09;size+=k>0.?2.+3.*k:0.;a+=k>0.?.35+.6*k:0.;}
else if(inL||inR){a=.22+.78*k;size=1.7+2.6*k;}
else if(gf){a=.5+.5*k;size=3.+10.*k;hue=mix(hue,vec3(1.),k);}
else if(dn){a=.2+.8*k;size=1.6+2.8*k;}
else{a+=.38*k;size+=.7*k;}
gl_PointSize=size*px;c=vec4(hue*a,a);}`;
const FRAG = `precision mediump float;varying vec4 c;void main(){float r=length(gl_PointCoord-.5)*2.;if(r>1.)discard;gl_FragColor=c*(1.-r*r*.6);}`;

const setup = () => {
  gl = $('gl').getContext('webgl', {alpha: true, premultipliedAlpha: true, antialias: false});
  if (!gl) { $('note').textContent = 'This browser has WebGL turned off, so the brains can\'t be drawn. Guesses and scores still work.'; return; }
  prog = gl.createProgram();
  for (const [t, s] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, FRAG]]) {
    const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(sh));
    gl.attachShader(prog, sh);
  }
  gl.linkProgram(prog); gl.useProgram(prog);
  loc = Object.fromEntries(['turn', 'fit', 'px', 'mapOn'].map(n => [n, gl.getUniformLocation(prog, n)]));
  const n = scene.shown, raw = words(scene.pos), pos = new Float32Array(n * 3);
  // seen from above: fly's left on the left, head at the top
  for (let i = 0; i < n; i++) {
    pos[3 * i] = -(raw[3 * i] - 24060) / 65535;
    pos[3 * i + 1] = -(raw[3 * i + 1] - 14500) / 65535;
    pos[3 * i + 2] = -(raw[3 * i + 2] - 32768) / 65535;
  }
  scene.xyz = pos;
  const role = Float32Array.from(bytes(scene.role));
  scene.roles = role;
  buffer('p', pos, 3); buffer('role', role, 1);
  for (const k of KINDS) { buffer('glow' + k, new Float32Array(n), 1); buffer('know' + k, new Float32Array(n), 1); }
  gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.enable(gl.SCISSOR_TEST);
};
const buffer = (name, data, size) => { const b = gl.createBuffer(); buffers[name] = {b, size, data}; gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW); };
const upload = name => { const {b, data} = buffers[name]; gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferSubData(gl.ARRAY_BUFFER, 0, data); };
const use = (attr, name) => { const {b, size} = buffers[name], l = gl.getAttribLocation(prog, attr); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, size, gl.FLOAT, false, 0, 0); };

const paint = () => {
  if (!gl) return;
  const cv = $('gl'), ratio = Math.min(devicePixelRatio || 1, 2), box = cv.getBoundingClientRect();
  const w = Math.round(box.width * ratio), h = Math.round(box.height * ratio);
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  gl.scissor(0, 0, w, h); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
  const c = Math.cos(yaw), s = Math.sin(yaw);
  KINDS.forEach((k, i) => {
    const r = $('view-' + k).getBoundingClientRect(), scale = Math.min(r.height * 1.9, r.width * 2.5);
    const x = (r.left - box.left) * ratio, y = (box.bottom - r.bottom) * ratio;
    gl.viewport(x, y, r.width * ratio, r.height * ratio); gl.scissor(x, y, r.width * ratio, r.height * ratio);
    if (trial && !map) {
      const g = buffers['glow' + k].data, d = trial[i], now = Math.floor(T); g.fill(0);
      for (let q = Math.max(0, now - TRAIL); q <= Math.min(now, scene.steps - 1); q++) {
        const v = Math.exp(-(T - q) / 2);
        for (let e = d.start[q]; e < d.start[q + 1]; e++) { const j = d.spikes[e]; if (g[j] < v) g[j] = v; }
      }
      upload('glow' + k);
    }
    use('p', 'p'); use('role', 'role'); use('glow', 'glow' + k); use('know', 'know' + k);
    gl.uniform2f(loc.turn, c, s); gl.uniform3f(loc.fit, scale / r.width, scale / r.height, 0);
    gl.uniform1f(loc.px, ratio * Math.max(.8, Math.min(1.35, r.height / 330))); gl.uniform1f(loc.mapOn, map ? 1 : 0);
    gl.drawArrays(gl.POINTS, 0, scene.shown);
    if (k === 'real') for (const t of tags) {
      const px = (t.at[0] * c + t.at[1] * s) * scale / 2 + r.width / 2, py = r.height / 2 - t.at[2] * scale / 2;
      t.el.style.transform = `translate(${px + t.dx}px,${py + t.dy}px) translate(${t.align}%,-50%)`;
    }
  });
};
let tags = [];
const makeTags = () => {
  const centre = (...roles) => { const s = [0, 0, 0]; let n = 0; for (let i = 0; i < scene.shown; i++) if (roles.includes(scene.roles[i])) { n++; for (let a = 0; a < 3; a++) s[a] += scene.xyz[3 * i + a]; } return s.map(v => v / n); };
  tags = [['Left looming cells', centre(1), -14, 50, -85, 'var(--a)'], ['Right looming cells', centre(2), 14, 50, -15, 'var(--b)'], ['Giant fibers', centre(4), 0, 66, -50, 'var(--holo)']]
    .map(([text, at, dx, dy, align, ink]) => { const el = document.createElement('span'); el.className = 'tag'; el.textContent = text; el.style.color = ink; $('view-real').append(el); return {at, dx, dy, align, el}; });
};

// ---- panels ----
const panels = () => $('stage').insertAdjacentHTML('beforeend', KINDS.map(k => `<article class="net ${k}"><h3>${NAME[k]}</h3><p>${ABOUT[k]}</p>
<div class="view" id="view-${k}"></div><div class="says"><b id="says-${k}"></b><span id="score-${k}"></span></div>
<div class="belief"><i id="bar-${k}"></i></div><div class="ends"><span class="end0"></span><span class="end1"></span></div></article>`).join(''));

const verdicts = () => {
  const [a, b] = scene.tasks[task], w = Math.floor(T / scene.bin) - 1;
  KINDS.forEach((k, i) => {
    const d = trial[i], says = $('says-' + k), bar = $('bar-' + k);
    if (!d.belief) { says.textContent = 'Learning'; bar.style.width = 0; return; }
    const p = d.belief[Math.max(0, w)], seen = (w + 1) * scene.bin > scene.warm;
    if (!seen) { says.textContent = 'Waiting'; bar.style.width = 0; return; }
    bar.style.cssText = `background:var(--${p > .5 ? 'b' : 'a'});left:${Math.min(p, .5) * 100}%;width:${Math.abs(p - .5) * 100}%`;
    says.textContent = Math.abs(p - .5) < .1 ? 'Unsure' : `Says ${p > .5 ? b : a}, ${(p > .5) === !!d.label ? 'correct' : 'wrong'}`;
  });
};
const tallies = () => KINDS.forEach(k => {
  const el = $('score-' + k);
  if (LIVE) { const p = live && live[k]; el.textContent = !p ? '' : p.tested ? `${p.right} of ${p.tested} correct` : `trial ${p.trial + 1} of ${scene.train}`; return; }
  const runs = results.runs.filter(r => r.kind === k).map(r => r.tasks[task].answers);
  el.textContent = `${pct(mean(runs.flat()))} correct in ${runs.flat().length} trials`;
});

// ---- timeline ----
const Y = 56;
const track = () => {
  const w = $('track').clientWidth, d = trial[0].drive, X = s => s / scene.steps * w, end = scene.warm + scene.stim;
  const area = e => `M0 ${Y}` + d.map((v, s) => `L${X(s)} ${Y - v[e] * 46}L${X(s + 1)} ${Y - v[e] * 46}`).join('') + `L${w} ${Y}Z`;
  $('track').innerHTML = `<svg><path d="${area(0)}" fill="var(--a)" fill-opacity=".75"/><path d="${area(1)}" fill="var(--b)" fill-opacity=".75"/>
<path d="M0 ${Y}H${w}" stroke="rgba(255,255,255,.3)"/><text x="0" y="${Y + 17}">rest</text><text x="${X(scene.warm)}" y="${Y + 17}">shadow</text><text x="${X(end)}" y="${Y + 17}">silence</text>
<g id="head"><path d="M0 0V${Y}" stroke="#fff" stroke-width="2"/><circle r="6" fill="#fff"/></g></svg>`;
  $('track').setAttribute('aria-valuemax', scene.steps * 20);
};
const tick = () => {
  const w = $('track').clientWidth, h = $('head');
  if (h) h.setAttribute('transform', `translate(${T / scene.steps * w} 0)`);
  $('track').setAttribute('aria-valuenow', Math.round(T * 20));
  if (trial) verdicts();
};
const buttons = (id, list, on, act) => { $(id).innerHTML = list.map(([v, text]) => `<button id="${id}-${String(v).replace('.', '_')}" aria-pressed="${v === on}">${text}</button>`).join(''); [...$(id).children].forEach((b, i) => b.onclick = () => act(list[i][0])); };

const controls = () => {
  if (!LIVE) buttons('tasks', Object.keys(TITLE).map(k => [k, TITLE[k]]), task, t => { task = t; pick = 0; open(); });
  buttons('speeds', SPEEDS, speed, s => { speed = s; controls(); });
  const list = LIVE ? [] : Array.from({length: results.recorded_trials}, (_, i) => [i, 'Trial ' + (i + 1)]);
  if (!LIVE) list.push(['map', 'Who knows the answer']);
  buttons('trials', list, map ? 'map' : pick, v => { if (v === 'map') { map = !map; } else { map = false; pick = v; playing = !STILL; } open(v === 'map'); });
  $('play').innerHTML = playing ? '<svg viewBox="0 0 20 20"><path d="M3 2h5v16H3zM12 2h5v16h-5z"/></svg>' : '<svg viewBox="0 0 20 20"><path d="M4 1l14 9-14 9z"/></svg>';
};
const note = () => {
  if (LIVE) { $('note').textContent = 'Live: each trial appears as soon as all three networks have finished computing it. Readouts learn for 100 trials, then are tested on 60.'; return; }
  if (!map) { $('note').innerHTML = 'Recorded from the first test trials of run 1, none left out. Gold is the left eye’s cells, violet the right’s; cyan points are neurons leaving the brain. Drag a brain to turn it.'; return; }
  const n = k => Math.round(mean(results.runs.filter(r => r.kind === k).map(r => r.tasks[task].informative))).toLocaleString('en');
  $('note').textContent = `Bright neurons fire differently for the two answers in the last 100 ms of the shadow. Beyond the cells being pushed, that is ${n('real')} neurons in the real brain, ${n('regions')} with regions kept and ${n('random')} when fully random (average of all runs, |t| above 5).`;
};
let asked = 0;
const open = async keep => {
  const mine = ++asked;
  controls(); note(); tallies();
  $('ask').innerHTML = ASK[task];
  document.querySelectorAll('.end0').forEach(e => e.textContent = scene.tasks[task][0]);
  document.querySelectorAll('.end1').forEach(e => e.textContent = scene.tasks[task][1]);
  try {
    const got = await load(task, scene.train + pick);
    if (map && gl && !maps[task]) maps[task] = await Promise.all(KINDS.map(k => get(`map-${task}-${k}`).then(([m]) => Float32Array.from(bytes(m.t10), v => v / 10))));
    if (mine !== asked) return;
    trial = got;
    if (map && gl) KINDS.forEach((k, i) => { buffers['know' + k].data.set(maps[task][i]); upload('know' + k); });
    if (!keep) T = STILL ? scene.warm + scene.stim : 0;
    track(); tick(); dirty = true;
    if (pick + 1 < results.recorded_trials) load(task, scene.train + pick + 1).catch(() => {});
  } catch (e) { if (mine === asked) $('note').textContent = 'This recording did not load (' + e.message + '). Pick the trial again to retry.'; }
};

// ---- results ----
const charts = () => {
  const {runs, during, after, first_window_ms: t0, window_ms: dt} = results, tasks = Object.keys(TITLE);
  const acc = (t, k) => runs.filter(r => r.kind === k).map(r => r.tasks[t].accuracy);
  const at = (t, k, w) => mean(acc(t, k).map(a => a[w]));
  $('charts').innerHTML = tasks.map(t => `<div><h3>${TITLE[t]}</h3><svg id="chart-${t}" role="img" aria-label="Accuracy over time for ${TITLE[t]}"></svg>
<dl><dt class="h">correct answers</dt><dd class="h">during</dd><dd class="h">just after</dd>${KINDS.map(k => `<dt style="color:${INK[k]}">${NAME[k]}</dt><dd>${pct(at(t, k, during))}</dd><dd>${pct(at(t, k, after))}</dd>`).join('')}
<dt class="h">average firing rate</dt><dd class="h" style="grid-column:2/-1">${KINDS.map(k => mean(runs.filter(r => r.kind === k).map(r => r.tasks[t].rate_hz)).toFixed(1)).join(' / ')} Hz</dd></dl></div>`).join('');
  const draw = () => tasks.forEach(t => {
    const svg = $('chart-' + t), w = svg.clientWidth, n = acc(t, 'real')[0].length, L = 38, B = 200;
    const X = i => L + (i + .5) / n * (w - L), Yv = v => B - (v - .3) / .7 * (B - 12), edge = ms => L + (ms - t0) / dt / n * (w - L);
    const end = (during + 1) * dt + t0;
    svg.innerHTML = `<rect x="${edge(0)}" y="12" width="${edge(end) - edge(0)}" height="${B - 12}" fill="rgba(255,255,255,.06)"/><text x="${edge(0) + 6}" y="${B - 6}">shadow on</text>`
      + [.5, 1].map(v => `<path d="M${L} ${Yv(v)}H${w}" stroke="rgba(255,255,255,.18)" ${v === .5 ? 'stroke-dasharray="4 4"' : ''}/><text x="0" y="${Yv(v) + 4}">${pct(v)}</text>`).join('')
      + `<text x="${edge(0)}" y="${B + 20}" text-anchor="middle">0</text><text x="${edge(end)}" y="${B + 20}" text-anchor="middle">${end} ms</text>`
      + KINDS.slice().reverse().map(k => { const a = acc(t, k), up = a[0].map((_, i) => Math.max(...a.map(r => r[i]))), lo = a[0].map((_, i) => Math.min(...a.map(r => r[i])));
        return `<path d="M${up.map((v, i) => X(i) + ' ' + Yv(v)).join('L')}L${lo.map((v, i) => X(i) + ' ' + Yv(v)).reverse().join('L')}Z" fill="${INK[k]}" opacity=".16"/><path d="M${up.map((_, i) => X(i) + ' ' + Yv(mean(a.map(r => r[i])))).join('L')}" fill="none" stroke="${INK[k]}" stroke-width="2.5" stroke-linejoin="round"/>`; }).join('');
  });
  const ro = new ResizeObserver(draw); ro.observe($('charts'));
  const during3 = k => tasks.map(t => pct(at(t, k, during)));
  const [side, order, motion] = during3('regions');
  $('finding').textContent = 'The real wiring answers almost every trial correctly. Fully random wiring only guesses.';
  $('reading').textContent = `The shuffle that keeps regions is the telling one. It still knows which side (${side}) and which came first (${order}), so broad anatomy is enough for those. It fails on growing or shrinking (${motion}, where guessing gets 50%), so that answer needs the right cells connected to each other. Lines average ${runs.length / 3} runs of ${results.test} test trials, and bands show the best and worst run. “During” is the last 100 ms of the shadow and “just after” the 100 ms that follow.`;
};

// ---- following a run in progress ----
const follow = async () => {
  const place = p => Object.keys(TITLE).indexOf(p.task) * 1000 + p.trial;
  try {
    const all = await Promise.all(KINDS.map(k => get('progress-' + k).then(r => r[0])));
    live = Object.fromEntries(KINDS.map((k, i) => [k, all[i]]));
    const last = all.reduce((a, b) => place(a) <= place(b) ? a : b), key = last.task + last.trial;
    if (key !== follow.key) {
      const got = await load(last.task, last.trial);
      follow.key = key; task = last.task; trial = got; T = 0;
      $('ask').innerHTML = `${ASK[task]} Trial ${last.trial + 1} of ${scene.train + scene.test}.`;
      document.querySelectorAll('.end0').forEach(e => e.textContent = scene.tasks[task][0]);
      document.querySelectorAll('.end1').forEach(e => e.textContent = scene.tasks[task][1]);
      track(); tallies(); dirty = true;
    }
  } catch { if (!trial) $('ask').textContent = 'Loading and shuffling the three networks. The first trial appears in about half a minute.'; }
  setTimeout(follow, trial ? Math.max(300, (scene.steps - T) * 20 / speed) : 700);
};

// ---- interaction and clock ----
const seek = x => { const r = $('track').getBoundingClientRect(); T = Math.max(0, Math.min(scene.steps, (x - r.left) / r.width * scene.steps)); playing = false; controls(); tick(); dirty = true; };
$('track').onpointerdown = e => { if (!trial) return; $('track').setPointerCapture(e.pointerId); seek(e.clientX); };
$('track').onpointermove = e => { if (trial && e.buttons) seek(e.clientX); };
$('track').onkeydown = e => { const d = {ArrowLeft: -1, ArrowRight: 1}[e.key]; if (d && trial) { e.preventDefault(); playing = false; T = Math.max(0, Math.min(scene.steps, Math.floor(T) + d)); controls(); tick(); dirty = true; } };
$('play').onclick = () => { if (!scene) return; playing = !playing; if (playing && T >= scene.steps) T = 0; controls(); };
$('stage').onpointerdown = e => { if (e.target.closest('.view')) { drag = {x: e.clientX, turn}; $('stage').setPointerCapture(e.pointerId); } };
$('stage').onpointermove = e => { if (drag) { turn = drag.turn + (e.clientX - drag.x) / 150; dirty = true; } };
$('stage').onpointerup = $('stage').onpointercancel = () => drag = null;
let hold = 0, before = 0;
const frame = now => {
  const dt = Math.min(100, now - before); before = now;
  if (trial && playing && !map) {
    if (T < scene.steps) { T = Math.min(scene.steps, T + dt / 20 * speed); tick(); dirty = true; hold = 0; }
    else if (!LIVE && (hold += dt) > 1200) { hold = 0; T = 0; pick = (pick + 1) % results.recorded_trials; open(); }
  }
  yaw = turn + (STILL ? 0 : Math.sin(now / 5000) * .22);
  if (dirty || !STILL) { const r = $('stage').getBoundingClientRect(); if (r.bottom > 0 && r.top < innerHeight) paint(); dirty = false; }
  requestAnimationFrame(frame);
};

(async () => {
  try {
    [[scene], results] = await Promise.all([get('scene'), get('results')]);
    panels(); setup(); if (gl) makeTags(); charts(); controls();
    new ResizeObserver(() => { if (trial) { track(); tick(); } dirty = true; }).observe($('stage'));
    if (LIVE) { speed = 1; controls(); note(); follow(); } else await open();
    requestAnimationFrame(frame);
  } catch (e) { $('ask').textContent = 'The recording did not load: ' + e.message; }
})();
}
