// The figures in "Reversing a Sequence with Sublinear Space". A critter is a state held in memory: it can hop right (apply f) and leave a copy
// where it stood, but never go back. Hops are the runtime, critters on the tiles are the space. No libraries. A run is worked out ahead of time.
(() => {
const figures = [...document.querySelectorAll('.undo-fig')]; if (!figures.length) return;
const CSS = `
.undo-fig{margin:1.6em 0 2em;clear:both}
.undo-stage{position:relative;height:290px}
[data-idea="3"] .undo-stage{height:345px}.undo-stage canvas{position:absolute;inset:0;display:block;width:100%;height:100%}
.undo-n{position:absolute;left:0;top:0;display:flex;gap:16px;font-size:15px;line-height:1.2;pointer-events:none}.undo-n b{font:900 16px/1.2 Jost,Futura,sans-serif;font-variant-numeric:tabular-nums}
.undo-bar{display:flex;align-items:center;gap:0 12px;height:34px;margin-top:2px;font-size:14px;line-height:1}
.undo-fig button{position:relative;display:grid;place-items:center;height:24px;min-width:24px;margin:0;padding:0 5px;font:500 14px/1 Jost,Futura,sans-serif;font-variant-numeric:tabular-nums;color:var(--ink,#14110f);background:none;border:0;border-radius:0;cursor:pointer;-webkit-tap-highlight-color:transparent}
.undo-fig button::before{content:'';position:absolute;inset:-9px -3px}.undo-fig button:hover{background:#e2d6b8}.undo-fig button[aria-pressed=true]{background:var(--ink,#14110f);color:#fffdf6}.undo-fig button:disabled{color:#b5a88a;background:none;cursor:default}
.undo-fig :is(button,input):focus-visible{outline:3px solid #0d4f9e;outline-offset:2px}
.undo-fig svg{display:block;width:16px;height:16px;fill:currentColor}.undo-play,.undo-set{display:flex;align-items:center;gap:2px;flex:none}.undo-play{margin-left:-4px;gap:6px}.undo-set>span{margin-right:4px}.undo-set output{min-width:1.3em;text-align:center;font:500 14px/1 Jost,Futura,sans-serif;font-variant-numeric:tabular-nums}
.undo-bar input{flex:1;min-width:40px;width:0;height:34px;margin:0;padding:0;background:none;-webkit-appearance:none;appearance:none;cursor:pointer;touch-action:pan-y}
.undo-bar input::-webkit-slider-runnable-track{height:3px;background:linear-gradient(#d4261c,#d4261c) 0/var(--p,0%) 100% no-repeat #d9cba6}.undo-bar input::-webkit-slider-thumb{-webkit-appearance:none;width:13px;height:13px;margin-top:-5px;border:0;border-radius:50%;background:#d4261c}
.undo-bar input::-moz-range-track{height:3px;background:#d9cba6}.undo-bar input::-moz-range-progress{height:3px;background:#d4261c}.undo-bar input::-moz-range-thumb{width:13px;height:13px;border:0;border-radius:50%;background:#d4261c}
@media(max-width:735px){.undo-bar{gap:0 9px}}
#undo-summary table{width:100%;border-collapse:collapse;margin:0;font-size:16px;line-height:1.3}#undo-summary :is(th,td){padding:5px 10px 5px 0;text-align:left;font-weight:400;border:0;background:none;vertical-align:baseline}#undo-summary thead th{border-bottom:1.5px solid var(--ink,#14110f)}
#undo-summary b{display:inline-block;min-width:4.2em;font:900 17px/1.2 Jost,Futura,sans-serif;font-variant-numeric:tabular-nums}
@media(max-width:735px){.undo-stage{height:250px}[data-idea="3"] .undo-stage{height:325px}#undo-summary table{display:table;font-size:15px}#undo-summary b{display:block}#undo-summary :is(th,td){padding-right:6px}}
`;
document.head.append(Object.assign(document.createElement('style'), { textContent: CSS }));
const NS = l => `<div class="undo-set" role="group" aria-label="Length of the sequence"><span>$n$</span>${l.map(n => `<button type="button" data-n="${n}">${n}</button>`).join('')}</div>`;
const icon = d => `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="${d}"/></svg>`, PLAY = icon('M3 1.5v13l11-6.500z'), PAUSE = icon('M3 2h3.600v12H3zM9.400 2H13v12H9.400z'), AGAIN = icon('M8 2.500V0L3.600 3.600 8 7.200V4.600a4.300 4.300 0 1 1-4.300 4.300H1.600A6.400 6.400 0 1 0 8 2.500z'), STEP = icon('M2 2v12l8.500-6zM11.500 2H14v12h-2.500z');
const typeset = e => { let n = 0; const t = setInterval(() => { if (window.MathJax && MathJax.typesetPromise && document.querySelector('p mjx-container')) { clearInterval(t); MathJax.typesetPromise([e]); } else if (++n > 200) clearInterval(t); }, 100); };
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const R = '#d4261c', B = '#0d4f9e', Y = '#f5b414', K = '#14110f', W = '#fffdf6', mix = (a, b, t) => a + (b - a) * t, ease = t => t * t * (3 - 2 * t), clamp = (v, a, b) => Math.max(a, Math.min(b, v));

// ---------- the algorithms ----------
// Tiles 0 … n-1 are the states. hop: one application of f, by a copy if `stay`. out: read off a state, which is then forgotten.
function plan(id, n, k) {
  const ops = [], hop = (t, stay) => ops.push({ t, hop: 1, stay }), out = t => ops.push({ t }), run = (a, b, keep) => { for (let t = a; t < b; t++) hop(t, keep(t)); }, back = (a, b) => { for (let t = b; t >= a; t--) out(t); }, size = n / k;
  if (id === 'all') { run(0, n - 1, () => true); back(0, n - 1); }
  if (id === '0') for (let t = n - 1; t >= 0; t--) { run(0, t, i => i === 0); out(t); }
  if (id === '1') { run(0, n - 1, t => t % size === 0); out(n - 1); for (let t = n - 2; t >= 0; t--) { const b = t - t % size; run(b, t, i => i === b); out(t); } }
  if (id === '2') { run(0, n - 1, t => t % size === 0 || t >= n - size); back(n - size, n - 1); for (let b = n - 2 * size; b >= 0; b -= size) { run(b, b + size - 1, () => true); back(b, b + size - 1); } }
  if (id === '3') (function rec(b, e) { if (e - b === 1) return out(b); const m = b + (e - b >> 1); run(b, m, i => i === b); rec(m, e); rec(b, m); })(0, n);
  return ops;
}
// Plays the plan: who is on the tiles before each step, and the lines of the diagram.
function simulate(id, n, k) {
  const ops = plan(id, n, k), held = new Set([0]), since = { 0: 0 }, waits = [], hops = [], outs = []; let time = 0, most = 1, mover = -1;
  ops.forEach(o => { o.time = time; o.held = [...held]; o.most = most; o.mover = mover; if (!held.has(o.t)) throw Error('lost state');
    if (!o.stay && since[o.t] < time) waits.push([o.t, since[o.t], time]);
    if (!o.stay) held.delete(o.t);
    if (o.hop) { hops.push([o.t, time]); time++; held.add(o.t + 1); since[o.t + 1] = time; mover = o.t + 1; most = Math.max(most, held.size); } else { outs.push([o.t, time]); mover = -1; } });
  return { ops, waits, hops, outs, time, most, left: held.size };
}
window.UndoFigure = { plan, simulate, figs: {} };

figures.forEach(root => {
const idea = root.dataset.idea, parts = idea === '1' || idea === '2';
root.innerHTML = `
<div class="undo-stage"><canvas role="img" aria-label="Critters on a row of tiles. They hop to the right, some stay behind as copies, and the tiles are read off from right to left. Below, a diagram with time running down shows where every critter waited and hopped."></canvas><div class="undo-n"><span><b data-v="hops">0</b> hops</span><span><b data-v="now">1</b> in memory, <b data-v="most">1</b> at most</span></div></div>
<div class="undo-bar"><div class="undo-play"><button type="button" data-do="play"></button><button type="button" data-do="step" aria-label="One step" title="One step">${STEP}</button></div><input type="range" min="0" step="1" aria-label="Position in the animation">${idea === 'all' ? '' : NS([16, 64])}${parts ? '<div class="undo-set" role="group" aria-label="Number of checkpoints"><span>$k$</span><button type="button" data-do="less" aria-label="Fewer checkpoints">−</button><output></output><button type="button" data-do="more" aria-label="More checkpoints">+</button></div>' : ''}</div>`;
typeset(root); const cv = root.querySelector('canvas'), stage = cv.parentElement, c = cv.getContext('2d');

// ---------- playing ----------
let n = 16, k = 4, run, wait = [], at = 0, u = 0, playing = false, stepping = false, raf = 0, last = 0, visible = false, resume = !calm;
const over = () => at >= run.ops.length, $ = q => root.querySelector(q), btn = q => $(`[data-do=${q}]`), LONG = 9;
function load() {
  run = simulate(idea, n, k); at = calm ? run.ops.length : 0; u = 0; stepping = false;
  const N = run.ops.length, floor = Math.min(.3, Math.max(.004, (LONG - 3) / N)); wait = run.ops.map((o, i) => floor + (.34 - floor) * Math.exp(-i / 9));   // slow at first, then as fast as it takes
  root.querySelectorAll('[data-n]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.n === n));
  if (parts) { $('output').textContent = k; btn('less').disabled = k <= 1; btn('more').disabled = k >= n; }
  name(); paint();
}
let shown = ''; const bar = $('input');
function name() { const [l, i] = playing ? ['Pause', PAUSE] : over() ? ['Play again', AGAIN] : ['Play', PLAY], b = btn('play'); if (shown !== l) { shown = l; b.innerHTML = i; b.title = l; b.setAttribute('aria-label', l); } btn('step').disabled = over(); }
function progress() { const N = run.ops.length; if (+bar.max !== N) bar.max = N; if (document.activeElement !== bar || playing) bar.value = at; bar.style.setProperty('--p', 100 * Math.min(1, (at + u) / N) + '%'); }
bar.oninput = () => { playing = stepping = resume = false; at = +bar.value; u = 0; name(); paint(); };
const wake = () => { if (!raf && visible) { last = 0; raf = requestAnimationFrame(tick); } };
function tick(now) { raf = 0; let dt = last ? Math.min(.05, (now - last) / 1000) : .016; last = now;
  if (stepping) { u += dt / .4; if (u >= 1) { at++; u = 0; stepping = false; name(); } }
  else if (playing) { while (dt > 0 && !over()) { const need = (1 - u) * wait[at]; if (dt < need) { u += dt / wait[at]; dt = 0; } else { dt -= need; at++; u = 0; } }
    if (over()) { playing = false; name(); } }
  paint(); if (playing || stepping) wake(); }
const play = on => { playing = on; stepping = false; name(); wake(); }, change = () => { load(); resume = false; if (calm) paint(); else play(true); };
btn('play').onclick = () => { if (playing) return play(false); if (over()) { load(); at = 0; } resume = false; play(true); };
btn('step').onclick = () => { if (over()) return; resume = false; playing = false; if (stepping || calm) { at++; u = 0; } stepping = !calm && !over(); name(); paint(); wake(); };
root.querySelectorAll('[data-n]').forEach(b => { b.onclick = () => { n = +b.dataset.n; k = Math.sqrt(n); change(); }; });
if (parts) { btn('less').onclick = () => { k /= 2; change(); }; btn('more').onclick = () => { k *= 2; change(); }; }

// ---------- drawing ----------
let w = 0, h = 0;
function body(x, y, bw, bh) { c.beginPath(); c.moveTo(x - bw / 2, y); c.lineTo(x - bw / 2, y - bh + bw / 2); c.arc(x, y - bh + bw / 2, bw / 2, Math.PI, 0); c.lineTo(x + bw / 2, y); c.closePath(); }
function critter(x, y, s, o) {   // x, y: between the feet
  if (s < 9) { body(x, y, s, s * 1.7); c.fillStyle = o.c; c.fill(); return; }
  const sq = o.sq || 1, bw = s * (1 + (1 - sq) * .6), bh = s * 1.15 * sq, leg = s * .24, lw = Math.max(1.2, s * .07); c.lineWidth = Math.max(1.5, s * .1); c.strokeStyle = K; c.lineCap = 'round';
  [-1, 1].forEach(i => { const q = (o.kick || 0) * i * s * .16; c.beginPath(); c.moveTo(x + i * bw * .22, y - leg); c.lineTo(x + i * bw * .22 + q, y - lw / 2); c.stroke(); });
  y -= leg; body(x, y, bw, bh); c.fillStyle = o.c; c.fill(); c.lineWidth = lw; c.stroke(); const e = s * .16, ey = y - bh * .6, g = o.look || [0, 0];
  [-1, 1].forEach(i => { const ex = x + i * bw * .2; c.beginPath(); if (o.nap) { c.arc(ex, ey - e * .2, e * .8, Math.PI * .1, Math.PI * .9); c.strokeStyle = W; c.lineWidth = Math.max(1.2, s * .06); c.stroke(); } else { c.arc(ex, ey, e, 0, 7); c.fillStyle = W; c.fill(); c.beginPath(); c.arc(ex + g[0] * e * .4, ey + g[1] * e * .4, e * .55, 0, 7); c.fillStyle = K; c.fill(); } });
}
function show(q, v) { const e = $(`[data-v=${q}]`), t = v.toLocaleString('en-US'); if (e.textContent !== t) e.textContent = t; }
function paint() {
  if (!w) return; c.clearRect(0, 0, w, h);
  progress(); const o = run.ops[at], P = (w - 4) / n, X = t => 2 + (t + .5) * P, S = Math.min(P * .78, 27), big = n <= 16, G = Math.round(27 + Math.min((w - 4) / 16 * .78, 27) * 2.05), box = big ? 24 : 16, top = G + box + 16, now = o ? o.time + (o.hop ? u : 0) : run.time;
  show('hops', o ? o.time : run.time); show('now', o ? o.held.length : 0); show('most', o ? o.most : run.most);
  // the tiles; those read off are yellow
  let read = n; if (o) { read = 0; for (let i = 0; i < at; i++) if (!run.ops[i].hop) read++; }
  c.lineWidth = 1.5; c.strokeStyle = K; c.textAlign = 'center'; c.textBaseline = 'middle'; c.font = `500 ${clamp(P * .5, 11, 15)}px Jost,Futura,sans-serif`;
  const drop = o && !o.hop ? clamp((u - .7) / .15, 0, 1) : 0;
  for (let t = 0; t < n; t++) { const full = t >= n - read || (drop === 1 && t === o.t); c.fillStyle = full ? Y : W; c.fillRect(X(t) - P / 2, G, P, box); c.strokeRect(X(t) - P / 2, G, P, box); if (big) { c.fillStyle = K; c.fillText(t, X(t), G + box / 2 + 1); } }
  // the diagram: time runs down, and the lines at one height are the critters there at that time
  const U = Math.min(14, (h - top - 12) / Math.max(1, run.time)), T = v => top + v * U, thin = clamp(U * .55, .8, 2.6); c.lineCap = 'butt'; c.lineJoin = 'round';
  c.beginPath(); run.waits.forEach(([t, a, b]) => { if (a < now) { c.moveTo(X(t), T(a)); c.lineTo(X(t), T(Math.min(b, now))); } }); c.strokeStyle = B; c.lineWidth = big ? 2.6 : 1.8; c.stroke();
  c.beginPath(); let was = null; for (const [t, a] of run.hops) { if (a >= now) break; const f = Math.min(1, now - a); if (!was || was[0] !== t || was[1] !== a) c.moveTo(X(t), T(a)); c.lineTo(X(t + f), T(a + f)); was = [t + 1, a + 1]; } c.strokeStyle = R; c.lineWidth = thin; c.stroke();
  const r = big ? 4.2 : 2.4; c.lineWidth = big ? 1.2 : .7; c.strokeStyle = K; c.fillStyle = Y; for (let i = 0; i < read; i++) { const [t, a] = run.outs[i]; c.beginPath(); c.arc(X(t), T(a), r, 0, 7); c.fill(); c.stroke(); }
  // the critters; the ground hides the one that is dropping into its tile
  if (!o) return; c.save(); c.beginPath(); c.rect(0, 0, w, G); c.clip();
  o.held.forEach(t => { if (t === o.t && !o.stay) return; critter(X(t), G, S, { c: B, nap: true }); });
  const color = o.hop || o.mover === o.t ? R : B, slow = clamp(wait[at] / .2, .15, 1);
  if (o.hop) { const f = ease(u); critter(X(o.t + f), G - Math.sin(Math.PI * f) * S * .75 * slow, S, { c: R, look: [1, 0], kick: Math.sin(Math.PI * f), sq: u && (u < .1 || u > .92) ? .86 : 1 }); }
  else { const lift = u < .45 ? Math.sin(u / .45 * Math.PI / 2) * S * .6 : mix(S * .6, -S * 1.9, ((u - .45) / .55) ** 2); critter(X(o.t), G - lift * (lift > 0 ? slow : 1), S, { c: color, look: [0, u < .45 ? -1 : 1] }); }
  c.restore();
}
new ResizeObserver(() => { const r = Math.min(devicePixelRatio || 1, 2); w = stage.clientWidth; h = stage.clientHeight; if (!w) return; cv.width = w * r; cv.height = h * r; c.setTransform(r, 0, 0, r, 0, 0); paint(); }).observe(stage);
new IntersectionObserver(es => { const e = es[es.length - 1]; visible = e.isIntersecting; if (visible) { if (resume && e.intersectionRatio >= .6) { resume = false; play(true); } wake(); } else if (playing) { resume = true; play(false); } }, { threshold: [0, .6] }).observe(stage);
if (document.fonts) document.fonts.ready.then(paint);
load();
UndoFigure.figs[idea] = (n1, k1, f) => { n = n1; k = k1; load(); play(false); resume = false; at = Math.floor(f * run.ops.length); u = f < 1 ? .5 : 0; name(); paint(); };
});

// ---------- the table at the end: the same counts, for longer sequences too ----------
const sum = document.getElementById('undo-summary');
if (sum) { sum.classList.add('undo-fig'); sum.insertAdjacentHTML('afterbegin', `<div class="undo-bar" style="margin:0">${NS([16, 64, 1024])}</div>`);
  const count = (id, n, k) => { const ops = plan(id, n, k); let hops = 0, now = 1, most = 1; ops.forEach(o => { if (o.hop) { hops++; if (o.stay) most = Math.max(most, ++now); } else now--; }); return [hops, most]; };
  const fill = n => { sum.querySelectorAll('[data-n]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.n === n)); sum.querySelectorAll('tr[data-i]').forEach(e => { count(e.dataset.i, n, Math.sqrt(n)).forEach((v, i) => { e.querySelectorAll('b')[i].textContent = v.toLocaleString('en-US'); }); }); };
  sum.querySelectorAll('[data-n]').forEach(b => { b.onclick = () => fill(+b.dataset.n); }); fill(64); typeset(sum.querySelector('.undo-bar')); }
})();
