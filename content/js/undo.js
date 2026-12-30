// The figure in "Reversing a Sequence with Sublinear Space". A critter is a state held in memory: it can hop right (apply f) and leave a copy
// where it stood, but never go back. Hops are the runtime, critters on the tiles are the space. No libraries. A run is worked out ahead of time.
(() => {
const root = document.getElementById('undo-figure'); if (!root) return;
const CSS = `
#undo-figure{margin:2em 0 2.2em;clear:both}
.undo-stage{position:relative;height:440px;border-top:4px solid var(--ink,#14110f);border-bottom:4px solid var(--ink,#14110f)}
.undo-stage canvas{position:absolute;inset:0;display:block;width:100%;height:100%}
.undo-n{position:absolute;left:0;top:10px;display:flex;gap:28px;font-size:15px;line-height:1.2;pointer-events:none}.undo-n b{display:block;font:900 34px/1 Jost,Futura,sans-serif;font-variant-numeric:tabular-nums}
.undo-say{display:grid;text-align:left;margin:14px 0 12px;line-height:1.5}.undo-say>span{grid-area:1/1;visibility:hidden}.undo-say>span.on{visibility:visible}
.undo-bar{display:flex;flex-wrap:wrap;gap:10px 14px}.undo-bar>div{display:flex}
#undo-figure button{font:inherit;font-size:15px;line-height:1.2;color:var(--ink,#14110f);background:#fffdf6;border:1.5px solid var(--ink,#14110f);border-radius:0;cursor:pointer;margin:0}
.undo-bar button{min-height:44px;min-width:44px;padding:8px 10px}.undo-bar button+button{margin-left:-1.5px!important}
#undo-figure button:hover{background:#e2d6b8}#undo-figure button[aria-pressed=true]{background:var(--ink,#14110f);color:#fffdf6}#undo-figure button:disabled{color:#a3967a;background:none;cursor:default}
#undo-figure button:focus-visible{outline:3px solid #0d4f9e;outline-offset:2px;position:relative;z-index:1}
.undo-bar [data-do=play]{min-width:68px}.undo-k output{display:grid;place-items:center;min-width:66px;border:solid var(--ink,#14110f);border-width:1.5px 0;font-size:15px;background:#fffdf6}.undo-k button+output+button{margin:0!important}.undo-k.off{visibility:hidden}
.undo-pick{margin:16px 0 0}.undo-row{display:grid!important;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr) minmax(0,1fr);gap:0 12px;align-items:center;width:100%;text-align:left;font-size:15px;line-height:1.25}
.undo-pick button{min-height:46px;padding:6px 12px}.undo-pick button+button{margin-top:-1.5px!important}div.undo-row{padding:0 13.5px 5px}
.undo-row>span+span{display:flex;flex-wrap:wrap;align-items:baseline;gap:0 10px}.undo-row b{font:900 20px/1.2 Jost,Futura,sans-serif;font-variant-numeric:tabular-nums;min-width:2.3em}
[data-undo]{background:linear-gradient(#f5b414,#f5b414) 0 100%/100% 0 no-repeat;-webkit-box-decoration-break:clone;box-decoration-break:clone}[data-undo].on{background-size:100% 42%}
@media(max-width:735px){.undo-stage{height:390px}.undo-pick button{padding:6px 8px}div.undo-row{padding:0 9.5px 5px}}
`;
const IDEAS = [
  { id: 'all', name: 'Record everything', time: '$O(n)$', space: '$O(n)$', say: 'Leave a copy on every tile, then read them off from the right.' },
  { id: '0', name: 'Idea 0: rerun', time: '$O(n^2)$', space: '$O(1)$', say: 'Keep only $s_0$, and run again from the start for every state.' },
  { id: '1', name: 'Idea 1: checkpoints', time: '$O(n^2/k)$', space: '$O(k)$', say: 'Leave $k$ checkpoints on the way. For every state, replay from the nearest checkpoint to its left.' },
  { id: '2', name: 'Idea 2: checkpoints + chunk', time: '$O(n)$', space: '$O(k + n/k)$', say: 'Replay each chunk only once, by remembering all of the chunk we are working on.' },
  { id: '3', name: 'Idea 3: recursion', time: '$O(n \\log n)$', space: '$O(\\log n)$', say: 'Send a copy to the midpoint. Reverse the right half from there, then the left half, each in the same way.' }];
root.innerHTML = `
<div class="undo-stage"><canvas role="img" aria-label="Critters on a row of numbered tiles. They hop to the right, some stay behind as copies, and the tiles are read off from right to left. Below, a diagram with time running down shows where every critter waited and hopped."></canvas><div class="undo-n"><span><b data-v="hops">0</b>hops</span><span><b data-v="now">1</b>critters now</span><span><b data-v="most">1</b>at most</span></div></div>
<div class="undo-say">${IDEAS.map(i => `<span data-k="${i.id}">${i.say}</span>`).join('')}</div>
<div class="undo-bar"><div><button type="button" data-do="play">Play</button><button type="button" data-do="step">Step</button></div><div role="group" aria-label="Length of the sequence"><button type="button" data-n="16">$n = 16$</button><button type="button" data-n="64">$n = 64$</button></div><div class="undo-k" role="group" aria-label="Number of checkpoints"><button type="button" data-do="less" aria-label="Fewer checkpoints">−</button><output></output><button type="button" data-do="more" aria-label="More checkpoints">+</button></div></div>
<div class="undo-pick"><div class="undo-row"><span></span><span>Hops (time)</span><span>Critters (space)</span></div>${IDEAS.map(i => `<button type="button" class="undo-row" data-i="${i.id}"><span>${i.name}</span><span><b></b>${i.time}</span><span><b></b>${i.space}</span></button>`).join('')}</div>`;
document.head.append(Object.assign(document.createElement('style'), { textContent: CSS }));
{ let n = 0; const t = setInterval(() => { if (window.MathJax && MathJax.typesetPromise && document.querySelector("p mjx-container")) { clearInterval(t); MathJax.typesetPromise([root]); } else if (++n > 200) clearInterval(t); }, 100); }
const cv = root.querySelector('canvas'), stage = cv.parentElement, c = cv.getContext('2d'), calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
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
window.UndoFigure = { plan, simulate };

// ---------- playing ----------
let n = 16, k = 4, idea = 'all', run, wait = [], at = 0, u = 0, playing = false, stepping = false, tour = !calm, rest = 0, raf = 0, last = 0, visible = false, resume = !calm;
const over = () => at >= run.ops.length, $ = q => root.querySelector(q), btn = q => $(`[data-do=${q}]`), LONG = 10;
function load() {
  run = simulate(idea, n, k); at = calm ? run.ops.length : 0; u = 0; rest = 0; stepping = false;
  const N = run.ops.length, floor = Math.min(.3, Math.max(.004, (LONG - 3) / N)); wait = run.ops.map((o, i) => floor + (.34 - floor) * Math.exp(-i / 9));   // slow at first, then as fast as it takes
  root.querySelectorAll('[data-i]').forEach(b => { const s = simulate(b.dataset.i, n, k), v = b.querySelectorAll('b'); v[0].textContent = s.time.toLocaleString('en-US'); v[1].textContent = s.most; b.setAttribute('aria-pressed', b.dataset.i === idea); });
  root.querySelectorAll('.undo-say>span').forEach(e => { const on = e.dataset.k === idea; e.classList.toggle('on', on); e.setAttribute('aria-hidden', !on); });
  root.querySelectorAll('[data-n]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.n === n));
  $('.undo-k').classList.toggle('off', idea !== '1' && idea !== '2'); $('output').textContent = 'k = ' + k; btn('less').disabled = k <= 1; btn('more').disabled = k >= n;
  document.querySelectorAll('[data-undo]').forEach(e => e.classList.toggle('on', e.dataset.undo === idea)); name(); paint();
}
function name() { btn('play').textContent = playing ? 'Pause' : over() ? 'Again' : 'Play'; btn('step').disabled = over(); }
const wake = () => { if (!raf && visible) { last = 0; raf = requestAnimationFrame(tick); } };
function tick(now) { raf = 0; let dt = last ? Math.min(.05, (now - last) / 1000) : .016; last = now;
  if (stepping) { u += dt / .4; if (u >= 1) { at++; u = 0; stepping = false; name(); } }
  else if (playing) { while (dt > 0 && !over()) { const need = (1 - u) * wait[at]; if (dt < need) { u += dt / wait[at]; dt = 0; } else { dt -= need; at++; u = 0; } }
    if (over()) { const i = IDEAS.findIndex(x => x.id === idea); if (tour && i < IDEAS.length - 1) { rest += dt; if (rest > 2.4) { idea = IDEAS[i + 1].id; load(); } } else { playing = false; name(); } } }
  paint(); if (playing || stepping) wake(); }
const play = on => { playing = on; stepping = false; name(); wake(); }, change = () => { tour = false; load(); resume = false; if (calm) paint(); else play(true); };
btn('play').onclick = () => { if (playing) return play(false); if (over()) { load(); at = 0; } resume = false; play(true); };
btn('step').onclick = () => { if (over()) return; tour = false; resume = false; playing = false; if (stepping || calm) { at++; u = 0; } stepping = !calm && !over(); name(); paint(); wake(); };
root.querySelectorAll('[data-i]').forEach(b => { b.onclick = () => { idea = b.dataset.i; change(); }; });
root.querySelectorAll('[data-n]').forEach(b => { b.onclick = () => { n = +b.dataset.n; k = Math.sqrt(n); change(); }; });
btn('less').onclick = () => { k /= 2; change(); }; btn('more').onclick = () => { k *= 2; change(); };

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
  const o = run.ops[at], P = (w - 4) / n, X = t => 2 + (t + .5) * P, S = Math.min(P * .78, 27), big = n <= 16, G = 132, box = big ? 24 : 16, top = G + box + 16, now = o ? o.time + (o.hop ? u : 0) : run.time;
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
  c.restore(); c.fillStyle = K; c.fillRect(0, G - 1, w, 2);
}
new ResizeObserver(() => { const r = Math.min(devicePixelRatio || 1, 2); w = stage.clientWidth; h = stage.clientHeight; if (!w) return; cv.width = w * r; cv.height = h * r; c.setTransform(r, 0, 0, r, 0, 0); paint(); }).observe(stage);
new IntersectionObserver(es => { const e = es[es.length - 1]; visible = e.isIntersecting; if (visible) { if (resume && e.intersectionRatio >= .35) { resume = false; play(true); } wake(); } else if (playing) { resume = true; play(false); } }, { threshold: [0, .35] }).observe(stage);
if (document.fonts) document.fonts.ready.then(paint);
load();
UndoFigure.goto = (id, n1, k1, f) => { idea = id; n = n1; k = k1; tour = false; load(); play(false); resume = false; at = Math.floor(f * run.ops.length); u = f < 1 ? .5 : 0; name(); paint(); };
})();
