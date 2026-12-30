// The figures in "The Simple Idea Behind EM": a mixture of two Gaussians with known variance. The little ones know where they stand but not
// their color; the red and the blue one ride the hills being fitted. No libraries. A run is worked out ahead of time (simulate).
(() => {
const root = document.getElementById('em-figure'); if (!root) return;
const CSS = `
#em-figure{margin:2em 0 2.2em;clear:both}
.em-stage{position:relative;height:430px}
.em-stage canvas{position:absolute;inset:0;display:block;width:100%;height:100%}
.em-say{display:grid;text-align:left;min-height:3em;margin:14px 0 12px;line-height:1.5}.em-say>span{grid-area:1/1;visibility:hidden}.em-say>span.on{visibility:visible}
[data-em]{background:linear-gradient(#f5b414,#f5b414) 0 100%/100% 0 no-repeat;-webkit-box-decoration-break:clone;box-decoration-break:clone}[data-em].on{background-size:100% 42%}
@media(max-width:735px){.em-stage{height:380px}}
`;
const HTML = String.raw`
<div class="em-stage"><canvas role="img" aria-label="Small critters stand along a line. A red and a blue critter each ride a hill. The small ones take on red or blue depending on the hills, then the hills move to fit the colors, again and again. Below, the track of where the two hills have been."></canvas></div>
${PlayBar.html({ label: 'Position in the animation', sets: '<div class="pb-set" role="group" aria-label="E-step"><span>E-step</span><button type="button" data-m="one" aria-pressed="true" title="Sample once">sampled</button><button type="button" data-m="exact" aria-pressed="false" title="Work out the average">exact</button></div><div class="pb-set"><button type="button" data-do="new" aria-label="New data" title="New data">'+PlayBar.DIE+'</button></div>' })}
<div class="em-say"><span data-k="start">Everybody knows where they stand, but not their color. The two hills are an initial guess of $\theta$.</span><span data-k="e-one">E-step: sample a color for each point.</span><span data-k="e-exact">E-step: no sampling, each point is part red and part blue.</span><span data-k="m-one">M-step: move each hill toward the average of its points. The steps shrink over time, so that the hills settle down.</span><span data-k="m-exact">M-step: move each hill to the average of its points.</span><span data-k="d-one">The hills have settled down. The dashed lines are where exact EM ends up.</span><span data-k="d-exact">Exact EM has converged.</span></div>
`;
root.innerHTML = HTML; document.head.append(Object.assign(document.createElement('style'), { textContent: CSS }));
// The page's own math first (it loads what \\boldsymbol needs), then ours.
{ let n = 0; const t = setInterval(() => { if (document.querySelector('.entry-content > p mjx-container')) { clearInterval(t); MathJax.typesetPromise([...document.querySelectorAll('#em-figure, #cap-figure, #star-figure')]); } else if (++n > 200) clearInterval(t); }, 100); }
const cv = root.querySelector('canvas'), stage = cv.parentElement, c = cv.getContext('2d'), calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const R = '#d4261c', B = '#0d4f9e', K = '#14110f', W = '#fffdf6', DIM = '#e2d6b8', mix = (a, b, t) => a + (b - a) * t, ease = t => t * t * (3 - 2 * t), clamp = (v, a, b) => Math.max(a, Math.min(b, v));

// ---------- the algorithm ----------
const START = 91, N = 30, LIM = 5.2, STEPS = 40, FADE = .6;
function rng(s) { return () => { s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
const phi = d => Math.exp(-d * d / 2), red = (v, th) => { const a = th.p * phi(v - th.r), b = (1 - th.p) * phi(v - th.b); return a / (a + b || 1); };
function mle(v, w, was) { const n = w.reduce((a, x) => a + x, 0), m = v.length - n; return { p: n / v.length, r: n > 1e-9 ? v.reduce((a, x, i) => a + x * w[i], 0) / n : was.r, b: m > 1e-9 ? v.reduce((a, x, i) => a + x * (1 - w[i]), 0) / m : was.b }; }
const loglik = (v, th) => v.reduce((a, x) => a + Math.log((th.p * phi(x - th.r) + (1 - th.p) * phi(x - th.b)) / Math.sqrt(2 * Math.PI)), 0);
function draw(seed) { const r = rng(seed), z = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()), m = [-1.75, 1.45], v = []; while (v.length < N) { const x = m[r() < .55 ? 0 : 1] + z(); if (Math.abs(x) < LIM - .5) v.push(x); } return v.sort((a, b) => a - b); }
function simulate(v, th, mode, seed) {   // T[t]: the color weights of the t-th E-step, and the next fit. With samples, the fit is to all the rounds so far, the old ones fading (stochastic approximation EM), so it settles
  const r = rng(seed), T = [], pool = v.map(() => 0); for (let t = 1; t <= STEPS; t++) {
    const q = v.map(x => red(x, th)), w = q.map(p => mode === 'exact' ? p : r() < p ? 1 : 0), step = mode === 'exact' ? 1 : t ** -FADE; w.forEach((x, i) => { pool[i] += step * (x - pool[i]); }); const next = mle(v, pool, th); T.push({ w, th: next });
    if (mode === 'exact' && Math.abs(next.r - th.r) + Math.abs(next.b - th.b) < .004) break; th = next; } return T; }
const best = (v, th) => { for (let i = 0; i < 3000; i++) th = mle(v, v.map(x => red(x, th)), th); return th; };
window.EMFigure = { kit: { critter, rng, ease, clamp, mix, calm, FADE }, simulate, mle, red, best, draw, loglik };

// ---------- playing ----------
let data, th0, seed, run, goal, mode = 'one', at = 0, u = 0, playing = false, stepping = false, raf = 0, last = 0, visible = false, resume = !calm, told = '';
// frames: 0 is the start, then 2t-1 is the t-th E-step and 2t its M-step, then the end
const end = () => 2 * run.length + 1, phase = () => at === 0 ? 'start' : at === end() ? 'done' : at % 2 ? 'e' : 'm', turn = () => at + 1 >> 1;
const dur = () => at === 0 ? 1.3 : at === end() ? 1 : (at % 2 ? 1.15 : 1) / (stepping ? 1 : turn() < 3 ? 1 : turn() < 6 ? 1.7 : turn() < 12 ? 3 : 5);
function restart() { run = simulate(data, th0, mode, seed + 7); at = 0; u = 0; told = ''; }
function fresh(s, th) { seed = s; data = draw(s); const r = rng(s + 1); th0 = th || (() => { const a = (r() * 2 - 1) * 3.6; return { p: .5, r: a, b: clamp(a + (r() < .5 ? -1 : 1) * (.8 + r()), -4.3, 4.3) }; })(); goal = best(data, th0); restart(); }
const btn = k => root.querySelector(`[data-do=${k}]`), says = {}, phrases = [...document.querySelectorAll('[data-em]')]; root.querySelectorAll('.em-say>span').forEach(e => { says[e.dataset.k] = e; });
function tell() { const ph = phase(), k = ph === 'e' || ph === 'm' ? ph + '-' + mode : ph === 'done' ? 'd-' + mode : ph; if (told === k) return; told = k; Object.keys(says).forEach(q => { says[q].classList.toggle('on', q === k); says[q].setAttribute('aria-hidden', q !== k); }); phrases.forEach(p => p.classList.toggle('on', p.dataset.em === ph && (ph !== 'e' || mode === 'one'))); }
const seek = () => PlayBar.seek(root, at + Math.min(1, u), end() + 1), name = () => { PlayBar.show(root, playing, at === end()); seek(); }, wake = () => { if (!raf && visible) { last = 0; raf = requestAnimationFrame(tick); } };
function tick(now) { raf = 0; const dt = last ? Math.min(.05, (now - last) / 1000) : .016; last = now;
  if (playing || stepping) { u += dt / dur(); if (u >= 1) { if (stepping) { u = 1; stepping = false; } else if (at < end()) { at++; u = 0; } else { u = 1; playing = false; } name(); } }
  paint(); tell(); seek(); if (playing || stepping) wake(); }
const play = on => { playing = on; stepping = false; name(); wake(); }, begin = () => { if (calm) u = 1; play(!calm); };
btn('play').onclick = () => { if (at === end()) { restart(); play(true); } else { if (u >= 1) { at++; u = 0; } play(!playing); } };
PlayBar.scrub(root, v => { playing = stepping = resume = false; at = Math.min(Math.floor(v), end()); u = Math.min(1, v - at); name(); paint(); tell(); });
btn('step').onclick = () => { if (at === end()) return; if (u >= 1 || calm || at === 0) { at++; u = 0; } playing = false; if (calm) u = 1; else stepping = true; name(); wake(); };
btn('new').onclick = () => { fresh(Math.random() * 1e9 | 0); begin(); };
root.querySelectorAll('[data-m]').forEach(b => { b.onclick = () => { mode = b.dataset.m; root.querySelectorAll('[data-m]').forEach(q => q.setAttribute('aria-pressed', q === b)); restart(); begin(); }; });

// ---------- drawing ----------
let w = 0, h = 0, S = 12, level = [];
const X = v => w / 2 + v * (w - 24) / (2 * LIM);
function pile() { S = clamp(w / 50, 10, 14.5); level = []; data.forEach((v, i) => { let l = 0; while (data.some((q, j) => j < i && level[j] === l && Math.abs(X(q) - X(v)) < S * 1.12)) l++; level.push(l); }); }
function body(c, x, y, bw, bh) { c.beginPath(); c.moveTo(x - bw / 2, y); c.lineTo(x - bw / 2, y - bh + bw / 2); c.arc(x, y - bh + bw / 2, bw / 2, Math.PI, 0); c.lineTo(x + bw / 2, y); c.closePath(); }
function critter(c, x, y, s, o) {   // x, y: between the feet; o.f: how much of it is red, or null for no color yet
  const sq = o.sq || 1, bw = s * (1 + (1 - sq) * .6), bh = s * 1.15 * sq, leg = s * .26, lw = Math.max(1.2, s * .07); c.lineWidth = Math.max(1.5, s * .1); c.strokeStyle = K; c.lineCap = 'round';
  [-1, 1].forEach(i => { const k = o.walk ? Math.sin(o.walk + i * 1.57) * s * .16 : 0; c.beginPath(); c.moveTo(x + i * bw * .22, y - leg); c.lineTo(x + i * bw * .22 + k, y - lw / 2); c.stroke(); });
  y -= leg; body(c, x, y, bw, bh); if (o.f === null) { c.fillStyle = o.c || DIM; c.fill(); } else { c.fillStyle = B; c.fill(); if (o.f > 0) { c.save(); c.clip(); c.fillStyle = R; c.fillRect(x - bw, y - bh * o.f, bw * 2, bh * o.f + 1); c.restore(); } }
  body(c, x, y, bw, bh); c.lineWidth = lw; c.stroke(); const e = s * .16, ey = y - bh * .62, g = o.look || [0, 0];
  [-1, 1].forEach(i => { const ex = x + i * bw * .2; if (o.glad) { c.beginPath(); c.arc(ex, ey + e * .4, e * .8, Math.PI * 1.1, Math.PI * 1.9); c.strokeStyle = o.c === W ? K : W; c.lineWidth = Math.max(1.3, s * .06); c.stroke(); } else { c.fillStyle = W; c.beginPath(); c.arc(ex, ey, e, 0, 7); c.fill(); c.fillStyle = K; c.beginPath(); c.arc(ex + g[0] * e * .4, ey + g[1] * e * .4, e * .55, 0, 7); c.fill(); } });
}
function paint() {
  if (!w) return; c.clearRect(0, 0, w, h); const ph = phase(), t = Math.min(turn(), run.length), was = k => k <= 0 ? th0 : run[k - 1].th;
  const a = ph === 'start' ? th0 : was(t - 1), b = ph === 'start' ? th0 : was(t), go = ph === 'm' ? ease(clamp(u / .8, 0, 1)) : ph === 'done' ? 1 : 0, th = { p: mix(a.p, b.p, go), r: mix(a.r, b.r, go), b: mix(a.b, b.b, go) };
  const G = h * .64, big = clamp(w / 17, 27, 38), A = (G - big * 1.6) / .96, rows = h - G - 26, y0 = G + 16;
  // the hills, and who rides them; one hill is seen through the other
  const hill = (m, p) => { c.beginPath(); c.moveTo(X(-LIM), G); for (let v = -LIM; v <= LIM; v += .05) c.lineTo(X(v), G - A * p * phi(v - m)); c.lineTo(X(LIM), G); c.closePath(); };
  [[th.r, th.p, R], [th.b, 1 - th.p, B]].forEach(([m, p, col]) => { hill(m, p); c.globalAlpha = .3; c.fillStyle = col; c.fill(); c.globalAlpha = 1; c.lineWidth = 2; c.strokeStyle = col; c.stroke(); });
  c.fillStyle = K; c.fillRect(0, G - 1, w, 2.5);
  // where exact EM ends up, and where the hills have been
  c.setLineDash([4, 5]); c.lineWidth = 1.5; c.strokeStyle = K; [goal.r, goal.b].forEach(v => { c.beginPath(); c.moveTo(X(v), G + 4); c.lineTo(X(v), h - 6); c.stroke(); }); c.setLineDash([]);
  const row = rows / STEPS, now = ph === 'start' ? 0 : ph === 'e' ? t - 1 : ph === 'done' ? t : t - 1 + go;
  [['r', R], ['b', B]].forEach(([k, col]) => { c.beginPath(); c.moveTo(X(th0[k]), y0); for (let i = 1; i <= Math.floor(now); i++) c.lineTo(X(was(i)[k]), y0 + i * row); c.lineTo(X(th[k]), y0 + now * row); c.lineWidth = 3; c.lineJoin = 'round'; c.strokeStyle = col; c.stroke(); c.fillStyle = col; c.beginPath(); c.arc(X(th[k]), y0 + now * row, 4.5, 0, 7); c.fill(); });
  // the data
  data.forEach((v, i) => { const cur = ph === 'start' ? null : run[t - 1].w[i], old = t > 1 ? run[t - 2].w[i] : null; let f = cur, y = 0, sq = 1; if (ph === 'e') { const k = clamp((u - .45 * i / N) / .45, 0, 1); f = k < .5 ? old : cur; y = Math.sin(k * Math.PI) * S * 1.1; if (k > 0 && k < .12) sq = .8; }
    critter(c, X(v), G - 1 - level[i] * S * 1.45 - y, S, { f, sq, look: [clamp(((th.r + th.b) / 2 - v) / 2, -1, 1), -1], glad: false }); });
  [[th.r, th.p, 1, a.r, b.r], [th.b, 1 - th.p, 0, a.b, b.b]].forEach(([m, p, f, x0, x1]) => { const moving = ph === 'm' && go < 1 && Math.abs(x1 - x0) > .02; critter(c, X(m), G - A * p + 1, big, { f, walk: moving ? X(m) * .35 : 0, look: [moving ? Math.sign(x1 - x0) : 0, moving ? 0 : 1], glad: ph === 'done' }); });
}
new ResizeObserver(() => { const r = Math.min(devicePixelRatio || 1, 2); w = stage.clientWidth; h = stage.clientHeight; if (!w) return; cv.width = w * r; cv.height = h * r; c.setTransform(r, 0, 0, r, 0, 0); pile(); paint(); }).observe(stage);
new IntersectionObserver(es => { const e = es[es.length - 1]; visible = e.isIntersecting; if (visible) { if (resume && e.intersectionRatio >= .35) { resume = false; play(true); } wake(); } else if (playing) { resume = true; play(false); } }, { threshold: [0, .35] }).observe(stage);
const fresh0 = fresh; fresh = (...q) => { fresh0(...q); if (w) pile(); };
fresh(START, { p: .5, r: -4.2, b: -3.2 }); if (calm) u = 1; name(); tell();
if (location.hash === '#em-debug') Object.assign(EMFigure, { goto: (m, a, b) => { root.querySelector(`[data-m=${m}]`).click(); playing = false; at = Math.min(a, end()); u = b; name(); paint(); tell(); }, info: () => ({ its: run.length, goal, last: run[run.length - 1].th }) });
})();

// The second one: learning to reason. Each critter is a rationale, a path sampled from the question to one of the answers. The paths are the
// model: a choice at every fork. Those who reach a right answer are kept, and the choices are refitted to them, part of the way or all of it.
(() => {
const root = document.getElementById('star-figure'); if (!root || !window.EMFigure) return;
const { critter, rng, ease, clamp, mix, calm } = EMFigure.kit, R = '#d4261c', B = '#0d4f9e', Y = '#f5b414', K = '#14110f', W = '#fffdf6', DIM = '#e2d6b8', ROAD = '#dccaa2', ROAD2 = '#c2aa76';
document.head.append(Object.assign(document.createElement('style'), { textContent: `
#star-figure{margin:2em 0 2.2em;clear:both}.star-stage{height:370px}.star-p{position:absolute;left:0;top:10px;font-size:15px;line-height:1.2;pointer-events:none}.star-p b{display:block;font:900 34px/1 Jost,Futura,sans-serif;font-variant-numeric:tabular-nums}
[data-star]{background:linear-gradient(#f5b414,#f5b414) 0 100%/100% 0 no-repeat;-webkit-box-decoration-break:clone;box-decoration-break:clone}[data-star].on{background-size:100% 42%}
@media(max-width:735px){.star-stage{height:340px}}` }));
root.innerHTML = String.raw`
<div class="em-stage star-stage"><canvas role="img" aria-label="Critters walk from a question along branching paths to four doors, two of which are right answers. Those at a wrong door drop out. The paths of the others get wider, and in the next round more critters find a right door."></canvas><div class="star-p"><b></b>chance of a right answer</div></div>
${PlayBar.html({ label: 'Position in the animation', sets: '<div class="pb-set"><button type="button" data-do="new" aria-label="New model" title="New model">'+PlayBar.DIE+'</button></div>' })}
<div class="em-say"><span data-k="start">Each path is a rationale, and the yellow doors are right answers. The more fibers a path has, the more likely the model is to take it.</span><span data-k="e">E-step: sample rationales, and keep those that reach a right answer.</span><span data-k="m">M-step: refit the model, part of the way. The ones we kept add fibers along their paths, and some old fibers drop out.</span><span data-k="none">Nobody made it, so there is nothing to fit.</span><span data-k="done">Now nearly every rationale reaches a right answer.</span><span data-k="stop">That was the last round.</span></div>`;
const cv = root.querySelector('canvas'), stage = cv.parentElement, c = cv.getContext('2d'), pct = root.querySelector('.star-p b');

// ---------- the algorithm ----------
const SIZES = [1, 3, 3, 4], RIGHT = [0, 2], CROWD = 12, ROUNDS = 12, STEP = .4;   // the forks in each column; the doors are the last one
const norm = a => { const z = a.reduce((x, y) => x + y, 0); return a.map(x => x / z); }, pick = (p, r) => { let i = 0; while (i < p.length - 1 && (r -= p[i]) > 0) i++; return i; };
const model = r => [0, 1, 2].map(l => Array.from({ length: SIZES[l] }, () => norm(Array.from({ length: SIZES[l + 1] }, (_, j) => (.35 + r()) * (l === 2 && RIGHT.includes(j) ? .11 : 1)))));
const reach = th => { const V = [[1]]; th.forEach((T, l) => V.push(Array.from({ length: SIZES[l + 1] }, (_, j) => V[l].reduce((a, v, i) => a + v * T[i][j], 0)))); return V; }, success = th => { const V = reach(th)[3]; return RIGHT.reduce((a, j) => a + V[j], 0); };
function fit(th, kept, eta) { return th.map((T, l) => T.map((p, i) => { const n = p.map(() => 0); kept.forEach(k => { if (k[l] === i) n[k[l + 1]]++; }); const z = n.reduce((a, b) => a + b, 0); return z ? p.map((x, j) => mix(x, n[j] / z, eta)) : p; })); }   // the log-likelihood is concave in p, so going part of the way improves it too
function simulate(th, eta, seed) { const r = rng(seed), T = []; while (T.length < ROUNDS && success(th) < .97) { const paths = Array.from({ length: CROWD }, () => { const k = [0]; for (let l = 0; l < 3; l++) k.push(pick(th[l][k[l]], r())); return k; }), kept = paths.filter(k => RIGHT.includes(k[3])), next = fit(th, kept, eta); T.push({ paths, kept, th, next }); th = next; } return T; }
EMFigure.star = { model, success, simulate, fit, rng };

// ---------- playing ----------
let th0, seed, run, at = 0, u = 0, playing = false, stepping = false, raf = 0, last = 0, visible = false, resume = !calm, told = '', w = 0, h = 0;
const end = () => 2 * run.length + 1, phase = () => at === 0 ? 'start' : at === end() ? 'done' : at % 2 ? 'e' : 'm', round = () => run[clamp((at + 1 >> 1) - 1, 0, run.length - 1)], final = () => run.length ? run[run.length - 1].next : th0;
const dur = () => at === 0 ? 1.6 : at === end() ? 1 : (at % 2 ? 4.2 : 2.3) / (stepping || at < 5 ? 1 : 1.7);
const restart = () => { run = simulate(th0, STEP, seed + 5); at = 0; u = 0; told = ''; }, fresh = s => { seed = s; th0 = model(rng(s)); restart(); };
const btn = k => root.querySelector(`[data-do=${k}]`), says = {}, phrases = [...document.querySelectorAll('[data-star]')]; root.querySelectorAll('.em-say>span').forEach(e => { says[e.dataset.k] = e; });
function tell() { const ph = phase(), k = ph === 'm' ? (round().kept.length ? 'm' : 'none') : ph === 'done' && success(final()) < .9 ? 'stop' : ph; if (told === k) return; told = k; Object.keys(says).forEach(q => { says[q].classList.toggle('on', q === k); says[q].setAttribute('aria-hidden', q !== k); }); phrases.forEach(p => p.classList.toggle('on', p.dataset.star === ph)); }
const seek = () => PlayBar.seek(root, at + Math.min(1, u), end() + 1), name = () => { PlayBar.show(root, playing, at === end()); seek(); }, wake = () => { if (!raf && visible) { last = 0; raf = requestAnimationFrame(tick); } };
function tick(now) { raf = 0; const dt = last ? Math.min(.05, (now - last) / 1000) : .016; last = now;
  if (playing || stepping) { u += dt / dur(); if (u >= 1) { if (stepping) { u = 1; stepping = false; } else if (at < end()) { at++; u = 0; } else { u = 1; playing = false; } name(); } }
  paint(); tell(); seek(); if (playing || stepping) wake(); }
const play = on => { playing = on; stepping = false; name(); wake(); }, begin = () => { if (calm) u = 1; play(!calm); };
btn('play').onclick = () => { if (at === end()) { restart(); play(true); } else { if (u >= 1) { at++; u = 0; } play(!playing); } };
PlayBar.scrub(root, v => { playing = stepping = resume = false; at = Math.min(Math.floor(v), end()); u = Math.min(1, v - at); name(); paint(); tell(); });
btn('step').onclick = () => { if (at === end()) return; if (u >= 1 || calm || at === 0) { at++; u = 0; } playing = false; if (calm) u = 1; else stepping = true; name(); wake(); };
btn('new').onclick = () => { fresh(Math.random() * 1e9 | 0); begin(); };

// ---------- drawing ----------
const node = (l, i) => [mix(30, w - 82, l / 3), l ? mix(l === 3 ? 58 : 84, h - (l === 3 ? 22 : 48), i / (SIZES[l] - 1)) : h * .56];
const bend = (a, b, t) => { const s = 1 - t, m = (a[0] + b[0]) / 2; return [s * s * s * a[0] + 3 * s * s * t * m + 3 * s * t * t * m + t * t * t * b[0], (s * s * s + 3 * s * s * t) * a[1] + (3 * s * t * t + t * t * t) * b[1]]; };
// The model as cables: a path has as many fibers as it is likely, so what comes into a fork goes out again. Edges are stacked at both ends.
const FIBERS = 26;
function wire(th) { const V = reach(th), U = clamp(h * .115, 34, 44), E = {}, at = (l, i) => node(l, i)[1] - V[l][i] * U / 2, into = SIZES.map(n => Array(n).fill(0));
  th.forEach((T, l) => T.forEach((p, i) => { let out = 0; p.forEach((x, j) => { const m = V[l][i] * x; E[[l, i, j]] = { m, a: [node(l, i)[0], at(l, i) + (out + m / 2) * U], b: [node(l + 1, j)[0], at(l + 1, j) + (into[l + 1][j] + m / 2) * U] }; out += m; into[l + 1][j] += m; }); })); return { V, U, E }; }
function strand(e, off, wd, col, from = 0, to = 1) { if (to <= from) return; c.beginPath(); const n = Math.max(2, Math.ceil(22 * (to - from))); for (let k = 0; k <= n; k++) { const t = mix(from, to, k / n), [x, y] = bend(e.a, e.b, t), q = bend(e.a, e.b, Math.min(1, t + .01)), o = bend(e.a, e.b, Math.max(0, t - .01)), dx = q[0] - o[0], dy = q[1] - o[1], z = Math.hypot(dx, dy) || 1; c[k ? 'lineTo' : 'moveTo'](x - dy / z * off, y + dx / z * off); } c.lineWidth = wd; c.strokeStyle = col; c.stroke(); }
const blend = (a, b, t) => '#' + [1, 3, 5].map(i => Math.round(mix(parseInt(a.slice(i, i + 2), 16), parseInt(b.slice(i, i + 2), 16), t)).toString(16).padStart(2, '0')).join('');
function paint() {
  if (!w) return; c.clearRect(0, 0, w, h); const ph = phase(), q = run.length ? round() : null, go = ph === 'm' ? ease(clamp((u - .2) / .5, 0, 1)) : 0, dry = ph === 'm' ? clamp((u - .8) / .2, 0, 1) : 0, th = ph === 'start' || !q ? th0 : ph === 'done' ? final() : q.th.map((T, l) => T.map((p, i) => p.map((x, j) => mix(x, q.next[l][i][j], go)))), { V, U, E } = wire(th), S = clamp(w / 46, 12, 15);
  const text = Math.round(100 * success(th)) + '%'; if (pct.textContent !== text) pct.textContent = text;
  c.lineCap = 'butt'; c.lineJoin = 'round'; const g = U / FIBERS, edges = Object.entries(E).sort((a, b) => a[1].m - b[1].m);
  const kept = ([key]) => { const [l, i, j] = key.split(',').map(Number); return go > 0 && q.kept.some(k => k[l] === i && k[l + 1] === j); };
  [...edges.filter(e => !kept(e)), ...edges.filter(kept)].forEach(([key, e]) => { const [l, i, j] = key.split(',').map(Number), n = e.m * FIBERS; let fresh = 0;   // how much of this edge's probability comes from the rationales just kept
    if (go) { const here = q.kept.filter(k => k[l] === i); if (here.length) fresh = go * STEP * here.filter(k => k[l + 1] === j).length / here.length / th[l][i][j]; }
    if (n < .6) { strand(e, 0, .9, ROAD2); return; } const old = n * (1 - fresh);
    for (let k = 0; k < n; k++) { const part = Math.min(1, n - k), off = (k + part / 2 - n / 2) * g, isNew = k + .5 * part > old; strand(e, off, g * part + .15, isNew ? blend(k % 2 ? '#e2443a' : '#b81f16', k % 2 ? ROAD : ROAD2, dry) : k % 2 ? ROAD : ROAD2); } });
  // each walker pulls a thread; those of the ones we keep are woven in
  const time = n => (u * 4.2 - n * .13) / 2; if (q && (ph === 'e' || ph === 'm')) q.paths.forEach((k, n) => { const ok = RIGHT.includes(k[3]), t = ph === 'm' ? 1 : time(n); if (t <= 0 || (ph === 'm' && (!ok || go >= 1))) return;
    const lost = ok ? 0 : clamp((t - 1) / .45, 0, 1), from = 3 * lost, to = 3 * Math.min(1, t); for (let l = 0; l < 3; l++) strand(E[[l, k[l], k[l + 1]]], (n % 3 - 1) * 1.6, 1.3, R, clamp(from - l, 0, 1), clamp(to - l, 0, 1)); });
  for (let l = 1; l < 3; l++) for (let i = 0; i < SIZES[l]; i++) { const [x, y] = node(l, i), z = V[l][i] * U + 8; c.fillStyle = K; c.fillRect(x - 2.5, y - z / 2, 5, z); }   // cable ties
  for (let i = 0; i < 4; i++) { const [x, y] = node(3, i), dw = 74, dh = 56; c.beginPath(); c.moveTo(x, y + 18); c.lineTo(x, y + 18 - dh + 20); c.arcTo(x, y + 18 - dh, x + 20, y + 18 - dh, 20); c.arcTo(x + dw, y + 18 - dh, x + dw, y + 18, 20); c.lineTo(x + dw, y + 18); c.closePath(); c.fillStyle = RIGHT.includes(i) ? Y : DIM; c.fill(); c.lineWidth = 2.5; c.strokeStyle = K; c.stroke(); }
  { const [x, y] = node(0, 0); c.fillStyle = W; c.strokeStyle = K; c.lineWidth = 2.5; c.beginPath(); c.arc(x, y, 21, 0, 7); c.fill(); c.stroke(); c.fillStyle = K; c.font = '900 27px Jost, Futura, sans-serif'; c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillText('?', x, y + 1.5); }
  if (!q || ph === 'start' || ph === 'done') return;
  const home = [0, 0, 0, 0], crowd = q.paths.map((k, n) => { const ok = RIGHT.includes(k[3]), slot = ok ? home[k[3]]++ : 0, t = ph === 'm' ? 9 : time(n), o = { f: null, c: [B, R, W][n % 3] }; if (t <= 0) return null;
    if (t < 1) { const z = t * 3, l = Math.min(2, Math.floor(z)), e = E[[l, k[l], k[l + 1]]], p = bend(e.a, e.b, z - l); return [p[0], p[1] + S * .5 + (n % 3 - 1) * 4, { ...o, walk: t * 60, look: [1, 0] }]; }
    const [x, y] = node(3, k[3]); if (ok) { const s = clamp((t - 1) * 4, 0, 1), tx = x + 11 + slot % 4 * 17.5, ty = y + 16 - Math.floor(slot / 4) * 16.5; return [mix(x, tx, s), mix(y + S * .5, ty, s) - Math.sin(s * Math.PI) * 9, { ...o, glad: true }]; }
    const f = t - 1; if (f > .55 || ph === 'm') return null; return [x - f * 34, y + S * .5 - 110 * f + 900 * f * f, { ...o, look: [0, 1] }]; });
  crowd.filter(Boolean).sort((a, b) => a[1] - b[1]).forEach(([x, y, o]) => critter(c, x, y, S, o));
}
new ResizeObserver(() => { const r = Math.min(devicePixelRatio || 1, 2); w = stage.clientWidth; h = stage.clientHeight; if (!w) return; cv.width = w * r; cv.height = h * r; c.setTransform(r, 0, 0, r, 0, 0); paint(); }).observe(stage);
new IntersectionObserver(es => { const e = es[es.length - 1]; visible = e.isIntersecting; if (visible) { if (resume && e.intersectionRatio >= .35) { resume = false; play(true); } wake(); } else if (playing) { resume = true; play(false); } }, { threshold: [0, .35] }).observe(stage);
fresh(62); if (calm) u = 1; name(); tell();
if (location.hash === '#em-debug') EMFigure.star.goto = (a, b) => { playing = false; at = Math.min(a, end()); u = b; name(); paint(); tell(); };
})();

// The third one, which comes first in the post: running times with a time limit. Each lane is a run. The blue ones finished. The red ones were
// stopped at the limit, so in the E-step the model, the curve below, predicts
// finishing times for them, and in the M-step it is refitted to all the times, its own predictions included.
// Time is on a log scale, so the model is a hill, as in the mixture: the density of log x. The exponential's peak is at its mean and its shape is
// fixed, so fitting it slides the hill; the log-normal's is a Gaussian, which slides and stretches. The average is the number in the corner.
// The model is exponential or log-normal, and the switch keeps the same runs.
(() => {
const root = document.getElementById('cap-figure'); if (!root || !window.EMFigure) return;
const { critter, rng, ease, clamp, mix, calm, FADE } = EMFigure.kit, R = '#d4261c', B = '#0d4f9e', Y = '#f5b414', K = '#14110f', LANE = '#dccaa2';
document.head.append(Object.assign(document.createElement('style'), { textContent: `
#cap-figure{margin:2em 0 2.2em;clear:both}#cap-figure .em-stage{height:620px}#cap-figure .em-say{min-height:4.5em}
@media(max-width:735px){#cap-figure .em-stage{height:580px}}
.cap-p{position:absolute;left:0;top:0;font-size:15px;line-height:1.2;pointer-events:none}.cap-p b{display:block;font:900 34px/1 Jost,Futura,sans-serif;font-variant-numeric:tabular-nums}
[data-cap]{background:linear-gradient(#f5b414,#f5b414) 0 100%/100% 0 no-repeat;-webkit-box-decoration-break:clone;box-decoration-break:clone}[data-cap].on{background-size:100% 42%}` }));
root.innerHTML = String.raw`
<div class="em-stage"><canvas role="img" aria-label="Critters race in lanes, one for each run. Blue ones finish. Red ones are stopped at a gate, the time limit. Below them is the model, a hill with a yellow critter on top. Its tail past the gate predicts finishing times for the red ones, who run on to them. Then all the times drop into the model and the hill moves to fit them, again and again. Below, the track of where the hill has been."></canvas><div class="cap-p"><b></b>average time</div></div>
${PlayBar.html({ label: 'Position in the animation', sets: '<div class="pb-set" role="group" aria-label="Model"><span>model</span><button type="button" data-f="expo" aria-pressed="true" title="Exponential">exponential</button><button type="button" data-f="logn" aria-pressed="false" title="Log-normal">log-normal</button></div><div class="pb-set" role="group" aria-label="E-step"><span>E-step</span><button type="button" data-m="one" aria-pressed="true" title="Sample once">sampled</button><button type="button" data-m="exact" aria-pressed="false" title="Work out the average">exact</button></div><div class="pb-set"><button type="button" data-do="new" aria-label="New data" title="New data">'+PlayBar.DIE+'</button></div>' })}
<div class="em-say"><span data-k="start">The blue runs finished. The red ones hit the time limit, so we know only that they would have taken longer. Below is the model, first fitted as if they had finished right there.</span><span data-k="e-one">E-step: the model predicts how long each red run would have taken, by sampling from its tail past the limit.</span><span data-k="e-exact">E-step: the model predicts that each red run takes $c + \mu$, the average of its tail past the limit.</span><span data-k="e-exact-logn">E-step: no sampling. Each red run is spread over the whole tail past the limit. The bars show about how far.</span><span data-k="m-one">M-step: refit the model to all the finishing times, including the ones that it just predicted. The steps shrink over time, so that it settles down.</span><span data-k="m-exact">M-step: refit the model to all the finishing times, including the ones that it just predicted.</span><span data-k="d-one">The model has settled down. Below the hill is where it has been, and the dashed line is where exact EM ends up.</span><span data-k="d-exact">Exact EM has converged.</span></div>`;
const cv = root.querySelector('canvas'), avgOut = root.querySelector('.cap-p b'), stage = cv.parentElement, c = cv.getContext('2d');

// ---------- the algorithm ----------
const RUNS = 14, CAP = 1, LO = .1, HI = 12, TURNS = 32, mean = a => a.reduce((x, y) => x + y, 0) / a.length;
const gauss = r => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()), tailZ = a => { const t = 1 / (1 + .3275911 * Math.abs(a) / Math.SQRT2), e = t * (.254829592 + t * (-.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-a * a / 2) / 2; return a > 0 ? e : 1 - e; };   // P(Z > a)
// Each model: what the M-step averages (stats), the fit to those averages, the density, and the tail past the limit, sampled or worked out (where to draw it, what to average, how far it spreads)
const FAM = {
  expo: { stats: x => [x], fit: ([m]) => ({ mean: m }), hill: (x, q) => x / q.mean * Math.exp(-x / q.mean), top: q => q.mean, sample: (r, q) => CAP - q.mean * Math.log(1 - r()), exact: q => ({ x: CAP + q.mean, stats: [CAP + q.mean] }) },
  logn: { stats: x => [Math.log(x), Math.log(x) ** 2], fit: ([a, b]) => { const s = Math.sqrt(Math.max(1e-4, b - a * a)); return { m: a, s, mean: Math.exp(a + s * s / 2) }; }, hill: (x, q) => Math.exp(-(((Math.log(x) - q.m) / q.s) ** 2) / 2) / (q.s * Math.sqrt(2 * Math.PI)), top: q => Math.exp(q.m),   // the density of log x, and where its peak is
    sample: (r, q) => { for (;;) { const x = Math.exp(q.m + q.s * gauss(r)); if (x > CAP) return x; } },
    exact: q => { const a = (Math.log(CAP) - q.m) / q.s, l = Math.exp(-a * a / 2) / Math.sqrt(2 * Math.PI) / tailZ(a), e = q.m + q.s * l, v = q.s * q.s * Math.max(0, 1 + a * l - l * l); return { x: Math.exp(e), stats: [e, e * e + v], span: [Math.max(CAP, Math.exp(e - Math.sqrt(v))), Math.exp(e + Math.sqrt(v))] }; } } };
const avg = (x, f) => { const z = x.map(f); return z[0].map((_, j) => mean(z.map(q => q[j]))); }, first = (x, F) => F.fit(avg(x, t => F.stats(t ?? CAP)));
function answer(x, F) { let q = first(x, F); for (let i = 0; i < 4000; i++) { const e = F.exact(q); q = F.fit(avg(x, t => t === null ? e.stats : F.stats(t))); } return q; }
const race = seed => { const r = rng(seed); for (;;) { const x = Array.from({ length: RUNS }, () => Math.exp(.1 + .8 * gauss(r))), k = x.filter(t => t > CAP).length, y = x.map(t => t > CAP ? null : t); if (k >= 5 && k <= 9 && Math.min(...x) > .12 && answer(y, FAM.logn).mean < 3.6) return y; } };   // null: stopped at the limit
function simulate(x, mode, seed, F) { const r = rng(seed), T = []; let q = first(x, F), S = avg(x, t => F.stats(t ?? CAP)); while (T.length < TURNS) { const e = mode === 'exact' ? F.exact(q) : null, full = x.map(t => t ?? (e ? e.x : F.sample(r, q))), now = avg(full.map((t, i) => [t, i]), ([t, i]) => e && x[i] === null ? e.stats : F.stats(t)), g = e ? 1 : (T.length + 1) ** -FADE; S = S.map((a, j) => mix(a, now[j], g));
  const next = F.fit(S), d = Math.abs(next.mean - q.mean); T.push({ full, q: next, span: e && e.span }); q = next; if (e && d < .004) break; } return T; }
EMFigure.cap = { race, answer, simulate, first, FAM, CAP };

// ---------- playing ----------
let data, seed, run, q0, goal, fam = 'expo', mode = 'one', at = 0, u = 0, playing = false, stepping = false, raf = 0, last = 0, visible = false, resume = !calm, told = '', w = 0, h = 0;
const end = () => 2 * run.length + 1, phase = () => at === 0 ? 'start' : at === end() ? 'done' : at % 2 ? 'e' : 'm', turn = () => at + 1 >> 1;
const dur = () => at === 0 ? 4 : at === end() ? 1 : (at % 2 ? 2.4 : 2.2) / (stepping || turn() < 3 ? 1 : turn() < 6 ? 1.6 : turn() < 12 ? 2.6 : 5);
const restart = () => { q0 = first(data, FAM[fam]); goal = answer(data, FAM[fam]); run = simulate(data, mode, seed + 7, FAM[fam]); at = 0; u = 0; told = ''; }, fresh = s => { seed = s; data = race(s); restart(); };
const btn = k => root.querySelector(`[data-do=${k}]`), says = {}, phrases = [...document.querySelectorAll('[data-cap]')]; root.querySelectorAll('.em-say>span').forEach(e => { says[e.dataset.k] = e; });
function tell() { const ph = phase(), k = ph === 'e' || ph === 'm' ? ph + '-' + mode + (ph === 'e' && mode === 'exact' && fam === 'logn' ? '-logn' : '') : ph === 'done' ? 'd-' + mode : ph; if (told === k) return; told = k; Object.keys(says).forEach(q => { says[q].classList.toggle('on', q === k); says[q].setAttribute('aria-hidden', q !== k); }); phrases.forEach(p => p.classList.toggle('on', p.dataset.cap === ph && (ph !== 'e' || mode === 'one'))); }
const seek = () => PlayBar.seek(root, at + Math.min(1, u), end() + 1), name = () => { PlayBar.show(root, playing, at === end()); seek(); }, wake = () => { if (!raf && visible) { last = 0; raf = requestAnimationFrame(tick); } };
function tick(now) { raf = 0; const dt = last ? Math.min(.05, (now - last) / 1000) : .016; last = now;
  if (playing || stepping) { u += dt / dur(); if (u >= 1) { if (stepping) { u = 1; stepping = false; } else if (at < end()) { at++; u = 0; } else { u = 1; playing = false; } name(); } }
  paint(); tell(); seek(); if (playing || stepping) wake(); }
const play = on => { playing = on; stepping = false; name(); wake(); }, begin = () => { if (calm) u = 1; play(!calm); };
btn('play').onclick = () => { if (at === end()) { restart(); play(true); } else { if (u >= 1) { at++; u = 0; } play(!playing); } };
PlayBar.scrub(root, v => { playing = stepping = resume = false; at = Math.min(Math.floor(v), end()); u = Math.min(1, v - at); name(); paint(); tell(); });
btn('step').onclick = () => { if (at === end()) return; if (u >= 1 || calm || at === 0) { at++; u = 0; } playing = false; if (calm) u = 1; else stepping = true; name(); wake(); };
btn('new').onclick = () => { fresh(Math.random() * 1e9 | 0); begin(); };
root.querySelectorAll('[data-m]').forEach(b => { b.onclick = () => { mode = b.dataset.m; root.querySelectorAll('[data-m]').forEach(q => q.setAttribute('aria-pressed', q === b)); restart(); at = 1; begin(); }; });   // no need to watch the race again
// Links in the text (<a data-model="logn" href="#cap-figure">) press the button and go back to the race
document.querySelectorAll('a[data-model]').forEach(a => { a.addEventListener('click', () => root.querySelector(`[data-f=${a.dataset.model}]`).click()); });
root.querySelectorAll('[data-f]').forEach(b => { b.onclick = () => { fam = b.dataset.f; root.querySelectorAll('[data-f]').forEach(q => q.setAttribute('aria-pressed', q === b)); restart(); at = 1; begin(); }; });

// ---------- drawing ----------
const X = t => 14 + Math.log(clamp(t, LO, HI) / LO) / Math.log(HI / LO) * (w - 32), TICKS = [[.25, '¼'], [.5, '½'], [1, '1'], [2, '2'], [4, '4'], [8, '8']];
function paint() {
  if (!w) return; c.clearRect(0, 0, w, h); const ph = phase(), t = Math.min(turn(), run.length), top = 74, base = h - 122, G = base - clamp(h * .25, 134, 150), row = (G - top) / RUNS, S = clamp(row * .7, 11, 14), M = FAM[fam], was = k => k <= 0 ? q0 : run[k - 1].q, blend = (a, b, t) => Object.fromEntries(Object.keys(a).map(k => [k, mix(a[k], b[k], t)]));
  const go = ph === 'm' ? ease(clamp((u - .42) / .45, 0, 1)) : 1, mu = ph === 'start' ? q0 : ph === 'e' ? was(t - 1) : blend(was(t - 1), was(t), go), Y0 = i => top + (i + 1) * row, grow = ph === 'start' ? ease(clamp((u - .8) / .17, 0, 1)) : 1;
  const said = grow > 0 ? mu.mean.toFixed(2) : '–'; if (avgOut.textContent !== said) avgOut.textContent = said;
  for (let i = 0; i < RUNS; i++) { c.fillStyle = LANE; c.fillRect(X(LO), Y0(i) - .5, X(HI) - X(LO), 1.2); }
  // the model: a hill, and its tail past the limit, which makes the predictions. Behind it, what it used to be. One scale for the whole run, so a wider hill is lower
  const big = 26, tall = q => M.hill(M.top(q), q), A = (base - G - big * 1.5) / Math.max(tall(q0), ...run.map(z => tall(z.q))), D = (x, m) => base - A * M.hill(x, m) * (m === mu ? grow : 1), curve = (m, a, b) => { for (let k = 0; k <= 90; k++) { const x = a * (b / a) ** (k / 90); c[k ? 'lineTo' : 'moveTo'](X(x), D(x, m)); } }, area = (m, a, b, col, al) => { c.beginPath(); curve(m, a, b); c.lineTo(X(b), base); c.lineTo(X(a), base); c.closePath(); c.globalAlpha = al; c.fillStyle = col; c.fill(); c.globalAlpha = 1; };
  const past = ph === 'start' ? 0 : ph === 'done' ? t : t - 1; c.lineWidth = 1; c.strokeStyle = '#c2aa76'; for (let k = 0, n = past + (ph === 'm' && go > 0 ? 1 : 0); k < n; k++) { if (k && k < n - 4) continue; c.beginPath(); curve(was(k), LO, HI); c.stroke(); }
  if (grow > 0) { area(mu, LO, CAP, B, .22); area(mu, CAP, HI, R, ph === 'e' ? .55 : .3); c.beginPath(); curve(mu, LO, HI); c.lineWidth = 2.5; c.strokeStyle = K; c.stroke(); }
  c.fillStyle = K; c.fillRect(X(LO) - 1, base, X(HI) - X(LO) + 2, 2.5);
  c.font = "14px 'Libre Caslon Text', Georgia, serif"; c.textBaseline = 'alphabetic'; c.textAlign = 'center'; TICKS.forEach(([v, s]) => { c.fillRect(X(v) - .75, base, 1.5, 7); c.fillText(s, X(v), base + 21); });
  c.fillRect(X(CAP) - 1.5, top - 8, 3.5, base - top + 8); c.font = "15px 'Libre Caslon Text', Georgia, serif"; c.fillText('time limit', X(CAP), top - 14);
  // predictions come up out of the tail; then every finishing time drops into the model
  const full = ph === 'start' ? null : run[t - 1].full; if (ph === 'e') data.forEach((d, i) => { if (d !== null) return; const k = ease(clamp((u - .02 * i) / .3, 0, 1)), x = full[i], y0 = D(x, mu), y = mix(y0, Y0(i) - S * .5, k); if (k <= 0) return; c.beginPath(); c.moveTo(X(x), y0); c.lineTo(X(x), y); c.lineWidth = 1.3; c.strokeStyle = R; c.stroke(); c.fillStyle = R; c.beginPath(); c.arc(X(x), y, 3, 0, 7); c.fill(); });
  const span = ph === 'e' && run[t - 1].span; if (span) { const k = ease(clamp((u - .45) / .35, 0, 1)); if (k > 0) data.forEach((d, i) => { if (d !== null) return; const y = Y0(i) - S * .55, x = X(full[i]); c.beginPath(); c.moveTo(mix(x, X(span[0]), k), y); c.lineTo(mix(x, X(span[1]), k), y); c.lineWidth = 3; c.globalAlpha = .4; c.strokeStyle = R; c.stroke(); c.globalAlpha = 1; }); }
  if (ph === 'm') data.forEach((d, i) => { const k = clamp((u - .012 * i) / .3, 0, 1); if (k <= 0 || go >= 1) return; c.fillStyle = d === null ? R : B; c.beginPath(); c.arc(X(full[i]), mix(Y0(i) - S * .5, base - 4, k * k), 3.6 * (1 - go * .99), 0, 7); c.fill(); c.lineWidth = 1; c.strokeStyle = K; c.stroke(); });
  // who rides the hill, and below, where it has been
  if (grow > 0) { const at = q => X(M.top(q)), x = at(mu), step = at(was(t)) - at(was(t - 1)), moving = ph === 'm' && go > 0 && go < 1 && Math.abs(step) > 1, y0 = base + 32, each = (h - 8 - y0) / TURNS, now = ph === 'start' ? 0 : ph === 'e' ? t - 1 : t - 1 + go;
    c.setLineDash([4, 5]); c.lineWidth = 1.5; c.strokeStyle = K; c.beginPath(); c.moveTo(at(goal), y0 - 5); c.lineTo(at(goal), h - 2); c.stroke(); c.setLineDash([]);
    [[5, K], [2.8, Y]].forEach(([wd, col]) => { c.beginPath(); c.moveTo(at(q0), y0); for (let k = 1; k <= Math.floor(now); k++) c.lineTo(at(was(k)), y0 + k * each); c.lineTo(x, y0 + now * each); c.lineWidth = wd; c.lineJoin = c.lineCap = 'round'; c.strokeStyle = col; c.stroke(); }); c.beginPath(); c.arc(x, y0 + now * each, 4.5, 0, 7); c.fillStyle = Y; c.fill(); c.lineWidth = 1.4; c.strokeStyle = K; c.stroke();
    critter(c, x, D(M.top(mu), mu) + 1, big, { f: null, c: Y, walk: moving ? x * .5 : 0, look: [moving ? Math.sign(step) : 0, moving ? 0 : 1], glad: ph === 'done' }); }
  // the runs
  data.forEach((d, i) => { const done = d !== null, gate = X(CAP) - S * .62, stop = done ? X(d) : gate; let x = stop, walk = 0, glad = done, hop = 0;
    if (ph === 'start') { const s = X(LO) + u * 1.35 * (X(CAP) - X(LO)); if (s < x) { x = s; walk = s * .5 + i; glad = false; } else if (!done) { const k = (s - x) / 22; if (k < 1) x -= Math.sin(k * Math.PI) * 9; } }
    else if (!done) { const from = t > 1 ? X(run[t - 2].full[i]) : gate, to = X(full[i]); if (ph === 'e') { const k = ease(clamp((u - .3 - .012 * i) / .5, 0, 1)); x = mix(from, to, k); if (k > 0 && k < 1) walk = x * .5 + i; if (t === 1) { const q = clamp((x - gate) / (S * 2.2), 0, 1); hop = Math.sin(q * Math.PI) * S * .8; } } else x = to; }
    critter(c, x, Y0(i) - hop, S, { f: null, c: done ? B : R, walk, look: [1, 0], glad }); });
}
new ResizeObserver(() => { const r = Math.min(devicePixelRatio || 1, 2); w = stage.clientWidth; h = stage.clientHeight; if (!w) return; cv.width = w * r; cv.height = h * r; c.setTransform(r, 0, 0, r, 0, 0); paint(); }).observe(stage);
new IntersectionObserver(es => { const e = es[es.length - 1]; visible = e.isIntersecting; if (visible) { if (resume && e.intersectionRatio >= .35) { resume = false; play(true); } wake(); } else if (playing) { resume = true; play(false); } }, { threshold: [0, .35] }).observe(stage);
fresh(19); if (calm) u = 1; name(); tell();
if (location.hash === '#em-debug') EMFigure.cap.goto = (m, a, b, f = 'expo') => { root.querySelector(`[data-f=${f}]`).click(); root.querySelector(`[data-m=${m}]`).click(); playing = false; at = Math.min(a, end()); u = b; name(); paint(); tell(); };
})();
