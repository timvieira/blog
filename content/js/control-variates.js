// The figure in "Control Variates Are Just Linear Regression", two views of one slope. Samples: fit a line, then slide each point (g, f) along the slope to
// g = 0, where it lands at f - lambda g. Triangle: f - lambda g slides along a line, on a leash whose length is its
// standard deviation. The critter stands at the fitted slope, which tends to the best one, the foot of the perpendicular, as M grows.
// Units: sd(f) = sd(g) = 1, so the best slope is the correlation. No libraries.
(() => {
const root = document.getElementById('cv-figure'); if (!root) return;
document.head.append(Object.assign(document.createElement('style'), { textContent: `
#cv-figure{margin:2em 0 2.2em;clear:both}
#cv-figure canvas{display:block;width:100%;height:300px}#cv-figure .cv-tri{touch-action:pan-y;cursor:ew-resize}
.cv-two{display:grid;grid-template-columns:1fr 1fr;gap:28px;margin-bottom:10px}
@media(max-width:640px){.cv-two{grid-template-columns:1fr;gap:0}#cv-figure .cv-tri{height:200px}}
#cv-figure button{font:inherit;font-size:15px;min-height:44px;padding:8px 14px;color:#14110f;background:#fffdf6;border:1.5px solid #14110f;cursor:pointer}#cv-figure button:disabled{opacity:.4;cursor:default}
.cv-row{display:grid;grid-template-columns:7.5em 1fr 3.2em;gap:12px;align-items:center;min-height:44px;font-size:16px}
.cv-row input{width:100%;margin:0;accent-color:#d4261c}.cv-row output{text-align:right;font-variant-numeric:tabular-nums}
.cv-say{margin:8px 0 0;font-size:16px;min-height:3.2em}#cv-figure button{margin-top:12px}` }));
root.innerHTML = `<div class="cv-two"><canvas class="cv-dots" role="img" aria-label="A scatter plot of samples of g and f, with a line through their average. Each sample slides along the slope of the line to where g is zero. The landing spots are least spread out at the regression slope."></canvas><canvas class="cv-tri" role="img" aria-label="A critter stands on a horizontal line of estimators, tied to the origin by a leash. The leash is shortest where it meets the line at a right angle."></canvas></div>
<label class="cv-row"><span>samples <i>M</i></span><input type="range" data-k="n" min="0" max="1" step="0.005" value="0.15"><output></output></label>
<label class="cv-row"><span>slope <i>λ</i></span><input type="range" data-k="l" min="-2" max="2" step="0.01" value="0"><output></output></label>
<label class="cv-row"><span>correlation <i>ρ</i></span><input type="range" data-k="r" min="-0.95" max="0.95" step="0.01" value="0.8"><output></output></label>
<p class="cv-say" aria-live="polite"></p><button type="button" data-do="new">New sample</button> <button type="button" data-do="fit">Fit the line</button>`;
const dots = root.querySelector('.cv-dots'), cv = root.querySelector('.cv-tri'), C = cv.getContext('2d'), D = dots.getContext('2d'), inp = k => root.querySelector(`[data-k=${k}]`), say = root.querySelector('.cv-say');
const R = '#d4261c', B = '#0d4f9e', Y = '#f5b414', K = '#14110f', W = '#fffdf6', P = '#f6eedb';
let c = C, w = 0, h = 0, dw = 0, dh = 0;
let lam = 0, tried = false;   // tried: the reader has set the slope by hand
const val = () => { const l = lam, r = +inp('r').value, s = Math.sqrt(1 - r * r); return { l, r, s, v: s * s + (l - r) ** 2 }; };
const U = () => Math.min((w - 50) / 2.4, (h - 100) / 1), OX = () => w / 2, OY = () => h - 36, X = x => OX() + x * U(), YY = y => OY() - y * U();
function line(a, b, x, y, col, lw, dash) { c.beginPath(); c.setLineDash(dash || []); c.moveTo(a, b); c.lineTo(x, y); c.strokeStyle = col; c.lineWidth = lw; c.stroke(); c.setLineDash([]); }
function arrow(a, b, x, y, col) { line(a, b, x, y, col, 4); const t = Math.atan2(y - b, x - a); c.beginPath(); c.moveTo(x, y); [2.65, -2.65].forEach(d => c.lineTo(x + 14 * Math.cos(t + d), y + 14 * Math.sin(t + d))); c.closePath(); c.fillStyle = col; c.fill(); }
function text(s, x, y, col, al) { c.font = 'italic 17px Georgia, serif'; c.textAlign = al || 'center'; c.lineWidth = 5; c.strokeStyle = P; c.strokeText(s, x, y); c.fillStyle = col || K; c.fillText(s, x, y); }
function critter(x, y, glad, lx, ly) {   // y: the feet
  const s = 26; [-5, 5].forEach(d => line(x + d, y - 7, x + d, y - 1, K, 2.5)); c.beginPath(); c.moveTo(x - s / 2, y - 7); c.lineTo(x - s / 2, y - 20); c.arc(x, y - 20, s / 2, Math.PI, 0); c.lineTo(x + s / 2, y - 7); c.closePath();
  c.fillStyle = R; c.fill(); c.strokeStyle = K; c.lineWidth = 2; c.stroke();
  [-5, 5].forEach(d => { c.beginPath(); if (glad) { c.arc(x + d, y - 19, 3.4, Math.PI * 1.1, Math.PI * 1.9); c.strokeStyle = W; c.lineWidth = 2; c.stroke(); } else { c.arc(x + d, y - 20, 4, 0, 7); c.fillStyle = W; c.fill(); c.beginPath(); c.arc(x + d + lx * 1.7, y - 20 + ly * 1.7, 2, 0, 7); c.fillStyle = K; c.fill(); } }); }
// ---------- the samples ----------
const MIN = 5, MAX = 1000; let G, E;
const count = () => Math.round(MIN * (MAX / MIN) ** +inp('n').value);
function sample(seed) { let t = seed; const rnd = () => { t = t + 0x6D2B79F5 | 0; let z = Math.imul(t ^ t >>> 15, 1 | t); z = z + Math.imul(z ^ z >>> 7, 61 | z) ^ z; return ((z ^ z >>> 14) >>> 0) / 4294967296; };
  const z = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd()); G = []; E = []; for (let i = 0; i < MAX; i++) { G.push(z()); E.push(z()); } }
function fitted() {   // least squares on the first n samples; f is measured from mu
  const n = count(), r = +inp('r').value, s = Math.sqrt(1 - r * r), g = G.slice(0, n), f = g.map((x, i) => r * x + s * E[i]), mean = a => a.reduce((q, x) => q + x, 0) / n, gb = mean(g), fb = mean(f);
  return { n, g, f, gb, fb, slope: g.reduce((q, x, i) => q + (x - gb) * (f[i] - fb), 0) / g.reduce((q, x) => q + (x - gb) ** 2, 0) }; }
function scatter(S) {
  if (!dw) return; c = D; const l = lam, { n, gb, fb } = S, u = Math.min(dw / 6, dh / 6), x0 = dw / 2, y0 = dh / 2, X = x => x0 + x * u, Y1 = y => y0 - y * u, a = fb - l * gb, thin = Math.min(1, Math.sqrt(40 / n));
  const land = S.g.map((g, i) => S.f[i] - l * g), sd = Math.sqrt(land.reduce((q, x) => q + (x - a) ** 2, 0) / n);
  c.clearRect(0, 0, dw, dh); c.save(); c.beginPath(); c.rect(0, 0, dw, dh); c.clip();
  line(0, Y1(0), dw, Y1(0), K, 1.5, [4, 5]); line(x0, 0, x0, dh, K, 1.5);
  c.globalAlpha = .24 * thin * thin; S.g.forEach((g, i) => line(X(g), Y1(S.f[i]), x0, Y1(land[i]), B, 1));
  c.globalAlpha = thin; S.g.forEach((g, i) => { c.beginPath(); c.arc(X(g), Y1(S.f[i]), 1.8 + 1.9 * thin, 0, 7); c.fillStyle = B; c.fill(); });
  c.globalAlpha = .35; line(x0, Y1(a - sd), x0, Y1(a + sd), R, 13); c.globalAlpha = thin; land.forEach(y => line(x0 - 6, Y1(y), x0 + 6, Y1(y), R, 1.5)); c.globalAlpha = 1;
  if (tried) line(X(-4), Y1(fb - S.slope * (gb + 4)), X(4), Y1(fb + S.slope * (4 - gb)), K, 1.5, [7, 6]);
  line(X(-4), Y1(a - 4 * l), X(4), Y1(a + 4 * l), K, 2.5);
  c.beginPath(); c.arc(x0, Y1(a), 6, 0, 7); c.fillStyle = Y; c.fill(); c.lineWidth = 2; c.strokeStyle = K; c.stroke();
  text('f', x0 - 16, 18); text('g', dw - 10, Y1(0) + 20, B); text('μ', 10, Y1(0) - 8); c.restore();
}
function paint() {
  const S = fitted(); if (!tried) lam = S.slope; inp('l').value = lam; scatter(S); c = C; if (!w) return; const { l, r, s, v } = val(), y = YY(s), px = Math.max(16, Math.min(w - 16, X(r - l))), home = Math.abs(l - r) < .02; c.clearRect(0, 0, w, h);
  line(X(-r), y, X(r), y, Y, 12);                       // better than plain Monte Carlo
  line(0, y, w, y, K, 2);
  line(X(0), OY(), X(0), y, K, 1.5, [4, 5]);            // the perpendicular
  { const q = 11; c.beginPath(); c.moveTo(X(0) + q, y); c.lineTo(X(0) + q, y + q); c.lineTo(X(0), y + q); c.lineWidth = home ? 3 : 1.5; c.strokeStyle = home ? R : K; c.stroke(); }
  arrow(X(0), OY(), X(1), OY(), B); text('g(X)', X(1) + 4, OY() + 24, B, 'right');
  arrow(X(0), OY(), X(r), y, K); text('f(X) − μ', X(r / 2) + (r < 0 ? -10 : 10), YY(s / 2) + 14, K, r < 0 ? 'right' : 'left');
  line(X(0), OY(), px, y, R, 5);                        // the leash
  c.beginPath(); c.arc(X(0), OY(), 6, 0, 7); c.fillStyle = K; c.fill();
  (Math.abs(r) < .15 ? [[r, '0']] : [[r, '0'], [0, 'λ*'], [-r, '2λ*']]).forEach(([x, t]) => { line(X(x), y - 6, X(x), y + 6, K, 2); if (X(x) > 12) text(t, X(x), y - 46); });
  critter(px, y, home, Math.sign(-(r - l)) * .6, .8);
  const f = (z, d = 2) => (Math.abs(z) < .005 ? 0 : z).toFixed(d).replace('-', '−'); inp('l').nextSibling.textContent = f(l); inp('r').nextSibling.textContent = f(r);
  inp('n').nextSibling.textContent = S.n; root.querySelector('[data-do=fit]').disabled = !tried;
  const pc = z => Math.round(z * 100) + '%'; say.textContent = (tried ? `Your slope is ${f(l)}. The fit is ${f(S.slope)}, and the best is ${f(r)}. ` : `The fitted slope is ${f(l)}, and the best is ${f(r)}. `)
    + `Variance: ${pc(v)} of plain Monte Carlo’s` + (v > 1.005 ? ', so it’s worse than ignoring g!' : Math.abs(v - 1) <= .005 ? ', no better than ignoring g.' : pc(v) === pc(s * s) ? ', as good as it gets.' : `. The best slope gets ${pc(s * s)}.`);
}
root.querySelectorAll('input').forEach(i => i.addEventListener('input', () => { tried = i.dataset.k === 'l'; if (tried) lam = +i.value; paint(); }));
let held = false; const drag = e => { if (!held) return; const { r } = val(); let l = r - (e.clientX - cv.getBoundingClientRect().left - OX()) / U(); lam = Math.max(-2, Math.min(2, l)); tried = true; paint(); };
cv.addEventListener('pointerdown', e => { held = true; cv.setPointerCapture(e.pointerId); drag(e); }); cv.addEventListener('pointermove', drag); ['pointerup', 'pointercancel'].forEach(t => cv.addEventListener(t, () => { held = false; }));
root.querySelector('[data-do=new]').onclick = () => { sample(Math.random() * 1e9 | 0); tried = false; paint(); };
root.querySelector('[data-do=fit]').onclick = () => { tried = false; paint(); };
sample(182);
const fit = (e, c) => { const d = Math.min(devicePixelRatio || 1, 2), a = e.clientWidth, b = e.clientHeight; e.width = a * d; e.height = b * d; c.setTransform(d, 0, 0, d, 0, 0); return [a, b]; };
new ResizeObserver(() => { [w, h] = fit(cv, C); [dw, dh] = fit(dots, D); paint(); }).observe(root.querySelector('.cv-two'));
})();
