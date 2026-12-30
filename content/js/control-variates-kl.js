// The second figure in "Control Variates Are Just Linear Regression": estimating KL(p||q), where q is a toy language model that writes movie
// reviews and p is q tuned to be positive. Each dot is a review. k3 slides it along the tangent at g = 0. Variances are exact (dynamic programming). No libraries.
(() => {
const root = document.getElementById('cv-kl'); if (!root) return;
document.head.append(Object.assign(document.createElement('style'), { textContent: `
#cv-kl{margin:2em 0 2.2em;clear:both}#cv-kl canvas{display:block;width:100%;height:340px}
#cv-kl label{display:grid;grid-template-columns:7.5em 1fr 3.2em;gap:12px;align-items:center;min-height:44px;font-size:16px}
#cv-kl input{width:100%;margin:0;accent-color:#d4261c}#cv-kl output{text-align:right;font-variant-numeric:tabular-nums}
#cv-kl p{margin:8px 0 0;font-size:16px;line-height:1.5}#cv-kl .cv-worst{min-height:6em}
#cv-kl .cv-bar{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
#cv-kl button{font:inherit;font-size:15px;min-height:44px;padding:8px 14px;color:#14110f;background:#fffdf6;border:1.5px solid #14110f;cursor:pointer}#cv-kl button[aria-pressed=true]{background:#14110f;color:#fffdf6}` }));
root.innerHTML = `<canvas role="img" aria-label="Each dot is a generated movie review, placed by its ratio and its log-ratio, with the tangent line of k3 and the best line. With more tuning, a few reviews run far to the right."></canvas>
<label><span>tuning <i>β</i></span><input type="range" min="0.05" max="2" step="0.05" value="0.5"><output></output></label>
<p class="cv-say" aria-live="polite"></p><p class="cv-worst"></p>
<div class="cv-bar"><button type="button" data-m="0" aria-pressed="true">Whole review</button><button type="button" data-m="1" aria-pressed="false">Token by token</button><button type="button" data-do="new">New reviews</button></div>`;
const cv = root.querySelector('canvas'), c = cv.getContext('2d'), inp = root.querySelector('input'), say = root.querySelector('.cv-say'), worst = root.querySelector('.cv-worst');
const R = '#d4261c', B = '#0d4f9e', Y = '#f5b414', K = '#14110f', P = '#f6eedb', N = 150;

// ---------- the language models ----------
const score = { great: 1, fun: .7, brilliant: 1.2, charming: .8, boring: -.8, awful: -1.2, terrible: -1.1, predictable: -.5, loved: 1, hated: -1 };
const adj = { great: .15, fun: .13, brilliant: .1, charming: .1, boring: .17, awful: .12, terrible: .12, predictable: .11 }, part = f => Object.fromEntries(Object.entries(adj).map(([k, v]) => [k, v * f]));
const next = { '<s>': { this: .4, the: .4, i: .2 }, this: { movie: 1 }, the: { acting: .35, plot: .35, ending: .3 }, i: { loved: .5, hated: .5 }, loved: { this: .4, the: .6 }, hated: { this: .4, the: .6 },
  was: { ...part(.75), really: .13, so: .12 }, really: adj, so: adj, and: { the: .5, ...part(.5) }, '.': { '</s>': .4, the: .3, this: .15, i: .15 } };
['movie', 'acting', 'plot', 'ending'].forEach(w => { next[w] = { was: .75, '.': .25 }; }); Object.keys(adj).forEach(w => { next[w] = { '.': .7, and: .3 }; });
const words = Object.keys(next), M = words.length, id = Object.fromEntries(words.map((w, i) => [w, i])); id['</s>'] = M;
const q = words.map(w => Object.entries(next[w]).map(([v, x]) => [id[v], x, score[v] || 0, v]));
const tune = b => q.map(row => { const z = row.reduce((a, [, x, s]) => a + x * Math.exp(b * s), 0); return row.map(([j, x, s]) => { const p = x * Math.exp(b * s) / z; return [j, p, Math.log(x / p)]; }); });   // [next, p, log r]
function solve(A, b) { const n = b.length; A = A.map((r, i) => [...r, b[i]]); for (let i = 0; i < n; i++) { let k = i; for (let j = i + 1; j < n; j++) if (Math.abs(A[j][i]) > Math.abs(A[k][i])) k = j; [A[i], A[k]] = [A[k], A[i]];
  for (let j = i + 1; j < n; j++) { const f = A[j][i] / A[i][i]; if (f) for (let l = i; l <= n; l++) A[j][l] -= f * A[i][l]; } } const x = Array(n); for (let i = n - 1; i >= 0; i--) { x[i] = A[i][n]; for (let j = i + 1; j < n; j++) x[i] -= A[i][j] * x[j]; x[i] /= A[i][i]; } return x; }
function exact(p) {   // the expected total of a per-token cost, and of the product of two totals
  const total = (weight, cost) => solve(p.map((row, i) => { const a = Array(M).fill(0); a[i] = 1; row.forEach(e => { if (e[0] < M) a[e[0]] -= weight(e); }); return a; }), p.map(row => row.reduce((t, e) => t + cost(e), 0)));
  const pr = e => e[1], F = e => -e[2], G = e => Math.expm1(e[2]), one = A => total(pr, e => e[1] * A(e)), at = (v, j) => j < M ? v[j] : 0;
  const two = (A, C) => { const a = one(A), b = one(C); return total(pr, e => e[1] * (A(e) * C(e) + A(e) * at(b, e[0]) + C(e) * at(a, e[0])))[0]; };
  const kl = one(F)[0], back = total(e => e[1] * Math.exp(e[2]), e => e[1] * Math.exp(e[2]) * e[2])[0], mc = two(F, F) - kl * kl, vg = two(G, G), cov = two(F, G);
  const sq = e => e[1] * Math.exp(2 * e[2]); let v = Array(M).fill(1), grow = 0; for (let t = 0; t < 400; t++) { v = p.map(row => row.reduce((a, e) => a + sq(e) * at(v, e[0]), 0)); const m = Math.max(...v); if (t > 200) grow += Math.log(m) / 199; v = v.map(x => x / m); }
  const chi = grow < 0 ? total(sq, e => e[0] === M ? sq(e) : 0)[0] - 1 : Infinity;
  return { kl, mc, best: [-(kl + back) / chi, cov / vg], k3: [mc + chi - 2 * (kl + back), mc + vg + 2 * cov], opt: [mc - (kl + back) ** 2 / chi, mc - cov * cov / vg] }; }

// ---------- the figure ----------
let U = [], seed = 0, mode = 0, w = 0, h = 0;
function rng(s) { return () => { s = s + 0x6D2B79F5 | 0; let z = Math.imul(s ^ s >>> 15, 1 | s); z = z + Math.imul(z ^ z >>> 7, 61 | z) ^ z; return ((z ^ z >>> 14) >>> 0) / 4294967296; }; }
function reviews(p) { return Array.from({ length: N }, (_, i) => { const r = rng(seed + i * 7919); let x = 0, f = 0, G = 0, s = []; while (x < M) { let u = r(), e; for (e of p[x]) if ((u -= e[1]) < 0) break; f -= e[2]; G += Math.expm1(e[2]); x = e[0]; if (x < M) s.push(words[x]); } return { f, g: [Math.expm1(-f), G], s: s.join(' ').replace(/ \./g, '.').replace(/\bi\b/g, 'I').replace(/(^|\. )([a-z])/g, (m, a, b) => a + b.toUpperCase()) }; }); }
const line = (a, b, x, y, col, lw, dash) => { c.beginPath(); c.setLineDash(dash || []); c.moveTo(a, b); c.lineTo(x, y); c.strokeStyle = col; c.lineWidth = lw; c.stroke(); c.setLineDash([]); };
const text = (s, x, y, col, al) => { c.font = 'italic 16px Georgia, serif'; c.textAlign = al || 'center'; c.lineWidth = 5; c.strokeStyle = P; c.strokeText(s, x, y); c.fillStyle = col; c.fillText(s, x, y); };
function paint() {
  if (!w) return; const b = +inp.value, p = tune(b), S = exact(p), D = reviews(p), slope = S.best[mode];
  const x0 = w * .36, u = Math.min((w - x0) / 4.4, h / 6.4), y0 = h * .6, X = g => x0 + g * u, V = f => y0 - f * u; c.clearRect(0, 0, w, h); c.save(); c.beginPath(); c.rect(0, 0, w, h); c.clip();
  line(x0, 0, x0, h, K, 1.5); line(0, V(0), w, V(0), K, 1);
  c.globalAlpha = .16; D.forEach(d => line(X(d.g[mode]), V(d.f), x0, V(d.f + d.g[mode]), R, 1)); c.globalAlpha = 1;
  if (!mode) { c.beginPath(); for (let i = 0; i <= 300; i++) { const g = -.998 + i / 300 * ((w - x0) / u + 1), y = V(-Math.log1p(g)); i ? c.lineTo(X(g), y) : c.moveTo(X(g), y); } c.strokeStyle = B; c.lineWidth = 1.5; c.stroke(); }
  const ends = (a, l, col, dash) => line(X(-4), V(a - 4 * l), X(12), V(a + 12 * l), col, 2.5, dash); ends(0, -1, R); ends(S.kl, slope, K, [8, 6]);
  D.forEach(d => { const g = d.g[mode]; c.globalAlpha = .6; line(x0 - 15, V(d.f + g), x0 - 3, V(d.f + g), R, 1.5); line(x0 + 3, V(d.f - slope * g), x0 + 15, V(d.f - slope * g), K, 1.5); c.beginPath(); c.arc(X(g), V(d.f), 3.2, 0, 7); c.fillStyle = B; c.fill(); c.globalAlpha = 1; });
  c.beginPath(); c.arc(x0, V(S.kl), 5.5, 0, 7); c.fillStyle = Y; c.fill(); c.strokeStyle = K; c.lineWidth = 2; c.stroke();
  const g1 = h * .33 / u; text(mode ? 'k₃, token by token' : 'tangent (k₃)', X(g1) - 14, V(-g1) + 6, R, 'right'); const ye = V(S.kl + slope * (w - x0) / u); text('best line', w - 8, Math.min(h - 14, ye - 10), K, 'right'); text('f', x0 - 24, 18, K); text('g', w - 10, V(0) + 18, K); c.restore();
  const pc = v => v === Infinity ? 'infinite variance' : `${v / S.mc < .1 ? (100 * v / S.mc).toFixed(1) : Math.round(100 * v / S.mc)}% of the variance`, n = z => z.toFixed(2).replace('-', '−').replace('−0.00', '0');
  inp.nextSibling.textContent = b.toFixed(2);
  say.textContent = `The KL divergence is ${S.kl.toFixed(S.kl < .1 ? 3 : 2)}, and the best slope is ${n(slope)}. Compared to plain Monte Carlo, k₃ has ${pc(S.k3[mode])}, and the best slope has ${pc(S.opt[mode])}.`;
  const top = D.reduce((a, d) => d.f < a.f ? d : a), off = D.filter(d => X(d.g[mode]) > w).length, cut = top.s.length > 190 ? top.s.slice(0, top.s.lastIndexOf(' ', 180)) + ' …' : top.s;
  worst.textContent = `Largest ratio (${Math.exp(-top.f).toLocaleString('en-US', { maximumSignificantDigits: 2 })}): “${cut}”` + (off ? ` ${off} of the ${N} reviews ${off > 1 ? 'are' : 'is'} off the chart to the right.` : '');
}
inp.addEventListener('input', paint);
root.querySelectorAll('[data-m]').forEach(b => { b.onclick = () => { mode = +b.dataset.m; root.querySelectorAll('[data-m]').forEach(o => o.setAttribute('aria-pressed', o === b)); paint(); }; });
root.querySelector('[data-do=new]').onclick = () => { seed = Math.random() * 1e9 | 0; paint(); }; seed = 11; window.CVKL = { exact, tune };
new ResizeObserver(() => { const d = Math.min(devicePixelRatio || 1, 2); w = cv.clientWidth; h = cv.clientHeight; cv.width = w * d; cv.height = h * d; c.setTransform(d, 0, 0, d, 0, 0); paint(); }).observe(cv);
})();
