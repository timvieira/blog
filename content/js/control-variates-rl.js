// The third figure in "Control Variates Are Just Linear Regression": tasks of different difficulty as walls that critters try to get over, and how
// noisy each task makes the policy gradient under three baselines. Each task is a softmax over A answers, C of them right. Exact. No libraries.
(() => {
const root = document.getElementById('cv-rl'); if (!root) return;
document.head.append(Object.assign(document.createElement('style'), { textContent: `
#cv-rl{margin:2em 0 2.2em;clear:both}#cv-rl canvas{display:block;width:100%;height:470px}
#cv-rl label{display:grid;grid-template-columns:3em 1fr 5.4em;gap:12px;align-items:center;min-height:44px;font-size:16px}
#cv-rl input{width:100%;margin:0;accent-color:#d4261c}#cv-rl output{text-align:right;font-variant-numeric:tabular-nums}
#cv-rl .cv-bar{display:flex;flex-wrap:wrap;gap:8px;margin:4px 0 10px}#cv-rl p{margin:0;font-size:16px;line-height:1.5;min-height:3em}
#cv-rl button{font:inherit;font-size:15px;min-height:44px;padding:8px 12px;color:#14110f;background:#fffdf6;border:1.5px solid #14110f;cursor:pointer}#cv-rl button[aria-pressed=true]{background:#14110f;color:#fffdf6}` }));
root.innerHTML = `<canvas role="img" aria-label="Four walls of increasing height, the last one impossibly high. Critters that solve the task get over the wall. Below each wall, a bar shows how noisy that task makes the gradient; the bar is wider if the task is more common. At the bottom, three bars compare the average noise with no baseline, one for all, and one per task."></canvas>
<label><span>mix</span><input type="range" data-k="mix" min="-1.2" max="1.2" step="0.05" value="0"><output></output></label>
<label><span>skill</span><input type="range" data-k="skill" min="-3" max="6" step="0.1" value="0"><output></output></label>
<div class="cv-bar" role="group" aria-label="Baseline"><button type="button" aria-pressed="false">No baseline</button><button type="button" aria-pressed="true">One for all</button><button type="button" aria-pressed="false">One per task</button></div><p aria-live="polite"></p>`;
const cv = root.querySelector('canvas'), c = cv.getContext('2d'), skill = root.querySelector('[data-k=skill]'), mix = root.querySelector('[data-k=mix]'), say = root.querySelector('p'), btn = [...root.querySelectorAll('button')];
const R = '#d4261c', B = '#0d4f9e', Y = '#f5b414', K = '#14110f', W = '#fffdf6', P = '#f6eedb', A = 16, C = 4, TRY = 8;
const tasks = [['Easy', -3, .16], ['Medium', 0, .4], ['Hard', 2.5, .66], ['Impossible', Infinity, 1.3]]; let mode = 1, w = 0, h = 0;
function noise(v, b) {   // the trace of the covariance of (R - b) grad log p, given the task
  const right = v / C, wrong = v ? (1 - v) / (A - C) : 1 / A, nr = v ? C : 0, nw = A - nr, sq = nr * right ** 2 + nw * wrong ** 2, len = p => 1 - 2 * p + sq;
  const second = nr * right * (1 - b) ** 2 * len(right) + nw * wrong * b * b * len(wrong), mean = nr * (right * (1 - v)) ** 2 + (v ? nw * (wrong * v) ** 2 : 0); return Math.max(0, second - mean); }
const pass = (s, d) => d === Infinity ? 0 : 1 / (1 + Math.exp(d - s)); window.CVRL = { noise, pass, tasks };
const text = (s, x, y, col, size) => { c.font = `${size || 15}px Georgia, serif`; c.textAlign = 'center'; c.fillStyle = col || K; c.fillText(s, x, y); };
function critter(x, y, glad, s) {
  c.lineWidth = 1.6; c.strokeStyle = K; [-.2, .2].forEach(d => { c.beginPath(); c.moveTo(x + d * s, y - s * .3); c.lineTo(x + d * s, y); c.stroke(); });
  c.beginPath(); c.moveTo(x - s / 2, y - s * .25); c.lineTo(x - s / 2, y - s * .75); c.arc(x, y - s * .75, s / 2, Math.PI, 0); c.lineTo(x + s / 2, y - s * .25); c.closePath(); c.fillStyle = glad ? Y : B; c.fill(); c.stroke();
  [-.19, .19].forEach(d => { c.beginPath(); if (glad) { c.arc(x + d * s, y - s * .68, s * .13, Math.PI * 1.1, Math.PI * 1.9); c.stroke(); } else { c.arc(x + d * s, y - s * .72, s * .14, 0, 7); c.fillStyle = W; c.fill(); c.beginPath(); c.arc(x + d * s, y - s * .76, s * .07, 0, 7); c.fillStyle = K; c.fill(); } }); }
const shares = m => { const e = tasks.map((_, i) => Math.exp(m * i)), t = e.reduce((a, b) => a + b); return e.map(x => x / t); };
const average = (v, q, m) => { const V = v.reduce((a, x, i) => a + q[i] * x, 0); return v.reduce((a, x, i) => a + q[i] * noise(x, [0, V, x][m]), 0); }; window.CVRL.shares = shares; window.CVRL.average = average;
function paint() {
  if (!w) return; const s = +skill.value, q = shares(+mix.value), v = tasks.map(t => pass(s, t[1])), V = v.reduce((a, x, i) => a + q[i] * x, 0), z = v.map(x => noise(x, [0, V, x][mode])), all = [0, 1, 2].map(m => average(v, q, m));
  const col = w / 4, ground = 170, top = ground + 60, base = top + 100, num = x => x < .0005 ? '0' : x < .01 ? x.toFixed(3) : x.toFixed(2); c.clearRect(0, 0, w, h);
  tasks.forEach(([name, , tall], i) => {
    const x = col * (i + .5), size = Math.min(17, col * .17), H = tall * (ground - 26), over = Math.round(v[i] * TRY), step = size * 1.12;
    c.fillStyle = K; c.fillRect(x - 3.5, ground - H, 7, H); c.fillRect(col * i + 5, ground, col - 10, 2);
    for (let n = 0; n < TRY - over; n++) critter(x - 6 - size * .55 - n % 2 * step, ground - (n >> 1) * size * 1.32, false, size);
    for (let n = 0; n < over; n++) critter(x + 6 + size * .55 + n % 2 * step, ground - (n >> 1) * size * 1.32, true, size);
    text(name, x, ground + 19, K, w < 420 ? 14 : 16); text(`${Math.round(q[i] * 100)}% of tasks`, x, ground + 36, K, 13);
    const bw = q[i] / .72 * (col - 10), H2 = Math.min(1, z[i] / .8) * 100; c.fillStyle = R; c.fillRect(x - bw / 2, base - H2, bw, H2); c.fillStyle = K; c.fillRect(col * i + 5, base, col - 10, 1.5); text(num(z[i]), x, base + 16, K, 14); });
  const left = 104, long = w - left - 48; ['No baseline', 'One for all', 'One per task'].forEach((t, m) => { const y = base + 48 + m * 30; c.font = `${m === mode ? 'bold ' : ''}15px Georgia, serif`; c.textAlign = 'left'; c.fillStyle = K; c.fillText(t, 5, y + 5); const L = Math.max(1, all[m] / .76 * long); c.fillStyle = m === mode ? R : '#a89f8c'; c.fillRect(left, y - 8, L, 16); c.fillStyle = K; c.fillText(num(all[m]), left + L + 7, y + 5); });
  skill.nextSibling.textContent = `pass ${Math.round(V * 100)}%`; mix.nextSibling.textContent = +mix.value < -.3 ? 'mostly easy' : +mix.value > .3 ? 'mostly hard' : 'mixed';
  const share = Math.round(100 * q[3] * z[3] / all[mode]), out = 1 - all[2] / all[1];
  say.textContent = [`Without a baseline, every success is a push, even on tasks that were easy.`, `The shared baseline is ${V.toFixed(2)}. The impossible tasks cause ${share}% of the noise.`, `Each task is graded against its own pass rate. That removes ${Math.round(100 * out)}% of the noise that’s left with a shared baseline.`][mode];
}
[skill, mix].forEach(e => e.addEventListener('input', paint)); btn.forEach((b, i) => { b.onclick = () => { mode = i; btn.forEach(o => o.setAttribute('aria-pressed', o === b)); paint(); }; });
new ResizeObserver(() => { const d = Math.min(devicePixelRatio || 1, 2); w = cv.clientWidth; h = cv.clientHeight; cv.width = w * d; cv.height = h * d; c.setTransform(d, 0, 0, d, 0, 0); paint(); }).observe(cv);
})();
