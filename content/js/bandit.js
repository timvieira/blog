// The figure in "Bandit Feedback: Fill in the Blanks": a critter presses one of three buttons, we see a random reward (one more or one less than that button's average), and three guesses fill in
// the rest of the vector. Real rewards are red, guesses blue, and the corrected entry purple, as in the post's equations. No libraries.
(() => {
const root = document.getElementById('bandit-vectors'); if (!root) return;
const P = [.5, .3, .2], R = [5, 7, 9], G = [[0, 0, 0], [6.4, 6.4, 6.4], [6, 7, 8]], NAMES = ['zeros', 'one guess for all', 'a guess for each'];
const KEY = ['triangle', 'square', 'circle'], SHAPE = ['▲', '■', '●'], INK = '#14110f', RED = '#c81f16', BLUE = '#0d4f9e', MIX = '#7a1fa2';
document.head.append(Object.assign(document.createElement('style'), { textContent: `
#bandit-vectors{margin:2em auto 2.2em;max-width:460px;clear:both;text-align:center}#bandit-vectors svg{display:block;width:100%;height:auto;font-family:inherit}
#bandit-vectors [role=button]{cursor:pointer}#bandit-vectors [role=button]:focus{outline:none}#bandit-vectors [role=button]:focus-visible .cap{stroke:${BLUE};stroke-width:3}
#bandit-vectors .sums{min-height:9.4em;font-size:.95em;line-height:1.75}#bandit-vectors .grid{display:inline-grid;grid-template-columns:auto auto;column-gap:14px;text-align:left}
#bandit-vectors sub{line-height:0}#bandit-vectors .sums i{font-style:italic}#bandit-vectors button{margin-top:.7em;padding:7px 14px;font:500 15px/1.2 Jost,Futura,sans-serif;color:${INK};background:#fffdf6;border:1.5px solid ${INK};border-radius:5px;cursor:pointer}
#bandit-vectors button:hover{background:#e2d6b8}#bandit-vectors button:focus-visible{outline:3px solid ${BLUE};outline-offset:2px}` }));
root.innerHTML = `<svg viewBox="0 0 340 236"></svg><div class="sums" aria-live="polite" aria-atomic="true"></div><button type="button">Press a random button</button>`;
const svg = root.querySelector('svg'), sums = root.querySelector('.sums'), still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const el = (tag, at, up = svg) => { const e = document.createElementNS('http://www.w3.org/2000/svg', tag); for (const k in at) e.setAttribute(k, at[k]); up.append(e); return e; };
const text = (s, x, y, size, at) => { const e = el('text', { x, y, 'font-size': size, 'text-anchor': 'middle', fill: INK, ...at }); e.textContent = s; return e; };
const num = v => v.toFixed(Math.abs(v - Math.round(v)) < .05 ? 0 : 1), X = [102, 156, 208, 260, 312], TOP = 96, ROW = 42, half = 20.5, cells = [], caps = [];
let A = 2, seen = 10, busy = false;
const band = el('rect', { x: 5, width: 330, height: ROW - 6, rx: 4, fill: '#fbdf93' });
text('what we fill in, ', X[2], 24, 16).innerHTML += `<tspan font-style="italic" fill="${MIX}">r̂</tspan>(<tspan font-style="italic">A</tspan>, <tspan font-style="italic" fill="${RED}">R</tspan>)`;
el('path', { d: `M${X[1] - 22} 40v-6H${X[3] + 22}v6`, fill: 'none', stroke: INK, 'stroke-width': 1.3 });
[['we see', 0, 76, 12.5], ['zeros', 1, 76, 12.5], ['one guess', 2, 62, 11.5], ['for all', 2, 76, 11.5], ['a guess', 3, 62, 11.5], ['for each', 3, 76, 11.5], ['average', 4, 62, 11.5]].forEach(([s, j, y, size]) => text(s, X[j], y, size));
text('r', X[4], 77, 15, { 'font-style': 'italic', fill: RED });
X.forEach((x, j) => {
  [-1, 1].forEach(s => el('path', { d: `M${x + s * (half - 6)} ${TOP - 8}H${x + s * half}V${TOP + 3 * ROW + 2}H${x + s * (half - 6)}`, fill: 'none', stroke: INK, 'stroke-width': 1.8 }));
  cells[j] = R.map((_, a) => text('', x, TOP + a * ROW + 25, j % 4 ? 17.5 : 18.5)); });
R.forEach((_, a) => {
  const y = TOP + a * ROW + 4, g = el('g', { tabindex: 0, role: 'button', 'aria-label': `Press the ${KEY[a]}` });
  el('rect', { x: 0, y: y - 6, width: 76, height: 40, fill: 'transparent' }, g); el('rect', { x: 45, y: y + 3, width: 27, height: 26, rx: 5, fill: INK }, g);
  const cap = caps[a] = el('g', {}, g); el('rect', { class: 'cap', x: 45, y, width: 27, height: 25, rx: 5, fill: '#fffdf6', stroke: INK, 'stroke-width': 1.6 }, cap);
  el('path', { d: ['M0 -6.8L7.4 6H-7.4Z', 'M-6 -6H6V6H-6Z', 'M-6.8 0a6.8 6.8 0 1 0 13.6 0a6.8 6.8 0 1 0 -13.6 0'][a], fill: INK, transform: `translate(58.5 ${y + 12.5})` }, cap);
  g.addEventListener('mousedown', e => e.preventDefault()); g.addEventListener('click', () => press(a));
  g.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); press(a); } }); });
const critter = el('g', { style: 'pointer-events:none' });
el('path', { d: 'M-5 -8V0M5 -8V0', stroke: INK, 'stroke-width': 2, 'stroke-linecap': 'round' }, critter); el('path', { d: 'M-12 -5V-23A12 12 0 0 1 12 -23V-5Z', fill: INK }, critter);
[-4.6, 4.6].forEach(x => { el('circle', { cx: x, cy: -23, r: 3.7, fill: '#fff' }, critter); el('circle', { cx: x + 1.4, cy: -22.6, r: 1.7, fill: INK }, critter); });
critter.append(text('π', 0, -8, 14, { fill: '#fff', 'font-style': 'italic', 'font-weight': 'bold' }));   // the policy's jersey
const place = y => critter.setAttribute('transform', `translate(24 ${y + 32})`), tint = (c, s) => `<span style="color:${c}">${s}</span>`, sub = s => `<i>${s}<sub>A</sub></i>`;
function show(stage) {   // 0: in the air, 1: we see the reward, 2: the guesses are corrected
  R.forEach((r, a) => {
    const hit = a === A && stage > 0; caps[a].setAttribute('transform', `translate(0 ${hit ? 3 : 0})`);
    cells[0][a].textContent = hit ? num(seen) : '?'; cells[0][a].setAttribute('fill', hit ? RED : '#8a7f6b'); cells[4][a].textContent = num(r); cells[4][a].setAttribute('fill', RED);
    G.forEach((g, k) => { const fix = hit && stage > 1, e = cells[k + 1][a]; e.textContent = num(fix ? g[a] + (seen - g[a]) / P[a] : g[a]); e.setAttribute('fill', fix ? MIX : BLUE); e.setAttribute('font-weight', fix ? 'bold' : 'normal'); }); });
  band.setAttribute('y', TOP + A * ROW + .5); band.style.opacity = stage ? 1 : 0; sums.style.visibility = stage > 1 ? 'visible' : 'hidden';
  if (stage > 1) sums.innerHTML = `<div><i>A</i> = <span role="img" aria-label="${KEY[A]}">${SHAPE[A]}</span>, which we press with probability ${sub('π')} = ${P[A]}</div>
    <div class="grid"><span></span><span>${tint(BLUE, sub('b'))} + (${tint(RED, '<i>R</i>')} − ${tint(BLUE, sub('b'))}) / ${sub('π')}</span>${G.map((g, k) => `<span>${NAMES[k]}</span><span>${tint(BLUE, num(g[A]))} + (${tint(RED, seen)} − ${tint(BLUE, num(g[A]))}) / ${P[A]} = <b>${tint(MIX, num(g[A] + (seen - g[A]) / P[A]))}</b></span>`).join('')}</div>`; }
function press(a) {
  if (busy) return; const from = A; A = a; seen = R[a] + (Math.random() < .5 ? -1 : 1); if (still) { place(TOP + A * ROW); show(2); return; }
  busy = true; show(0); let t0;
  requestAnimationFrame(function hop(t) { t0 ??= t; const x = Math.min(1, (t - t0) / 600), e = x * x * (3 - 2 * x); place(TOP + (from + (A - from) * e) * ROW - Math.sin(Math.PI * x) * 16);
    if (x < 1) requestAnimationFrame(hop); else { show(1); setTimeout(() => { show(2); busy = false; }, 900); } }); }
root.querySelector('button').addEventListener('click', () => { const u = Math.random(); press(u < P[0] ? 0 : u < P[0] + P[1] ? 1 : 2); });
place(TOP + A * ROW); show(2);
})();
