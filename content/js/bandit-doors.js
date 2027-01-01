// The opening of "Bandit Feedback: Fill in the Blanks": a critter opens one of three doors, likes the prize, and then wonders about the other two.
// Whenever it looks away from a closed door, somebody peeks out. Moves only while on screen; a tap pauses it. No libraries.
(() => {
const root = document.getElementById('bandit-doors'); if (!root) return;
const W = 340, H = 174, INK = '#14110f', CARD = '#fffdf6', RED = '#c81f16', YELLOW = '#f5b81c', DX = [66, 170, 274], DW = 58, DT = 40, DB = 126, GROUND = 184;
const P = [.5, .3, .2], still = matchMedia('(prefers-reduced-motion: reduce)').matches, canvas = document.createElement('canvas'), g = canvas.getContext('2d');
Object.assign(root.style, { maxWidth: '460px', margin: '1.6em auto 2em', clear: 'both' });
canvas.style.cssText = 'display:block;width:100%;height:auto;cursor:pointer;touch-action:manipulation';
canvas.setAttribute('role', 'img'); canvas.setAttribute('aria-label', root.textContent.trim()); root.replaceChildren(canvas);
const D = Math.max(2, window.devicePixelRatio || 1); canvas.width = W * D; canvas.height = H * D;
let A = 1, old = 0, t = still ? .48 : 0, play = !still, seen = false, last, raf = 0;
const ease = x => (x = Math.max(0, Math.min(1, x)), x * x * (3 - 2 * x)), bump = (a, b, w) => ease((t - a) / w) * (1 - ease((t - b) / w));
function shape(i, x, y, s) { g.beginPath(); if (i === 0) { g.moveTo(x, y - s); g.lineTo(x + s * 1.08, y + s * .85); g.lineTo(x - s * 1.08, y + s * .85); } else if (i === 1) g.rect(x - s * .88, y - s * .88, s * 1.76, s * 1.76); else g.arc(x, y, s, 0, 7); g.closePath(); g.fill(); }
function eye(x, y, dx, dy, r = 4.6) { g.fillStyle = '#fff'; g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); g.fillStyle = INK; g.beginPath(); g.arc(x + dx * r * .45, y + dy * r * .45, r * .48, 0, 7); g.fill(); }
// The prizes stand on (0, 0) and get better from door to door, like the rewards in the post: cherries, an ice cream, a cake.
function prize(i) {
  const path = (d, fill, line = 1.7) => { const p = new Path2D(d); if (fill) { g.fillStyle = fill; g.fill(p); } g.strokeStyle = INK; g.lineWidth = line; g.stroke(p); };
  g.lineJoin = g.lineCap = 'round';
  if (i === 0) { path('M-7 -12Q-6 -28 5 -35Q7 -24 8 -10', null, 2); path('M5 -35Q14 -41 19 -33Q11 -29 5 -35Z', CARD); path('M-15 -8a8 8 0 1 0 16 0a8 8 0 1 0 -16 0Z', RED); path('M0 -7a8 8 0 1 0 16 0a8 8 0 1 0 -16 0Z', RED); }
  else if (i === 1) { path('M-10 -29L0 -1L10 -29Z', YELLOW); path('M-5 -29L3.3 -10M5 -29L-3.3 -10', null, 1.2); path('M-9 -44a9 9 0 0 1 18 0Z', CARD); path('M-12 -29Q-14 -43 0 -43Q14 -43 12 -29Q9 -25 6 -29Q3 -25 0 -29Q-3 -25 -6 -29Q-9 -25 -12 -29Z', RED); path('M-3 -55a3 3 0 1 0 6 0a3 3 0 1 0 -6 0Z', RED); }
  else { path('M-19 0H19', null, 2.4); path('M-17 -1V-19H17V-1Z', CARD); path('M-17 -19H17V-13Q14 -8 11 -13Q8 -8 5.5 -13Q3 -8 0 -13Q-3 -8 -5.5 -13Q-8 -8 -11 -13Q-14 -8 -17 -13Z', RED);
    path('M-11 -19V-35H11V-19Z', CARD); path('M-11 -35H11V-30Q8 -25 5.5 -30Q3 -25 0 -30Q-3 -25 -5.5 -30Q-8 -25 -11 -30Z', RED);
    for (const x of [-6, 0, 6]) { path(`M${x} -35V-44`, null, 2.2); g.fillStyle = YELLOW; g.beginPath(); g.ellipse(x, -48.5, 2, 3.4, 0, 0, 7); g.fill(); g.lineWidth = 1; g.stroke(); } } }
function critter(x, y, lx, ly, happy) {
  g.strokeStyle = INK; g.lineWidth = 2.6; g.lineCap = 'round'; g.beginPath(); for (const d of [-6, 6]) { g.moveTo(x + d, y - 9); g.lineTo(x + d, y - 1); } g.stroke();
  g.fillStyle = INK; g.beginPath(); g.moveTo(x - 15, y - 8); g.lineTo(x - 15, y - 21); g.arc(x, y - 21, 15, Math.PI, 0); g.lineTo(x + 15, y - 8); g.closePath(); g.fill();
  if (happy) { g.strokeStyle = '#fff'; g.lineWidth = 2; for (const d of [-5.5, 5.5]) { g.beginPath(); g.arc(x + d, y - 19, 3.6, Math.PI * 1.1, Math.PI * 1.9); g.stroke(); } } else for (const d of [-5.6, 5.6]) eye(x + d, y - 21, lx, ly); }
function door(i, open, peek) {
  const x = DX[i] - DW / 2, h = DB - DT, mine = i === A; g.fillStyle = mine && open > .02 ? CARD : '#3a322a'; g.fillRect(x, DT, DW, h);
  if (mine && open > .25) { g.save(); g.globalAlpha = ease((open - .25) / .5); g.translate(DX[i] + 6, DB - 4); prize(i); g.restore(); }
  if (peek > .05) { g.save(); g.beginPath(); g.rect(x + DW * (1 - .46 * peek), DT, DW * .46 * peek, h); g.clip(); eye(x + DW - 18, DT + 52, -.5, .9); eye(x + DW - 8, DT + 52, -.5, .9); g.restore(); }
  const w = DW * (1 - (mine ? .8 * open : .46 * peek)), skew = mine ? 8 * open : 4 * peek;
  g.fillStyle = YELLOW; g.strokeStyle = INK; g.lineWidth = 2; g.lineJoin = 'round'; g.beginPath(); g.moveTo(x, DT); g.lineTo(x + w, DT + skew); g.lineTo(x + w, DB); g.lineTo(x, DB); g.closePath(); g.fill(); g.stroke();
  g.save(); g.translate(x, 0); g.scale(w / DW, 1); g.fillStyle = INK; shape(i, DW / 2, DT + 30 + skew * .5, 11); g.fillStyle = CARD; g.beginPath(); g.arc(DW - 10, DT + 54 + skew * .5, 3.6, 0, 7); g.fill(); g.restore();
  g.strokeStyle = INK; g.lineWidth = 3; g.strokeRect(x, DT, DW, h); }
function draw() {
  g.setTransform(D, 0, 0, D, 0, 0); g.clearRect(0, 0, W, H); g.translate(0, -22);
  const q = [0, 1, 2].filter(i => i !== A), open = bump(.13, .9, .06), look = [bump(.42, .55, .03), bump(.6, .73, .03)], happy = t > .2 && t < .38;
  for (const i of [0, 1, 2]) door(i, open, i === q[0] ? look[1] : i === q[1] ? look[0] : 0);
  g.fillStyle = INK; g.fillRect(14, DB, W - 28, 3); g.fillRect(14, GROUND, W - 28, 3);
  const hop = Math.min(1, t / .1), x = DX[old] + (DX[A] - DX[old]) * ease(hop), y = GROUND - Math.sin(Math.PI * hop) * 18 - (happy ? Math.abs(Math.sin((t - .2) / .06 * Math.PI)) * 13 : 0);
  const k = look[1] > look[0] ? 1 : 0, s = look[k], side = Math.sign(DX[q[k]] - x) || 1, looking = s > .5;
  if (s > .05) { g.globalAlpha = s; g.fillStyle = CARD; g.strokeStyle = INK; g.lineWidth = 1.6; for (const [d, h, r] of [[19, 31, 2.4], [23, 36, 3]]) { g.beginPath(); g.arc(x + side * d, GROUND - h, r, 0, 7); g.fill(); g.stroke(); }
    g.beginPath(); g.ellipse(x + side * 38, GROUND - 38, 12.5, 10.5, 0, 0, 7); g.fill(); g.stroke(); g.fillStyle = INK; g.font = 'bold 15px Georgia,serif'; g.textAlign = 'center'; g.fillText('?', x + side * 38, GROUND - 32.5); g.globalAlpha = 1; }
  critter(x, y, looking ? side : 0, looking ? -.7 : t < .2 ? -.9 : t > .78 && t < .9 ? .9 : 0, happy); }
function next() { old = A; do { const u = Math.random(); A = u < P[0] ? 0 : u < P[0] + P[1] ? 1 : 2; } while (A === old); t = 0; }
function step(now) { raf = 0; if (!play || !seen) return; t += Math.min(.05, (now - (last ?? now)) / 1000) / 8; last = now; if (t >= 1) next(); draw(); raf = requestAnimationFrame(step); }
const go = () => { last = undefined; if (!raf && play && seen) raf = requestAnimationFrame(step); };
canvas.addEventListener('click', () => { play = !play; go(); });
new IntersectionObserver(e => { seen = e[e.length - 1].isIntersecting; go(); }).observe(canvas);
draw();
})();
