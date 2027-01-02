// The opening of "Bandit Feedback: Fill in the Blanks": a critter opens one of three doors, runs off with the prize, eats it, and then wonders what it could have
// had. Real prizes are red and imagined ones blue, like the rewards and the guesses in the post. While it thinks about one door, somebody peeks out of the
// other. Moves only while on screen; a tap pauses it. No libraries.
(() => {
const root = document.getElementById('bandit-doors'); if (!root) return;
const W = 340, H = 212, INK = '#14110f', CARD = '#fffdf6', RED = '#c81f16', YELLOW = '#f5b81c', BLUE = '#0d4f9e', DX = [66, 170, 274], DW = 58, DT = 40, DB = 126, GROUND = 222;
const P = [.5, .3, .2], ODDS = [[.6, .3, .1], [.25, .5, .25], [.1, .3, .6]],   // of each prize, behind each door
  still = matchMedia('(prefers-reduced-motion: reduce)').matches, canvas = document.createElement('canvas'), g = canvas.getContext('2d');
Object.assign(root.style, { maxWidth: '460px', margin: '1.6em auto 2em', clear: 'both' });
canvas.style.cssText = 'display:block;width:100%;height:auto;cursor:pointer;touch-action:manipulation';
canvas.setAttribute('role', 'img'); canvas.setAttribute('aria-label', root.textContent.trim()); root.replaceChildren(canvas);
const D = Math.max(2, window.devicePixelRatio || 1); canvas.width = W * D; canvas.height = H * D;
let A = 1, B = 1, edge = 1, t = still ? .68 : 0, play = !still, seen = false, last, raf = 0;
const ease = x => (x = Math.max(0, Math.min(1, x)), x * x * (3 - 2 * x)), bump = (a, b, w) => ease((t - a) / w) * (1 - ease((t - b) / w));
function shape(i, x, y, s) { g.beginPath(); if (i === 0) { g.moveTo(x, y - s); g.lineTo(x + s * 1.08, y + s * .85); g.lineTo(x - s * 1.08, y + s * .85); } else if (i === 1) g.rect(x - s * .88, y - s * .88, s * 1.76, s * 1.76); else g.arc(x, y, s, 0, 7); g.closePath(); g.fill(); }
function eye(x, y, dx, dy, r = 4.6) { g.fillStyle = '#fff'; g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); g.fillStyle = INK; g.beginPath(); g.arc(x + dx * r * .45, y + dy * r * .45, r * .48, 0, 7); g.fill(); }
// The prizes stand on (0, 0) and go from good to best; what's behind a door is random, but the best ones are likelier behind the later doors: cherries, an ice cream, a cake.
function prize(i, real = true) {
  const main = real ? RED : BLUE, warm = real ? YELLOW : '#a9c6e6', line = real ? INK : '#0a3668';
  const path = (d, fill, wide = 1.7) => { const p = new Path2D(d); if (fill) { g.fillStyle = fill; g.fill(p); } g.strokeStyle = line; g.lineWidth = wide; g.stroke(p); };
  g.lineJoin = g.lineCap = 'round';
  if (i === 0) { path('M-7 -12Q-6 -28 5 -35Q7 -24 8 -10', null, 2); path('M5 -35Q14 -41 19 -33Q11 -29 5 -35Z', CARD); path('M-15 -8a8 8 0 1 0 16 0a8 8 0 1 0 -16 0Z', main); path('M0 -7a8 8 0 1 0 16 0a8 8 0 1 0 -16 0Z', main); }
  else if (i === 1) { path('M-10 -29L0 -1L10 -29Z', warm); path('M-5 -29L3.3 -10M5 -29L-3.3 -10', null, 1.2); path('M-9 -44a9 9 0 0 1 18 0Z', CARD); path('M-12 -29Q-14 -43 0 -43Q14 -43 12 -29Q9 -25 6 -29Q3 -25 0 -29Q-3 -25 -6 -29Q-9 -25 -12 -29Z', main); path('M-3 -55a3 3 0 1 0 6 0a3 3 0 1 0 -6 0Z', main); }
  else { path('M-19 0H19', null, 2.4); path('M-17 -1V-19H17V-1Z', CARD); path('M-17 -19H17V-13Q14 -8 11 -13Q8 -8 5.5 -13Q3 -8 0 -13Q-3 -8 -5.5 -13Q-8 -8 -11 -13Q-14 -8 -17 -13Z', main);
    path('M-11 -19V-35H11V-19Z', CARD); path('M-11 -35H11V-30Q8 -25 5.5 -30Q3 -25 0 -30Q-3 -25 -5.5 -30Q-8 -25 -11 -30Z', main);
    for (const x of [-6, 0, 6]) { path(`M${x} -35V-44`, null, 2.2); g.fillStyle = warm; g.beginPath(); g.ellipse(x, -48.5, 2, 3.4, 0, 0, 7); g.fill(); g.lineWidth = 1; g.stroke(); } } }
function critter(x, y, lx, ly, happy, mouth = 0) {
  g.strokeStyle = INK; g.lineWidth = 2.6; g.lineCap = 'round'; g.beginPath(); for (const d of [-6, 6]) { g.moveTo(x + d, y - 9); g.lineTo(x + d, y - 1); } g.stroke();
  g.fillStyle = INK; g.beginPath(); g.moveTo(x - 15, y - 8); g.lineTo(x - 15, y - 21); g.arc(x, y - 21, 15, Math.PI, 0); g.lineTo(x + 15, y - 8); g.closePath(); g.fill();
  if (happy) { g.strokeStyle = '#fff'; g.lineWidth = 2; for (const d of [-5.5, 5.5]) { g.beginPath(); g.arc(x + d, y - 19, 3.6, Math.PI * 1.1, Math.PI * 1.9); g.stroke(); } } else for (const d of [-5.6, 5.6]) eye(x + d, y - 21, lx, ly);
  if (mouth > .05) { g.fillStyle = RED; g.beginPath(); g.ellipse(x + lx * 4, y - 12.5, 5, 3.4 * mouth, 0, 0, 7); g.fill(); } }
function door(i, open, peek) {
  const x = DX[i] - DW / 2, h = DB - DT, mine = i === A; g.fillStyle = mine && open > .02 ? CARD : '#3a322a'; g.fillRect(x, DT, DW, h);
  if (mine && open > .25 && t < .22) { g.save(); g.globalAlpha = ease((open - .25) / .5); g.translate(DX[i] + 6, DB - 4); prize(B); g.restore(); }
  if (peek > .05) { g.save(); g.beginPath(); g.rect(x + DW * (1 - .46 * peek), DT, DW * .46 * peek, h); g.clip(); eye(x + DW - 18, DT + 52, -.5, .9); eye(x + DW - 8, DT + 52, -.5, .9); g.restore(); }
  const w = DW * (1 - (mine ? .8 * open : .46 * peek)), skew = mine ? 8 * open : 4 * peek;
  g.fillStyle = YELLOW; g.strokeStyle = INK; g.lineWidth = 2; g.lineJoin = 'round'; g.beginPath(); g.moveTo(x, DT); g.lineTo(x + w, DT + skew); g.lineTo(x + w, DB); g.lineTo(x, DB); g.closePath(); g.fill(); g.stroke();
  g.save(); g.translate(x, 0); g.scale(w / DW, 1); g.fillStyle = INK; shape(i, DW / 2, DT + 30 + skew * .5, 11); g.fillStyle = CARD; g.beginPath(); g.arc(DW - 10, DT + 54 + skew * .5, 3.6, 0, 7); g.fill(); g.restore();
  g.strokeStyle = INK; g.lineWidth = 3; g.strokeRect(x, DT, DW, h); }
function draw() {
  g.setTransform(D, 0, 0, D, 0, 0); g.clearRect(0, 0, W, H); g.translate(0, -22);
  const q = [0, 1, 2].filter(i => i !== A), open = bump(.09, .29, .035), think = [bump(.62, .75, .015), bump(.78, .91, .015)], happy = (t > .13 && t < .22) || (t > .55 && t < .6);
  for (const i of [0, 1, 2]) door(i, open, i === q[0] ? think[1] : i === q[1] ? think[0] : 0);
  g.fillStyle = INK; g.fillRect(14, DB, W - 28, 3); g.fillRect(14, GROUND, W - 28, 3);
  // in from the edge, across to the far side with the prize, and off again once it's eaten
  const side = A === 2 ? -1 : 1, off = side > 0 ? W + 26 : -26, spot = side > 0 ? W - 42 : 42, from = edge > 0 ? W + 26 : -26, eating = t > .385 && t < .545, chew = eating ? Math.abs(Math.sin((t - .385) / .04 * Math.PI)) : 0;
  const x = (t < .08 ? from + (DX[A] - from) * ease(t / .08) : t < .25 ? DX[A] : t < .93 ? DX[A] + (spot - DX[A]) * ease((t - .25) / .1) : spot + (off - spot) * ease((t - .93) / .065)) - side * 5 * chew;
  const running = t < .08 || (t > .25 && t < .35) || t > .93, y = GROUND - (running ? Math.abs(Math.sin(t * 225)) * 5 : happy ? Math.abs(Math.sin((t - .13) / .045 * Math.PI)) * 12 : 0);
  const k = think[1] > think[0] ? 1 : 0, s = think[k];
  if (t >= .22 && t < .545) {   // the prize goes from the door to its head, and then to the ground, where it loses a bite with every chew
    const up = ease((t - .22) / .03), down = ease((t - .35) / .03), px = DX[A] + 6 + (x - DX[A] - 6) * up; g.save();
    if (down > 0) g.translate(spot - side * 34 * down, GROUND - 1 - 35 * (1 - down)); else g.translate(px, DB - 4 + (y - 36 - DB + 4) * up);
    g.scale(1 - .2 * up, 1 - .2 * up);
    [[3, -56, 21], [15, -32, 18], [-9, -36, 18], [14, -8, 18]].forEach(([bx, by, r], n) => { if (t < .405 + n * .04) return; const hole = new Path2D(); hole.rect(-60, -90, 120, 120); hole.arc(side * bx, by, r, 0, 7); g.clip(hole, 'evenodd'); });
    prize(B); g.restore(); }
  if (eating) for (let n = 0; n < 5; n++) { const c = ((t - .385) / .04 + n * .37) % 1; g.fillStyle = n % 2 ? RED : YELLOW; g.beginPath(); g.arc(spot - side * (20 + (n - 2) * 9 * c), GROUND - 16 - 22 * c + 36 * c * c, 1.7, 0, 7); g.fill(); }
  if (s > .05) {
    const cx = x - side * 82, cy = GROUND - 51; g.save(); g.globalAlpha = s; g.fillStyle = CARD; g.strokeStyle = INK; g.lineWidth = 1.6;
    for (const [d, h, r] of [[21, 30, 2.6], [29, 37, 3.8]]) { g.beginPath(); g.arc(x - side * d, GROUND - h, r, 0, 7); g.fill(); g.stroke(); }
    g.beginPath(); g.ellipse(cx, cy, 47, 30, 0, 0, 7); g.fill(); g.stroke();
    g.fillStyle = INK; shape(q[k], cx - 27, cy + 1, 7.5); g.font = 'bold 21px Georgia,serif'; g.textAlign = 'center'; g.fillText('?', cx + 29, cy + 8);
    g.translate(cx + 1, cy + 22); g.scale(.8, .8); prize((q[k] + 1 + Math.floor((t - (k ? .78 : .62)) / .049)) % 3, false); g.restore(); }
  critter(x, y, running ? Math.sign((t < .08 ? DX[A] : t > .93 ? off : spot) - x) : s > .5 || (t > .35 && t < .55) ? -side : 0, s > .5 ? -.7 : t < .13 ? -.9 : t > .35 && t < .55 ? .4 : 0, happy, chew); }
function next() { edge = A === 2 ? -1 : 1; const u = Math.random(); let a = u < P[0] ? 0 : u < P[0] + P[1] ? 1 : 2; A = a === A ? (a + 1) % 3 : a; const v = Math.random(), o = ODDS[A]; B = v < o[0] ? 0 : v < o[0] + o[1] ? 1 : 2; t = 0; }
function step(now) { raf = 0; if (!play || !seen) return; t += Math.min(.05, (now - (last ?? now)) / 1000) / 13; last = now; if (t >= 1) next(); draw(); raf = requestAnimationFrame(step); }
const go = () => { last = undefined; if (!raf && play && seen) raf = requestAnimationFrame(step); };
canvas.addEventListener('click', () => { play = !play; go(); });
new IntersectionObserver(e => { seen = e[e.length - 1].isIntersecting; go(); }).observe(canvas);
draw();
})();
