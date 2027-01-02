// The opening of "Bandit Feedback: Fill in the Blanks": a critter opens one of three doors, takes the prize to a table, eats it, and then wonders what it could have
// had. Real prizes are red and imagined ones blue, like the rewards and the guesses in the post. While it thinks about one door, somebody peeks out of the
// other. Moves only while on screen; a tap pauses it. No libraries.
(() => {
const root = document.getElementById('bandit-doors'); if (!root) return;
const W = 340, H = 222, INK = '#14110f', CARD = '#fffdf6', RED = '#c81f16', YELLOW = '#f5b81c', GREEN = '#3c8d3a', BLUE = '#0d4f9e', DX = [66, 170, 274], DW = 58, DT = 40, DB = 126, GROUND = 232;
const P = [.5, .3, .2], ODDS = [[.6, .3, .1], [.25, .5, .25], [.1, .3, .6]],   // of each prize, behind each door
  still = matchMedia('(prefers-reduced-motion: reduce)').matches, canvas = document.createElement('canvas'), g = canvas.getContext('2d');
Object.assign(root.style, { maxWidth: '460px', margin: '1.6em auto 2em', clear: 'both' });
canvas.style.cssText = 'display:block;width:100%;height:auto;cursor:pointer;touch-action:manipulation';
canvas.setAttribute('role', 'img'); canvas.setAttribute('aria-label', root.textContent.trim()); root.replaceChildren(canvas);
const D = Math.max(2, window.devicePixelRatio || 1); canvas.width = W * D; canvas.height = H * D;
let A = 1, B = 1, t = still ? .68 : 0, play = !still, seen = false, last, raf = 0;
const ease = x => (x = Math.max(0, Math.min(1, x)), x * x * (3 - 2 * x)), bump = (a, b, w) => ease((t - a) / w) * (1 - ease((t - b) / w));
function shape(i, x, y, s) { g.beginPath(); if (i === 0) { g.moveTo(x, y - s); g.lineTo(x + s * 1.08, y + s * .85); g.lineTo(x - s * 1.08, y + s * .85); } else if (i === 1) g.rect(x - s * .88, y - s * .88, s * 1.76, s * 1.76); else g.arc(x, y, s, 0, 7); g.closePath(); g.fill(); }
function eye(x, y, dx, dy, r = 4.6) { g.fillStyle = '#fff'; g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); g.fillStyle = INK; g.beginPath(); g.arc(x + dx * r * .45, y + dy * r * .45, r * .48, 0, 7); g.fill(); }
// The prizes stand on (0, 0) and go from good to best; what's behind a door is random, but the best ones are likelier behind the later doors: broccoli, an ice cream, a cake.
function prize(i, real = true) {
  const main = real ? RED : BLUE, warm = real ? YELLOW : '#a9c6e6', line = real ? INK : '#0a3668';
  const path = (d, fill, wide = 1.7) => { const p = new Path2D(d); if (fill) { g.fillStyle = fill; g.fill(p); } g.strokeStyle = line; g.lineWidth = wide; g.stroke(p); };
  g.lineJoin = g.lineCap = 'round';
  if (i === 0) { const leaf = real ? GREEN : BLUE; path('M-5 0L-5 -13L-12 -26H12L5 -13L5 0Z', real ? '#b5d48a' : warm); path('M0 -14V-26', null, 1.2);
    path('M-15 -24a8 8 0 0 1 -1 -14a9 9 0 0 1 11 -10a9 9 0 0 1 13 1a9 9 0 0 1 9 11a8 8 0 0 1 -3 12Z', leaf); path('M-8 -32a4 4 0 0 1 6 -3M3 -38a4 4 0 0 1 6 2M2 -28a4 4 0 0 1 6 -1', null, 1.2); }
  else if (i === 1) { path('M-10 -29L0 -1L10 -29Z', warm); path('M-5 -29L3.3 -10M5 -29L-3.3 -10', null, 1.2); path('M-9 -44a9 9 0 0 1 18 0Z', CARD); path('M-12 -29Q-14 -43 0 -43Q14 -43 12 -29Q9 -25 6 -29Q3 -25 0 -29Q-3 -25 -6 -29Q-9 -25 -12 -29Z', main); path('M-3 -55a3 3 0 1 0 6 0a3 3 0 1 0 -6 0Z', main); }
  else { path('M-19 0H19', null, 2.4); path('M-17 -1V-19H17V-1Z', CARD); path('M-17 -19H17V-13Q14 -8 11 -13Q8 -8 5.5 -13Q3 -8 0 -13Q-3 -8 -5.5 -13Q-8 -8 -11 -13Q-14 -8 -17 -13Z', main);
    path('M-11 -19V-35H11V-19Z', CARD); path('M-11 -35H11V-30Q8 -25 5.5 -30Q3 -25 0 -30Q-3 -25 -5.5 -30Q-8 -25 -11 -30Z', main);
    for (const x of [-6, 0, 6]) { path(`M${x} -35V-44`, null, 2.2); g.fillStyle = warm; g.beginPath(); g.ellipse(x, -48.5, 2, 3.4, 0, 0, 7); g.fill(); g.lineWidth = 1; g.stroke(); } } }
function critter(x, y, lx, ly, happy, mouth = 0, meh = false) {   // the policy: π is on its jersey
  g.strokeStyle = INK; g.lineWidth = 2.6; g.lineCap = 'round'; g.beginPath(); for (const d of [-6, 6]) { g.moveTo(x + d, y - 9); g.lineTo(x + d, y - 1); } g.stroke();
  g.fillStyle = INK; g.beginPath(); g.moveTo(x - 15, y - 7); g.lineTo(x - 15, y - 30); g.arc(x, y - 30, 15, Math.PI, 0); g.lineTo(x + 15, y - 7); g.closePath(); g.fill();
  if (happy) { g.strokeStyle = '#fff'; g.lineWidth = 2; for (const d of [-5.5, 5.5]) { g.beginPath(); g.arc(x + d, y - 28, 3.6, Math.PI * 1.1, Math.PI * 1.9); g.stroke(); } } else for (const d of [-5.6, 5.6]) eye(x + d, y - 30, lx, ly);
  if (meh) { g.fillStyle = INK; g.fillRect(x - 11, y - 35.5, 22, 5.5); }   // half-closed eyes, for broccoli
  if (mouth > .05) { g.fillStyle = RED; g.beginPath(); g.ellipse(x + lx * 4, y - 21.5, 5, 3.2 * mouth, 0, 0, 7); g.fill(); }
  g.fillStyle = '#fff'; g.font = 'italic bold 16px Georgia,serif'; g.textAlign = 'center'; g.fillText('π', x, y - 10); }
function door(i, open, peek) {
  const x = DX[i] - DW / 2, h = DB - DT, mine = i === A; g.fillStyle = mine && open > .02 ? CARD : '#3a322a'; g.fillRect(x, DT, DW, h);
  if (mine && open > .25 && t < .22) { g.save(); g.globalAlpha = ease((open - .25) / .5); g.translate(DX[i] + 6, DB - 4); prize(B); g.restore(); }
  if (peek > .05) { g.save(); g.beginPath(); g.rect(x + DW * (1 - .46 * peek), DT, DW * .46 * peek, h); g.clip(); eye(x + DW - 18, DT + 52, -.5, .9); eye(x + DW - 8, DT + 52, -.5, .9); g.restore(); }
  const w = DW * (1 - (mine ? .8 * open : .46 * peek)), skew = mine ? 8 * open : 4 * peek;
  g.fillStyle = YELLOW; g.strokeStyle = INK; g.lineWidth = 2; g.lineJoin = 'round'; g.beginPath(); g.moveTo(x, DT); g.lineTo(x + w, DT + skew); g.lineTo(x + w, DB); g.lineTo(x, DB); g.closePath(); g.fill(); g.stroke();
  g.save(); g.translate(x, 0); g.scale(w / DW, 1); g.fillStyle = INK; shape(i, DW / 2, DT + 30 + skew * .5, 11); g.fillStyle = CARD; g.beginPath(); g.arc(DW - 10, DT + 54 + skew * .5, 3.6, 0, 7); g.fill(); g.restore();
  g.strokeStyle = INK; g.lineWidth = 3; g.strokeRect(x, DT, DW, h); }
const TABLE = GROUND - 27, SEAT = GROUND - 22;
function furniture() {   // a table with a cloth and a plate, and a stool
  g.strokeStyle = INK; g.lineJoin = g.lineCap = 'round'; g.lineWidth = 2.6; g.beginPath(); for (const [a, b] of [[247, 247], [285, 285]]) { g.moveTo(a, TABLE); g.lineTo(b, GROUND); } g.moveTo(299, SEAT); g.lineTo(296, GROUND); g.moveTo(311, SEAT); g.lineTo(314, GROUND); g.stroke();
  const cloth = new Path2D(`M240 ${TABLE}H292V${TABLE + 8}Q287.7 ${TABLE + 13} 283.3 ${TABLE + 8}T274.7 ${TABLE + 8}T266 ${TABLE + 8}T257.3 ${TABLE + 8}T248.7 ${TABLE + 8}T240 ${TABLE + 8}Z`); g.fillStyle = CARD; g.fill(cloth); g.lineWidth = 1.8; g.stroke(cloth);
  g.fillStyle = YELLOW; g.beginPath(); g.rect(293, SEAT, 24, 4); g.fill(); g.stroke(); g.fillStyle = CARD; g.beginPath(); g.ellipse(266, TABLE - 1, 17, 2.6, 0, 0, 7); g.fill(); g.lineWidth = 1.4; g.stroke(); }
function draw() {
  g.setTransform(D, 0, 0, D, 0, 0); g.clearRect(0, 0, W, H); g.translate(0, -22);
  const q = [0, 1, 2].filter(i => i !== A), open = bump(.09, .29, .035), think = [bump(.62, .75, .015), bump(.78, .91, .015)], nice = B > 0, pleased = (t > .13 && t < .22) || (t > .55 && t < .6), happy = nice && pleased, meh = !nice && t > .13 && t < .6;
  for (const i of [0, 1, 2]) door(i, open, i === q[0] ? think[1] : i === q[1] ? think[0] : 0);
  g.fillStyle = INK; g.fillRect(14, DB, W - 28, 3); g.fillRect(14, GROUND, W - 28, 3);
  furniture();
  // in from the left, over to the table with the prize, and off to the right once it has eaten and wondered
  const side = 1, off = W + 26, spot = 305, from = -26, sit = ease((t - .33) / .03) * (1 - ease((t - .925) / .02)), eating = t > .385 && t < .545, chew = eating ? Math.abs(Math.sin((t - .385) / .04 * Math.PI)) : 0;
  const x = (t < .08 ? from + (DX[A] - from) * ease(t / .08) : t < .25 ? DX[A] : t < .93 ? DX[A] + (spot - DX[A]) * ease((t - .25) / .1) : spot + (off - spot) * ease((t - .93) / .065)) - side * 5 * chew;
  const running = t < .08 || (t > .25 && t < .35) || t > .93, y = GROUND - 15 * sit - (running ? Math.abs(Math.sin(t * 225)) * 5 : happy ? Math.abs(Math.sin((t - .13) / .045 * Math.PI)) * 12 : 0);
  const k = think[1] > think[0] ? 1 : 0, s = think[k];
  if (t >= .22 && t < .545) {   // the prize goes from the door to its head, and then to the plate, where it loses a bite with every chew
    const up = ease((t - .22) / .03), down = ease((t - .35) / .03), px = DX[A] + 6 + (x - DX[A] - 6) * up; g.save();
    if (down > 0) g.translate(spot + (266 - spot) * down, (y - 44) * (1 - down) + (TABLE - 2) * down); else g.translate(px, DB - 4 + (y - 44 - DB + 4) * up);
    g.scale(1 - .2 * up, 1 - .2 * up);
    [[3, -56, 21], [15, -32, 18], [-9, -36, 18], [14, -8, 18]].forEach(([bx, by, r], n) => { if (t < .405 + n * .04) return; const hole = new Path2D(); hole.rect(-60, -90, 120, 120); hole.arc(side * bx, by, r, 0, 7); g.clip(hole, 'evenodd'); });
    prize(B); g.restore(); }
  if (eating) for (let n = 0; n < 5; n++) { const c = ((t - .385) / .04 + n * .37) % 1; g.fillStyle = !nice ? GREEN : n % 2 ? RED : YELLOW; g.beginPath(); g.arc(spot - side * (20 + (n - 2) * 9 * c), TABLE - 14 - 20 * c + 34 * c * c, 1.7, 0, 7); g.fill(); }
  if (s > .05) {
    const cx = x - side * 82, cy = GROUND - 68; g.save(); g.globalAlpha = s; g.fillStyle = CARD; g.strokeStyle = INK; g.lineWidth = 1.6;
    for (const [d, h, r] of [[20, 47, 2.6], [30, 52, 3.8]]) { g.beginPath(); g.arc(x - side * d, GROUND - h, r, 0, 7); g.fill(); g.stroke(); }
    g.beginPath(); g.ellipse(cx, cy, 47, 30, 0, 0, 7); g.fill(); g.stroke();
    g.fillStyle = INK; shape(q[k], cx - 27, cy + 1, 7.5); g.font = 'bold 21px Georgia,serif'; g.textAlign = 'center'; g.fillText('?', cx + 29, cy + 8);
    g.translate(cx + 1, cy + 22); g.scale(.8, .8); prize((q[k] + 1 + Math.floor((t - (k ? .78 : .62)) / .049)) % 3, false); g.restore(); }
  critter(x, y, running ? Math.sign((t < .08 ? DX[A] : t > .93 ? off : spot) - x) : s > .5 || (t > .35 && t < .55) ? -side : 0, s > .5 ? -.7 : t < .13 ? -.9 : t > .35 && t < .55 ? .4 : 0, happy, chew, meh); }
function next() { const u = Math.random(); let a = u < P[0] ? 0 : u < P[0] + P[1] ? 1 : 2; A = a === A ? (a + 1) % 3 : a; const v = Math.random(), o = ODDS[A]; B = v < o[0] ? 0 : v < o[0] + o[1] ? 1 : 2; t = 0; }
function step(now) { raf = 0; if (!play || !seen) return; t += Math.min(.05, (now - (last ?? now)) / 1000) / 13; last = now; if (t >= 1) next(); draw(); raf = requestAnimationFrame(step); }
const go = () => { last = undefined; if (!raf && play && seen) raf = requestAnimationFrame(step); };
canvas.addEventListener('click', () => { play = !play; go(); });
new IntersectionObserver(e => { seen = e[e.length - 1].isIntersecting; go(); }).observe(canvas);
draw();
})();
