// The Nelder-Mead figure in "Black-Box Optimization": three critters stand on the surface of f, and the worst one jumps through the middle
// of the others. No libraries. A run is worked out ahead of time (simulate), and what is drawn depends only on the run, the frame, and how
// far into the frame we are (pose), so playing, stepping and pausing cannot disagree with the algorithm.
(() => {
const root = document.getElementById('nelder-mead'); if (!root) return;
if (!document.createElement('canvas').getContext('webgl2')) return;      // the animated picture in the page stays, for browsers without WebGL
const CSS = `
#nelder-mead{margin:2.2em 0 2.4em;clear:both}
.nm-stage{position:relative;height:clamp(400px,58vh,600px);border-top:4px solid var(--ink,#14110f);border-bottom:4px solid var(--ink,#14110f);overflow:hidden}
.nm-stage canvas{position:absolute;inset:0;display:block;width:100%;height:100%;cursor:grab;touch-action:pan-y}.nm-stage canvas:active{cursor:grabbing}.nm-stage canvas:focus-visible{outline-offset:-4px}
.nm-count{position:absolute;left:0;top:0;padding:8px 12px 7px 2px;background:var(--paper,#f7f0dd);margin:0;font-size:15px;line-height:1.2;pointer-events:none}.nm-count b{display:block;font:900 38px/1 Jost,Futura,sans-serif;font-variant-numeric:tabular-nums}
.nm-label{position:absolute;left:0;top:0;white-space:nowrap;pointer-events:none;font-size:15px;line-height:1.3;padding:0 6px;background:#fffdf6;border:1.5px solid var(--ink,#14110f)}.nm-label[hidden]{display:none}
.nm-label b{font-weight:400;font-variant-numeric:tabular-nums}.nm-label[data-k=worst]{background:#d4261c;color:#fffdf6}.nm-label[data-k=grad]{background:#0d4f9e;color:#fffdf6}
.nm-say{display:grid;text-align:left;min-height:3.3em;margin:14px 0 12px;line-height:1.5}.nm-say>span{grid-area:1/1;visibility:hidden}.nm-say>span.on{visibility:visible}
.nm-bar{display:flex;flex-wrap:wrap;gap:10px 14px}.nm-bar>div{display:flex}
.nm-bar button{font:inherit;font-size:15px;line-height:1.2;min-height:44px;padding:8px 10px;margin:0 0 0 -1.5px;color:var(--ink,#14110f);background:#fffdf6;border:1.5px solid var(--ink,#14110f);border-radius:0;cursor:pointer}.nm-bar button:first-child{margin-left:0}
.nm-bar button:hover{background:#e2d6b8}.nm-bar button[aria-pressed=true]{background:var(--ink,#14110f);color:#fffdf6}.nm-bar [data-do=play]{min-width:64px}
[data-nm]{background:linear-gradient(#f5b414,#f5b414) 0 100%/100% 0 no-repeat;-webkit-box-decoration-break:clone;box-decoration-break:clone}[data-nm].on{background-size:100% 42%}
@media(min-width:1061px){#nelder-mead{margin-left:calc(-1*var(--hang,0px))}#nelder-mead :is(.nm-say,.nm-bar){margin-left:var(--hang,0px);max-width:720px}}
@media(max-width:735px){.nm-stage{height:min(108vw,62vh);min-height:340px}.nm-label{font-size:14px;padding:0 4px}.nm-bar{gap:10px 12px}.nm-bar button{font-size:15px;padding:8px 9px}}
`;
const HTML = String.raw`
<div class="nm-stage"><canvas tabindex="0" role="img" aria-label="Three critters stand on the surface of a function of two variables, holding a triangle between them. The highest one jumps through the middle of the other two and lands lower down, again and again, until all three are together in a valley. Arrow keys turn the picture."></canvas>
<div class="nm-count"><b>3</b>function evaluations</div>
<span class="nm-label" data-k="v0" hidden></span><span class="nm-label" data-k="v1" hidden></span><span class="nm-label" data-k="v2" hidden></span>
<span class="nm-label" data-k="t0" hidden></span><span class="nm-label" data-k="t1" hidden></span>
<span class="nm-label" data-k="center" hidden>center of mass</span><span class="nm-label" data-k="grad" hidden>$-\nabla f$</span><span class="nm-label" data-k="worst" hidden>worst, <b></b></span></div>
<div class="nm-say"><span data-k="drop">Here $d = 2$, so there are three points, stuck to the surface at the height of their $f$ values.</span><span data-k="worst">The highest of the three is $\boldsymbol{x}^{(\text{worst})}$.</span><span data-k="center">The center of mass of the other two.</span><span data-k="direction">The NM direction, at no additional function evaluations.</span><span data-k="search">Now it pays for evaluations: one or two points along that direction.</span><span data-k="best">Over it goes, to the new best point. The others stay stuck.</span><span data-k="better">Over it goes: better than it was, though not the new best point.</span><span data-k="shrink">Neither beats the worst point, so the set shrinks toward its best point, for two more evaluations.</span><span data-k="done">The points have closed in, with $f =$ <b></b> at the best one.</span></div>
<div class="nm-bar"><div><button type="button" data-do="play">Play</button><button type="button" data-do="step">Step</button><button type="button" data-do="new">New points</button></div><div role="group" aria-label="Function"><button type="button" data-f="smooth" aria-pressed="true">Smooth</button><button type="button" data-f="nonsmooth" aria-pressed="false">Nonsmooth</button><button type="button" data-f="noisy" aria-pressed="false">Noisy</button></div><div><button type="button" data-do="hide" aria-pressed="false">Black box</button><button type="button" data-do="grad" aria-pressed="false">Show $-\nabla f$</button></div></div>
`;
root.innerHTML = HTML; document.head.append(Object.assign(document.createElement('style'), { textContent: CSS }));
// The page's own math first (it loads what \\boldsymbol needs), then ours.
{ let n = 0; const t = setInterval(() => { if (document.querySelector('.entry-content > p mjx-container')) { clearInterval(t); MathJax.typesetPromise([root]).then(() => { wake(); }); } else if (++n > 200) clearInterval(t); }, 100); }
const canvas = root.querySelector('canvas'), stage = root.querySelector('.nm-stage'), gl = canvas.getContext('webgl2', { antialias: true, alpha: true });
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const hex = s => [1, 3, 5].map(i => parseInt(s.slice(i, i + 2), 16) / 255);
const R = hex('#d4261c'), B = hex('#0d4f9e'), Y = hex('#f5b414'), K = hex('#14110f'), W = hex('#fffdf6');
const clamp = (v, a, b) => Math.max(a, Math.min(b, v)), mix = (a, b, t) => a + (b - a) * t, ease = t => t * t * (3 - 2 * t), part = (u, a, b) => clamp((u - a) / (b - a), 0, 1);
const add = (a, b, t = 1) => a.map((v, i) => v + b[i] * t), sub = (a, b) => a.map((v, i) => v - b[i]), dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const len = a => Math.hypot(...a), unit = a => { const l = len(a) || 1; return a.map(v => v / l); }, cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

// ---------- the functions ----------
// `h` is the height at which a value is drawn. It is increasing in f, and Nelder-Mead only compares values, so the run is the same as on f.
const L = 5.2;
const hash = (i, j) => { const s = Math.sin(i * 127.1 + j * 311.7) * 43758.5453; return s - Math.floor(s); };
const noise = (x, y) => { const i = Math.floor(x), j = Math.floor(y), u = ease(x - i), v = ease(y - j); return mix(mix(hash(i, j), hash(i + 1, j), u), mix(hash(i, j + 1), hash(i + 1, j + 1), u), v); };
const FACETS = [[1.0, .25, 0], [-.55, .95, .3], [-.8, -.6, -.2], [.35, -1.05, .5], [.1, .15, .9]];
const F = {
  smooth: { f: (x, y) => (x * x + y - 11) ** 2 + (x + y * y - 7) ** 2, h: v => 3.3 * Math.log1p(v / 9) / Math.log1p(100), start: null },   // Himmelblau's function, as in the picture this replaces
  nonsmooth: { f: (x, y) => Math.max(...FACETS.map(p => p[0] * (x - .8) + p[1] * (y + .6) + p[2])), h: v => .52 * (v - .74) },
  noisy: { f: (x, y) => .16 * ((x + .8) ** 2 + 1.3 * (y - .7) ** 2) + 1.15 * noise(x * 1.7 + 9, y * 1.7 + 4) + .35 * noise(x * 4.3, y * 4.3 + 7), h: v => 3.5 * (1 - Math.exp(-v / 4.2)) }
};
let fun = F.smooth;
const f = p => fun.f(p[0], p[1]), H = p => fun.h(f(p)), up = p => [p[0], p[1], H(p)];
const grad = p => { const e = 1e-4; return [0, 1].map(i => { const a = [...p], b = [...p]; a[i] += e; b[i] -= e; return (f(a) - f(b)) / (2 * e); }); };

// ---------- the algorithm ----------
const DONE = .3, inside = p => Math.abs(p[0]) < L - .15 && Math.abs(p[1]) < L - .15;
const spread = P => Math.max(...[0, 1, 2].map(i => len(sub(P[i], P[(i + 1) % 3]))));
function simulate(start) {
  let P = start.map(p => [...p]), V = P.map(f), n = 3, off = !P.every(inside); const its = [];
  while (its.length < 60 && spread(P) > DONE) {
    const [best, mid, worst] = [0, 1, 2].sort((a, b) => V[a] - V[b]), c = P[best].map((v, i) => (v + P[mid][i]) / 2), d = sub(c, P[worst]), T = [];
    const tryAt = a => { const x = add(c, d, a), t = { a, x, v: f(x) }; if (!inside(x)) off = true; T.push(t); return t; };
    const r = tryAt(1); let take = null;
    if (r.v < V[best]) { const e = tryAt(2); take = e.v < r.v ? e : r; }
    else if (r.v < V[mid]) take = r;
    else if (r.v < V[worst]) { const o = tryAt(.5); if (o.v <= r.v) take = o; }
    else { const i = tryAt(-.5); if (i.v < V[worst]) take = i; }
    const it = { P, V, best, mid, worst, c, d, T, take, n }; its.push(it); n += T.length; P = P.slice(); V = V.slice();
    if (take) { P[worst] = take.x; V[worst] = take.v; } else { [mid, worst].forEach(i => { P[i] = P[i].map((v, j) => (v + P[best][j]) / 2); V[i] = f(P[i]); if (!inside(P[i])) off = true; }); n += 2; }
    it.newBest = take && take.v < it.V[best]; it.P2 = P; it.V2 = V; it.n2 = n;
  }
  return { its, P0: start, V0: start.map(f), P, V, n, off, closed: spread(P) <= DONE };
}
const around = (c, r, a) => [0, 1, 2].map(i => [c[0] + r * Math.cos(a + i * 2.0944 + .3 * Math.sin(3 * a + i)), c[1] + r * Math.sin(a + i * 2.0944)]);
function launch(c) {      // three points around c, or anywhere; tries again only if a point would leave the picture
  let s; for (let k = 0; k < 400; k++) { const r = 1.05 + Math.random() * .5, q = c && k < 200 ? c : [0, 1].map(() => (Math.random() * 2 - 1) * (L - 1.7)); s = simulate(around(q.map(v => clamp(v, r + .2 - L, L - r - .2)), r, Math.random() * 6.28)); if (!s.off && s.closed) break; }
  return s;
}
window.NelderMeadFigure = { simulate, F, around, use: k => { fun = F[k]; } };

// ---------- frames ----------
let started = false, seen = -1, run, frames, at = 0, u = 0, playing = false, stepping = false;
const DUR = { drop: 1.9, worst: 1.25, center: 1.1, direction: 1.2, flip: 1.25, done: 1 };
function setRun(s) {
  run = s; frames = [{ ph: 'drop' }]; s.its.forEach((it, i) => ['worst', 'center', 'direction', 'search', 'flip'].forEach(ph => frames.push({ ph, it, i }))); frames.push({ ph: 'done' }); at = 0; u = 0; told = ''; held = false; seen = -1; goal = sideFor(s.P0, 0); if (!started) { started = true; cam.yaw = goal; }
  seenPts = []; s.its.forEach((it, i) => it.T.forEach(t => seenPts.push({ x: t.x, i }))); s.P0.forEach(x => seenPts.unshift({ x, i: -1 }));
}
let seenPts = [], told = '';
const pace = i => i < 1 ? 1 : i < 3 ? 1.35 : i < 7 ? 2 : 3, duration = fr => (fr.ph === 'search' ? .35 + .85 * fr.it.T.length : DUR[fr.ph]) / (fr.it ? (stepping ? 1.2 : pace(fr.i)) : 1);

// Where everybody is.
function pose() {
  const fr = frames[at], it = fr.it; if (it && seen !== fr.i) { seen = fr.i; goal = sideFor(it.take ? [...it.P, it.take.x] : it.P, clamp((3 - spread(it.P)) / 2.4, 0, 1)); }
  const s = { fr, it, C: [], centre: 0, line: 0, trials: 0, n: run.n, lift: 0 };
  const stand = (p, i) => ({ p: up(p), sq: 1, spin: 0 });
  if (fr.ph === 'drop') { s.C = run.P0.map((p, i) => { const t = part(u, i * .2, i * .2 + .38), q = stand(p, i), land = part(u, i * .2 + .38, i * .2 + .6); q.p[2] += 5 * (1 - t * t); q.sq = 1 - .4 * Math.sin(land * Math.PI) * (1 - land); q.in = t >= 1; return q; }); s.n = s.C.filter(q => q.in).length; s.P = run.P0; s.V = run.V0; }
  else if (fr.ph === 'done') { s.C = run.P.map(stand); s.P = run.P; s.V = run.V; s.glad = true; }
  else {
    s.P = it.P; s.V = it.V; s.C = it.P.map(stand); s.n = it.n;
    const k = { worst: 0, center: 1, direction: 2, search: 3, flip: 4 }[fr.ph];
    s.worst = k ? 1 : part(u, 0, .3); s.centre = k > 1 ? 1 : k ? ease(part(u, 0, .6)) : 0; s.line = k > 2 ? 1 : k === 2 ? ease(part(u, 0, .8)) : 0;
    s.trials = k === 4 ? it.T.length : k === 3 ? u * (it.T.length + .25) : 0; s.n += Math.min(it.T.length, Math.floor(s.trials + .45));
    if (k === 0) { const w = s.C[it.worst]; w.p[0] += .03 * size(it.P) * Math.sin(u * 60) * Math.sin(u * Math.PI); }
    if (k === 4) {
      const t = ease(part(u, .16, .72)), land = part(u, .72, 1), crouch = Math.sin(part(u, 0, .16) * Math.PI);
      (it.take ? [it.worst] : [it.mid, it.worst]).forEach(i => { const a = it.P[i], b = it.P2[i], g = [mix(a[0], b[0], t), mix(a[1], b[1], t)], far = len(sub(b, a)), q = s.C[i];
        q.p = [...g, mix(H(a), H(b), t) + (it.take ? Math.min(1.5, .3 + .4 * far) : .2 + .1 * far) * 4 * t * (1 - t)]; q.p[2] = Math.max(q.p[2], H(g)); q.sq = 1 - .35 * crouch - .35 * Math.sin(land * Math.PI) * (1 - land); q.spin = it.take ? t * 6.2832 : 0; q.dir = Math.atan2(b[1] - a[1], b[0] - a[0]); });
      s.centre = 1 - part(u, .55, .8); s.line = 1 - part(u, .75, 1); s.worst = 1 - part(u, .1, .3); s.moved = u >= .72; if (s.moved) { s.V = it.V2; s.n = it.n2; }
    }
  }
  s.size = size(s.C.map(q => q.p.slice(0, 2)));
  return s;
}
const size = P => clamp(.34 * spread(P), .09, .62);

// ---------- meshes ----------
const VS = `#version 300 es
in vec3 p; in vec3 n; uniform mat4 M, VP; uniform float hull; out vec3 N, X;
void main(){ vec4 w = M * vec4(p, 1.); N = mat3(M) * n; if (hull > 0.) { vec4 c = M * vec4(0., 0., .5, 1.); w.xyz += normalize(w.xyz - c.xyz) * hull; } X = w.xyz; gl_Position = VP * w; }`;
const FS = `#version 300 es
precision highp float; in vec3 N, X; uniform vec4 col; uniform float shade; out vec4 o;
void main(){ float l = dot(normalize(N), normalize(vec3(-.45, -.35, .8))); float t = shade > 0. ? (l < -.05 ? .76 : l < .35 ? .9 : 1.) : 1.; o = vec4(col.rgb * t * col.a, col.a); }`;
const TVS = `#version 300 es
in vec3 p; in vec2 g; in float side; uniform mat4 VP; uniform float open; out vec3 X; out vec2 G; out float S, Z;
void main(){ Z = p.z; S = side; G = g; X = vec3(p.xy, side > .5 ? -.75 : p.z * open); gl_Position = VP * vec4(X, 1.); }`;
const TFS = `#version 300 es
precision highp float; in vec3 X; in vec2 G; in float S, Z; uniform float open, seg, facet; uniform vec2 tri[3], a, b; uniform vec3 blob[3]; uniform vec4 past[8]; uniform float show; out vec4 o;
vec3 ramp(float t){ vec3 c0 = vec3(.27,.49,.70), c1 = vec3(.52,.68,.79), c2 = vec3(.80,.83,.77), c3 = vec3(.93,.88,.75), c4 = vec3(.89,.77,.57), c5 = vec3(.83,.62,.42);
  return t < .2 ? mix(c0, c1, t * 5.) : t < .4 ? mix(c1, c2, t * 5. - 1.) : t < .6 ? mix(c2, c3, t * 5. - 2.) : t < .8 ? mix(c3, c4, t * 5. - 3.) : mix(c4, c5, min(1., t * 5. - 4.)); }
float cr(vec2 u, vec2 v){ return u.x * v.y - u.y * v.x; }
float edge(vec2 p, vec2 u, vec2 v){ vec2 d = v - u; float t = clamp(dot(p - u, d) / max(dot(d, d), 1e-6), 0., 1.); return length(p - u - d * t); }
void main(){
  vec3 ink = vec3(.078,.067,.059); if (S > .01) { o = vec4(ink, 1.); return; }
  float step_ = .24, q = Z / step_, w = fwidth(q); vec3 c = ramp(clamp((floor(q) + .5) * step_ / 3.4, 0., 1.));
  vec3 n = normalize(vec3(-G, 1.)); float l = dot(n, normalize(vec3(-.45, -.35, .8))); c *= mix(l < .25 ? .8 : l < .6 ? .9 : l < .85 ? .97 : 1.03, .74 + .32 * l, .5);
  float ln = 1. - smoothstep(0., 1.4, abs(fract(q - .5) - .5) / max(w, 1e-5)); c = mix(c, ink, ln * .55 * (1. - smoothstep(.25, .7, w)));
  vec2 e = abs(fract(X.xy + .5) - .5) / fwidth(X.xy); vec3 k = mix(ink * 1.35, vec3(.36,.33,.29), 1. - smoothstep(0., 1.3, min(e.x, e.y))); c = mix(k, c, smoothstep(.0, .5, open));
  float px = length(fwidth(X.xy)) * .7;
  float s0 = cr(tri[1] - tri[0], X.xy - tri[0]), s1 = cr(tri[2] - tri[1], X.xy - tri[1]), s2 = cr(tri[0] - tri[2], X.xy - tri[2]);
  if (show > .5 && ((s0 > 0. && s1 > 0. && s2 > 0.) || (s0 < 0. && s1 < 0. && s2 < 0.))) c = mix(c, open > .5 ? c * .72 : c + .13, 1.);
  for (int i = 0; i < 3; i++) if (length(X.xy - blob[i].xy) < blob[i].z) c *= .62;
  if (seg > 0.) { vec2 d = b - a; float t = dot(X.xy - a, d) / dot(d, d), L = length(d); vec2 r = X.xy - a - d * t; float m = 1. - smoothstep(px * 1.8, px * 2.9, length(r)); if (t > 0. && t < seg && fract(t * L / (px * 16.)) < .62) c = mix(c, vec3(.83,.15,.11), m); }
  o = vec4(c, 1.); }`;
function program(v, s) { const p = gl.createProgram(); [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, s]].forEach(([t, src]) => { const o = gl.createShader(t); gl.shaderSource(o, src); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(o)); gl.attachShader(p, o); }); gl.linkProgram(p);
  const U = {}; for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const n = gl.getActiveUniform(p, i).name; U[n.replace('[0]', '')] = gl.getUniformLocation(p, n); } return { p, U, a: n => gl.getAttribLocation(p, n) }; }
const solid = program(VS, FS), land = program(TVS, TFS);
const buffer = (d, t = gl.ARRAY_BUFFER) => { const b = gl.createBuffer(); gl.bindBuffer(t, b); gl.bufferData(t, d, gl.STATIC_DRAW); return b; };
function mesh(P, N, I) { const v = gl.createVertexArray(); gl.bindVertexArray(v); [['p', P], ['n', N]].forEach(([k, d]) => { buffer(new Float32Array(d)); gl.enableVertexAttribArray(solid.a(k)); gl.vertexAttribPointer(solid.a(k), 3, gl.FLOAT, false, 0, 0); }); buffer(new Uint16Array(I), gl.ELEMENT_ARRAY_BUFFER); gl.bindVertexArray(null); return { v, n: I.length }; }
function lathe(prof, m = 28) {   // turns a profile [[radius, height, normal out, normal up], ...] about the vertical axis
  const P = [], N = [], I = [], k = m + 1; prof.forEach(([r, z, a, b]) => { for (let j = 0; j <= m; j++) { const t = j / m * 2 * Math.PI; P.push(r * Math.cos(t), r * Math.sin(t), z); N.push(a * Math.cos(t), a * Math.sin(t), b); } });
  for (let i = 0; i + 1 < prof.length; i++) for (let j = 0; j < m; j++) { const q = i * k + j; I.push(q, q + 1, q + k, q + 1, q + k + 1, q + k); } return mesh(P, N, I); }
const arc = (r, z0, a, b, n) => Array.from({ length: n + 1 }, (_, i) => { const t = mix(a, b, i / n); return [r * Math.cos(t), z0 + r * Math.sin(t), Math.cos(t), Math.sin(t)]; }), Q = Math.PI / 2;
const ball = lathe(arc(.5, .5, -Q, Q, 14)), rod = lathe([[0, 0, 0, -1], [.5, 0, 0, -1], [.5, 0, 1, 0], [.5, 1, 1, 0], [.5, 1, 0, 1], [0, 1, 0, 1]], 12), tip = lathe([[0, 0, 0, -1], [.5, 0, 0, -1], [.5, 0, .9, .45], [0, 1, .9, .45]], 18);
const dome = lathe([[0, 0, 0, -1], [.5, 0, 0, -1], [.5, 0, 1, 0], ...arc(.5, .55, 0, Q, 10)]), hat = lathe([[0, 0, 0, -1], [.5, 0, 0, -1], ...arc(.09, .09, 0, .5, 3).map(q => [q[0] + .46, q[1], q[2], q[3]]), ...arc(.12, .98, .5, Q, 6)]);
const sheet = (() => { const v = gl.createVertexArray(), b = gl.createBuffer(), n = gl.createBuffer(); gl.bindVertexArray(v); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, 36, gl.DYNAMIC_DRAW); gl.enableVertexAttribArray(solid.a('p')); gl.vertexAttribPointer(solid.a('p'), 3, gl.FLOAT, false, 0, 0); gl.bindBuffer(gl.ARRAY_BUFFER, n); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), gl.STATIC_DRAW); gl.enableVertexAttribArray(solid.a('n')); gl.vertexAttribPointer(solid.a('n'), 3, gl.FLOAT, false, 0, 0); gl.bindVertexArray(null); return { v, b }; })();
let ground = null;
function terrain() {
  if (ground) { gl.deleteVertexArray(ground.v); ground.b.forEach(b => gl.deleteBuffer(b)); }
  const n = 200, D = [], I = [], e = .004, h = (x, y) => fun.h(fun.f(x, y)), put = (x, y, s) => D.push(x, y, h(x, y), (h(x + e, y) - h(x - e, y)) / (2 * e), (h(x, y + e) - h(x, y - e)) / (2 * e), s), c = i => -L + 2 * L * i / n;
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) put(c(i), c(j), 0);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const q = j * (n + 1) + i; I.push(q, q + 1, q + n + 1, q + 1, q + n + 2, q + n + 1); }
  [i => [c(i), -L], i => [L, c(i)], i => [c(i), L], i => [-L, c(i)]].forEach(w => { const o = D.length / 6; for (let i = 0; i <= n; i++) { put(...w(i), .02); put(...w(i), 1); if (i < n) { const q = o + 2 * i; I.push(q, q + 1, q + 2, q + 1, q + 3, q + 2); } } });
  const v = gl.createVertexArray(); gl.bindVertexArray(v); const b1 = buffer(new Float32Array(D)); [['p', 3, 0], ['g', 2, 12], ['side', 1, 20]].forEach(([k, m, o]) => { gl.enableVertexAttribArray(land.a(k)); gl.vertexAttribPointer(land.a(k), m, gl.FLOAT, false, 24, o); }); const b2 = buffer(new Uint32Array(I), gl.ELEMENT_ARRAY_BUFFER); gl.bindVertexArray(null); ground = { v, n: I.length, b: [b1, b2] };
}

// ---------- camera ----------
const cam = { yaw: -2.2, pitch: .66, dist: 17, look: [0, 0, 1], sway: 0 }, FOV = Math.tan(.29); let held = false, goal = null, steep = 0, eye, fwd, right, upv, VP, aspect = 1;
// The side to look from: nobody behind a hill or behind somebody else, and not far from where we are. Once you turn the picture yourself, it stays put.
function sideFor(P, near) {
  let best = 0, top = -1e9; const e = 1 + near * .7, tan = Math.tan(mix(cam.pitch, 1, near));
  for (let k = 0; k < 36; k++) {
    const y = cam.yaw + (k - 18) * Math.PI / 18, a = [Math.cos(y), Math.sin(y)], side = P.map(p => p[1] * a[0] - p[0] * a[1]); let v = -Math.abs(k - 18) * .022;
    P.forEach((p, i) => { const z = H(p) + .25 / e; for (let t = .15; t < 7; t += .15) { const q = add(p, a, t); if (Math.abs(q[0]) > L || Math.abs(q[1]) > L) break; if (H(q) > z + t * tan) { v -= .8; break; } } for (let j = 0; j < i; j++) v += .5 * Math.min(.45, Math.abs(side[i] - side[j]) / spread(P)); });
    if (v > top) { top = v; best = y; }
  }
  return best;
}
const mul = (a, b) => { const o = new Float32Array(16); for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) for (let k = 0; k < 4; k++) o[j * 4 + i] += a[k * 4 + i] * b[j * 4 + k]; return o; };
function aim(s, dt) {
  const c = [0, 1, 2].map(i => (s.C[0].p[i] + s.C[1].p[i] + s.C[2].p[i]) / 3), wide = aspect < 1.25 ? 1.25 / aspect : 1, sp = spread(s.P), near = clamp((3 - sp) / 2.4, 0, 1), whole = s.fr.ph === 'drop' || hush, k = 1 - Math.exp(-dt * 1.5);
  const ground = add([0, 1].map(i => s.P.reduce((t, p) => t + p[i] / 3, 0)), [0, 0]), z = s.P.reduce((t, p) => t + H(p) / 3, 0), pull = whole ? .15 : mix(.6, 1, near);
  const to = [ground[0] * pull, ground[1] * pull, mix(.7, z + .1, pull)], d = (whole ? 17.5 : mix(15.5, 2.5, near ** .8)) * Math.min(wide, 1.65);
  cam.look = cam.look.map((v, i) => mix(v, to[i], k)); cam.dist = mix(cam.dist, d, k); if (!held && goal !== null) { const w = Math.atan2(Math.sin(goal - cam.yaw), Math.cos(goal - cam.yaw)); cam.yaw += clamp(w * (1 - Math.exp(-dt * 1.3)), -dt * .6, dt * .6); }
  steep = mix(steep, whole ? 0 : near, k); const y = cam.yaw, p = cam.pitch < 1 ? mix(cam.pitch, 1, steep) : cam.pitch; eye = add(cam.look, [Math.cos(y) * Math.cos(p), Math.sin(y) * Math.cos(p), Math.sin(p)], cam.dist); fwd = unit(sub(cam.look, eye)); right = unit(cross(fwd, [0, 0, 1])); upv = cross(right, fwd);
  // keep above the hills
  if (Math.abs(eye[0]) < L && Math.abs(eye[1]) < L) eye[2] = Math.max(eye[2], H(eye) * open + .4);
  const V = new Float32Array([right[0], upv[0], -fwd[0], 0, right[1], upv[1], -fwd[1], 0, right[2], upv[2], -fwd[2], 0, -dot(right, eye), -dot(upv, eye), dot(fwd, eye), 1]), n = .1, f_ = 60;
  VP = mul(new Float32Array([1 / (FOV * aspect), 0, 0, 0, 0, 1 / FOV, 0, 0, 0, 0, (f_ + n) / (n - f_), -1, 0, 0, 2 * f_ * n / (n - f_), 0]), V);
  return Math.abs(cam.dist - d) > .02 || len(sub(cam.look, to)) > .01 || (!held && goal !== null && Math.abs(Math.sin((goal - cam.yaw) / 2)) > .004);
}
const project = p => { const q = [0, 1, 3].map(i => VP[i] * p[0] + VP[4 + i] * p[1] + VP[8 + i] * p[2] + VP[12 + i]); return [(q[0] / q[2] + 1) / 2 * stage.clientWidth, (1 - q[1] / q[2]) / 2 * stage.clientHeight]; };

// ---------- drawing ----------
let open = 1, openTo = 1, hush = false, withGrad = false, queue = [];
const frameOf = (o, x, y, z) => new Float32Array([...x, 0, ...y, 0, ...z, 0, ...o, 1]);
const put = (m, M, col, o = {}) => queue.push({ m, M, col, ...o });
const box = (m, o, s, col, opt) => put(m, frameOf(o, [s[0], 0, 0], [0, s[1], 0], [0, 0, s[2]]), col, opt);
function stick(a, b, w, col, m = rod, opt) { const d = sub(b, a); if (len(d) < 1e-4) return; const z = unit(d), x = unit(cross(Math.abs(z[2]) > .95 ? [1, 0, 0] : [0, 0, 1], z)), y = cross(z, x); put(m, frameOf(a, x.map(v => v * w), y.map(v => v * w), d), col, opt); }
const KIND = [{ m: dome, c: R, w: 1, h: 1.05, eye: .62, r: .47 }, { m: hat, c: Y, w: 1.12, h: 1.1, eye: .36, r: .37 }, { m: ball, c: B, w: 1.08, h: 1.05, eye: .56, r: .48 }];
function critter(i, q, s, S) {
  const k = KIND[i], z = S * q.sq, w = S * (1 + (1 - q.sq) * .6), leg = S * .34 * q.sq, face = Math.atan2(eye[1] - q.p[1], eye[0] - q.p[0]);
  let turn = 0; const to = s.gaze && s.gaze !== q ? sub(s.gaze.p || s.gaze, q.p) : null; if (to) { turn = Math.atan2(to[1], to[0]) - face; turn = Math.atan2(Math.sin(turn), Math.cos(turn)); turn = clamp(turn * .45, -.5, .5); }
  let X = [Math.cos(face + turn), Math.sin(face + turn), 0], Yv = [-X[1], X[0], 0], Z = [0, 0, 1]; const mid = add(q.p, [0, 0, S * .7]);
  if (q.spin) { const ax = [-Math.sin(q.dir), Math.cos(q.dir), 0], rot = v => { const c = Math.cos(q.spin), d = Math.sin(q.spin), x = cross(ax, v), t = dot(ax, v) * (1 - c); return v.map((a, j) => a * c + x[j] * d + ax[j] * t); }; X = rot(X); Yv = rot(Yv); Z = rot(Z); }
  const base = add(mid, Z, -S * .7), on = (x, y, h) => add(add(add(base, X, x), Yv, y), Z, h);
  [-1, 1].forEach(j => { stick(on(0, j * w * .2, 0), on(0, j * w * .2, leg + z * .1), S * .085, K, rod, { flat: true }); stick(on(-S * .03, j * w * .2, S * .04), on(S * .17, j * w * .2, S * .04), S * .085, K, rod, { flat: true }); });
  const bw = k.w * w, bh = k.h * z; put(k.m, frameOf(on(0, 0, leg), X.map(v => v * bw), Yv.map(v => v * bw), Z.map(v => v * bh)), k.c, { hull: .012 + S * .035 });
  const e = S * .3, h = leg + bh * k.eye; let g = [0, .1]; if (to) { const t = unit(to); g = [clamp(dot(t, Yv), -1, 1), clamp(dot(t, Z) * 1.4, -1, 1)]; }
  [-1, 1].forEach(j => { const a = j * .42, c = on(Math.cos(a) * k.r * bw, Math.sin(a) * k.r * bw, h), sc = (o, r, col, hull) => put(ball, frameOf(add(o, Z, -r / 2), X.map(v => v * r * .6), Yv.map(v => v * r), Z.map(v => v * r)), col, { flat: true, hull });
    if (s.glad) { for (let t = 0; t < 5; t++) { const p = n => add(add(c, Yv, e * .45 * Math.cos(Math.PI * n / 5)), Z, e * .4 * Math.sin(Math.PI * n / 5) - e * .15); stick(add(p(t), X, e * .1), add(p(t + 1), X, e * .1), e * .2, i === 1 ? K : W, rod, { flat: true }); } }
    else { sc(c, e, W, S * .012); sc(add(add(add(c, X, e * .16), Yv, g[0] * e * .2), Z, g[1] * e * .2), e * .56, K); } });
}
const label = {}; root.querySelectorAll('.nm-label').forEach(el => { label[el.dataset.k] = el; });
const shown = [], show = (k, p, text) => { const el = label[k]; el.hidden = !p; if (!p) return; if (text !== undefined) { const t = el.querySelector('b') || el; if (t.textContent !== text) t.textContent = text; } const q = project(p); shown.push({ el, x: q[0], y: q[1], w: el.offsetWidth, h: el.offsetHeight }); };
function settle() {   // labels that would cover each other are stacked
  const W_ = stage.clientWidth, done = []; shown.filter(l => !l.el.hidden).sort((a, b) => b.y - a.y).forEach(l => { l.x = clamp(l.x, l.w / 2 + 4, W_ - l.w / 2 - 4); l.y = clamp(l.y, l.h + 4, stage.clientHeight - 6); for (let k = 0; k < 6; k++) { const o = done.find(o => Math.abs(o.x - l.x) < (o.w + l.w) / 2 + 2 && l.y > o.y - o.h - 2 && l.y - l.h < o.y + 2); if (!o) break; l.y = o.y - o.h - 3; } done.push(l); l.el.style.transform = `translate(${l.x.toFixed(1)}px,${l.y.toFixed(1)}px) translate(-50%,-100%)`; }); shown.length = 0;
}
const fmt = v => v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2);
function paint(s) {
  const S = s.size, it = s.it, dark = open < .5, flat = p => [p[0], p[1], H(p) * open], post = p => { if (open < .97) stick([p[0], p[1], 0], up(p), S * .1, dark ? W : K, rod, { flat: true }); };
  queue = []; s.gaze = null; const pts = [];
  if (it) { const j = Math.min(it.T.length, Math.ceil(s.trials)) - 1; s.gaze = s.fr.ph === 'flip' ? s.C[it.worst] : j >= 0 ? up(it.T[j].x) : s.C[it.worst]; if (s.fr.ph === 'flip' && s.moved) s.gaze = null; }
  s.C.forEach((q, i) => { critter(i, q, s, S); if (q.in !== false) post(q.p); });
  const now = it ? s.fr.i : s.fr.ph === 'done' ? 1e9 : -2, hold = q => [q.p[0], q.p[1], q.p[2] + S * .62], C = s.C.map(hold), roped = s.fr.ph !== 'drop' || s.n === 3;
  seenPts.forEach(p => { if (p.i < now) { const z = up(p.x), r = clamp(S * .22, .024, .1); if (open < .97) stick([z[0], z[1], 0], z, r * .35, [.62, .57, .5], rod, { flat: true }); box(ball, [z[0], z[1], z[2] - r / 2], [r, r, r], dark ? [.75, .7, .62] : K, { flat: true }); } });
  if (roped) [0, 1, 2].forEach(i => stick(C[i], C[(i + 1) % 3], S * .075, K, rod, { flat: true }));
  if (it && s.centre > 0) {
    const c = it.c, a = hold({ p: up(it.P[it.best]) }), b = hold({ p: up(it.P[it.mid]) }), m = a.map((v, i) => (v + b[i]) / 2), r = S * .42 * s.centre; box(ball, [m[0], m[1], m[2] - r / 2], [r, r, r], W, { hull: .01 + S * .035 }); s.mark = [m[0], m[1], m[2] + S * .4];
    if (s.line > 0 && s.fr.ph !== 'flip') { const w = hold({ p: up(it.P[it.worst]) }), d = sub(m, w), e = add(w, d, 1.42 * s.line), hd = Math.min(S * .55, len(d) * .4); stick(add(w, unit(d), S * .5), add(e, unit(d), -hd), S * .12, R, rod, { flat: true }); stick(add(e, unit(d), -hd), e, S * .42, R, tip, { hull: .008 + S * .02 }); }
    it.T.forEach((t, j) => { const v = part(s.trials, j, j + .45); if (!v || (s.fr.ph === 'flip' && s.moved)) return; const z = up(t.x), drop = 1.6 * (1 - v * v), r = S * .5, win = s.fr.ph === 'flip' && t === it.take; box(ball, [z[0], z[1], z[2] + drop - r * .2], [r, r, r], win ? R : W, { hull: .01 + S * .03 }); if (open < .97) post(z); if (v >= 1) pts.push([j, [z[0], z[1], z[2] + r * .95], t.v]); });
  }
  if (withGrad && it && s.fr.ph !== 'flip') { const p = it.P[it.worst], g = unit(grad(p).map(v => -v)), l = len(it.d) * 1.2, a = add(up(p), [0, 0, S * .16]), slope = (H(add(p, g, .02)) - H(p)) / .02, d = unit([...g, slope]), e = add(a, d, l), hd = Math.min(S * .55, l * .4); stick(add(a, d, S * .5), add(e, d, -hd), S * .12, B, rod, { flat: true, over: true }); stick(add(e, d, -hd), e, S * .42, B, tip, { over: true }); s.g = e; }

  gl.viewport(0, 0, canvas.width, canvas.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.depthMask(true); gl.disable(gl.CULL_FACE);
  let U = land.U; gl.useProgram(land.p); gl.uniformMatrix4fv(U.VP, false, VP); gl.uniform1f(U.open, open); gl.uniform1f(U.show, roped ? 1 : 0); gl.uniform2fv(U.tri, s.C.flatMap(q => q.p.slice(0, 2))); gl.uniform3fv(U.blob, s.C.flatMap(q => [q.p[0], q.p[1], S * .42]));
  const far = it ? Math.max(...it.T.map(t => t.a), 1) + 1.15 : 1; gl.uniform2fv(U.a, it ? it.P[it.worst] : [0, 0]); gl.uniform2fv(U.b, it ? add(it.P[it.worst], it.d, far) : [1, 0]); gl.uniform1f(U.seg, s.line); gl.bindVertexArray(ground.v); gl.drawElements(gl.TRIANGLES, ground.n, gl.UNSIGNED_INT, 0);
  U = solid.U; gl.useProgram(solid.p); gl.uniformMatrix4fv(U.VP, false, VP);
  const draw = (q, col, hull, shade) => { gl.uniformMatrix4fv(U.M, false, q.M); gl.uniform4f(U.col, ...col); gl.uniform1f(U.hull, hull); gl.uniform1f(U.shade, shade); gl.bindVertexArray(q.m.v); gl.drawElements(gl.TRIANGLES, q.m.n, gl.UNSIGNED_SHORT, 0); };
  gl.enable(gl.CULL_FACE); gl.cullFace(gl.FRONT); queue.forEach(q => { if (q.hull) draw(q, [...K, 1], q.hull * (cam.dist > 9 ? 1.3 : 1), 0); }); gl.disable(gl.CULL_FACE);
  queue.forEach(q => { if (!q.over) draw(q, [...q.col, 1], 0, q.flat ? 0 : 1); });
  if (roped) { gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false); gl.bindVertexArray(sheet.v); gl.bindBuffer(gl.ARRAY_BUFFER, sheet.b); gl.bufferSubData(gl.ARRAY_BUFFER, 0, new Float32Array(C.flat())); gl.uniformMatrix4fv(U.M, false, frameOf([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1])); gl.uniform1f(U.hull, 0); gl.uniform1f(U.shade, 0); gl.uniform4f(U.col, ...W, .62); gl.drawArrays(gl.TRIANGLES, 0, 3); gl.depthMask(true); }

  const over = queue.filter(q => q.over); gl.disable(gl.BLEND); if (over.length) { gl.depthFunc(gl.ALWAYS); over.forEach(q => draw(q, [...q.col, 1], 0, 0)); gl.depthFunc(gl.LESS); }

  // words
  const tall = S * 1.75; s.C.forEach((q, i) => { const w = it && i === it.worst && s.worst > 0; show('v' + i, (!s.glad || s.V[i] === Math.min(...s.V)) && s.fr.ph !== 'flip' && q.in !== false || (s.fr.ph === 'flip' && (s.moved || it.take && i !== it.worst)) ? add(q.p, [0, 0, tall]) : null, fmt(s.V[i])); if (i === 0) show('worst', null); });
  if (it && s.worst > .5) show('worst', add(s.C[it.worst].p, [0, 0, tall])), label['v' + it.worst].hidden = true, label.worst.querySelector('b').textContent = fmt(it.V[it.worst]);
  show('center', it && s.fr.ph === 'center' && s.centre > .5 ? s.mark : null); show('grad', s.g || null);
  [0, 1].forEach(j => { const t = pts.find(q => q[0] === j); show('t' + j, t ? t[1] : null, t ? fmt(t[2]) : undefined); });
  settle();
}

// ---------- the text ----------
const says = {}; root.querySelectorAll('.nm-say > span').forEach(el => { says[el.dataset.k] = el; });
const phrases = [...document.querySelectorAll('[data-nm]')], count = root.querySelector('.nm-count b');
function tell(s) {
  const ph = s.fr.ph, k = ph === 'flip' ? (!s.it.take ? 'shrink' : s.it.newBest ? 'best' : 'better') : ph; if (count.textContent !== '' + s.n) count.textContent = s.n;
  if (told === k + at) return; told = k + at; Object.keys(says).forEach(q => { says[q].classList.toggle('on', q === k); says[q].setAttribute('aria-hidden', q !== k); }); phrases.forEach(p => p.classList.toggle('on', p.dataset.nm.split(' ').includes(ph)));
  if (ph === 'done') says.done.querySelector('b').textContent = fmt(Math.min(...run.V));
}

// ---------- running ----------
const btn = k => root.querySelector(`[data-do=${k}]`), playB = btn('play'); let raf = 0, last = 0, visible = false, drag = null;
const ended = () => frames[at].ph === 'done';
function label_() { playB.textContent = playing ? 'Pause' : ended() ? 'Again' : 'Play'; }
function wake() { if (!raf && visible) { last = 0; raf = requestAnimationFrame(tick); } }
function tick(now) {
  raf = 0; const dt = last ? Math.min(.05, (now - last) / 1000) : .016; last = now;
  if (playing || stepping) { u += dt / duration(frames[at]); if (u >= 1) { if (stepping) { u = 1; stepping = false; } else if (at < frames.length - 1) { at++; u = 0; } else { u = 1; playing = false; } label_(); } }
  const o = open; open = calm ? openTo : open + clamp(openTo - open, -dt * 1.6, dt * 1.6); const s = pose(), moving = aim(s, calm ? 9 : dt); paint(s); tell(s); if (playing || stepping || moving || drag || o !== openTo) wake();
}
const fit = () => { const w = stage.clientWidth, h = stage.clientHeight, r = Math.min(devicePixelRatio || 1, 2); if (!w) return; canvas.width = w * r; canvas.height = h * r; aspect = w / h; wake(); };
function play(on) { playing = on; stepping = false; label_(); wake(); }
function step() { if (ended()) return; if (u >= 1 || !stepping && playing) { if (u >= 1) { at++; u = 0; } } playing = false; if (calm) { if (told && u > 0 && !ended()) { at++; } u = 1; } else stepping = true; label_(); wake(); }
function begin(s) { setRun(s); if (calm) u = 1; play(!calm); }
playB.onclick = () => { if (ended()) begin(launch()); else { if (u >= 1 && at < frames.length - 1) { at++; u = 0; } play(!playing); } };
btn('step').onclick = step; btn('new').onclick = () => { begin(launch()); };
root.querySelectorAll('[data-f]').forEach(b => { b.onclick = () => { fun = F[b.dataset.f]; root.querySelectorAll('[data-f]').forEach(q => q.setAttribute('aria-pressed', q === b)); terrain(); begin(fun.start ? simulate(fun.start) : launch()); }; });
const toggle = (k, fn) => { const b = btn(k); b.onclick = () => { const on = b.getAttribute('aria-pressed') !== 'true'; b.setAttribute('aria-pressed', on); fn(on); wake(); }; };
toggle('hide', on => { openTo = on ? 0 : 1; }); toggle('grad', on => { withGrad = on; });

// Drag to turn it; tap the surface to put the three points there.
canvas.addEventListener('pointerdown', e => { drag = { x: e.clientX, y: e.clientY, far: 0, id: e.pointerId }; canvas.setPointerCapture(e.pointerId); wake(); });
canvas.addEventListener('pointermove', e => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.far += Math.abs(dx) + Math.abs(dy); drag.x = e.clientX; drag.y = e.clientY; if (drag.far > 6) { held = true; cam.yaw -= dx * .008; cam.pitch = clamp(cam.pitch + dy * .006, .3, 1.45); } });
canvas.addEventListener('pointerup', e => { const d = drag; drag = null; if (!d || d.far > 6) return; const b = canvas.getBoundingClientRect(), nx = (e.clientX - b.left) / b.width * 2 - 1, ny = 1 - (e.clientY - b.top) / b.height * 2, r = unit(add(add(fwd, right, nx * FOV * aspect), upv, ny * FOV));
  for (let t = 1; t < 40; t += .03) { const p = add(eye, r, t); if (Math.abs(p[0]) < L && Math.abs(p[1]) < L && p[2] < H(p) * open) { begin(launch(p.slice(0, 2))); return; } } });
canvas.addEventListener('pointercancel', () => { drag = null; });
canvas.addEventListener('keydown', e => { const d = { ArrowLeft: [-.12, 0], ArrowRight: [.12, 0], ArrowUp: [0, .08], ArrowDown: [0, -.08] }[e.key]; if (!d) return; e.preventDefault(); held = true; cam.yaw += d[0]; cam.pitch = clamp(cam.pitch + d[1], .3, 1.45); wake(); });

F.smooth.start = [[1.06, -2.97], [-.64, -2.29], [-.07, -3.94]];
terrain(); setRun(simulate(F.smooth.start)); if (calm) u = 1; new ResizeObserver(fit).observe(stage);
let resume = !calm; new IntersectionObserver(es => { const e = es[es.length - 1]; visible = e.isIntersecting; if (visible) { if (resume && e.intersectionRatio >= .35) { resume = false; play(true); } wake(); } else if (playing) { resume = true; play(false); } }, { threshold: [0, .35] }).observe(stage);
label_();
if (location.hash === '#nm-debug') Object.assign(NelderMeadFigure, { goto: (a, b) => { playing = stepping = false; at = a; u = b; for (let i = 0; i < 200; i++) aim(pose(), .05); label_(); wake(); }, cam, info: () => ({ frames: frames.length, its: run.its.map(i => i.take ? i.take.a : 'shrink'), n: run.n, V: run.V }) });
})();
