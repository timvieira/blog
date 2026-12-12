// Interactive figure for "Value Functions Are Not Just Expected Returns":
// the value-function polytope and the dual feasible region of a two-state MDP.
// No dependencies.  Replaces the contents of #vf-polytope (a static fallback image).
(function () {
  'use strict';
  const root = document.getElementById('vf-polytope');
  if (!root) return;

  // ---- The MDP: example (d) of Dadashi et al. (2019), two states, two actions.
  const g = 0.9;
  const R = [[-0.45, -0.1], [0.5, 0.5]];                     // R[s][a]
  const P = [[[0.7, 0.3], [0.99, 0.01]], [[0.2, 0.8], [0.99, 0.01]]];   // P[s][a][t]
  const b = [(1 - g) / 2, (1 - g) / 2];                     // (1-γ) p0, p0 uniform

  // ---- Linear algebra for two states
  const dot = (u, v) => u[0] * v[0] + u[1] * v[1];
  function V(p) {                       // p[s] = π(a1 | s)
    const pi = [[p[0], 1 - p[0]], [p[1], 1 - p[1]]];
    const M = [[1, 0], [0, 1]], r = [0, 0];
    for (let s = 0; s < 2; s++) for (let a = 0; a < 2; a++) {
      r[s] += pi[s][a] * R[s][a];
      for (let t = 0; t < 2; t++) M[s][t] -= g * pi[s][a] * P[s][a][t];
    }
    const det = M[0][0] * M[1][1] - M[0][1] * M[1][0];
    return [(M[1][1] * r[0] - M[0][1] * r[1]) / det, (M[0][0] * r[1] - M[1][0] * r[0]) / det];
  }
  const Q = (lam, s, a) => R[s][a] + g * dot(P[s][a], lam);
  const slack = (lam, s, a) => lam[s] - Q(lam, s, a);       // η(s,a); ≥ 0 iff constraint holds
  // constraint (s,a) as  c·λ ≥ d
  const con = (s, a) => ({ c: [(s === 0) - g * P[s][a][0], (s === 1) - g * P[s][a][1]], d: R[s][a] });
  function vstar() {
    let v = [0, 0];
    for (let i = 0; i < 3000; i++) v = [0, 1].map(s => Math.max(Q(v, s, 0), Q(v, s, 1)));
    return v;
  }
  const Vs = vstar(), Jstar = dot(b, Vs);
  const greedy = lam => [0, 1].map(s => (Q(lam, s, 0) >= Q(lam, s, 1) ? 1 : 0));

  // ---- View box in λ-space
  const corners = [[1, 1], [1, 0], [0, 1], [0, 0]].map(V);
  let x0 = Math.min(...corners.map(v => v[0])), x1 = Math.max(Vs[0], ...corners.map(v => v[0]));
  let y0 = Math.min(...corners.map(v => v[1])), y1 = Math.max(Vs[1], ...corners.map(v => v[1]));
  const px = 0.3 * (x1 - x0), py = 0.3 * (y1 - y0);
  x0 -= 0.12 * px; x1 += 1.6 * px; y0 -= 0.25 * py; y1 += 1.3 * py;

  const W = 640, H = 560, ML = 52, MR = 16, MT = 14, MB = 46;
  const PW = W - ML - MR, PH = H - MT - MB;
  const sx = x => ML + (x - x0) / (x1 - x0) * PW;
  const sy = y => MT + (y1 - y) / (y1 - y0) * PH;
  const ix = X => x0 + (X - ML) / PW * (x1 - x0);
  const iy = Y => y1 - (Y - MT) / PH * (y1 - y0);
  const pt = v => `${sx(v[0]).toFixed(1)},${sy(v[1]).toFixed(1)}`;

  // ---- Geometry helpers
  const rect = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
  function clipHalf(poly, c, d) {       // keep c·x ≥ d  (Sutherland–Hodgman)
    const out = [];
    for (let i = 0; i < poly.length; i++) {
      const A = poly[i], B = poly[(i + 1) % poly.length];
      const fa = dot(c, A) - d, fb = dot(c, B) - d;
      if (fa >= 0) out.push(A);
      if ((fa >= 0) !== (fb >= 0)) {
        const t = fa / (fa - fb);
        out.push([A[0] + t * (B[0] - A[0]), A[1] + t * (B[1] - A[1])]);
      }
    }
    return out;
  }
  function lineInView(c, d) {           // endpoints of {c·x = d} inside the view box
    const pts = [];
    const add = p => { if (p[0] >= x0 - 1e-9 && p[0] <= x1 + 1e-9 && p[1] >= y0 - 1e-9 && p[1] <= y1 + 1e-9) pts.push(p); };
    if (Math.abs(c[1]) > 1e-12) { add([x0, (d - c[0] * x0) / c[1]]); add([x1, (d - c[0] * x1) / c[1]]); }
    if (Math.abs(c[0]) > 1e-12) { add([(d - c[1] * y0) / c[0], y0]); add([(d - c[1] * y1) / c[0], y1]); }
    pts.sort((p, q) => p[0] - q[0] || p[1] - q[1]);
    return [pts[0], pts[pts.length - 1]];
  }

  // ---- Build the DOM
  const NS = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  };
  const SC = ['#c0392b', '#2a6fb0'];            // color by state
  const DASH = ['', '6 4'];                     // dash by action
  const sub = n => '₁₂'[n];

  root.innerHTML = '';
  root.classList.add('vfp');
  const style = document.createElement('style');
  style.textContent = `
  .vfp { margin: 1.5em 0; }
  .vfp svg { width: 100%; height: auto; display: block; touch-action: none; user-select: none;
             background: #fff; border-radius: 4px; }
  .vfp text { font-family: inherit; }
  .vfp .hit { stroke: transparent; stroke-width: 14; cursor: pointer; fill: none; }
  .vfp .controls { display: flex; flex-wrap: wrap; gap: 0.4em 1.4em; align-items: center; margin-top: 0.6em; font-size: 0.9em; }
  .vfp .controls label { display: flex; align-items: center; gap: 0.5em; }
  .vfp .controls input[type=range] { width: 9em; }
  .vfp button { font: inherit; font-size: 0.95em; padding: 0.1em 0.7em; border: 1px solid #bbb;
                border-radius: 3px; background: #fafafa; cursor: pointer; }
  .vfp .info { margin-top: 0.5em; font-size: 0.9em; line-height: 1.45; min-height: 4.4em; color: #333; }
  .vfp .info b { font-weight: 600; }
  .vfp .ok { color: #2e7d32; } .vfp .bad { color: #c0392b; }`;
  root.appendChild(style);

  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img',
    'aria-label': 'The value-function polytope and the dual feasible region of a two-state MDP' }, root);

  // axes and ticks
  const ticks = (lo, hi) => { const out = []; for (let t = Math.ceil(lo); t <= Math.floor(hi); t++) out.push(t); return out; };
  for (const t of ticks(x0, x1)) {
    el('line', { x1: sx(t), x2: sx(t), y1: MT, y2: MT + PH, stroke: '#f0f0f0' }, svg);
    el('text', { x: sx(t), y: MT + PH + 16, 'text-anchor': 'middle', 'font-size': 12, fill: '#777' }, svg).textContent = t;
  }
  for (const t of ticks(y0, y1)) {
    el('line', { x1: ML, x2: ML + PW, y1: sy(t), y2: sy(t), stroke: '#f0f0f0' }, svg);
    el('text', { x: ML - 8, y: sy(t) + 4, 'text-anchor': 'end', 'font-size': 12, fill: '#777' }, svg).textContent = t;
  }
  el('text', { x: ML + PW / 2, y: H - 8, 'text-anchor': 'middle', 'font-size': 15, fill: '#333' }, svg).innerHTML =
    '<tspan font-style="italic">λ</tspan>(<tspan font-style="italic">s</tspan>₁)';
  el('text', { transform: `translate(15,${MT + PH / 2}) rotate(-90)`, 'text-anchor': 'middle', 'font-size': 15, fill: '#333' }, svg).innerHTML =
    '<tspan font-style="italic">λ</tspan>(<tspan font-style="italic">s</tspan>₂)';

  // dual feasible region
  let region = rect;
  for (let s = 0; s < 2; s++) for (let a = 0; a < 2; a++) { const k = con(s, a); region = clipHalf(region, k.c, k.d); }
  el('polygon', { points: region.map(pt).join(' '), fill: '#dde9f6' }, svg);

  // value polytope: the image of the policy square, drawn as small quads
  const gPoly = el('g', { fill: '#c9c9c9', stroke: '#c9c9c9', 'stroke-width': 0.6 }, svg);
  const N = 36;
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    const q = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]].map(([u, v]) => V([u / N, v / N]));
    el('polygon', { points: q.map(pt).join(' ') }, gPoly);
  }

  // region labels
  {
    // inside the wedge, near the right edge: midpoint of the region's vertical extent there
    const xr = x1 - 0.04 * (x1 - x0);
    const ys = region.flatMap((A, i) => {
      const B = region[(i + 1) % region.length];
      if ((A[0] - xr) * (B[0] - xr) > 0 || A[0] === B[0]) return [];
      return [A[1] + (xr - A[0]) / (B[0] - A[0]) * (B[1] - A[1])];
    });
    const ym = (Math.min(...ys) + Math.max(...ys)) / 2;
    el('text', { x: sx(xr), y: sy(ym) + 5, 'text-anchor': 'end', 'font-size': 14, fill: '#1f5a94' }, svg).textContent = 'dual feasible region';
  }
  const lowCorner = corners.reduce((m, v) => (v[0] + v[1] < m[0] + m[1] ? v : m));
  el('text', { x: sx(lowCorner[0]) + 46, y: sy(lowCorner[1]) + 4, 'font-size': 14, fill: '#555' }, svg).textContent = 'value polytope';

  // objective line through V*:  bᵀλ = J*
  {
    const [p, q] = lineInView(b, Jstar);
    el('line', { x1: sx(p[0]), y1: sy(p[1]), x2: sx(q[0]), y2: sy(q[1]), stroke: '#222', 'stroke-width': 1, 'stroke-dasharray': '1.5 3.5' }, svg);
    const L = q[1] < p[1] ? q : p;    // label near the lower-right end, below the line
    el('text', { x: sx(L[0]) - 4, y: sy(L[1]) + 16, 'text-anchor': 'end', 'font-size': 13, fill: '#222' }, svg).innerHTML =
      '<tspan font-weight="bold">b</tspan>ᵀ<tspan font-weight="bold">λ</tspan> = <tspan font-style="italic">J</tspan>*';
  }


  // the four constraint lines, each with a highlightable polytope edge and a label
  const lines = [];
  for (let s = 0; s < 2; s++) for (let a = 0; a < 2; a++) {
    const k = con(s, a), [p, q] = lineInView(k.c, k.d);
    const grp = el('g', {}, svg);
    const ln = el('line', { x1: sx(p[0]), y1: sy(p[1]), x2: sx(q[0]), y2: sy(q[1]), stroke: SC[s], 'stroke-width': 1.4,
                            'stroke-dasharray': DASH[a] }, grp);
    // the polytope edge on this line: π(s) fixed to a, the other state's policy varies
    const e0 = s === 0 ? [a === 0 ? 1 : 0, 0] : [0, a === 0 ? 1 : 0];
    const e1 = s === 0 ? [a === 0 ? 1 : 0, 1] : [1, a === 0 ? 1 : 0];
    const edge = el('line', { x1: sx(V(e0)[0]), y1: sy(V(e0)[1]), x2: sx(V(e1)[0]), y2: sy(V(e1)[1]),
                              stroke: SC[s], 'stroke-width': 4, 'stroke-linecap': 'round', opacity: 0 }, grp);
    const hit = el('line', { x1: sx(p[0]), y1: sy(p[1]), x2: sx(q[0]), y2: sy(q[1]), class: 'hit' }, grp);
    // label at whichever end has room (prefer the top/right end), as a small pill
    // label near the end farther from V* (less crowded), except (s2, a2), whose far end is in
    // the same corner as (s1, a1)'s; pulled back along the line, inside the frame
    let far = Math.hypot(p[0] - Vs[0], p[1] - Vs[1]) > Math.hypot(q[0] - Vs[0], q[1] - Vs[1]) ? [p, q] : [q, p];
    if (s === 1 && a === 1) far = [far[1], far[0]];
    const t = 0.07, E = [far[0][0] + t * (far[1][0] - far[0][0]), far[0][1] + t * (far[1][1] - far[0][1])];
    const L = [Math.min(Math.max(sx(E[0]), ML + 30), ML + PW - 30), Math.min(Math.max(sy(E[1]), MT + 14), MT + PH - 14)];
    const lab = el('g', { transform: `translate(${L[0]},${L[1]})`, style: 'cursor:pointer' }, grp);
    el('rect', { x: -29, y: -11, width: 58, height: 21, rx: 10, fill: '#fff', stroke: SC[s], 'stroke-width': 1,
                 'stroke-dasharray': DASH[a] }, lab);
    el('text', { x: 0, y: 4.5, 'text-anchor': 'middle', 'font-size': 13, fill: SC[s] }, lab).innerHTML =
      `<tspan font-style="italic">s</tspan>${sub(s)}, <tspan font-style="italic">a</tspan>${sub(a)}`;
    lines.push({ s, a, ln, edge, grp });
    const on = () => select({ s, a }), off = () => select(null);
    for (const t of [hit, lab]) {
      t.addEventListener('pointerenter', on); t.addEventListener('pointerleave', off);
      t.addEventListener('click', ev => { ev.stopPropagation(); on(); });
    }
  }

  // deterministic policies
  for (const [u, v] of [[1, 1], [1, 0], [0, 1], [0, 0]]) {
    const w = V([u, v]);
    const c = el('circle', { cx: sx(w[0]), cy: sy(w[1]), r: 4, fill: '#222' }, svg);
    el('title', {}, c).textContent = `deterministic policy: a${sub(u ? 0 : 1)} in s₁, a${sub(v ? 0 : 1)} in s₂`;
  }

  // policy-iteration trail, the current policy's value, the draggable λ, and V*
  const mk = el('marker', { id: 'vfp-arrow', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7,
                           orient: 'auto-start-reverse' }, el('defs', {}, svg));
  el('path', { d: 'M0,1 L10,5 L0,9 Z', fill: '#333' }, mk);
  const trail = el('polyline', { fill: 'none', stroke: '#333', 'stroke-width': 1.6, 'marker-mid': 'url(#vfp-arrow)',
                                 'marker-end': 'url(#vfp-arrow)' }, svg);
  const vpi = el('circle', { r: 6, fill: '#fff', stroke: '#222', 'stroke-width': 2 }, svg);
  const lamG = el('g', { style: 'cursor:grab' }, svg);
  el('circle', { r: 11, fill: 'transparent' }, lamG);
  const lamDot = el('path', { d: 'M-6,0 L0,-6 L6,0 L0,6 Z', fill: '#e67e22', stroke: '#fff', 'stroke-width': 1 }, lamG);
  el('path', { d: 'M0,-9.5 L2.6,-3.4 L9.2,-2.9 L4.2,1.5 L5.7,8 L0,4.6 L-5.7,8 L-4.2,1.5 L-9.2,-2.9 L-2.6,-3.4 Z',
               transform: `translate(${sx(Vs[0])},${sy(Vs[1])}) scale(1.1)`, fill: '#e67e22', stroke: '#fff', 'stroke-width': 0.8 }, svg);
  el('text', { x: sx(Vs[0]) + 12, y: sy(Vs[1]) + 22, 'font-size': 15, fill: '#b35900' }, svg).innerHTML =
    '<tspan font-weight="bold">v</tspan>*';

  // ---- Controls and readout
  const controls = document.createElement('div'); controls.className = 'controls'; root.appendChild(controls);
  const slider = (s) => {
    const lab = document.createElement('label');
    lab.textContent = `π(a₁ | s${sub(s)})`;
    const inp = document.createElement('input');
    Object.assign(inp, { type: 'range', min: 0, max: 1, step: 0.01 });
    lab.appendChild(inp); controls.appendChild(lab);
    inp.addEventListener('input', () => { stopPI(); trail.setAttribute('points', ''); update(); });
    return inp;
  };
  const sl = [slider(0), slider(1)];
  const btn = document.createElement('button'); btn.textContent = 'Run policy iteration'; controls.appendChild(btn);
  const info = document.createElement('div'); info.className = 'info'; root.appendChild(info);

  // ---- State
  let pol = [0.5, 0.2];             // π(a1|s1), π(a1|s2)
  let lam = [0, 1].map(i => 0.6 * region.reduce((m, v) => m + v[i], 0) / region.length + 0.4 * Vs[i]);
  let selected = null, timer = null;
  const fmt = x => (x < 0 ? '−' : '') + Math.abs(x).toFixed(2);

  function select(k) { selected = k; render(); }

  function render() {
    const v = V(pol), J = dot(b, v);
    vpi.setAttribute('cx', sx(v[0])); vpi.setAttribute('cy', sy(v[1]));
    lamG.setAttribute('transform', `translate(${sx(lam[0])},${sy(lam[1])})`);
    const feas = [0, 1].every(s => [0, 1].every(a => slack(lam, s, a) >= -1e-9));
    for (const L of lines) {
      const hot = selected && selected.s === L.s && selected.a === L.a;
      L.ln.setAttribute('stroke-width', hot ? 2.6 : 1.4);
      L.edge.setAttribute('opacity', hot ? 0.55 : 0);
      L.grp.setAttribute('opacity', selected && !hot ? 0.35 : 1);
    }
    if (selected) {
      const { s, a } = selected;
      info.innerHTML =
        `<b>Constraint (<i>s</i>${sub(s)}, <i>a</i>${sub(a)})</b>: ` +
        `<i>λ</i>(<i>s</i>${sub(s)}) ≥ <i>r</i>(<i>s</i>${sub(s)}, <i>a</i>${sub(a)}) + <i>γ</i> Σ<sub><i>s′</i></sub> <i>p</i>(<i>s′</i> | <i>s</i>${sub(s)}, <i>a</i>${sub(a)}) <i>λ</i>(<i>s′</i>). ` +
        `On the line, it holds with equality. Every policy that always plays <i>a</i>${sub(a)} in <i>s</i>${sub(s)} ` +
        `has its value function on this line, along the highlighted edge of the polytope. ` +
        `At <span style="font-weight:bold">v</span>*, its slack is <i>η</i>*(<i>s</i>${sub(s)}, <i>a</i>${sub(a)}) = ${fmt(slack(Vs, s, a))}` +
        (Math.abs(slack(Vs, s, a)) < 1e-9 ? ' (tight: the optimal policy plays this action).' : ' (loose: the optimal policy avoids this action).');
    } else {
      const sl4 = [];
      for (let s = 0; s < 2; s++) for (let a = 0; a < 2; a++) {
        const e = slack(lam, s, a);
        sl4.push(`<span class="${e >= -1e-9 ? 'ok' : 'bad'}"><i>η</i>(<i>s</i>${sub(s)},<i>a</i>${sub(a)}) = ${fmt(e)}</span>`);
      }
      info.innerHTML =
        `<b>Policy</b> (circle): <i>J</i><sub><i>π</i></sub> = <span style="font-weight:bold">b</span>ᵀ<span style="font-weight:bold">v</span><sub><i>π</i></sub> = ${(J < 0 ? "−" : "") + Math.abs(J).toFixed(3)} ≤ <i>J</i>* = ${Jstar.toFixed(3)}.<br>` +
        `<b>Multipliers</b> (diamond, drag it): ${feas
          ? `feasible, so <span style="font-weight:bold">b</span>ᵀ<span style="font-weight:bold">λ</span> = ${dot(b, lam).toFixed(3)} ≥ <i>J</i>*.`
          : `infeasible: some constraint is violated.`}<br>` + sl4.join(' &nbsp; ');
    }
    sl[0].value = pol[0]; sl[1].value = pol[1];
  }
  function update() { pol = [+sl[0].value, +sl[1].value]; render(); }

  // dragging λ
  let dragging = false;
  const toLam = ev => {
    const P2 = svg.createSVGPoint(); P2.x = ev.clientX; P2.y = ev.clientY;
    const Z = P2.matrixTransform(svg.getScreenCTM().inverse());
    return [Math.min(Math.max(ix(Z.x), x0), x1), Math.min(Math.max(iy(Z.y), y0), y1)];
  };
  lamG.addEventListener('pointerdown', ev => { dragging = true; lamG.setPointerCapture(ev.pointerId); selected = null; ev.preventDefault(); });
  lamG.addEventListener('pointermove', ev => { if (dragging) { lam = toLam(ev); render(); } });
  lamG.addEventListener('pointerup', () => { dragging = false; });
  svg.addEventListener('click', ev => { if (ev.target === svg) select(null); });

  // policy iteration, animated from the current policy
  function stopPI() { if (timer) { clearInterval(timer); timer = null; } }
  btn.addEventListener('click', () => {
    stopPI(); selected = null;
    const pts = [V(pol)];
    let p = pol.slice();
    for (let i = 0; i < 10; i++) {
      const next = greedy(V(p));
      if (next[0] === p[0] && next[1] === p[1]) break;
      p = next; pts.push(V(p));
    }
    let k = 0;
    trail.setAttribute('points', pt(pts[0]));
    timer = setInterval(() => {
      k += 1;
      if (k >= pts.length) { stopPI(); return; }
      trail.setAttribute('points', pts.slice(0, k + 1).map(pt).join(' '));
      pol = greedy(pts[k - 1]); render();
    }, 700);
    render();
  });

  render();
})();
