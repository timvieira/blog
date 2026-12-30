// A slim player for a figure: play, a scrubber, and small settings beside it. The look is that of the figures in "Reversing a Sequence with Sublinear Space".
// For a figure with a clock of its own there is PlayBar.html({ label, sets }), then .show, .seek and .scrub (see em.js).
// PlayBar(root, { stage, seconds, label, sets, draw }): draw(t) paints the figure at t in [0, 1]. It plays once by itself, when it is first in view. No libraries.
window.PlayBar = window.PlayBar || (() => {
const CSS = `
.pb-n{display:flex;flex-wrap:wrap;gap:2px 16px;margin:0 0 6px;font-size:15px;line-height:1.35}.pb-n b{font:900 16px/1.2 Jost,Futura,sans-serif;font-variant-numeric:tabular-nums}
.pb{display:flex;align-items:center;gap:0 14px;min-height:34px;margin-top:4px;font-size:14px;line-height:1}
.pb button{position:relative;display:grid;place-items:center;height:24px;min-width:24px;margin:0;padding:0 5px;font:500 14px/1 Jost,Futura,sans-serif;font-variant-numeric:tabular-nums;color:var(--ink,#14110f);background:none;border:0;border-radius:0;cursor:pointer;-webkit-tap-highlight-color:transparent}
.pb button::before{content:'';position:absolute;inset:-9px -2px}.pb button:hover{background:#e2d6b8}.pb button[aria-pressed=true]{background:var(--ink,#14110f);color:#fffdf6}.pb button:disabled{color:#b5a88a;background:none;cursor:default}
.pb :is(button,input):focus-visible{outline:3px solid #0d4f9e;outline-offset:2px}.pb svg{display:block;width:16px;height:16px;fill:currentColor}
.pb svg.pb-dice{width:35px;height:21px;overflow:visible}.pb-die{transform-box:fill-box;transform-origin:center}.roll .pb-die{animation:pb-shake .22s linear infinite}.roll>:last-child .pb-die{animation-duration:.18s;animation-direction:reverse}
@keyframes pb-shake{0%,100%{transform:none}20%{transform:translate(-1.5px,-2.5px) rotate(-24deg)}45%{transform:translate(1.5px,1px) rotate(16deg)}70%{transform:translate(-1px,1.5px) rotate(-12deg)}85%{transform:translate(1.5px,-2px) rotate(22deg)}}
.pb-run{display:flex;align-items:center;gap:8px;flex:1;min-width:0;margin-left:-4px}.pb-sets{display:flex;align-items:center;gap:0 16px;flex:none}.pb-set{display:flex;align-items:center;gap:2px}.pb-set>span{margin-right:4px}.pb-set>span i{font-family:Georgia,serif}
.pb-set output{min-width:2.3em;text-align:center;font:500 14px/1 Jost,Futura,sans-serif;font-variant-numeric:tabular-nums}
.pb input{flex:1;min-width:40px;width:0;height:34px;margin:0;padding:0;background:none;-webkit-appearance:none;appearance:none;cursor:pointer;touch-action:pan-y}
.pb input::-webkit-slider-runnable-track{height:3px;background:linear-gradient(#d4261c,#d4261c) 0/var(--p,0%) 100% no-repeat #d9cba6}.pb input::-webkit-slider-thumb{-webkit-appearance:none;width:13px;height:13px;margin-top:-5px;border:0;border-radius:50%;background:#d4261c}
.pb input::-moz-range-track{height:3px;background:#d9cba6}.pb input::-moz-range-progress{height:3px;background:#d4261c}.pb input::-moz-range-thumb{width:13px;height:13px;border:0;border-radius:50%;background:#d4261c}
@media(max-width:600px){.pb{flex-wrap:wrap}.pb{gap:0 12px}.pb-run{flex:1 0 calc(100% - 60px)}.pb-sets{display:contents}.pb-set{order:2}.pb-set:has(.pb-dice){order:1}.pb-set>span{margin-right:1px}.pb-set button{padding:0 4px}.pb-set{min-height:38px}.pb:has(.pb-sets>:only-child){flex-wrap:nowrap}.pb:has(.pb-sets>:only-child) .pb-run{flex:1}}`;
const svg = d => `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="${d}"/></svg>`, PLAY = svg('M3.5 2v12l10-6z'), PAUSE = svg('M3.5 2h3.2v12H3.5zM9.3 2h3.2v12H9.3z'),
  STEP = svg('M3 2.5v11l7.5-5.5zM11 2.5h2.2v11H11z'), AGAIN = svg('M8 3V.6L4 4l4 3.4V5a4 4 0 1 1-4 4H2a6 6 0 1 0 6-6z'), calm = matchMedia('(prefers-reduced-motion: reduce)').matches; let styled = false; const clampTo = (v, m) => Math.max(0, Math.min(m, v));
function dress() { if (!styled) { document.head.append(Object.assign(document.createElement('style'), { textContent: CSS })); styled = true; } }
function PlayBar(root, { stage, seconds = 8, label, sets = '', draw }) {
  dress();
  const el = document.createElement('div'); el.className = 'pb'; el.innerHTML = `<div class="pb-run"><button type="button" data-do="play"></button><input type="range" min="0" max="1" step="0.005" aria-label="${label}"></div><div class="pb-sets">${sets}</div>`; stage.after(el);
  const b = el.querySelector('[data-do=play]'), bar = el.querySelector('input'); let t = calm ? 1 : 0, playing = false, raf = 0, last = 0, visible = false, resume = !calm, shown = '';
  const paint = () => { const [l, i] = playing ? ['Pause', PAUSE] : t >= 1 ? ['Play again', AGAIN] : ['Play', PLAY]; if (shown !== l) { shown = l; b.innerHTML = i; b.title = l; b.setAttribute('aria-label', l); }
    if (document.activeElement !== bar || playing) bar.value = t; bar.style.setProperty('--p', 100 * t + '%'); draw(t, playing); };
  const wake = () => { if (!raf && visible && playing) { last = 0; raf = requestAnimationFrame(tick); } };
  function tick(now) { raf = 0; if (!playing) return; t = Math.min(1, t + (last ? Math.min(.05, (now - last) / 1000) : .016) / seconds); last = now; if (t >= 1) playing = false; paint(); wake(); }
  const play = on => { playing = on; paint(); wake(); };
  b.onclick = () => { resume = false; if (playing) return play(false); if (t >= 1) t = 0; play(true); };
  bar.oninput = () => { playing = resume = false; t = +bar.value; paint(); };
  new IntersectionObserver(es => { const e = es[es.length - 1]; visible = e.isIntersecting; if (visible) { if (resume && e.intersectionRatio >= .6) { resume = false; play(true); } wake(); } else if (playing) { resume = true; play(false); } }, { threshold: [0, .6] }).observe(stage);
  return { el, paint, play, stop: () => { resume = false; if (playing) play(false); }, set: v => { t = v; playing = resume = false; paint(); }, get t() { return t; } };
}
PlayBar.html = ({ label, sets = '' }) => { dress(); return `<div class="pb"><div class="pb-run"><button type="button" data-do="play"></button><button type="button" data-do="step" aria-label="One step" title="One step">${STEP}</button><input type="range" min="0" max="1" step="any" aria-label="${label}"></div><div class="pb-sets">${sets}</div></div>`; };
PlayBar.show = (root, playing, over) => { const b = root.querySelector('.pb [data-do=play]'), [l, i] = playing ? ['Pause', PAUSE] : over ? ['Play again', AGAIN] : ['Play', PLAY]; if (b.title !== l) { b.innerHTML = i; b.title = l; b.setAttribute('aria-label', l); } root.querySelector('.pb [data-do=step]').disabled = over; };
PlayBar.seek = (root, at, of) => { const e = root.querySelector('.pb input'); e.max = of; if (document.activeElement !== e || !e.matches(':active')) e.value = at; e.style.setProperty('--p', 100 * Math.min(1, at / of) + '%'); };
PlayBar.scrub = (root, f) => { const e = root.querySelector('.pb input'); e.oninput = () => f(+e.value); e.onkeydown = k => { const d = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[k.key]; if (d) { k.preventDefault(); f(clampTo(Math.round(+e.value) + d, +e.max)); } }; };
PlayBar.set = (name, aria, items) => `<div class="pb-set" role="group" aria-label="${aria}">${name ? `<span>${name}</span>` : ''}${items.map(([v, s, title]) => `<button type="button" data-${aria.split(' ')[0].toLowerCase()}="${v}"${title ? ` title="${title}"` : ''}>${s}</button>`).join('')}</div>`;
// The button for new random data: a pair of dice, which shake and land on new faces when it is pressed.
const FACES = ['', '4', '26', '246', '0268', '02468', '023568'], pips = (n, col) => [...FACES[n]].map(k => `<circle cx="${3.3 + 3.7 * (k % 3)}" cy="${3.3 + 3.7 * Math.floor(k / 3)}" r="1.45" fill="${col}"/>`).join(''), die = (x, y, a, n, bg, fg) => `<g transform="translate(${x} ${y}) rotate(${a} 7 7)"><g class="pb-die"><rect x=".7" y=".7" width="12.6" height="12.6" rx="2.2" fill="${bg}" stroke="#14110f" stroke-width="1.4"/><g data-pips="${fg}">${pips(n, fg)}</g></g></g>`;
PlayBar.DIE = `<svg class="pb-dice" viewBox="0 0 33 20" aria-hidden="true">${die(1.5, 4, -12, 5, '#fffdf6', '#14110f')}${die(17.5, 2, 14, 3, '#d4261c', '#fffdf6')}</svg>`;
document.addEventListener('click', e => { const b = e.target.closest && e.target.closest('.pb button'), d = b && b.querySelector('.pb-dice'); if (!d) return;
  const land = () => d.querySelectorAll('[data-pips]').forEach(g => { g.innerHTML = pips(1 + Math.floor(Math.random() * 6), g.dataset.pips); }); clearInterval(d.rolling); d.classList.remove('roll'); land(); if (calm) return;
  d.getBoundingClientRect(); d.classList.add('roll'); let n = 0; d.rolling = setInterval(() => { land(); if (++n > 4) { clearInterval(d.rolling); d.classList.remove('roll'); } }, 110); });
return PlayBar;
})();
