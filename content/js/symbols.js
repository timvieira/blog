// Symbol definitions: hovering over (or tapping) a symbol in the math shows its definition.
//
// A post lists its symbols in a <symbols> block (TeX :: definition).  The build
// (build.py, _extract_symbols and _wrap_symbols) wraps each one in the post's math as
// \class{sym-i}{...}, and embeds the definitions as JSON in <script id="symbol-defs">.
// Styles are in css/blog.css.  Shared by the blog and its satellite sites, which load it
// from /blog/js/symbols.js.
(function () {
  var data = document.getElementById('symbol-defs');
  if (!data) return;
  var DEFS = JSON.parse(data.textContent);
  var active = null, timer = null;

  function symbolOf(el) {
    var m = (el.getAttribute('class') || '').match(/\bsym-\d+\b/);
    return m && DEFS[m[0]] ? m[0] : null;
  }

  function dismiss() {
    clearTimeout(timer);
    if (active) { active.remove(); active = null; }
  }

  // Below the symbol, or above it if there's no room; kept inside the viewport.
  function place(pop, el) {
    var r = el.getBoundingClientRect(), p = pop.getBoundingClientRect();
    var left = Math.max(8, Math.min(r.left + r.width / 2 - p.width / 2,
                                    document.documentElement.clientWidth - p.width - 8));
    var top = r.bottom + p.height + 6 > window.innerHeight && r.top - p.height - 6 > 0
      ? r.top - p.height - 6 : r.bottom + 6;
    var o = pop.offsetParent ? pop.offsetParent.getBoundingClientRect() : {left: -scrollX, top: -scrollY};
    pop.style.left = left - o.left + 'px';
    pop.style.top = top - o.top + 'px';
    pop.style.visibility = '';
  }

  // Hovering shows a definition while the pointer is on the symbol or the box; clicking (or
  // tapping) pins it open until you click elsewhere, click the symbol again, or press Escape.
  function show(el, pin) {
    var key = symbolOf(el);
    if (!key) return;
    if (active && active.symbol === el) { if (pin) active.pinned = true; return; }
    dismiss();
    var pop = document.createElement('div');
    pop.className = 'symbol-popover';
    pop.setAttribute('role', 'tooltip');
    pop.innerHTML = DEFS[key].html;
    pop.style.visibility = 'hidden';
    document.body.appendChild(pop);
    active = pop;
    active.symbol = el;
    active.pinned = !!pin;
    pop.addEventListener('mouseenter', function () { clearTimeout(timer); });   // stay open while read
    pop.addEventListener('mouseleave', function () { if (!pop.pinned) timer = setTimeout(dismiss, 200); });
    MathJax.typesetPromise([pop]).then(function () { if (active === pop) place(pop, el); });
  }

  function symbolAt(target) {
    var el = target.closest && target.closest('mjx-container [class*="sym-"]');
    return el && symbolOf(el) ? el : null;
  }

  // Delegated, so it works whenever MathJax finishes typesetting.
  // A tap also fires synthetic mouseover/mouseout, which would close the popover it opened;
  // touches open and close it by click only.
  var touchedAt = 0;
  document.addEventListener('touchstart', function () { touchedAt = Date.now(); }, {passive: true});
  function fromTouch() { return Date.now() - touchedAt < 1000; }
  document.addEventListener('mouseover', function (e) {
    var el = symbolAt(e.target);
    if (!el || fromTouch() || (active && active.pinned)) return;
    clearTimeout(timer);
    timer = setTimeout(function () { show(el); }, 150);
  });
  document.addEventListener('mouseout', function (e) {
    var el = symbolAt(e.target);
    if (!el || fromTouch() || (active && active.pinned) || (e.relatedTarget && el.contains(e.relatedTarget))) return;
    clearTimeout(timer);
    timer = setTimeout(dismiss, 200);
  });
  // Symbols are small on a phone, so a tap that misses every symbol goes to the nearest one
  // within TAP_SLOP pixels: an invisible tap area that moves nothing on the page.
  var TAP_SLOP = 12;
  function nearestSymbol(e) {
    if (e.target.closest && e.target.closest('a, button, summary, input, label, .symbol-popover')) return null;
    var best = null, bestDist = TAP_SLOP;
    var els = document.querySelectorAll('mjx-container [class*="sym-"]');
    for (var i = 0; i < els.length; i++) {
      var r = els[i].getBoundingClientRect();
      if (!r.width || r.bottom < e.clientY - TAP_SLOP || r.top > e.clientY + TAP_SLOP) continue;
      var dx = Math.max(r.left - e.clientX, 0, e.clientX - r.right);
      var dy = Math.max(r.top - e.clientY, 0, e.clientY - r.bottom);
      var d = Math.sqrt(dx * dx + dy * dy);
      if (d < bestDist && symbolOf(els[i])) { best = els[i]; bestDist = d; }
    }
    return best;
  }
  document.addEventListener('click', function (e) {
    var el = symbolAt(e.target) || (fromTouch() ? nearestSymbol(e) : null);
    if (el) {
      clearTimeout(timer);
      if (active && active.symbol === el && active.pinned) dismiss(); else show(el, true);
    } else if (active && !active.contains(e.target)) {
      dismiss();
    }
  });
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape') dismiss();
  });
})();
