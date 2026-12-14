// Verified pills: clicking a ✓ shows the source of the tests it links to, in a popover.
// Links to a Python file of the site (class="code-file", from _attach_file_snippets) open the
// same popover, with the whole file or the function their #anchor names.
//
// The build (build.py, _attach_verified_snippets) gives each pill a data-snippets attribute
// naming its snippets, and embeds their highlighted source as JSON in
// <script id="verified-snippets">.  Styles are in css/blog.css.  Shared by the blog and
// its satellite sites, which load it from /blog/js/verified.js.
(function () {
  var data = document.getElementById('verified-snippets');
  if (!data || window.SNIPPET_DATA) return;   // none, or the page has its own popovers (older satellites)
  var SNIPPETS = JSON.parse(data.textContent);
  var active = null;

  function dismiss() {
    if (active) { active.remove(); active = null; }
  }

  // A link to the file, at the snippet's lines when the file is on GitHub.
  function onGitHub(pill) {
    return /github\.com\/[^/]+\/[^/]+\/blob\//.test(pill.getAttribute('href'));
  }
  function fileLink(pill, s) {
    var file = pill.getAttribute('href').split('#')[0];
    return onGitHub(pill) && !s.whole ? file + '#L' + s.start + '-L' + s.end : file;
  }
  function linkText(pill, s) {
    if (s.whole) return (onGitHub(pill) ? 'view on GitHub' : 'open file') + ' →';
    return 'lines ' + s.start + '–' + s.end + (onGitHub(pill) ? ' on GitHub' : '') + ' →';
  }

  function build(pill) {
    var pop = document.createElement('div');
    pop.className = 'verified-popover';
    pop.setAttribute('role', 'dialog');
    pill.dataset.snippets.split(' ').forEach(function (key) {
      var s = SNIPPETS[key];
      if (!s) return;
      var head = document.createElement('div');
      head.className = 'verified-popover-header';
      var name = document.createElement('span');
      name.className = 'verified-popover-name';
      name.textContent = s.name;
      var link = document.createElement('a');
      link.href = fileLink(pill, s);
      link.target = '_blank';
      link.textContent = linkText(pill, s);
      head.appendChild(name);
      head.appendChild(link);
      var body = document.createElement('pre');
      body.className = 'verified-popover-body highlight';
      body.innerHTML = s.html;
      pop.appendChild(head);
      pop.appendChild(body);
    });
    var first = pop.querySelector('.verified-popover-header');
    if (first) draggable(pop, first);
    return pop;
  }

  // Below the pill, or above it if there's no room; kept inside the viewport.
  function place(pop, pill) {
    pop.style.visibility = 'hidden';
    document.body.appendChild(pop);
    if (getComputedStyle(pop).position === 'fixed') { pop.style.visibility = ''; return; }  // phone: bottom sheet
    var r = pill.getBoundingClientRect(), p = pop.getBoundingClientRect();
    var left = Math.max(8, Math.min(r.left + r.width / 2 - p.width / 2,
                                    document.documentElement.clientWidth - p.width - 8));
    var top = r.bottom + p.height + 6 > window.innerHeight && r.top - p.height - 6 > 0
      ? r.top - p.height - 6 : r.bottom + 6;
    // left and top are viewport coordinates; convert to the offset parent's (body may be positioned).
    var o = pop.offsetParent ? pop.offsetParent.getBoundingClientRect() : {left: -scrollX, top: -scrollY};
    pop.style.left = left - o.left + 'px';
    pop.style.top = top - o.top + 'px';
    pop.style.visibility = '';
  }

  function draggable(pop, handle) {
    handle.addEventListener('pointerdown', function (e) {
      if (e.target.tagName === 'A' || getComputedStyle(pop).position === 'fixed') return;
      e.preventDefault();
      var x = e.clientX, y = e.clientY, left = pop.offsetLeft, top = pop.offsetTop;
      function move(e) {
        pop.style.left = left + e.clientX - x + 'px';
        pop.style.top = top + e.clientY - y + 'px';
      }
      function up() {
        document.removeEventListener('pointermove', move);
        document.removeEventListener('pointerup', up);
      }
      document.addEventListener('pointermove', move);
      document.addEventListener('pointerup', up);
    });
  }

  document.querySelectorAll('a.verified[data-snippets], a.code-file[data-snippets]').forEach(function (pill) {
    pill.addEventListener('click', function (e) {
      if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;   // open the file as usual
      e.preventDefault();
      var same = active && active.pill === pill;
      dismiss();
      if (same) return;
      active = build(pill);
      active.pill = pill;
      place(active, pill);
    });
  });
  document.addEventListener('click', function (e) {
    if (active && !active.contains(e.target) && !e.target.closest('a.verified, a.code-file')) dismiss();
  });
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape') dismiss();
  });
})();
