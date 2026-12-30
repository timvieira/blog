#!/usr/bin/env python3
"""
Minimal static blog builder.

Reads markdown (.md) files from content/, renders them to HTML,
handles Jupyter notebook embedding, and generates an archive index.

Dependencies: markdown, jinja2, nbconvert, pygments
"""

import hashlib
import json
import os
import re
import shutil
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin
from xml.sax.saxutils import escape as xml_escape

import jinja2
import markdown
from pygments.formatters import HtmlFormatter

CONTENT_DIR = Path("content")
OUTPUT_DIR = Path("output/blog")
TEMPLATE_DIR = Path(".")
NB_TEMPLATE_DIR = Path(__file__).resolve().parent / "nbtemplates"  # next to build.py, so satellites find it too
STATIC_DIRS = ["images", "figures", "downloads", "css", "js"]
SITE_NAME = "Graduate Descent"
EXTRA_TEMPLATE_VARS = {}  # satellite posts can set e.g. {"css_url": "/blog/css/blog.css"}
SATELLITE = False  # when True, single published post becomes root index (no archive page)
# Absolute links to these URLs point into the site being built, so they are
# rewritten as relative links.  blog.py clears this for satellite sites, whose
# pages are not under /blog/: their links to the blog must stay absolute.
SELF_URLS = ["https://timvieira.github.io/blog/", "http://timvieira.github.io/blog/"]

def slugify(title):
    """Convert a title to a URL slug, matching Pelican's default behavior."""
    import unicodedata
    slug = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode("ascii")
    slug = slug.lower()
    slug = re.sub(r"[^\w\s-]", "", slug)     # remove non-word chars
    slug = re.sub(r"[-\s]+", "-", slug)       # collapse whitespace/hyphens
    slug = slug.strip("-")
    return slug
AUTHOR = "Tim Vieira"
# Absolute URL only used in Atom feed (required by spec)
FEED_URL = "https://timvieira.github.io/blog"

# Matches the pelican-style metadata header lines (key: value)
META_RE = re.compile(r"^([A-Za-z_-]+)\s*:\s*(.+)$")

# Matches {% notebook path.ipynb cells[start:end] %}
NOTEBOOK_RE = re.compile(
    r"\{%\s*notebook\s+(\S+)\s+cells\[(\d*):(\d*)\]\s*%\}"
)


def parse_post(filepath):
    """Parse a markdown file into metadata dict and body string."""
    meta = {}
    lines = filepath.read_text(encoding="utf-8").splitlines()

    # Parse header lines (key: value) until first blank line
    body_start = 0
    for i, line in enumerate(lines):
        m = META_RE.match(line)
        if m:
            meta[m.group(1).lower()] = m.group(2).strip()
        elif line.strip() == "":
            body_start = i + 1
            # Keep consuming blank lines
            while body_start < len(lines) and lines[body_start].strip() == "":
                body_start += 1
            break
        else:
            break
    else:
        body_start = len(lines)  # file is all header, no body

    body = "\n".join(lines[body_start:])
    return meta, body


def render_notebook(nb_path, start=0, end=None):
    """Convert a Jupyter notebook (or slice of it) to HTML."""
    from nbconvert import HTMLExporter
    from nbconvert.preprocessors import Preprocessor
    from traitlets import Integer
    import nbformat

    class SliceIndex(Integer):
        default_value = None
        def validate(self, obj, value):
            if value is None:
                return value
            return super().validate(obj, value)

    class SubCell(Preprocessor):
        start = SliceIndex(0, config=True)
        end = SliceIndex(None, config=True)
        def preprocess(self, nb, resources):
            nb.cells = nb.cells[self.start:self.end]
            return nb, resources

    nb = nbformat.read(str(nb_path), as_version=4)

    # Slice cells, then drop empty code cells (they render as blank boxes)
    nb.cells = [
        c for c in nb.cells[start:end]
        if not (c.cell_type == "code" and not c.source.strip() and not c.get("outputs"))
    ]

    # template_name only takes effect when passed to the constructor.  This code used to set
    # template_name = "classic" afterwards, which nbconvert ignored, so every notebook post
    # has been rendered with its default "lab" template; keep that.  The blog template
    # extends it with one opt-in feature: code cells tagged "collapse-input" are folded
    # into a click-to-expand <details> element.
    exporter = HTMLExporter(
        template_name="lab",
        extra_template_paths=[str(NB_TEMPLATE_DIR)],
        template_file="blog_notebook.html.j2",
    )
    exporter.exclude_input_prompt = True
    exporter.exclude_output_prompt = True

    html, resources = exporter.from_notebook_node(nb)

    # Strip the full HTML wrapper — extract just the body content
    # The template wraps in <body> tags
    body_match = re.search(r"<body[^>]*>(.*)</body>", html, re.DOTALL)
    if body_match:
        html = body_match.group(1)

    return html


def _protect_math(body):
    """Protect LaTeX math blocks from markdown processing.

    Replaces content inside $$...$$ and $...$ with placeholders,
    so markdown doesn't mangle characters like * and _.
    """
    placeholders = []

    def save(m):
        placeholders.append(m.group(0))
        return f"\x00MATH{len(placeholders) - 1}\x00"

    # Protect display math ($$...$$), bare \begin{}...\end{}, then inline ($...$)
    body = re.sub(r'\$\$.*?\$\$', save, body, flags=re.DOTALL)
    body = re.sub(r'\\begin\{[^}]+\}.*?\\end\{[^}]+\}', save, body, flags=re.DOTALL)
    body = re.sub(r'(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)', save, body, flags=re.DOTALL)
    return body, placeholders


def _restore_math(html, placeholders):
    """Restore LaTeX math from placeholders."""
    for i, original in enumerate(placeholders):
        html = html.replace(f"\x00MATH{i}\x00", original)
    return html


def _extract_macros(body):
    """Extract <macros>...</macros> block, return (body_without_macros, macros_dict).

    Parses LaTeX \\newcommand and \\def into a dict suitable for MathJax tex.macros.
    """
    m = re.search(r'<macros>(.*?)</macros>', body, re.DOTALL)
    if not m:
        return body, {}
    block = m.group(1)
    body = body[:m.start()] + body[m.end():]
    macros = {}

    def _match_braced(s, start):
        """Return content between matched braces starting at s[start]='{'. """
        assert s[start] == '{'
        depth, i = 1, start + 1
        while i < len(s) and depth > 0:
            if s[i] == '{': depth += 1
            elif s[i] == '}': depth -= 1
            i += 1
        return s[start + 1 : i - 1], i

    i = 0
    while i < len(block):
        # \newcommand{\name}[nargs]{expansion} or \def\name{expansion}
        cm = re.match(r'\\(?:newcommand|renewcommand)\{\\(\w+)\}', block[i:])
        if cm:
            i += cm.end()
            nargs = None
            if i < len(block) and block[i] == '[':
                j = block.index(']', i)
                nargs = int(block[i + 1 : j])
                i = j + 1
            expansion, i = _match_braced(block, i)
            macros[cm.group(1)] = [expansion, nargs] if nargs else expansion
            continue
        dm = re.match(r'\\def\\(\w+)', block[i:])
        if dm:
            i += dm.end()
            expansion, i = _match_braced(block, i)
            macros[dm.group(1)] = expansion
            continue
        i += 1

    return body, macros


def _extract_symbols(body):
    """Extract a <symbols>...</symbols> glossary, return (body_without_it, [(tex, definition), ...]).

    One symbol per line, `TeX :: definition`, where the definition is markdown (with math).
    Each listed symbol is tagged in the post's math so that hovering over it shows its
    definition (see js/symbols.js).
    """
    m = re.search(r'<symbols>(.*?)</symbols>', body, re.DOTALL)
    if not m:
        return body, []
    symbols = []
    for line in m.group(1).strip().splitlines():
        if '::' in line:
            tex, definition = line.split('::', 1)
            symbols.append((tex.strip(), definition.strip()))
    return body[:m.start()] + body[m.end():], symbols


# Commands whose brace argument is part of the symbol (\mathbf{v}), commands whose arguments are
# not math to search (\text{s.t.}), and operators whose scripts hold symbols (\max_{\mu}).
_SYMBOL_ARG_CMDS = {"mathbf", "boldsymbol", "mathcal", "mathbb", "mathsf", "hat", "tilde", "bar", "vec"}
_SKIP_ARG_CMDS = {"text", "mathrm", "operatorname", "textbf", "textit", "begin", "end", "label", "tag",
                  "class", "href", "newcommand"}
_SCRIPT_OPERATORS = {r"\sum", r"\partial", r"\nabla", r"\Pr", r"\prod", r"\max", r"\min", r"\arg", r"\mathbb{E}", r"\E", r"\lim", "|", r"\Big|",
                     r"\big|", r"\right|"}
_TEX_TOKEN = re.compile(r"\\[A-Za-z]+\*?|\\.|\s+|.", re.DOTALL)


def _tex_items(math, i=0):
    """Parse TeX into items: (start, end, kind) with kind 'cmd', 'group' or 'char'; group items
    also carry their children.  Returns (items, index after the closing brace or end)."""
    items = []
    while i < len(math):
        c = math[i]
        if c == "}":
            return items, i + 1
        if c == "{":
            children, j = _tex_items(math, i + 1)
            items.append((i, j, "group", children))
            i = j
            continue
        m = _TEX_TOKEN.match(math, i)
        tok = m.group(0)
        if not tok.isspace():
            items.append((i, m.end(), "cmd" if tok.startswith("\\") and tok[1:2].isalpha() else "char", None))
        i = m.end()
    return items, i


def _norm(tex):
    """Spelling-insensitive form of a symbol: no spaces, no braces around a single-token script."""
    tex = re.sub(r"\s+", "", tex)
    return re.sub(r"([_^])\{(\\[A-Za-z]+|[^{}\\])\}", r"\1\2", tex)


def _wrap_symbols(math, symbols):
    """Wrap each glossary symbol in a math string as \\class{sym-i}{...}.

    The math is parsed into symbols with their scripts (a base such as \\mathbf{v} or \\pi, then an
    optional subscript and superscript).  A symbol is wrapped, scripts included, when its base and
    subscript (with or without its superscript) is in the glossary, or its base is and it has no
    subscript.  Command names, \\text{...} and the like, and the scripts of symbols are left alone,
    so \\pi in \\mathbf{r}_\\pi is not wrapped; the scripts of operators such as \\max are searched.
    """
    if not symbols:
        return math
    index = {_norm(tex): i for i, (tex, _) in enumerate(symbols)}
    edits = []                                           # (start, end, i)

    def walk(items):
        k = 0
        while k < len(items):
            start, end, kind, children = items[k]
            if kind == "group":
                walk(children)
                k += 1
                continue
            name = math[start + 1:end] if kind == "cmd" else None
            if name in _SKIP_ARG_CMDS:                   # skip the command and its brace arguments
                k += 1
                while k < len(items) and items[k][2] == "group":
                    k += 1
                continue
            base_end, k2 = end, k + 1
            if name in _SYMBOL_ARG_CMDS and k2 < len(items) and items[k2][2] == "group":
                base_end, k2 = items[k2][1], k2 + 1
            base = math[start:base_end]
            scripts = {}
            while k2 + 1 < len(items) and math[items[k2][0]:items[k2][1]] in ("_", "^") \
                    and math[items[k2][0]:items[k2][1]] not in scripts:
                scripts[math[items[k2][0]:items[k2][1]]] = items[k2 + 1]
                k2 += 2
            sub, sup = scripts.get("_"), scripts.get("^")
            text = lambda it: math[it[0]:it[1]] if it else ""
            atom_end = max([base_end] + [it[1] for it in scripts.values()])
            candidates = [base + ("_" + text(sub) if sub else "") + ("^" + text(sup) if sup else "")]
            if sub and sup:
                candidates.append(base + "_" + text(sub))
            elif sup:
                candidates.append(base)
            hit = next((index[_norm(c)] for c in candidates if _norm(c) in index), None)
            if hit is not None:
                edits.append((start, atom_end, hit))
            else:
                # The scripts of an operator (\max_{\mu}) hold symbols; a subscript of anything
                # else is part of its name (r_\pi), but a superscript may still hold one.
                operator = _norm(base) in _SCRIPT_OPERATORS
                for mark, it in scripts.items():
                    if it[2] == "group" and (operator or mark == "^"):
                        walk(it[3])
            k = k2

    walk(_tex_items(math)[0])
    for start, end, i in sorted(edits, reverse=True):
        math = math[:start] + f"\\class{{sym-{i}}}{{{math[start:end]}}}" + math[end:]
    return math


def _convert_sidenotes(body):
    """Convert <footnote>...</footnote> to sidenote markup."""
    return re.sub(
        r'<footnote>(.*?)</footnote>',
        r'<label class="sidenote-number"></label><span class="margin-note">\1</span>',
        body,
        flags=re.DOTALL,
    )


def _convert_simple_footnotes(body):
    """Convert legacy [ref]...[/ref] tags to markdown [^N] footnote syntax."""
    footnotes = []

    def replace_ref(match):
        n = len(footnotes) + 1
        footnotes.append(f"[^{n}]: {match.group(1).strip()}")
        return f"[^{n}]"

    body = re.sub(r'\[ref\](.*?)\[/ref\]', replace_ref, body, flags=re.DOTALL)
    if footnotes:
        body = body.rstrip() + "\n\n" + "\n\n".join(footnotes)
    return body


def _render_md_in_html_blocks(body):
    """Pre-render markdown inside HTML block tags.

    The standard markdown processor skips markdown inside HTML blocks.
    This finds content between block-level HTML tags and renders it
    inline, so images, emphasis, links, etc. all work inside HTML.
    """
    block_tags = r'address|article|aside|blockquote|center|details|dialog|dd|div|dl|dt|fieldset|figcaption|figure|footer|form|h[1-6]|header|hgroup|hr|li|main|nav|ol|p|pre|section|summary|table|ul'

    def render_inner(m):
        open_tag = m.group(1)
        inner = m.group(2)
        close_tag = m.group(3)
        md = markdown.Markdown(extensions=["extra"])
        rendered = md.convert(inner.strip())
        return f"{open_tag}\n{rendered}\n{close_tag}"

    return re.sub(
        rf'(<(?:{block_tags})(?:\s[^>]*)?>)(.*?)(</(?:{block_tags})>)',
        render_inner,
        body,
        flags=re.DOTALL,
    )


def _render_details_bodies(body):
    """Render markdown in the body of each <details> block, after its <summary>.

    _render_md_in_html_blocks pairs each opening tag with the first closing
    block tag, so in <details><summary>...</summary> ... </details> it renders
    only the summary, and links and emphasis after it would reach the page as
    raw text.
    """
    def render_body(m):
        return f"{m.group(1)}\n\n{_markdown().convert(m.group(2).strip())}\n\n{m.group(3)}"

    return re.sub(
        r'(<details(?:\s[^>]*)?>\s*<summary(?:\s[^>]*)?>.*?</summary>)(.*?)(</details>)',
        render_body,
        body,
        flags=re.DOTALL,
    )


def _markdown():
    """The markdown converter used for post bodies."""
    return markdown.Markdown(
        extensions=["extra", "codehilite", "toc"],
        extension_configs={
            "codehilite": {"css_class": "highlight"},
        },
    )


def _protect_mermaid(body):
    """Replace ```mermaid...``` blocks with placeholders before markdown rendering."""
    mermaid_blocks = []
    def replace(m):
        idx = len(mermaid_blocks)
        mermaid_blocks.append(m.group(1))
        return f"MERMAID_PLACEHOLDER_{idx}"
    body = re.sub(r'```mermaid\n(.*?)```', replace, body, flags=re.DOTALL)
    return body, mermaid_blocks


def _restore_mermaid(html, mermaid_blocks):
    """Restore mermaid placeholders as <div class="mermaid"> elements."""
    for i, block in enumerate(mermaid_blocks):
        html = html.replace(
            f"MERMAID_PLACEHOLDER_{i}",
            f'<div class="mermaid">\n{block}</div>',
        )
        # Also handle case where markdown wraps it in a <p>
        html = html.replace(
            f"<p>MERMAID_PLACEHOLDER_{i}</p>",
            f'<div class="mermaid">\n{block}</div>',
        )
    return html


def _protect_theorem_blocks(body):
    """Render each <div class="theorem" markdown="1"> block as a whole, and set it aside.

    A theorem block nests <details class="derivation" markdown="1"> for its proof.
    _render_md_in_html_blocks would pair the theorem's <div> with the first closing
    block tag inside it (the proof's </summary>), which pushes the proof out of its
    <details>.  Python-Markdown's md_in_html (part of "extra") handles the nesting,
    so we render the whole block with it and restore it after the main pass.
    """
    blocks = []
    opener = re.compile(r'<div class="theorem" markdown="1">')
    out, pos = [], 0
    while True:
        m = opener.search(body, pos)
        if not m:
            break
        # find the matching </div>, allowing nested <div>s
        depth, i = 0, m.start()
        for t in re.finditer(r'<div\b[^>]*>|</div>', body[m.start():]):
            depth += 1 if t.group(0) != '</div>' else -1
            if depth == 0:
                i = m.start() + t.end()
                break
        else:
            break   # unbalanced: leave the rest to the usual passes
        out.append(body[pos:m.start()])
        blocks.append(_markdown().convert(body[m.start():i]))
        out.append(f"\n\nTHEOREM_PLACEHOLDER_{len(blocks) - 1}\n\n")
        pos = i
    out.append(body[pos:])
    return "".join(out), blocks


def _restore_theorem_blocks(html, blocks):
    for i, block in enumerate(blocks):
        html = html.replace(f"<p>THEOREM_PLACEHOLDER_{i}</p>", block)
        html = html.replace(f"THEOREM_PLACEHOLDER_{i}", block)
    return html


# ── Verified pills ──────────────────────────────────────────────────
# A pill is a check mark that links to the test of a claim:
#     <a href="downloads/x/test_x.py#test_name" title="test_name, test_other" class="verified" ...>✓</a>
# The build reads each named function (from `title`, else the #anchor; a link to the bare file
# means its module docstring) out of the local file, and embeds its highlighted source in the
# page.  js/verified.js shows it in a popover on click.  Without JavaScript, the pill is a link.

BLOG_CONTENT_DIR = Path(__file__).resolve().parent / "content"
BLOG_URLS = ["https://timvieira.github.io/blog/", "http://timvieira.github.io/blog/", "/blog/"]
_VERIFIED_RE = re.compile(r'<a\b[^>]*\bclass="verified"[^>]*>')
_snippet_cache = {}


def _repo_blob_url():
    """https://github.com/<owner>/<repo>/blob/<default branch> for the repo being built, or None."""
    import subprocess
    if "url" not in _repo_blob_url.__dict__:
        def git(*args):
            r = subprocess.run(["git", *args], capture_output=True, text=True)
            return r.stdout.strip() if r.returncode == 0 else ""
        m = re.search(r"(?:github\.com[:/]|/git/)([^/]+/[^/]+?)(?:\.git)?/?$", git("remote", "get-url", "origin"))
        branch = git("rev-parse", "--abbrev-ref", "origin/HEAD").removeprefix("origin/") or \
                 git("rev-parse", "--abbrev-ref", "HEAD")
        _repo_blob_url.url = f"https://github.com/{m.group(1)}/blob/{branch}" if m and branch not in ("", "HEAD") else None
    return _repo_blob_url.url


def _verified_file(path):
    """For a pill's href (without its #anchor): the local file it names and the href to publish,
    or None if it names no local file (e.g. a file in another repo).

    - /blog/... and https://timvieira.github.io/blog/... name a file in the blog's content/.
    - A GitHub link into the repo being built names the file at that path in the checkout.
    - A relative path names a file in content/ or, for a satellite, in the repo; a file outside
      content/ isn't published, so its link becomes a GitHub link.
    A path that should be local but isn't there fails the build.
    """
    for prefix in BLOG_URLS:
        if path.startswith(prefix):
            f = BLOG_CONTENT_DIR / path[len(prefix):]
            break
    else:
        blob = _repo_blob_url()
        m = re.match(r"https://github\.com/([^/]+/[^/]+)/blob/[^/]+/(.+)", path)
        if m:
            if not (blob and blob.startswith(f"https://github.com/{m.group(1)}/blob/")):
                return None
            f = Path(m.group(2))
        elif re.match(r"[a-z]+:|/", path):
            return None
        elif (CONTENT_DIR / path).exists():
            return CONTENT_DIR / path, path
        else:
            f = Path(path)
            if f.exists() and blob:
                return f, f"{blob}/{path}"
    if not f.exists():
        sys.exit(f"ERROR: verified pill links to {path}, but {f} does not exist")
    return f, path


def _python_snippets(path):
    """{name: snippet} for the module docstring ("__file__"), functions, classes and methods
    ("Class.method") of a Python file, each with its highlighted source and line range."""
    import ast
    from pygments import highlight
    from pygments.lexers import PythonLexer
    from textwrap import dedent

    key = path.resolve()
    if key not in _snippet_cache:
        source = path.read_text(encoding="utf-8")
        lines = source.splitlines()
        tree = ast.parse(source)

        def snippet(name, node):
            start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
            code = dedent("\n".join(lines[start - 1:node.end_lineno]))
            html = highlight(code, PythonLexer(), HtmlFormatter(nowrap=True))
            return {"name": name, "start": start, "end": node.end_lineno, "html": html}

        found = {}
        if ast.get_docstring(tree) is not None:
            found["__file__"] = snippet(path.name, tree.body[0])
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                found[node.name] = snippet(node.name, node)
            if isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        found[f"{node.name}.{sub.name}"] = snippet(f"{node.name}.{sub.name}", sub)
        _snippet_cache[key] = found
    return _snippet_cache[key]


def _attach_verified_snippets(html):
    """Give each verified pill a data-snippets attribute naming its snippets, and return
    (html, snippets) where snippets maps those keys to highlighted source."""
    import html as htmllib
    snippets = {}

    def attach(m):
        tag = m.group(0)
        href = re.search(r'\bhref="([^"]*)"', tag)
        if not href:
            return tag
        path, _, anchor = htmllib.unescape(href.group(1)).partition("#")
        found = _verified_file(path)
        if found is None:
            return tag
        f, public = found
        if public != path:
            tag = tag.replace(href.group(0), f'href="{htmllib.escape(public)}#{htmllib.escape(anchor)}"'
                              if anchor else f'href="{htmllib.escape(public)}"')
        if f.suffix != ".py":       # only Python files get a popover
            return tag
        title = re.search(r'\btitle="([^"]*)"', tag)
        names = [n.strip() for n in htmllib.unescape(title.group(1)).split(",")] if title else []
        names = [n for n in names if n] or ([anchor] if anchor else ["__file__"])
        available = _python_snippets(f)
        keys = []
        for name in names:
            if name not in available:
                sys.exit(f"ERROR: verified pill names {name!r}, which is not in {f}")
            keys.append(f"{path}::{name}")
            snippets[keys[-1]] = available[name]
        return tag[:-1] + f' data-snippets="{htmllib.escape(" ".join(keys))}">'

    return _VERIFIED_RE.sub(attach, html), snippets


_FILE_LINK_RE = re.compile(r'<a\b(?![^>]*\bclass=)[^>]*\bhref="([^"#]+\.py)(?:#([^"]*))?"[^>]*>')


def _attach_file_snippets(html):
    """Like _attach_verified_snippets, for an ordinary link to a Python file of this site (or,
    for a satellite, of its repo): the link gets class="code-file" and a data-snippets
    attribute, so that clicking it shows the file (or the function its #anchor names) in the
    same popover, with a link to the file on GitHub.  Returns (html, snippets)."""
    import html as htmllib
    snippets = {}

    def attach(m):
        tag = m.group(0)
        path, anchor = htmllib.unescape(m.group(1)), htmllib.unescape(m.group(2) or "")
        if not re.match(r"[a-z]+:|/", path) and not (CONTENT_DIR / path).exists() and not Path(path).exists():
            return tag                                   # a relative link to a file we don't have
        found = _verified_file(path)
        if found is None:
            return tag                                   # e.g. a file in another repo
        f, public = found
        available = _python_snippets(f)
        if anchor and anchor in available:
            name, snippet = anchor, available[anchor]
        else:
            from pygments import highlight
            from pygments.lexers import PythonLexer
            source = f.read_text(encoding="utf-8")
            name = "__whole__"
            snippet = {"name": f.name, "start": 1, "end": len(source.splitlines()), "whole": True,
                       "html": highlight(source, PythonLexer(), HtmlFormatter(nowrap=True))}
        key = f"{path}::{name}"
        snippets[key] = snippet
        if public != path:
            tag = tag.replace(m.group(1), htmllib.escape(public), 1)
        return tag[:-1] + f' class="code-file" data-snippets="{htmllib.escape(key)}">'

    return _FILE_LINK_RE.sub(attach, html), snippets


def render_markdown(body, symbols=None):
    """Render markdown string to HTML with math-friendly settings.  Glossary symbols in the
    math are tagged for hover definitions (see _extract_symbols)."""
    body = _convert_sidenotes(body)
    body = _convert_simple_footnotes(body)
    body, placeholders = _protect_math(body)
    placeholders = [_wrap_symbols(p, symbols) for p in placeholders]
    body, mermaid_blocks = _protect_mermaid(body)
    body, theorem_blocks = _protect_theorem_blocks(body)
    body = _render_md_in_html_blocks(body)
    body = _render_details_bodies(body)
    html = _markdown().convert(body)
    html = _restore_mermaid(html, mermaid_blocks)
    html = _restore_theorem_blocks(html, theorem_blocks)
    html = _restore_math(html, placeholders)
    return html


_BIBTEX_SKIP_WORDS = {"a", "an", "the", "on", "of", "for", "to", "in", "and", "how", "why", "what", "is", "my"}


def _bibtex_entry(title, year, url, key=None):
    """BibTeX @misc entry for citing a post."""
    if not key:
        words = [w for w in slugify(title).split("-") if w and w not in _BIBTEX_SKIP_WORDS]
        key = f"vieira{year}{words[0] if words else ''}"
    title = re.sub(r"([&%#_$])", r"\\\1", title)
    return (
        f"@misc{{{key},\n"
        f"  author = {{Tim Vieira}},\n"
        f"  title  = {{{title}}},\n"
        f"  year   = {{{year}}},\n"
        f"  url    = {{{url}}}\n"
        f"}}"
    )


def process_post(filepath):
    """Process a single post: parse, handle notebooks, render to HTML."""
    meta, body = parse_post(filepath)

    is_draft = meta.get("status", "").lower() == "draft"

    # Extract LaTeX macros for MathJax config
    body, tex_macros = _extract_macros(body)
    body, symbols = _extract_symbols(body)

    # Check for notebook embedding (supports multiple {% notebook %} tags)
    nb_matches = list(NOTEBOOK_RE.finditer(body))
    if nb_matches:
        parts = []
        last_end = 0
        for nb_match in nb_matches:
            # Render any markdown before this notebook tag
            pre = body[last_end:nb_match.start()].strip()
            if pre:
                parts.append(render_markdown(pre))
            nb_src = nb_match.group(1)
            start = int(nb_match.group(2)) if nb_match.group(2) else 0
            end = int(nb_match.group(3)) if nb_match.group(3) else None
            nb_path = CONTENT_DIR / nb_src
            if not nb_path.exists():
                print(f"  WARNING: notebook not found: {nb_path}", file=sys.stderr)
                return None
            print(f"  Converting notebook: {nb_src} [{start}:{end}]")
            parts.append(render_notebook(nb_path, start=start, end=end))
            last_end = nb_match.end()
        # Render any markdown after the last notebook tag
        post = body[last_end:].strip()
        if post:
            parts.append(render_markdown(post))
        content = "\n".join(parts)
    else:
        content = render_markdown(body, symbols)

    # Parse date
    date_str = meta.get("date", "")
    try:
        date = datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        print(f"  WARNING: bad date '{date_str}' in {filepath}", file=sys.stderr)
        return None

    # Build slug from title (matching Pelican's behavior for URL compatibility)
    slug = slugify(meta.get("title", filepath.stem))

    # Tags
    tags = [t.strip() for t in meta.get("tags", "").split(",") if t.strip()]

    old_url = f"post/{date:%Y}/{date:%m}/{date:%d}/{slug}/"
    url = f"{slug}/"
    depth = len(Path(url).parts)
    root = "/".join([".."] * depth)

    # Embed the source of the tests that verified pills link to
    content, snippets = _attach_verified_snippets(content)
    content, file_snippets = _attach_file_snippets(content)
    snippets.update(file_snippets)

    # Rewrite absolute self-links to relative (only in href/src attributes,
    # not in plain text like bibtex entries where URLs should stay absolute)
    for prefix in SELF_URLS:
        content = re.sub(
            r'(href|src)="' + re.escape(prefix),
            r'\1="' + root + "/",
            content,
        )

    return {
        "title": meta.get("title", slug),
        "date": date,
        "date_str": date.strftime("%b %d, %Y"),
        "tags": tags,
        "slug": slug,
        "content": content,
        "url": url,
        "old_url": old_url,
        "draft": is_draft,
        "ai": meta.get("ai", "").lower() == "true",    # says so in the banner of a draft
        "tex_macros": tex_macros,
        "symbol_defs": json.dumps({f"sym-{i}": {"tex": tex, "html": render_markdown(d)}
                                   for i, (tex, d) in enumerate(symbols)},
                                  ensure_ascii=False).replace("</", "<\\/") if symbols else "",
        "verified_snippets": json.dumps(snippets, ensure_ascii=False).replace("</", "<\\/") if snippets else "",
        "external_url": meta.get("external_url", ""),
        "image": meta.get("image", ""),
        "summary": _summary(content),
        # Closing "cite this post" block; off for satellites and with `cite: false`
        "bibtex": (
            _bibtex_entry(meta.get("title", slug), date.year, f"{FEED_URL}/{url}", meta.get("bibtex_key"))
            if not SATELLITE and meta.get("cite", "").lower() != "false"
            else ""
        ),
    }


PREVIEWS = "https://timvieira.github.io/critters"   # link previews, drawn in the homepage repo (critters/previews.py)
_drawn = None


def link_preview(post):
    """The picture shown when the post is shared: its own (`image:` in the header, a full URL), else its
    critter beside its title, else (a post whose critter is not drawn yet) the homepage's."""
    global _drawn
    if post["image"]:
        return post["image"]
    if _drawn is None:
        try:
            with urllib.request.urlopen(f"{PREVIEWS}/previews/index.json", timeout=20) as f:
                _drawn = set(json.load(f))
        except (OSError, ValueError) as e:
            print(f"  No list of link previews ({e!r}); assuming every post has one", file=sys.stderr)
            _drawn = False
    return f"{PREVIEWS}/previews/{post['slug']}.png" if _drawn is False or post["slug"] in _drawn else f"{PREVIEWS}/preview.png"


def _summary(html):
    """The opening sentences of a post, for link previews. Empty if it opens with math, since later
    paragraphs make little sense by themselves."""
    import html as htmllib
    html = re.sub(r'<(style|script|details)\b.*?</\1>|<div class="theorem.*?</div>', " ", html, flags=re.DOTALL)
    # an opening paragraph that is a side note or the key to the check marks doesn't count
    paragraphs = [p for p in re.findall(r"<p>(.*?)</p>", html, re.DOTALL) if not re.match(r'\s*<(\w+)[^>]*class="[^"]*(?:margin-note|verified)', p)]
    for p in paragraphs[:1]:
        text = re.sub(r"\s+", " ", htmllib.unescape(re.sub(r"<[^>]+>", "", p))).strip()
        out = ""
        for sentence in re.findall(r".+?[.!?][\"\u201d)]*(?=\s|$)", text):
            if "$" in sentence or len(out) + len(sentence) > 200:
                break
            out += sentence
        if len(out) >= 50:
            return out.strip()
    return ""


def fresh_scripts(html):
    """Put a hash of each figure's script in its address, so that nobody sees an old copy that their
    browser kept.  For drafts, whose figures change often."""
    def version(m):
        path = Path("content/js") / m[1]
        return f'src="/blog/js/{m[1]}?v={hashlib.md5(path.read_bytes()).hexdigest()[:8]}"' if path.is_file() else m[0]
    return re.sub(r'src="/blog/js/([\w-]+\.js)"', version, html)


def frame_satellite(post):
    """The parts of the live page of a post with a site of its own (external_url), for template.html.

    Lets such a post appear at its address on the blog in the blog's look; its figures, data and scripts
    still load from its own site. Returns None (the caller then leaves a redirect) if the page cannot be
    read, or if it already has the look because it was built with the current template.
    """
    site = "https://timvieira.github.io"
    url = post["external_url"].rstrip("/")
    if not url.startswith(site + "/"):
        return None
    home = url[len(site):]
    try:
        with urllib.request.urlopen(f"{os.environ.get('SITE_URL', site)}{home}/", timeout=30) as f:
            raw = f.read().decode("utf-8")
        if 'id="doors"' in raw:
            return None
        # Relative addresses, in the markup and in the page's scripts, become absolute
        raw = re.sub(r'\b(href|src)="(?!https?:|/|#|data:|mailto:|javascript:|\$)(?:\./)?([^"]*)"', rf'\1="{home}/\2"', raw)
        files = r"""(['"`])(?!https?:|/|three/)(?:\./)?(?=[\w./-]+\.(?:js|json|bin|glb|png|csv)\b)"""
        raw = re.sub(r"<script(?![^>]*\bsrc=)[^>]*>.*?</script>", lambda m: re.sub(files, rf"\1{home}/", m[0]), raw, flags=re.S)
        head = re.search(r"<head>(.*?)</head>", raw, re.S)[1]
        attrs, body = re.search(r"<body([^>]*)>(.*)</body>", raw, re.S).groups()
        # Its scripts, link previews and styles; the styles go in a layer below the blog's look
        keep = re.findall(r'<meta (?:property|name)="(?:og|twitter|description)[^>]*>|<script\b.*?</script>|<style>.*?</style>', head, re.S)
        keep = [re.sub(r"<style>(.*)</style>", lambda m: f"<style>@layer post{{{m[1]}}}</style>", k, flags=re.S) for k in keep]
        start = re.search(r'<div class="entry-content"[^>]*>', body)
        end = body.rindex("</article>")
        tail = re.sub(r"<!--.*?-->", "", body[end + len("</article>"):], flags=re.S)
        return {
            "head": "\n".join(keep),
            "body_attrs": attrs,
            # the article's own closing </div>, and what follows it, are part of this
            "content": body[:body.index('<header role="banner"')] + body[start.end():end].rstrip(),
            "tail": re.sub(r"^(?:\s|</div>)+", "", tail),
        }
    except (OSError, ValueError, TypeError) as e:
        print(f"  Leaving a link to {url} ({e!r})", file=sys.stderr)
        return None


def build():
    # Load template
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=False,
    )
    template = env.get_template("template.html")

    # Clean and create output
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)

    # Process all posts
    posts = []
    md_files = sorted(CONTENT_DIR.glob("*.md"))
    print(f"Processing {len(md_files)} markdown files...")
    for filepath in md_files:
        print(f"  {filepath.name}")
        post = process_post(filepath)
        if post:
            posts.append(post)

    # Citation keys must be unique (set `bibtex_key:` on a post to fix a clash)
    keys = {}
    for post in posts:
        if post["bibtex"]:
            key = post["bibtex"].split("{", 1)[1].split(",", 1)[0]
            if key in keys:
                sys.exit(f"ERROR: duplicate bibtex key '{key}' in '{keys[key]}' and '{post['title']}'")
            keys[key] = post["title"]

    # Sort by date, newest first
    posts.sort(key=lambda p: p["date"], reverse=True)

    # Separate drafts from published posts
    drafts = [p for p in posts if p["draft"]]
    published = [p for p in posts if not p["draft"]]
    print(f"\n{len(published)} posts, {len(drafts)} drafts")

    # Collect all unique tags (from published posts only)
    seen_tags = {}
    for post in published:
        for tag in post["tags"]:
            if tag not in seen_tags:
                seen_tags[tag] = True
    all_tags = list(seen_tags.keys())

    # Render all posts (including drafts). A post with a site of its own is framed at its slug
    # (see frame_satellite); if that is not possible, or it is a draft, there is a redirect to its site.
    for post in posts:
        framed = frame_satellite(post) if post["external_url"] and not post["draft"] else None
        if framed:
            post = {**post, **framed, "bibtex": ""}
        elif post["external_url"]:
            post_dir = OUTPUT_DIR / post["url"]
            post_dir.mkdir(parents=True, exist_ok=True)
            target = post["external_url"]
            (post_dir / "index.html").write_text(
                f'<!DOCTYPE html><html><head>'
                f'<meta http-equiv="refresh" content="0; url={target}">'
                f'<link rel="canonical" href="{target}">'
                f'</head><body>'
                f'Redirecting to <a href="{target}">{post["title"]}</a>'
                f'</body></html>', encoding="utf-8")
            continue
        post_dir = OUTPUT_DIR / post["url"]
        post_dir.mkdir(parents=True, exist_ok=True)
        # post lives at e.g. post/2021/03/20/slug/index.html — 5 levels deep
        depth = len(Path(post["url"]).parts)
        root = "/".join([".."] * depth)
        html = template.render(
            page_type="article",
            post=post,
            preview=link_preview(post),
            posts=published,
            site_name=SITE_NAME,
            root=root,
            author=AUTHOR,
            all_tags=all_tags,
            **EXTRA_TEMPLATE_VARS,
        )
        if post["draft"]:
            html = fresh_scripts(html)
        (post_dir / "index.html").write_text(html, encoding="utf-8")

        # Create redirect from old dated URL to the canonical slug URL
        old_dir = OUTPUT_DIR / post["old_url"]
        old_dir.mkdir(parents=True, exist_ok=True)
        redirect_url = "/blog/" + post["url"]
        redirect_html = (
            f'<!DOCTYPE html><html><head>'
            f'<meta http-equiv="refresh" content="0; url={redirect_url}">'
            f'<link rel="canonical" href="{redirect_url}">'
            f'</head><body>'
            f'Redirecting to <a href="{redirect_url}">{post["title"]}</a>'
            f'</body></html>'
        )
        (old_dir / "index.html").write_text(redirect_html, encoding="utf-8")

    # Root index: for satellite repos with one post, use the article itself
    # (a lone draft counts, so a draft satellite can be previewed at its root)
    root_posts = published or drafts
    if SATELLITE and len(root_posts) == 1:
        post = dict(root_posts[0])
        # Rewrite relative paths: article content uses ../ (relative to slug/),
        # but the root index is one level up, so strip one ../ prefix
        post["content"] = re.sub(
            r'(href|src)="\.\.\/',
            r'\1="./',
            post["content"],
        )
        html = template.render(
            page_type="article",
            post=post,
            preview=link_preview(post),
            posts=published,
            site_name=SITE_NAME,
            root=".",
            author=AUTHOR,
            all_tags=all_tags,
            **EXTRA_TEMPLATE_VARS,
        )
        (OUTPUT_DIR / "index.html").write_text(html, encoding="utf-8")
    else:
        # Render archive index (lives at output root)
        html = template.render(
            page_type="archive",
            posts=published,
            site_name=SITE_NAME,
            root=".",
            author=AUTHOR,
            all_tags=all_tags,
            **EXTRA_TEMPLATE_VARS,
        )
        (OUTPUT_DIR / "index.html").write_text(html, encoding="utf-8")

    # Render drafts index
    if drafts:
        drafts_dir = OUTPUT_DIR / "drafts"
        drafts_dir.mkdir(parents=True, exist_ok=True)
        html = template.render(
            page_type="archive",
            posts=drafts,
            heading="Drafts",
            site_name=SITE_NAME,
            root="..",
            author=AUTHOR,
            all_tags=all_tags,
            **EXTRA_TEMPLATE_VARS,
        )
        (drafts_dir / "index.html").write_text(html, encoding="utf-8")

    # Copy static assets
    for static_dir in STATIC_DIRS:
        src = CONTENT_DIR / static_dir
        if src.exists():
            dst = OUTPUT_DIR / static_dir
            shutil.copytree(src, dst, dirs_exist_ok=True)
            print(f"Copied {static_dir}/")

    favicon = CONTENT_DIR / "favicon.png"
    if favicon.exists():
        shutil.copy2(favicon, OUTPUT_DIR / "favicon.png")

    # Generate pygments CSS
    formatter = HtmlFormatter(cssclass="highlight")
    pygments_css = formatter.get_style_defs(".highlight")
    (OUTPUT_DIR / "pygments.css").write_text(pygments_css, encoding="utf-8")

    # Generate Atom feed
    build_feed(published)

    print(f"\nDone. Output in {OUTPUT_DIR}/")


def _feed_html(html, base_url):
    """Prepare post HTML for feed readers: absolute URLs, no scripts."""
    html = re.sub(r"<script\b.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
    return re.sub(
        r'\b(href|src)="([^"]*)"',
        lambda m: f'{m.group(1)}="{urljoin(base_url, m.group(2))}"',
        html,
    )


def build_feed(posts, max_entries=20):
    """Generate an Atom feed with full post content."""
    entries = posts[:max_entries]
    if not entries:     # e.g., a satellite whose only post is a draft
        return
    feed_lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<feed xmlns="http://www.w3.org/2005/Atom">',
        f"  <title>{xml_escape(SITE_NAME)}</title>",
        f'  <link href="{FEED_URL}/" rel="alternate"/>',
        f'  <link href="{FEED_URL}/atom.xml" rel="self"/>',
        f"  <id>{FEED_URL}/</id>",
        f"  <updated>{entries[0]['date'].strftime('%Y-%m-%dT%H:%M:%SZ')}</updated>",
    ]
    for post in entries:
        entry_id = f"{FEED_URL}/{post['url']}"
        link = post["external_url"] if post["external_url"] else entry_id
        body = post["content"]
        if post["external_url"]:
            # External posts are interactive pages on their own site. The feed
            # shows the teaser written in the .md body, then links out.
            body += (
                f'\n<p><a href="{link}">Continue reading on the site →</a>'
                " (interactive figures don't run in feed readers)</p>"
            )
        feed_lines.extend([
            "  <entry>",
            f"    <title>{xml_escape(post['title'])}</title>",
            f'    <link href="{link}" rel="alternate"/>',
            f"    <id>{entry_id}</id>",
            f"    <published>{post['date'].strftime('%Y-%m-%dT%H:%M:%SZ')}</published>",
            f"    <updated>{post['date'].strftime('%Y-%m-%dT%H:%M:%SZ')}</updated>",
            f"    <author><name>{xml_escape(AUTHOR)}</name></author>",
            f'    <content type="html">{xml_escape(_feed_html(body, link))}</content>',
            "  </entry>",
        ])
    feed_lines.append("</feed>")
    (OUTPUT_DIR / "atom.xml").write_text("\n".join(feed_lines), encoding="utf-8")


if __name__ == "__main__":
    build()
