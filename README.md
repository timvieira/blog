Graduate Descent
================

[http://timvieira.github.io/blog](http://timvieira.github.io/blog)

## Build

```bash
make html     # build site to output/blog/
make serve    # build + serve locally at http://localhost:8000/blog/
```

Dependencies: `python3`, `markdown`, `jinja2`, `nbconvert`, `pygments`

## Post metadata

Posts are markdown files in `content/`. Each file starts with key-value
metadata lines (Pelican-style), followed by a blank line, then the body:

```
title: My Post Title
date: 2024-01-15
tags: foo, bar, baz
status: draft

Post body starts here...
```

Supported fields:

| Field          | Required | Description                                          |
|----------------|----------|------------------------------------------------------|
| `title`        | yes      | Post title                                           |
| `date`         | yes      | Publication date (`YYYY-MM-DD`)                      |
| `tags`         | no       | Comma-separated list of tags                         |
| `status`       | no       | Set to `draft` to exclude from the main archive      |
| `ai`           | no       | `true` if drafted extensively with AI; a draft's banner says so |
| `external_url` | no       | Link to external content instead of rendering a page |

## Body features

**Notebook embedding** — include Jupyter notebook cells inline:

```
{% notebook path/to/notebook.ipynb cells[0:5] %}
```

The path is relative to `content/`. You can embed multiple notebooks in one
post, with markdown between them.

**LaTeX math** — use `$...$` for inline and `$$...$$` for display math.
MathJax renders them in the browser. Math blocks are protected from markdown
processing.

**Macros** — define LaTeX macros in a `<macros>` block:

```html
<macros>
\newcommand{\R}{\mathbb{R}}
\def\argmin{\operatorname{argmin}}
</macros>
```

These are passed to MathJax's `tex.macros` config.

**Symbol definitions** — list a post's symbols in a `<symbols>` block, one per line as
`TeX :: definition` (markdown, with math):

```html
<symbols>
\mathbf{b} :: The restart mass, $\mathbf{b} = (1-\gamma)\, \mathbf{p}_0$.
</symbols>
```

The build tags each symbol in the post's math, and hovering over it (or tapping it) shows its
definition (`js/symbols.js`). The build reads the math as symbols with their scripts, so
`r` tags $r(s,a)$ but not the `r` in `\right` or the subscripted $r_\pi$ (list that as its own
symbol); a superscript that is not listed rides along ($\mathbf{b}^\top$ uses `\mathbf{b}`), and
braces around a one-token script don't matter (`J_\pi` matches `J_{\pi}`).

**Sidenotes** — `<footnote>text</footnote>` renders as a margin sidenote.

**Legacy footnotes** — `[ref]text[/ref]` is converted to standard markdown
footnotes (`[^N]`).

**Verified pills** — a ✓ after a claim links to the test that checks it:

```html
<a href="/blog/downloads/x/test_x.py#test_claim" title="test_claim" class="verified" target="_blank">✓</a>
```

Clicking it shows the test's source in a popover (`content/js/verified.js`, styles in
`blog.css`), without leaving the page. The build reads the functions named in `title`
(comma-separated; `Class.method` works too), or else the `#anchor`, from the local file; a
link to the bare file shows its module docstring. The file can be given as `/blog/...`, as a
path relative to `content/` or (in a satellite) to the repo, or as a GitHub link into the repo
being built. A relative path outside `content/` isn't published, so the build turns it into a
GitHub link. A missing file or function fails the build. Links into other repos stay plain
links, and so do pills for non-Python files (no popover). Satellites get this too: their pages load the script from
`/blog/js/verified.js`.

**Mermaid diagrams** — fenced code blocks with `mermaid` language are rendered
as diagrams.

## Satellite mode

For standalone post repos (outside this main blog repo), a CLI tool (`blog.py`)
handles building, serving, and deploying. Configure via `[tool.blog]` in
`pyproject.toml` or in `blog.toml`:

```toml
[tool.blog]
content = "content"       # source directory (default: "content")
output = "docs"           # build output (default: "docs")
static = ["images"]       # extra dirs to copy from content/
build = true              # set false for hand-crafted HTML
port = 8000               # dev server port
preprocess = [            # shell commands to run before build
    "python generate_figures.py",
]
```

Commands: `blog build`, `blog dev` (build + watch + serve), `blog deploy`.
