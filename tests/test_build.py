"""Tests for blog build system core functionality."""

import json
import re
from datetime import datetime
from pathlib import Path

import pytest

import build


# ── slugify ─────────────────────────────────────────────────────────


def test_slugify_basic():
    assert build.slugify("Hello World") == "hello-world"


def test_slugify_special_chars():
    assert build.slugify("Fast Rank-One Updates to Matrix Inverse?") == \
        "fast-rank-one-updates-to-matrix-inverse"


def test_slugify_unicode():
    assert build.slugify("Evaluating ∇f(x) Is as Fast as f(x)") == \
        "evaluating-fx-is-as-fast-as-fx"


def test_slugify_collapses_whitespace_and_hyphens():
    assert build.slugify("Too   Many---Dashes") == "too-many-dashes"


def test_slugify_strips_leading_trailing_hyphens():
    assert build.slugify("--leading and trailing--") == "leading-and-trailing"


# ── parse_post ──────────────────────────────────────────────────────


def test_parse_post_basic(tmp_path):
    p = tmp_path / "post.md"
    p.write_text("title: My Post\ndate: 2025-01-15\ntags: math, sampling\n\nBody here.\n")
    meta, body = build.parse_post(p)
    assert meta["title"] == "My Post"
    assert meta["date"] == "2025-01-15"
    assert meta["tags"] == "math, sampling"
    assert body == "Body here."


def test_parse_post_header_only(tmp_path):
    p = tmp_path / "post.md"
    p.write_text("title: Link Post\nexternal_url: https://example.com/\n")
    meta, body = build.parse_post(p)
    assert meta["external_url"] == "https://example.com/"
    assert body == ""


def test_parse_post_skips_blank_lines_after_header(tmp_path):
    p = tmp_path / "post.md"
    p.write_text("title: Test\ndate: 2025-01-01\n\n\n\nActual body.\n")
    meta, body = build.parse_post(p)
    assert body == "Actual body."


def test_parse_post_external_url(tmp_path):
    p = tmp_path / "post.md"
    p.write_text("title: External\ndate: 2025-06-01\nexternal_url: https://example.com/\n\n")
    meta, body = build.parse_post(p)
    assert meta["external_url"] == "https://example.com/"


def test_parse_post_draft(tmp_path):
    p = tmp_path / "post.md"
    p.write_text("title: Draft\ndate: 2025-01-01\nstatus: draft\n\nWIP.\n")
    meta, body = build.parse_post(p)
    assert meta["status"] == "draft"


# ── math protection ─────────────────────────────────────────────────


def test_protect_math_inline():
    body = "Text with $x^2$ and more."
    protected, placeholders = build._protect_math(body)
    assert "$" not in protected
    assert len(placeholders) == 1
    restored = build._restore_math(protected, placeholders)
    assert restored == body


def test_protect_math_display():
    body = "Before $$\\sum_{i=1}^n x_i$$ after."
    protected, placeholders = build._protect_math(body)
    assert "$$" not in protected
    assert len(placeholders) == 1
    restored = build._restore_math(protected, placeholders)
    assert restored == body


def test_protect_math_begin_end():
    body = "Before \\begin{align} x &= 1 \\end{align} after."
    protected, placeholders = build._protect_math(body)
    assert "\\begin" not in protected
    assert len(placeholders) == 1
    restored = build._restore_math(protected, placeholders)
    assert restored == body


def test_protect_math_multiple():
    body = "Inline $a$ and display $$b$$ and $c$."
    protected, placeholders = build._protect_math(body)
    assert len(placeholders) == 3
    restored = build._restore_math(protected, placeholders)
    assert restored == body


def test_protect_math_preserves_underscores():
    """Math underscores should not become <em> tags."""
    body = "The formula $x_{i+1}$ is important."
    protected, placeholders = build._protect_math(body)
    assert "_" not in protected  # underscore is inside placeholder
    restored = build._restore_math(protected, placeholders)
    assert "$x_{i+1}$" in restored


# ── macros ──────────────────────────────────────────────────────────


def test_extract_macros_newcommand():
    body = "<macros>\\newcommand{\\R}{\\mathbb{R}}</macros>\n\nBody."
    cleaned, macros = build._extract_macros(body)
    assert "macros" not in cleaned.lower()
    assert macros["R"] == "\\mathbb{R}"


def test_extract_macros_with_args():
    body = "<macros>\\newcommand{\\norm}[1]{\\left\\| #1 \\right\\|}</macros>\n\nBody."
    cleaned, macros = build._extract_macros(body)
    assert macros["norm"] == ["\\left\\| #1 \\right\\|", 1]


def test_extract_macros_none():
    body = "No macros here."
    cleaned, macros = build._extract_macros(body)
    assert cleaned == body
    assert macros == {}


# ── sidenotes and footnotes ─────────────────────────────────────────


def test_convert_sidenotes():
    body = "Text<footnote>A side note.</footnote> more."
    result = build._convert_sidenotes(body)
    assert "sidenote-number" in result
    assert "margin-note" in result
    assert "A side note." in result
    assert "<footnote>" not in result


def test_convert_simple_footnotes():
    body = "Claim[ref]See paper X.[/ref] and another[ref]See paper Y.[/ref]."
    result = build._convert_simple_footnotes(body)
    assert "[^1]" in result
    assert "[^2]" in result
    assert "See paper X." in result
    assert "See paper Y." in result
    assert "[ref]" not in result


# ── URL construction (process_post) ─────────────────────────────────


def test_process_post_url_structure(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "CONTENT_DIR", tmp_path)
    p = tmp_path / "test.md"
    p.write_text("title: My Great Post\ndate: 2025-03-15\ntags: math\n\nHello world.\n")
    post = build.process_post(p)
    assert post["slug"] == "my-great-post"
    assert post["url"] == "my-great-post/"
    assert post["old_url"] == "post/2025/03/15/my-great-post/"


def test_process_post_date_parsing(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "CONTENT_DIR", tmp_path)
    p = tmp_path / "test.md"
    p.write_text("title: Test\ndate: 2025-12-25\n\nBody.\n")
    post = build.process_post(p)
    assert post["date"] == datetime(2025, 12, 25)
    assert post["date_str"] == "Dec 25, 2025"


def test_process_post_bad_date_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "CONTENT_DIR", tmp_path)
    p = tmp_path / "test.md"
    p.write_text("title: Bad\ndate: not-a-date\n\nBody.\n")
    assert build.process_post(p) is None


def test_process_post_tags(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "CONTENT_DIR", tmp_path)
    p = tmp_path / "test.md"
    p.write_text("title: Test\ndate: 2025-01-01\ntags: math, sampling, algorithms\n\nBody.\n")
    post = build.process_post(p)
    assert post["tags"] == ["math", "sampling", "algorithms"]


def test_process_post_no_tags(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "CONTENT_DIR", tmp_path)
    p = tmp_path / "test.md"
    p.write_text("title: Test\ndate: 2025-01-01\n\nBody.\n")
    post = build.process_post(p)
    assert post["tags"] == []


def test_process_post_draft_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "CONTENT_DIR", tmp_path)
    p = tmp_path / "test.md"
    p.write_text("title: Test\ndate: 2025-01-01\nstatus: draft\n\nBody.\n")
    post = build.process_post(p)
    assert post["draft"] is True


def test_process_post_published_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "CONTENT_DIR", tmp_path)
    p = tmp_path / "test.md"
    p.write_text("title: Test\ndate: 2025-01-01\n\nBody.\n")
    post = build.process_post(p)
    assert post["draft"] is False


def test_process_post_external_url(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "CONTENT_DIR", tmp_path)
    p = tmp_path / "test.md"
    p.write_text("title: Ext\ndate: 2025-01-01\nexternal_url: https://example.com/\n\n")
    post = build.process_post(p)
    assert post["external_url"] == "https://example.com/"


def test_process_post_rewrites_absolute_urls(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "CONTENT_DIR", tmp_path)
    p = tmp_path / "test.md"
    p.write_text(
        'title: Test\ndate: 2025-01-01\n\n'
        'See [this post](https://timvieira.github.io/blog/other-post/).\n'
    )
    post = build.process_post(p)
    assert "timvieira.github.io/blog/" not in post["content"]
    assert 'href="../other-post/"' in post["content"]


def test_render_markdown_inside_details_after_summary():
    html = build.render_markdown(
        '<details class="derivation">\n<summary>Proof</summary>\n\n'
        'A **bold** word and [a link](https://example.com/).\n\n</details>\n'
    )
    assert "<strong>bold</strong>" in html
    assert '<a href="https://example.com/">a link</a>' in html
    assert "**" not in html and "](" not in html


def test_render_markdown_theorem_block_keeps_proof_inside_details():
    html = build.render_markdown(
        '<div class="theorem" markdown="1">\n\n'
        '**Proposition:** For any $x_1$,\n\n$$\na_1 = b_1\n$$\n\n'
        '<details class="derivation" markdown="1">\n<summary>Proof</summary>\n\n'
        'Since *this*, [a link](https://example.com/) and $c_1$.\n\n'
        '$$\nd_1 = e_1\n$$\n\n</details>\n\n</div>\n\nAfter.\n'
    )
    details = html[html.index("<details"):html.index("</details>")]
    assert "<summary>Proof</summary>" in details
    assert "<em>this</em>" in details and '<a href="https://example.com/">a link</a>' in details
    assert "$c_1$" in details and "d_1 = e_1" in details           # math restored, inside
    assert html.index("</details>") < html.index("</div>") < html.index("After.")
    assert "<strong>Proposition:</strong>" in html and "$x_1$" in html
    assert "PLACEHOLDER" not in html and "\x00" not in html


def test_process_post_keeps_blog_urls_absolute_in_satellite_builds(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "CONTENT_DIR", tmp_path)
    monkeypatch.setattr(build, "SELF_URLS", [])     # as set by blog.py
    p = tmp_path / "test.md"
    p.write_text(
        'title: Test\ndate: 2025-01-01\n\n'
        'See [this post](https://timvieira.github.io/blog/other-post/).\n'
    )
    post = build.process_post(p)
    assert 'href="https://timvieira.github.io/blog/other-post/"' in post["content"]


# ── redirect generation ─────────────────────────────────────────────


def test_redirect_points_to_canonical(tmp_path, monkeypatch):
    """Old dated URLs should redirect to the canonical slug URL."""
    monkeypatch.setattr(build, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(build, "CONTENT_DIR", tmp_path)
    monkeypatch.setattr(build, "TEMPLATE_DIR", str(Path(__file__).parent.parent))

    p = tmp_path / "test.md"
    p.write_text("title: My Post\ndate: 2025-06-15\n\nHello.\n")

    post = build.process_post(p)

    # Simulate what build() does for redirects
    old_dir = tmp_path / post["old_url"]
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
    (old_dir / "index.html").write_text(redirect_html)

    html = (old_dir / "index.html").read_text()
    assert "/blog/my-post/" in html
    assert "post/2025/06/15/my-post" not in html or "url=/blog/my-post/" in html


# ── render_markdown ─────────────────────────────────────────────────


def test_render_markdown_basic():
    html = build.render_markdown("**bold** and *italic*")
    assert "<strong>bold</strong>" in html
    assert "<em>italic</em>" in html


def test_render_markdown_preserves_math():
    html = build.render_markdown("Text $x_{i*j}$ more")
    assert "$x_{i*j}$" in html


def test_render_markdown_code_highlight():
    md = "```python\ndef foo():\n    pass\n```"
    html = build.render_markdown(md)
    assert "highlight" in html


def test_render_markdown_footnote_ref():
    md = "Claim[ref]Citation here.[/ref] and text."
    html = build.render_markdown(md)
    assert "Citation here." in html
    assert "[ref]" not in html


# ── markdown inside HTML blocks ─────────────────────────────────────


def test_details_markdown1_renders():
    """Markdown inside <details markdown="1"> should render (real post pattern)."""
    md = (
        '<details class="derivation" markdown="1">\n'
        "<summary>Proof</summary>\n\n"
        "**bold** and *italic* and [link](http://example.com)\n\n"
        "</details>"
    )
    html = build.render_markdown(md)
    assert "<strong>bold</strong>" in html
    assert "<em>italic</em>" in html
    assert 'href="http://example.com"' in html


def test_details_markdown1_with_math():
    """Math inside <details markdown="1"> should survive rendering."""
    md = (
        '<details markdown="1">\n<summary>Derivation</summary>\n\n'
        "We start with $x^2$ and then\n"
        "$$\\sum_{i=1}^n x_i$$\n\n"
        "</details>"
    )
    html = build.render_markdown(md)
    assert "$x^2$" in html
    assert "$$\\sum_{i=1}^n x_i$$" in html


def test_details_markdown1_math_underscores():
    """Math underscores inside <details> must not become <em> (issue #5)."""
    md = (
        '<details markdown="1">\n<summary>Formal definition</summary>\n\n'
        "* $\\boldsymbol{w} \\in \\boldsymbol{K}^n$\n\n"
        "* $\\oplus: \\boldsymbol{K} \\times \\boldsymbol{K} \\mapsto \\boldsymbol{K}$.\n\n"
        "</details>"
    )
    html = build.render_markdown(md)
    assert "<em>" not in html
    assert "$\\boldsymbol{w} \\in \\boldsymbol{K}^n$" in html


def test_details_markdown1_with_image():
    """Images inside <details markdown="1"> should render as <img> tags."""
    md = (
        '<details markdown="1">\n<summary>Figure</summary>\n\n'
        "![alt text](/images/fig.png)\n\n"
        "</details>"
    )
    html = build.render_markdown(md)
    assert "<img" in html
    assert "/images/fig.png" in html


def test_details_markdown1_with_code():
    """Code blocks inside <details markdown="1"> should render."""
    md = (
        '<details markdown="1">\n<summary>Code</summary>\n\n'
        "```python\ndef foo():\n    return 42\n```\n\n"
        "</details>"
    )
    html = build.render_markdown(md)
    assert "foo" in html
    assert "return" in html


def test_div_with_markdown():
    """Markdown inside <div> should also render."""
    md = "<div>\n\n**bold** text\n\n</div>"
    html = build.render_markdown(md)
    assert "<strong>bold</strong>" in html


def test_multiline_inline_math_protected():
    """Inline math spanning lines should be protected (issue #5 fix)."""
    md = "Text $a_i\n+ b_j$ end."
    html = build.render_markdown(md)
    assert "$a_i\n+ b_j$" in html
    assert "<em>" not in html


# ── citation block ──────────────────────────────────────────────────


def test_bibtex_default_key_skips_stopwords():
    entry = build._bibtex_entry("On the Distribution of Things", 2021, "https://x/")
    assert entry.startswith("@misc{vieira2021distribution,")
    assert "url    = {https://x/}" in entry


def test_bibtex_key_override_and_escaping():
    entry = build._bibtex_entry("Tips & Tricks: 50% Off", 2014, "https://x/", key="vieira2014gumbel")
    assert entry.startswith("@misc{vieira2014gumbel,")
    assert r"title  = {Tips \& Tricks: 50\% Off}" in entry


# ── verified pills ──────────────────────────────────────────────────

_TEST_FILE = '''"""Module docstring."""

class MDP:
    def v(self):
        return 1


@decorated
def test_a():
    "Checks a."
    assert True


def test_b():
    pass
'''


def _pill_post(tmp_path, monkeypatch, pills):
    monkeypatch.setattr(build, "CONTENT_DIR", tmp_path)
    build._snippet_cache.clear()
    (tmp_path / "downloads").mkdir()
    (tmp_path / "downloads" / "test_x.py").write_text(_TEST_FILE)
    p = tmp_path / "post.md"
    p.write_text("title: T\ndate: 2025-01-01\n\nClaim." + pills + "\n")
    return build.process_post(p)


def test_verified_pill_embeds_named_test(tmp_path, monkeypatch):
    post = _pill_post(tmp_path, monkeypatch,
                      '<a href="downloads/test_x.py#test_a" title="test_a" class="verified">✓</a>')
    assert 'data-snippets="downloads/test_x.py::test_a"' in post["content"]
    s = json.loads(post["verified_snippets"])["downloads/test_x.py::test_a"]
    assert (s["name"], s["start"], s["end"]) == ("test_a", 8, 11)       # includes the decorator
    assert "Checks a." in s["html"] and "test_b" not in s["html"]


def test_verified_pill_with_several_tests_methods_and_the_module(tmp_path, monkeypatch):
    post = _pill_post(tmp_path, monkeypatch,
                      '<a href="downloads/test_x.py#test_a" title="test_a, MDP.v" class="verified">✓</a>'
                      '<a href="downloads/test_x.py" class="verified">✓</a>')
    assert 'data-snippets="downloads/test_x.py::test_a downloads/test_x.py::MDP.v"' in post["content"]
    snippets = json.loads(post["verified_snippets"])
    assert snippets["downloads/test_x.py::MDP.v"]["html"].startswith('<span class="k">def</span>')
    assert "Module docstring." in snippets["downloads/test_x.py::__file__"]["html"]


def test_verified_pill_naming_a_missing_test_fails_the_build(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="test_missing"):
        _pill_post(tmp_path, monkeypatch,
                   '<a href="downloads/test_x.py#test_missing" title="test_missing" class="verified">✓</a>')


def test_verified_pill_to_a_file_elsewhere_stays_a_plain_link(tmp_path, monkeypatch):
    post = _pill_post(tmp_path, monkeypatch,
                      '<a href="https://github.com/a/b/blob/main/t.py#test_a" title="test_a" class="verified">✓</a>')
    assert "data-snippets" not in post["content"] and post["verified_snippets"] == ""



def test_verified_pill_relative_path_outside_content_becomes_a_github_link(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(build, "_repo_blob_url", lambda: "https://github.com/o/r/blob/main")
    (tmp_path / "content").mkdir(); (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_y.py").write_text("def test_a():\n    pass\n")
    monkeypatch.setattr(build, "CONTENT_DIR", tmp_path / "content")
    build._snippet_cache.clear()
    p = tmp_path / "content" / "post.md"
    p.write_text('title: T\ndate: 2025-01-01\n\n<a href="tests/test_y.py#test_a" title="test_a" class="verified">✓</a>\n')
    post = build.process_post(p)
    assert 'href="https://github.com/o/r/blob/main/tests/test_y.py#test_a"' in post["content"]
    assert "data-snippets" in post["content"]


def test_verified_pill_to_a_missing_local_file_fails_the_build(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="does not exist"):
        _pill_post(tmp_path, monkeypatch,
                   '<a href="test_nowhere.py#test_a" title="test_a" class="verified">✓</a>')


def test_verified_pill_to_a_non_python_file_is_published_but_has_no_popover(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(build, "_repo_blob_url", lambda: "https://github.com/o/r/blob/main")
    (tmp_path / "content").mkdir(); (tmp_path / "bench").mkdir()
    (tmp_path / "bench" / "x.R").write_text("f <- function() 1\n")
    monkeypatch.setattr(build, "CONTENT_DIR", tmp_path / "content")
    p = tmp_path / "content" / "post.md"
    p.write_text('title: T\ndate: 2025-01-01\n\n<a href="bench/x.R" title="f" class="verified">✓</a>\n')
    post = build.process_post(p)
    assert 'href="https://github.com/o/r/blob/main/bench/x.R"' in post["content"]
    assert "data-snippets" not in post["content"]


# ── links to Python files ───────────────────────────────────────────

def test_link_to_a_python_file_opens_the_whole_file(tmp_path, monkeypatch):
    post = _pill_post(tmp_path, monkeypatch, ' See [the tests](downloads/test_x.py).')
    assert 'class="code-file" data-snippets="downloads/test_x.py::__whole__"' in post["content"]
    s = json.loads(post["verified_snippets"])["downloads/test_x.py::__whole__"]
    assert (s["name"], s["start"], s["end"], s["whole"]) == ("test_x.py", 1, 15, True)
    assert "Module docstring." in s["html"] and "test_b" in s["html"]


def test_link_to_a_python_function_opens_that_function(tmp_path, monkeypatch):
    post = _pill_post(tmp_path, monkeypatch, ' See [test_a](downloads/test_x.py#test_a).')
    assert 'data-snippets="downloads/test_x.py::test_a"' in post["content"]


def test_links_elsewhere_or_to_missing_files_stay_plain(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    post = _pill_post(tmp_path, monkeypatch,
                      ' [a](https://github.com/a/b/blob/main/t.py) [b](missing.py) [c](notes.txt)')
    assert "code-file" not in post["content"] and post["verified_snippets"] == ""


# ── symbol definitions ─────────────────────────────────────────────

def test_extract_symbols():
    body = "Intro.\n<symbols>\n\\mathbf{b} :: The restart mass.\nq_\\pi :: The action value, $q_\\pi(s,a)$.\n</symbols>\nBody."
    cleaned, symbols = build._extract_symbols(body)
    assert "symbols>" not in cleaned
    assert symbols == [("\\mathbf{b}", "The restart mass."), ("q_\\pi", "The action value, $q_\\pi(s,a)$.")]


def test_wrap_symbols_longest_first_and_superscripts_stay_stacked():
    symbols = [("\\boldsymbol{\\lambda}", ""), ("q_{\\boldsymbol{\\lambda}}", ""), ("\\boldsymbol{\\delta}_\\pi", "")]
    out = build._wrap_symbols("q_{\\boldsymbol{\\lambda}}(s,a) + \\boldsymbol{\\lambda} + \\boldsymbol{\\delta}_\\pi^\\top", symbols)
    assert out == ("\\class{sym-1}{q_{\\boldsymbol{\\lambda}}}(s,a) + \\class{sym-0}{\\boldsymbol{\\lambda}}"
                   " + \\class{sym-2}{\\boldsymbol{\\delta}_\\pi^\\top}")


def test_wrap_symbols_single_letters_skip_commands_names_and_text():
    symbols = [("r", ""), ("\\mathbf{r}_\\pi", ""), ("\\pi", "")]
    out = build._wrap_symbols("\\left( r(s,a) \\right) + \\mathbf{r}_\\pi + r_\\pi \\text{for r}", symbols)
    assert out == ("\\left( \\class{sym-0}{r}(s,a) \\right) + \\class{sym-1}{\\mathbf{r}_\\pi}"
                   " + r_\\pi \\text{for r}")


def test_wrap_symbols_scripts_of_operators_and_spellings():
    symbols = [("\\mu", ""), ("\\pi^*", ""), ("J_\\pi", "")]
    out = build._wrap_symbols("\\max_{\\mu \\ge 0} J_{\\pi} + \\pi_\\theta + \\pi^{*}", symbols)
    assert out == ("\\max_{\\class{sym-0}{\\mu} \\ge 0} \\class{sym-2}{J_{\\pi}} + \\pi_\\theta"
                   " + \\class{sym-1}{\\pi^{*}}")


def test_render_markdown_tags_symbols_only_in_math():
    html = build.render_markdown("The vector $\\mathbf{b}$ and the word mathbf{b}.", [("\\mathbf{b}", "")])
    assert "$\\class{sym-0}{\\mathbf{b}}$" in html
    assert "the word mathbf{b}" in html


def test_no_symbols_leaves_math_alone():
    assert build._wrap_symbols("\\mathbf{b}", []) == "\\mathbf{b}"
