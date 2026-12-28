# Blog Build System

Static blog builder: `python3 build.py` (or `make html`). Serves locally with `make serve`.

## Rules

- **Pushing to master publishes the live site.** GitHub Actions (`.github/workflows/publish.yml`) builds and deploys to https://timvieira.github.io/blog/ on every push to master, including merged PRs. Only `git push` when requested.
- **The look is the homepage's.** `template.html` is the frame of every page: articles, the archive, drafts, and satellites (on their next build). The bar, styles and critters load from `/critters/` on the live site (`frame.css`, `article.css`, `archive.css`, `critters.js`), which live in the homepage repo, `timvieira/timvieira.github.com`, with their own notes in its `CLAUDE.md`. An article's look is `article.css` there; `/blog/css/blog.css` here is in a lower cascade layer and only shows through where `article.css` says nothing (notebooks, sidenotes, proofs, popovers). Previews use the homepage repo if it is checked out next to this one, else the live files.
- **Critters go by title.** A heading's `canvas[data-post]` gets the act of the post with that title from `critters.js`. A new post has a stand-in until it is in the homepage repo's `blog_posts.yaml`.
- **Link previews.** Shared links show the post's critter beside its title (`link_preview` in `build.py`; the pictures are drawn in the homepage repo). A post can have its own instead: `image: https://...` in its header. The description is the post's first sentences without math.
- **Posts with a site of their own** (`external_url`) are shown at `/blog/<slug>/` in this look, framed from their live page (`frame_satellite` in `build.py`), until their own site is rebuilt with the current template; then the address redirects to it.
- **`blog.py` is shared.** It is symlinked as `~/.local/bin/blog` and used by satellite projects (e.g. steering-embeddings, table-theorem, conditional-poisson-sampling), whose live pages also load `/blog/css/blog.css`. Don't break its CLI or move that CSS.
- **Rebuild after each change.** Run `make html` after every modification to verify the output.
- **Tags must never move.** On state change (active, disabled, hover), only modify color, background-color, opacity, border-color. Never modify font-weight, font-size, padding, or margin.
- **Inline citations are hyperlinks.** Link a paper wherever the prose cites it, e.g. `([Manne, 1960](https://doi.org/...))` or `[Dadashi et al. (2019)](https://arxiv.org/abs/...)`: to its DOI, arXiv page, or an author's copy. Verify the link before adding it.
- **Suggest commit checkpoints** after meaningful changes to avoid losing good states.
