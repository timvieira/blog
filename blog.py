#!/usr/bin/env python3
"""Build and dev server for satellite blog posts.

Usage:
    blog dev       # build + watch + serve
    blog build     # build only
    blog deploy    # build + commit output/ + push

Reads config from [tool.blog] in pyproject.toml, or from blog.toml.
All fields are optional with sensible defaults:

    [tool.blog]
    content = "content"     # source directory
    output = "output"       # build output directory
    static = []             # extra dirs to copy from content/ (e.g. ["images"])
    build = true            # false for hand-crafted HTML (no build.py step)
    port = 8000             # dev server port
"""

import subprocess
import sys
import threading
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

BLOG_DIR = Path(__file__).resolve().parent
BLOG_CONTENT_DIR = BLOG_DIR / "content"
BLOG_CSS_URL = "/blog/css/blog.css"
HOMEPAGE_DIR = BLOG_DIR.parent / "timvieira.github.com"   # if checked out next to the blog, previews use its critters/

SATELLITE_TEMPLATE_VARS = {"css_url": BLOG_CSS_URL, "verified_js_url": "/blog/js/verified.js",
                           "symbols_js_url": "/blog/js/symbols.js",
                           "blog_url": "https://timvieira.github.io/blog/"}

DEFAULTS = {
    "content": "content",
    "output": "docs",
    "static": [],
    "build": True,
    "port": 8000,
}


def load_config():
    """Load config from pyproject.toml [tool.blog] or blog.toml."""
    config = dict(DEFAULTS)

    pyproject = Path("pyproject.toml")
    blog_toml = Path("blog.toml")

    if pyproject.exists():
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib
        with open(pyproject, "rb") as f:
            data = tomllib.load(f)
        config.update(data.get("tool", {}).get("blog", {}))
    elif blog_toml.exists():
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib
        with open(blog_toml, "rb") as f:
            config.update(tomllib.load(f))

    return config


def do_build(config):
    """Run the blog build system for this satellite post."""
    for cmd in config.get("preprocess", []):
        subprocess.run(cmd, shell=True, check=True)

    sys.path.insert(0, str(BLOG_DIR))
    sys.dont_write_bytecode = True
    import build

    build.CONTENT_DIR = Path(config["content"])
    build.OUTPUT_DIR = Path(config["output"])
    build.TEMPLATE_DIR = BLOG_DIR
    build.STATIC_DIRS = list(config["static"])
    build.EXTRA_TEMPLATE_VARS = SATELLITE_TEMPLATE_VARS
    build.SATELLITE = config.get("satellite", True)
    build.SELF_URLS = []    # this site is not the blog, so links to the blog stay absolute
    build.build()


def serve(directory, port=8000):
    """Serve a directory over HTTP, proxying /blog/* to the blog's content, and /critters/* (the
    look: bar, styles, critters) to the homepage repo next to the blog's, or else the live site.

    Auto-increments port if the requested one is busy.
    Blocks forever (Ctrl-C to stop).
    """
    directory = str(Path(directory).resolve())

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=directory, **kw)

        def translate_path(self, path):
            if path.startswith("/blog/"):
                return str(BLOG_CONTENT_DIR / path[len("/blog/"):])
            if path.startswith("/critters/"):
                return str(HOMEPAGE_DIR / path.split("?")[0].lstrip("/"))
            return super().translate_path(path)

        def do_GET(self):
            if self.path.startswith("/critters/") and not Path(self.translate_path(self.path)).exists():
                self.send_response(302)
                self.send_header("Location", "https://timvieira.github.io" + self.path)
                self.end_headers()
                return
            super().do_GET()

        def log_message(self, fmt, *args):
            pass

    while True:
        try:
            httpd = HTTPServer(("", port), Handler)
            break
        except OSError:
            port += 1

    print(f"Serving at http://localhost:{port}/")
    httpd.serve_forever()


def watch(watch_paths, build_fn, extensions=None):
    """Watch paths for changes and call build_fn with debouncing.

    Returns the watchdog Observer (already started).
    """
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler

    if extensions is None:
        extensions = {'.md', '.ipynb', '.html', '.css', '.js'}

    lock = threading.Lock()
    timer = [None]

    class Rebuild(FileSystemEventHandler):
        def on_any_event(self, event):
            if event.event_type not in {'modified', 'created', 'deleted', 'moved'}:
                return
            if event.is_directory:
                return
            path = Path(event.dest_path if event.event_type == 'moved' else event.src_path)
            if path.suffix not in extensions:
                return
            if '.ipynb_checkpoints' in str(path):
                return
            with lock:
                if timer[0] is not None:
                    timer[0].cancel()
                timer[0] = threading.Timer(0.5, self._rebuild, args=[path.name])
                timer[0].start()

        def _rebuild(self, name):
            print(f"\n--- Rebuilding ({name} changed) ---")
            try:
                build_fn()
            except Exception as e:
                print(f"\n*** Build error: {e} ***\n")

    handler = Rebuild()
    observer = Observer()
    for p in watch_paths:
        p = Path(p)
        if p.is_dir():
            observer.schedule(handler, str(p), recursive=True)
        elif p.exists():
            observer.schedule(handler, str(p.parent), recursive=False)
    observer.start()
    return observer


# --- CLI commands ---

def cmd_build(config):
    """Build the site (deletes output dir first)."""
    if config["build"]:
        do_build(config)
    else:
        print("No build step configured.")


def cmd_dev(config):
    """Build + watch + serve (auto-rebuilds on file changes)."""
    if config["build"]:
        do_build(config)
        watch_paths = [config["content"], BLOG_DIR / "template.html"]
        watch(watch_paths, lambda: do_build(config))
    serve(config["output"], port=config["port"])


def cmd_deploy(config):
    """Build, commit output dir, and git push."""
    if not config["build"]:
        subprocess.run(["git", "push"], check=True)
        print("Pushed.")
        return

    do_build(config)

    output = config["output"]
    subprocess.run(["git", "add", f"{output}/"], check=True)

    result = subprocess.run(["git", "diff", "--cached", "--quiet"])
    if result.returncode == 0:
        print("No changes to deploy.")
        return

    subprocess.run(
        ["git", "commit", "-m", "Rebuild output for GitHub Pages"],
        check=True,
    )
    subprocess.run(["git", "push"], check=True)
    print("Deployed.")


def main():
    commands = {"build": cmd_build, "dev": cmd_dev, "deploy": cmd_deploy}

    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help") or sys.argv[1] not in commands:
        prog = Path(sys.argv[0]).name
        print(f"usage: {prog} <command>\n")
        print("commands:")
        w = max(len(c) for c in commands)
        for name, fn in commands.items():
            desc = fn.__doc__ or ""
            print(f"  {name:<{w}}  {desc}")
        print(f"\nnotes:")
        print(f"  build/dev delete and recreate the output dir on every run")
        print(f"  dev watches .md, .ipynb, .html, .css, .js for changes")
        print(f"  dev auto-increments port if the default is busy")
        print(f"  deploy will 'git push' even when build=false")
        print(f"\nconfiguration (via [tool.blog] in pyproject.toml or blog.toml):")
        for key, val in DEFAULTS.items():
            print(f"  {key:<10} {val!r}")
        sys.exit(0 if len(sys.argv) >= 2 and sys.argv[1] in ("-h", "--help") else 1)

    config = load_config()
    commands[sys.argv[1]](config)


if __name__ == "__main__":
    main()
