"""E17-T01 AC1: `mkdocs build --strict` passes and the internal links of the built site resolve."""

from __future__ import annotations

import re
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlparse

import pytest

ROOT = Path(__file__).resolve().parents[2]


class _Collector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for key, value in attrs:
            if key == "href" and value:
                self.hrefs.append(value)
            if key in ("id", "name") and value:
                self.ids.add(value)


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The site built with `mkdocs build --strict` into a temporary directory."""
    out = tmp_path_factory.mktemp("site")
    done = subprocess.run(
        ["uv", "run", "mkdocs", "build", "--strict", "--site-dir", str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:] + done.stdout[-1000:]
    return out


def _parse(path: Path) -> _Collector:
    parser = _Collector()
    parser.feed(path.read_text(encoding="utf-8"))
    return parser


def test_e17_t01_internal_links_and_anchors_resolve(site: Path) -> None:
    """Every relative link of every page points at an existing page, and its `#anchor` exists there."""
    pages = {
        p: _parse(p) for p in site.rglob("*.html") if p.name != "404.html"
    }  # 404 uses root-absolute links
    assert len(pages) > 80
    broken: list[str] = []
    for page, parsed in pages.items():
        for href in parsed.hrefs:
            url = urlparse(href)
            if url.scheme or url.netloc or href.startswith(("mailto:", "javascript:")):
                continue
            target = page if not url.path else (page.parent / unquote(url.path)).resolve()
            if target.is_dir():
                target = target / "index.html"
            if not target.is_file():
                if target.suffix in {".html", ""}:
                    broken.append(f"{page.relative_to(site)} -> {href}")
                continue  # assets that the theme copies lazily are not checked
            if url.fragment and target.suffix == ".html":
                known = pages.get(target) or _parse(target)
                if unquote(url.fragment) not in known.ids:
                    broken.append(f"{page.relative_to(site)} -> {href} (no anchor)")
    assert not broken, broken[:20]


def test_e17_t01_nav_contains_the_new_sections(site: Path) -> None:
    """The site has the generated pages, the extending pages and the new math pages."""
    for rel in (
        "generated/cli/index.html",
        "generated/families/index.html",
        "guide/extending/case_study/index.html",
        "guide/core/durations_topology/index.html",
        "math/clocks/index.html",
        "math/online/index.html",
        "tutorials/index.html",
    ):
        assert (site / rel).is_file(), rel


def test_e17_t01_every_math_page_has_a_symbol_table() -> None:
    """Each page of `docs/math/` ends its argument with a symbol <-> code-name table."""
    missing = [
        p.name
        for p in sorted((ROOT / "docs" / "math").glob("*.md"))
        if not re.search(r"^## Symbols and code names\s*$", p.read_text(encoding="utf-8"), re.MULTILINE)
    ]
    assert not missing, missing
