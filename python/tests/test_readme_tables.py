"""The README tables that come from outside the file stay in sync.

`python/readme_tables.py` owns three regions: the crate README's Layer 2
leaderboard and Layer 6 artifact inventory (read from the tour notebook's
RECORDED run, which `make notebook` refreshes) and the binding's menu table in
`python/README.md` (read from `gras.menus()` in the imported package).

They are checked here rather than in a workflow step of their own for one
concrete reason: a script run by path gets its own directory prepended to
`sys.path`, so a checker sitting next to `python/gras/` imports the checkout's
unbuilt package instead of the wheel CI just built. A test loaded by path puts
nothing on `sys.path`.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _tables():
    """`python/readme_tables.py`, loaded by path so no directory joins `sys.path`."""
    path = REPO_ROOT / "python" / "readme_tables.py"
    spec = importlib.util.spec_from_file_location("readme_tables", path)
    assert spec and spec.loader, f"cannot load {path}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_measured_tables_match_the_notebook() -> None:
    """Layer 2 and Layer 6 are what the tour notebook's recorded run printed."""
    tables = _tables()
    (path, current, wanted) = tables.plan(include_menus=False)[0]
    assert current == wanted, (
        f"{path.relative_to(REPO_ROOT)} is stale against the tour notebook's recorded run "
        "— run `make notebook` (or `python python/readme_tables.py`) and commit the result"
    )


def check_menu_table_matches_the_installed_package() -> None:
    """The PyPI description lists only names this engine accepts."""
    tables = _tables()
    planned = tables.plan()
    path, current, wanted = planned[1]
    assert path.name == "README.md" and path.parent.name == "python", path
    assert current == wanted, (
        f"{path.relative_to(REPO_ROOT)} is stale against `gras.menus()` in the installed "
        "package — run `python python/readme_tables.py` and commit the result"
    )


def test_readme_tables() -> None:
    check_measured_tables_match_the_notebook()
    check_menu_table_matches_the_installed_package()
    print("README tables ok: notebook run in sync, menu table in sync")


def main() -> None:
    test_readme_tables()


if __name__ == "__main__":
    main()
