"""Refresh the README tables that come from outside the file.

Two families, one command:

* The crate README's Layer 2 leaderboard and Layer 6 artifact inventory are read
  from the RECORDED output of the tour notebook
  (`python/notebooks/python_bindings_tour.ipynb`). Nothing runs a race here:
  `make notebook` re-executes the cells, and this picks the numbers back out.
* The binding's menu table in `python/README.md` — which is also the PyPI
  description — is read from `gras.menus()` in the imported package, so the page
  cannot advertise a menu entry or a string the shipped extension rejects.

    python python/readme_tables.py           # rewrite the marked regions
    python python/readme_tables.py --check   # exit 1 if any are stale (tests)

The notebook's tables are box-drawn for humans, so the parsing below reads the
final field's rows and the run's own summary lines by name. If the notebook stops
printing one of them this fails loudly rather than writing a wrong number.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
PY_README = ROOT / "python" / "README.md"
NOTEBOOK = ROOT / "python" / "notebooks" / "python_bindings_tour.ipynb"

OPEN = "<!-- gen:{name} -->"
CLOSE = "<!-- /gen:{name} -->"

# Which of the tour's runs the crate README quotes: the supervised ten-net one.
# The other cells record their own runs (CartPole, in-memory arrays), so the
# selector cannot be "the cell with a final field" — three of them have one.
RUN_SECTION = "Supervised race"

# The binding's README copies no numbers, but it lists names the engine validates.
MENUS = "py-menus"
LEADERS = "leaders"
ARTIFACTS = "artifacts"


# ---------------------------------------------------------------- the notebook


def stream_text(index: int, cell: dict) -> str:
    """Everything a code cell printed, stdout and stderr, in stored order."""
    parts = []
    for output in cell.get("outputs", []):
        if output.get("output_type") == "stream":
            parts.append("".join(output.get("text", [])))
    return "".join(parts)


def run_cell() -> str:
    """The recorded run the README quotes, found by its section heading.

    The cell must also show a final field and a stop line: a heading that lost its
    output is a stale notebook, and that is worth failing on rather than quoting.
    """
    notebook = json.loads(NOTEBOOK.read_text())
    code = [
        ("".join(cell["source"]), stream_text(index, cell))
        for index, cell in enumerate(notebook["cells"])
        if cell.get("cell_type") == "code"
    ]
    candidates = [text for source, text in code if RUN_SECTION in source]
    if len(candidates) != 1:
        raise SystemExit(
            f"expected exactly one `{RUN_SECTION}` cell in the notebook, found {len(candidates)}"
            " — run `make notebook` and check its output"
        )
    text = candidates[0]
    for needed in ("Final field", "stop:", "run seed"):
        if needed not in text:
            raise SystemExit(
                f"the notebook's `{RUN_SECTION}` cell has no recorded {needed!r}"
                " — run `make notebook`"
            )
    return text


def one(pattern: str, text: str, what: str) -> str:
    """The single match of `pattern`, or a loud failure naming what was missing."""
    match = re.search(pattern, text)
    if not match:
        raise SystemExit(f"the notebook output has no {what} — run `make notebook`")
    return match.group(1)


def field_rows(text: str) -> list[dict[str, str]]:
    """The final field's data rows, keyed by the column they sit in.

    Rows are `│ <rank> ┆ <hash> ┆ … ┆ <fit> ┆ …`. The columns are drawn vertically
    for humans, so the header wraps over several lines and the column COUNT shifts
    with the run (an RL run prints no `loss`); the `fit` column is therefore found
    by NAME in the header block, never by a fixed index.
    """
    # The `#` cell carries the card's MARKS inline (`1 ★` = rank 1 inside the champion
    # slice, `·` = not saved), so the row pattern strips them rather than losing the row: the top
    # net is exactly the row a reader wants first.
    lines = text.splitlines()
    candidates = [
        [cell.strip() for cell in line.split("┆")]
        for line in lines
        if re.match(r"^│\s*(\d+|na)\s*[★·]?\s*┆", line)
    ]
    if not candidates:
        raise SystemExit("the notebook's final field printed no rows — run `make notebook`")
    width = max(len(cells) for cells in candidates)
    # The header: the nearest `│ # ┆ hash ┆ …` line above the first data row. Its cells line up
    # 1:1 with the data rows', so the `fit` column's index is read off it by name.
    def is_data_row(line: str) -> bool:
        return len(line.split("┆")) == width and line.split("┆")[0].strip()[
            len("│") :
        ].strip(" ★·").isdigit()

    first_row = next(i for i, line in enumerate(lines) if is_data_row(line))
    fit_idx = None
    for i in range(first_row - 1, max(0, first_row - 40), -1):
        head = [cell.strip() for cell in lines[i].split("┆")]
        if len(head) == width and head[0][len("│") :].strip().startswith("#"):
            fit_idx = next((k for k, cell in enumerate(head) if cell.startswith("fit")), None)
            break
    if fit_idx is None:
        raise SystemExit(
            "the notebook's final field has no `fit` header cell — run `make notebook`"
            " and recheck this parser"
        )
    rows = []
    for cells in candidates:
        if len(cells) != width:
            continue
        rank = cells[0].lstrip("│ ").strip().strip("★·").strip()
        # The fit cell carries the card's inline marks too (`0.2500 ★ ↑`): the number is the
        # first token, the marks after it say saved / trend.
        fit_cell = cells[fit_idx].replace("★", " ").split()
        fit = fit_cell[0] if fit_cell else "na"
        if not re.fullmatch(r"[0-9a-f]{8}", cells[1]) or not re.fullmatch(r"\d+\.\d+|na", fit):
            raise SystemExit(
                "the notebook's final field does not look like `# / hash / … / fit`"
                " any more — run `make notebook` and recheck this parser"
            )
        rows.append({"rank": rank, "hash": cells[1], "fit": fit})
    return rows


def run_facts() -> dict[str, object]:
    """Everything the two crate-README tables need, read off the recorded run."""
    text = run_cell()
    rows = field_rows(text)
    ranked = sorted(
        (row for row in rows if row["rank"].isdigit()), key=lambda row: int(row["rank"])
    )
    measured = [row for row in rows if row["rank"] != "na"]
    recipe = re.search(r"│ fitness\s+┆ (\w+) \((maximize|minimize)\)", text)
    if not recipe:
        raise SystemExit("the notebook output has no fitness recipe — run `make notebook`")
    fitness, direction = recipe.group(1), recipe.group(2)

    history = sum(int(ran) for ran in re.findall(r"step \d+ │ ran (\d+) of", text))
    return {
        "seed": one(r"run seed (\d+)", text, "run seed"),
        "clocks": int(one(r"stop: \w+ after (\d+) clock", text, "stop line")),
        "nets": int(one(r"│ live nets\s+┆ (\d+)", text, "live-net count")),
        "fitness": fitness,
        "lower_is_better": direction == "minimize",
        "leaders": [(row["fit"], row["rank"]) for row in ranked[:4]],
        "history_rows": history,
        "net_files": int(one(r"frontier snapshots\s+┆ (\d+)", text, "frontier snapshot count")),
        "field_rows": len(rows),
        "measured": len(measured),
        "unmeasured": len(rows) - len(measured),
        "top_fit": ranked[0]["fit"] if ranked else "na",
        "champions": int(one(r"│ ranked\s+┆ (\d+)", text, "champion count")),
    }


def leaders(facts: dict[str, object]) -> str:
    """Layer 2: the top four window centres, as the recorded ranking reads them."""
    better, holder = (
        ("lower", "smallest") if facts["lower_is_better"] else ("higher", "largest")
    )
    caption = (
        f"_Measured in the tour notebook "
        f"(`python/notebooks/python_bindings_tour.ipynb`): seed {facts['seed']}, "
        f"{facts['nets']} nets over {facts['clocks']} clocks. Fitness is "
        f"`{facts['fitness']}` and {better} is better, so rank 1 holds the "
        f"{holder} centre._"
    )
    lines = [
        textwrap.fill(caption, width=88),
        "",
        "| net | window centre | rank |",
        "|---|---:|---:|",
    ]
    for letter, (fit, rank) in zip("ABCD", facts["leaders"]):
        lines.append(f"| {letter} | {fit} | {rank} |")
    return "\n".join(lines)


def artifacts(facts: dict[str, object]) -> str:
    """Layer 6: what the same recorded run directory holds."""
    caption = (
        f"_From the same run as the table above: {facts['history_rows']} rows over "
        f"{facts['clocks']} clocks._"
    )
    lines = [
        textwrap.fill(caption, width=88),
        "",
        "| artifact | what it holds | this run |",
        "|---|---|---:|",
        f"| `engine.json` | seed, config, trainer recipe | seed {facts['seed']}, "
        f"{facts['clocks']} clocks |",
        f"| `history.csv` | one row per live net per clock | {facts['history_rows']} rows |",
        f"| `nets/<hash>.json` | the blueprints | {facts['net_files']} files |",
        f"| `final-field.csv` | the stopping table | {facts['field_rows']} rows — "
        f"{facts['measured']} ranked, {facts['unmeasured']} unmeasured; "
        f"top `F = {facts['top_fit']}` |",
        f"| `champions.json` | the ranking the next run can inherit | {facts['champions']} |",
    ]
    return "\n".join(lines)


# ------------------------------------------------------------- the menu table


def _menu_row(kwarg: str, values: list[str]) -> str:
    """One menu entry as a table row, values in the order the binding lists them."""
    return f"| `{kwarg}` | " + ", ".join(f"`{value}`" for value in values) + " |"


def menus() -> str:
    """The binding's menus, so its README cannot outrun the installed package."""
    import gras

    table = gras.menus()
    knobs = {name: values for name, values in table.items() if hasattr(gras.RaceConfig, name)}
    recipe = {name: values for name, values in table.items() if name not in knobs}
    lines = [
        "**`RaceConfig(...)` knobs**",
        "",
        "| kwarg | accepted strings |",
        "|---|---|",
        *(_menu_row(name, values) for name, values in knobs.items()),
        "",
        "**Trainer and RL menus** — read from the same dict, keyed as `menus()` keys "
        "them:",
        "",
        "| menu entry | accepted strings |",
        "|---|---|",
        *(_menu_row(name, values) for name, values in recipe.items()),
    ]
    return "\n".join(lines)


# ------------------------------------------------------------------- splicing


def splice(text: str, name: str, body: str, where: Path) -> str:
    """Replace what sits between one pair of markers, markers included."""
    opening, closing = OPEN.format(name=name), CLOSE.format(name=name)
    start, end = text.find(opening), text.find(closing)
    if start < 0 or end < start:
        raise SystemExit(f"{where.relative_to(ROOT)} is missing a {opening} … {closing} pair")
    return f"{text[: start + len(opening)]}\n{body}\n{text[end:]}"


def plan(include_menus: bool = True) -> list[tuple[Path, str, str]]:
    """The (file, current, wanted) triple for every region this tool owns."""
    current = README.read_text()
    facts = run_facts()
    wanted = splice(splice(current, LEADERS, leaders(facts), README), ARTIFACTS, artifacts(facts), README)
    planned = [(README, current, wanted)]
    if include_menus:
        py_current = PY_README.read_text()
        py_wanted = splice(py_current, MENUS, menus(), PY_README)
        planned.append((PY_README, py_current, py_wanted))
    return planned


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="do not write; exit 1 if a generated region is stale",
    )
    args = parser.parse_args()

    planned = plan()
    stale = [(path, wanted) for path, current, wanted in planned if current != wanted]

    if args.check:
        if stale:
            print(
                "stale generated regions in "
                + ", ".join(str(path.relative_to(ROOT)) for path, _ in stale)
                + " — run `make notebook` (or `python python/readme_tables.py`)",
                file=sys.stderr,
            )
            return 1
        print("README tables match the notebook and the installed package")
        return 0

    if not stale:
        print("README tables already current")
        return 0
    for path, wanted in stale:
        path.write_text(wanted)
    print("rewrote " + " and ".join(str(path.relative_to(ROOT)) for path, _ in stale))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
