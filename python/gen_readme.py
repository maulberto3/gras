"""Fill the README's measured tables from one real, fixed-seed run.

The README's Layer 2 leaderboard and Layer 6 artifact inventory used to be
hand-written numbers, which is a strange thing for a crate whose claim is
reproducibility: a reader cannot tell a measurement from an illustration. Both
now come from the same tiny race — `data/blobs`, seed 42, the default population
of ten over ten clocks — written between `<!-- gen:NAME -->` markers.

Determinism is what makes this safe to generate: same seed + same config ⇒ the
same run (AGENTS.md rule 7), so the generated text is stable, and a behaviour
change shows up as a README diff in review instead of drifting silently.

    python python/gen_readme.py           # rewrite the marked regions
    python python/gen_readme.py --check   # exit 1 if they are stale (CI)

`--check` is the point of the whole file: it is what stops a hand-edited table
from claiming to be measured. The run is the cheapest one that still produces
every artifact, so it fits inside CI's 60-second step budget.

Layers 1 and 5 stay illustrative on purpose — their numbers teach arithmetic
(what a median does, how a ticket odds works), and real fitness floats make that
harder to see, not easier.

The binding's own README (`python/README.md`, which is also the PyPI description)
gets its name table the same way, from `gras.menus()` in the imported package: it
cannot then advertise a kwarg or a string the shipped extension rejects. Two
files, one run, one `--check`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

from gras import RaceConfig, RaceEngine

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
PY_README = ROOT / "python" / "README.md"
DATA_DIR = ROOT / "data" / "blobs"

# One run feeds every block. Fixed on purpose: change these and the README
# numbers change with them, which is exactly the diff a reviewer should see.
SEED = 42
POP_SIZE = 10
STEPS = 10

OPEN = "<!-- gen:{name} -->"
CLOSE = "<!-- /gen:{name} -->"


def run_race() -> Path:
    """Run the fixed race in a fresh dir and return where its artifacts landed."""
    if not DATA_DIR.is_dir():
        raise SystemExit(
            f"{DATA_DIR.relative_to(ROOT)} is missing: `data/` is gitignored, so run the "
            "workflow's `Generate the test dataset` step (ci.yml) first"
        )
    run_dir = Path(tempfile.mkdtemp(prefix="gras-readme-"))
    cfg = RaceConfig(pop_size=POP_SIZE, champion_count=1, max_steps=STEPS, log_level="none")
    engine = RaceEngine(DATA_DIR, cfg, seed=SEED, run_dir=run_dir)
    stopped = engine.run()
    if stopped != "MaxSteps":
        raise SystemExit(f"expected a step-budget stop, got {stopped!r}")
    return run_dir


def read_csv(path: Path) -> list[dict[str, str]]:
    """Rows as dicts, keyed by the file's own header — no column positions here."""
    with path.open() as handle:
        return list(csv.DictReader(handle))


def meta(run_dir: Path) -> dict:
    """`engine.json`: the run's own record of what it measured and which way it ranks."""
    return json.loads((run_dir / "engine.json").read_text())


def ranked(field: list[dict[str, str]]) -> list[dict[str, str]]:
    """The rows the ranking actually placed, best first.

    A net that never got a reading prints `na` in every scored column — it is in
    the field but not in the order, so it can neither headline the table nor
    hold a rank.
    """
    placed = [row for row in field if row["#"].isdigit()]
    return sorted(placed, key=lambda row: int(row["#"]))


def leaders(run_dir: Path) -> str:
    """Layer 2: the top four nets' window centres, as the ranking reads them."""
    rows = ranked(read_csv(run_dir / "final-field.csv"))[:4]
    # The direction is the run's, not the crate's: `fitness_direction` is what the
    # ranking minimised or maximised here, so the caption cannot go stale.
    recorded = meta(run_dir)
    lower = recorded["fitness_direction"] == "Minimize"
    lines = [
        f"_Measured on `data/blobs` — seed {SEED}, {POP_SIZE} nets over {STEPS} clocks. "
        f"Fitness is `{recorded['fitness_label']}` and "
        f"{'lower' if lower else 'higher'} is better, so rank 1 holds the "
        f"{'smallest' if lower else 'largest'} centre. "
        f"`python python/gen_readme.py` regenerates this table._",
        "",
        "| net | window centre | rank |",
        "|---|---:|---:|",
    ]
    for letter, row in zip("ABCD", rows):
        lines.append(f"| {letter} | {row['fit (F = median)']} | {row['#']} |")
    return "\n".join(lines)


def artifacts(run_dir: Path) -> str:
    """Layer 6: what one finished run directory actually holds."""
    history = read_csv(run_dir / "history.csv")
    field = read_csv(run_dir / "final-field.csv")
    champions = json.loads((run_dir / "champions.json").read_text())
    nets = sorted((run_dir / "nets").glob("*.json"))
    best = ranked(field)[0]
    lines = [
        f"_From the same run as the table above: {len(history)} rows over "
        f"{max(int(row['step']) for row in history) + 1} clocks._",
        "",
        "| artifact | what it holds | this run |",
        "|---|---|---:|",
        f"| `engine.json` | seed, config, trainer recipe | seed {SEED}, {STEPS} clocks |",
        f"| `history.csv` | one row per live net per clock | {len(history)} rows |",
        f"| `nets/<hash>.json` | the blueprints | {len(nets)} files |",
        f"| `final-field.csv` | the stopping table | {len(field)} rows, top "
        f"`F = {best['fit (F = median)']}` |",
        f"| `champions.json` | the ranking the next run can inherit | {len(champions)} |",
    ]
    return "\n".join(lines)


def _menu_row(kwarg: str, values: list[str]) -> str:
    """One menu entry as a table row, values in the order the binding lists them."""
    return f"| `{kwarg}` | " + ", ".join(f"`{value}`" for value in values) + " |"


def py_menus() -> str:
    """The binding's menus, so its README cannot outrun the installed package.

    `menus()` is what the engine validates names against; `hasattr(RaceConfig, …)`
    is what splits a config knob from a recipe menu, both read from the imported
    package. No version string in the output: that would make every release bump
    rewrite this table for no reason.
    """
    import gras

    menus = gras.menus()
    knobs = {name: values for name, values in menus.items() if hasattr(gras.RaceConfig, name)}
    recipe = {name: values for name, values in menus.items() if name not in knobs}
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


def splice(text: str, name: str, body: str) -> str:
    """Replace what sits between one pair of markers, markers included."""
    opening, closing = OPEN.format(name=name), CLOSE.format(name=name)
    start, end = text.find(opening), text.find(closing)
    if start < 0 or end < start:
        raise SystemExit(f"README.md is missing a {opening} … {closing} pair")
    return f"{text[: start + len(opening)]}\n{body}\n{text[end:]}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="do not write; exit 1 if the generated regions are stale",
    )
    args = parser.parse_args()

    run_dir = run_race()
    current = README.read_text()
    wanted = splice(splice(current, "leaders", leaders(run_dir)), "artifacts", artifacts(run_dir))
    py_current = PY_README.read_text()
    py_wanted = splice(py_current, "py-menus", py_menus())
    planned = ((README, current, wanted), (PY_README, py_current, py_wanted))
    stale = [path for path, now, next_ in planned if now != next_]

    if args.check:
        if stale:
            print(
                "stale generated regions in "
                + ", ".join(str(path.relative_to(ROOT)) for path in stale)
                + " — run `python python/gen_readme.py` and commit the result",
                file=sys.stderr,
            )
            return 1
        print(f"generated regions match seed {SEED}")
        return 0

    if not stale:
        print(f"generated regions already current (seed {SEED})")
        return 0
    for path, _, next_ in planned:
        path.write_text(next_)
    print(
        f"rewrote {' and '.join(str(path.relative_to(ROOT)) for path in stale)} "
        f"from seed {SEED} ({POP_SIZE} nets, {STEPS} clocks)"
    )
    return 0


raise SystemExit(main())
