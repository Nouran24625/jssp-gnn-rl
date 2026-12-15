"""Refresh the generated blocks of README.md (results, hardware, statement).

    python report/update_readme.py [--results DIR]

Text between <!-- BEGIN name --> and <!-- END name --> is overwritten; do not edit it by hand.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from common import PENDING, ROOT, STATEMENT, Results
from jssp.utils import results_root


def table(header: list, rows: list) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def results_block(res: Results) -> str:
    out = []
    if res.smoke:
        out.append("**SMOKE TEST BUILD: these numbers are not results.**")
    out.append("Main comparison (E1) on the 100 test instances (10×10), mean ± std across seeds. " +
               res.completeness())
    for severity in res.severities("e1_main"):
        out.append("**No disruptions**" if severity == "none" else f"**{severity.title()} disruptions**")
        out.append(table(*res.main_table(severity)))
    return "\n\n".join(out)


def hardware_block(res: Results) -> str:
    rows = [["Training and evaluation: " + name, value] for name, value in res.software()]
    return "\n\n".join([table(["Recorded from the runs", "Value"], rows), res.expert_sentence()])


def statement_block() -> str:
    return "\n\n".join(p.format(l2d="(Zhang et al., NeurIPS 2020)") for p in STATEMENT)


def update(readme: Path, results: Path, config: Path) -> None:
    res = Results(results, config)
    text = readme.read_text()
    for name, block in (("results", results_block(res)), ("hardware", hardware_block(res)),
                        ("statement", statement_block())):
        pattern = rf"(<!-- BEGIN {name} -->\n).*?(<!-- END {name} -->)"
        text, found = re.subn(pattern, lambda m: f"{m[1]}{block}\n{m[2]}", text, flags=re.S)
        if found != 1:
            raise ValueError(f"{readme}: expected one '{name}' block, found {found}")
    readme.write_text(text)
    print(f"updated {readme} ({text.count(PENDING)} entries pending)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, help="default: Drive on Colab, else results/")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiments.yaml")
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    args = parser.parse_args()
    update(args.readme, args.results or results_root(), args.config)


if __name__ == "__main__":
    main()
