"""Summarize one or more ordered RoboDojo runs without changing originals."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emerge_icl.evaluation.report import write_report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run", type=Path, action="append", required=True, help="Repeat in chronological run order"
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    s = write_report(a.run, a.output)
    print(f"{s['native_complete']}/{s['planned_cases']} valid native results; report: {a.output}")


if __name__ == "__main__":
    main()
