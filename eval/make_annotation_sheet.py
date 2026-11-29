"""Create a blind annotation sheet for a second human annotator.

It copies the 10 sampled answers from eval/results/<tag>/human_check.csv into
eval/results/<tag>/human_check_annotator2.csv, keeping only the question, the
answer and its citations. The judge's verdicts and the first annotator's
labels are left out, so the second annotator isn't influenced by them.

Usage:  python -m eval.make_annotation_sheet            (baseline)
        python -m eval.make_annotation_sheet --tag k2
"""

from __future__ import annotations

import argparse
import csv

from .run_eval import RESULTS_DIR

BLIND_COLUMNS = ["id", "question", "answer", "cited"]
LABEL_COLUMNS = ["human_grounded", "human_citations_supported"]


def make_sheet(tag: str = "baseline", overwrite: bool = False):
    src = RESULTS_DIR / tag / "human_check.csv"
    dst = RESULTS_DIR / tag / "human_check_annotator2.csv"
    if dst.exists() and not overwrite:
        raise SystemExit(f"{dst} already exists; use --overwrite to replace it (this erases its labels).")
    with open(src, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    # utf-8-sig adds a byte-order mark so Excel shows accents and quotes correctly.
    with open(dst, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=BLIND_COLUMNS + LABEL_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({**{c: r[c] for c in BLIND_COLUMNS}, **{c: "" for c in LABEL_COLUMNS}})
    return dst


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="baseline")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    path = make_sheet(args.tag, args.overwrite)
    print(f"Wrote {path}. Fill in {', '.join(LABEL_COLUMNS)} with true or false.")
    return path


if __name__ == "__main__":
    main()