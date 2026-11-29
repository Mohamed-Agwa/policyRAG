"""Agreement between the LLM judge and the human annotators.

Annotator 1 fills in the human_* columns of eval/results/<tag>/human_check.csv.
Annotator 2 (optional) fills in a blind copy made by
`python -m eval.make_annotation_sheet`: eval/results/<tag>/human_check_annotator2.csv.

Run:  python -m eval.agreement            (or --tag <name>)

Reports, for groundedness and for citation support:
- judge vs annotator 1 (and vs annotator 2, if present)
- annotator 1 vs annotator 2: inter-annotator agreement
- percent agreement and Cohen's kappa (agreement corrected for chance)
and lists the rows where the two humans disagree, to discuss and resolve.
"""

from __future__ import annotations

import argparse
import csv
import json

from .run_eval import RESULTS_DIR

FIELDS = {"grounded": ("judge_grounded", "human_grounded"),
          "citations": ("judge_citations_supported", "human_citations_supported")}


def as_bool(v: str):
    v = (v or "").strip().lower()
    return {"true": True, "yes": True, "1": True, "false": False, "no": False, "0": False}.get(v)


def read_rows(path) -> dict[str, dict]:
    # utf-8-sig also reads files saved by Excel (with a byte-order mark).
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def percent_agreement(pairs: list[tuple[bool, bool]]) -> float | None:
    return round(100 * sum(a == b for a, b in pairs) / len(pairs), 1) if pairs else None


def cohens_kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    """Cohen's kappa for two raters and two labels.

    Returns None when it is undefined: no pairs, or both raters gave the same
    single label to every item (chance agreement is then 100%). With a few
    items that are almost all "true", kappa is unstable, so report it
    alongside percent agreement, not instead of it.
    """
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    p_a = sum(a for a, _ in pairs) / n
    p_b = sum(b for _, b in pairs) / n
    pe = p_a * p_b + (1 - p_a) * (1 - p_b)
    if pe == 1:
        return None
    return round((po - pe) / (1 - pe), 3)


def compare(rows_a: dict, col_a: str, rows_b: dict, col_b: str) -> dict:
    pairs = []
    for rid, ra in rows_a.items():
        rb = rows_b.get(rid)
        if rb is None:
            continue
        a, b = as_bool(ra.get(col_a)), as_bool(rb.get(col_b))
        if a is not None and b is not None:
            pairs.append((a, b))
    return {"n": len(pairs), "agreement_pct": percent_agreement(pairs), "kappa": cohens_kappa(pairs)}


def disagreements(rows_a: dict, rows_b: dict, col: str) -> list[str]:
    out = []
    for rid, ra in rows_a.items():
        rb = rows_b.get(rid)
        if rb is None:
            continue
        a, b = as_bool(ra.get(col)), as_bool(rb.get(col))
        if a is not None and b is not None and a != b:
            out.append(rid)
    return out


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="baseline")
    args = parser.parse_args(argv)
    folder = RESULTS_DIR / args.tag
    ann1 = read_rows(folder / "human_check.csv")
    ann2_path = folder / "human_check_annotator2.csv"
    ann2 = read_rows(ann2_path) if ann2_path.exists() else None

    result: dict = {}
    for name, (judge_col, human_col) in FIELDS.items():
        entry = {"judge_vs_annotator1": compare(ann1, judge_col, ann1, human_col)}
        if ann2 is not None:
            entry["judge_vs_annotator2"] = compare(ann1, judge_col, ann2, human_col)
            entry["annotator1_vs_annotator2"] = compare(ann1, human_col, ann2, human_col)
            entry["human_disagreements"] = disagreements(ann1, ann2, human_col)
        result[name] = entry

    # Kept for backwards compatibility with the results table in the design doc.
    result["groundedness_agreement_pct"] = result["grounded"]["judge_vs_annotator1"]["agreement_pct"]
    result["citation_agreement_pct"] = result["citations"]["judge_vs_annotator1"]["agreement_pct"]

    (folder / "agreement.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["grounded"]["judge_vs_annotator1"]["n"]:
        print("Fill in the human_* columns in", folder / "human_check.csv", "first.")
    if ann2 is None:
        print("No second annotator yet. Create a blind sheet with: python -m eval.make_annotation_sheet")
    return result


if __name__ == "__main__":
    main()