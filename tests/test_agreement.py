import csv

import eval.agreement as agreement
import eval.make_annotation_sheet as sheet
from eval.agreement import cohens_kappa, percent_agreement

HEADER = ["id", "question", "answer", "cited", "judge_grounded", "judge_citations_supported",
          "human_grounded", "human_citations_supported"]


def test_percent_agreement_and_kappa():
    pairs = [(True, True), (True, True), (False, False), (True, False)]
    assert percent_agreement(pairs) == 75.0
    assert cohens_kappa(pairs) == 0.5
    assert cohens_kappa([(True, True)] * 10) is None  # undefined: only one label used
    assert cohens_kappa([]) is None


def test_blind_sheet_and_two_annotator_agreement(tmp_path, monkeypatch):
    folder = tmp_path / "baseline"
    folder.mkdir()
    with open(folder / "human_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerow(["q01", "Q1?", "A1 [POL-HR-003]", "POL-HR-003", "True", "True", "true", "true"])
        w.writerow(["q02", "Q2?", "A2 [POL-FIN-001]", "POL-FIN-001", "True", "True", "false", "true"])
    monkeypatch.setattr(sheet, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(agreement, "RESULTS_DIR", tmp_path)

    path = sheet.make_sheet("baseline")
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    # Blind: no judge verdicts and no labels from annotator 1.
    assert list(rows[0].keys()) == ["id", "question", "answer", "cited",
                                    "human_grounded", "human_citations_supported"]
    assert all(r["human_grounded"] == "" for r in rows)

    rows[0]["human_grounded"], rows[0]["human_citations_supported"] = "TRUE", "TRUE"   # Excel style
    rows[1]["human_grounded"], rows[1]["human_citations_supported"] = "TRUE", "TRUE"
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    result = agreement.main(["--tag", "baseline"])
    g = result["grounded"]
    assert g["judge_vs_annotator1"]["agreement_pct"] == 50.0
    assert g["judge_vs_annotator2"]["agreement_pct"] == 100.0
    assert g["annotator1_vs_annotator2"]["agreement_pct"] == 50.0
    assert g["human_disagreements"] == ["q02"]
    assert result["citations"]["annotator1_vs_annotator2"]["agreement_pct"] == 100.0
    assert (folder / "agreement.json").exists()