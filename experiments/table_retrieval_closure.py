"""Re-score saved table_retrieval predictions with a schema-derived join closure (no model calls).

    uv run python experiments/table_retrieval_closure.py runs/table_retrieval/<run>

Closure rules come from the schema's id columns, not from the questions:
  itemid     → its dictionary (labevents → d_labitems; chart/input/outputevents → d_items)
  icd_code   → d_icd_diagnoses / d_icd_procedures
  stay_id    → icustays (ICU events link to hospital stays through it)
  subject_id / hadm_id → admissions (the hub every patient-level query joins through)
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

CLOSURE = {
    "labevents": {"d_labitems"},
    "chartevents": {"d_items", "icustays"},
    "inputevents": {"d_items", "icustays"},
    "outputevents": {"d_items", "icustays"},
    "diagnoses_icd": {"d_icd_diagnoses"},
    "procedures_icd": {"d_icd_procedures"},
}
HUB = "admissions"


def close(tables: set[str]) -> set[str]:
    out = set(tables) | {HUB}
    for t in tables:
        out |= CLOSURE.get(t, set())
    return out


def evaluate(rows, select) -> tuple[float, float, float]:
    full = hits = total = 0
    kept = []
    for r in rows:
        chosen = select(r["scores"])
        gold = set(r["gold"])
        full += gold <= chosen
        hits += len(gold & chosen)
        total += len(gold)
        kept.append(len(chosen))
    return full / len(rows), hits / total, statistics.mean(kept)


def main(run: Path) -> None:
    print("| method | selection | full coverage | table recall | tables kept (of 17) |")
    print("|---|---|---|---|---|")
    for method in ("lexical", "laya", "laya_desc", "laya_swap", "choice_desc", "llm"):
        path = run / f"{method}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if method == "llm":
            sels = [("listed + closure", lambda s: close({t for t, v in s.items() if v > 0}))]
        else:
            sels = [(f"top-{k} + closure", (lambda k: lambda s: close(set(sorted(s, key=lambda t: -s[t])[:k])))(k))
                    for k in (1, 2, 3, 4)]
        for name, sel in sels:
            full, rec, kept = evaluate(rows, sel)
            print(f"| {method} | {name} | {full:.0%} | {rec:.0%} | {kept:.1f} |")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
