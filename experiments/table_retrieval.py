"""Experiment: can a small System-One model pick the tables a MIMIC question needs?

    export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/nl2sql
    uv run python experiments/table_retrieval.py                 # all methods
    uv run python experiments/table_retrieval.py --methods lexical,laya --limit 10

Gold labels come for free: the tables referenced by each answerable item's gold SQL (sqlglot).
Methods score all 17 tables per question:
  lexical    keyword overlap between question and table card (no model)
  laya       System-One yes/no per table, card = name + columns   (simple-jev server, AKH_S1_URL)
  laya_desc  same, card also has a one-line description
  laya_swap  table card (with description) as the state, request in the question: 17 requests
  choice_desc  like laya_desc, but each yes/no is asked as a choice {yes, no}; score = p(yes).
             Needed for Qwen via simple-jev, whose noul scoring returns 0.01 for everything
             (checked 2026-09-23 on a trivial "Is Mia's dog named Max?").
  llm        Gemma 4 31B via OpenRouter lists the needed tables (reference point, not System-One)
  coverage   System-One yes/no "is the question answerable from this schema?" on all 200 items

Retrieval is recall-first: a missing table breaks the query, an extra one only costs tokens.
Headline metric = full coverage: share of questions where *every* gold table is retrieved.
EHRSQL gold SQL reaches subject_id through `admissions` even when the question never mentions
admissions, so results are also reported with a code rule that always adds that hub table.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
import sqlglot
from sqlglot import exp

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from nl2sql.agent.models import get_model  # noqa: E402
from nl2sql.agent.openrouter import OpenRouterClient  # noqa: E402

SUITE = PROJECT / "evals" / "suites" / "mimic.jsonl"
OUT_ROOT = PROJECT / "runs" / "table_retrieval"
S1_URL = os.environ.get("AKH_S1_URL", "http://127.0.0.1:8000").rstrip("/")
S1_MODEL = os.environ.get("AKH_S1_MODEL", "convaiinnovations/laya")
S1_API_KEY = os.environ.get("AKH_S1_API_KEY", "")  # hosted APIs, e.g. Jev via OpenRouter
HUB = "admissions"

COLUMNS = {
    "admissions": "subject_id, hadm_id, admittime, dischtime, admission_type, admission_location, discharge_location, insurance, language, marital_status, age",
    "chartevents": "subject_id, hadm_id, stay_id, itemid, charttime, valuenum, valueuom",
    "cost": "subject_id, hadm_id, event_type, event_id, chargetime, cost",
    "d_icd_diagnoses": "icd_code, long_title",
    "d_icd_procedures": "icd_code, long_title",
    "d_items": "itemid, label, abbreviation, linksto",
    "d_labitems": "itemid, label",
    "diagnoses_icd": "subject_id, hadm_id, icd_code, charttime",
    "icustays": "subject_id, hadm_id, stay_id, first_careunit, last_careunit, intime, outtime",
    "inputevents": "subject_id, hadm_id, stay_id, starttime, itemid, totalamount, totalamountuom",
    "labevents": "subject_id, hadm_id, itemid, charttime, valuenum, valueuom",
    "microbiologyevents": "subject_id, hadm_id, charttime, spec_type_desc, test_name, org_name",
    "outputevents": "subject_id, hadm_id, stay_id, charttime, itemid, value, valueuom",
    "patients": "subject_id, gender, dob, dod",
    "prescriptions": "subject_id, hadm_id, starttime, stoptime, drug, dose_val_rx, dose_unit_rx, route",
    "procedures_icd": "subject_id, hadm_id, icd_code, charttime",
    "transfers": "subject_id, hadm_id, transfer_id, eventtype, careunit, intime, outtime",
}
# Written from general MIMIC-IV documentation, before looking at any eval question.
DESCRIPTIONS = {
    "admissions": "Hospital admissions: one row per hospital stay with admit/discharge times, type, insurance and the patient's age.",
    "chartevents": "Bedside charted ICU measurements such as vital signs (heart rate, blood pressure, temperature); item names are in d_items.",
    "cost": "Cost charged for diagnoses, procedures, lab tests and prescriptions during a hospital stay.",
    "d_icd_diagnoses": "Dictionary of ICD diagnosis codes and their long names.",
    "d_icd_procedures": "Dictionary of ICD procedure codes and their long names.",
    "d_items": "Dictionary of ICU chart, input and output item names.",
    "d_labitems": "Dictionary of laboratory test names.",
    "diagnoses_icd": "Diagnoses a patient received during a hospital stay, as ICD codes.",
    "icustays": "ICU stays with care unit and ICU admission/discharge times.",
    "inputevents": "ICU intake: fluids and drugs given to the patient, with amounts.",
    "labevents": "Laboratory test results with values and units.",
    "microbiologyevents": "Microbiology cultures and tests: specimen type, test name and organism found.",
    "outputevents": "ICU output measurements such as urine or drain output.",
    "patients": "Patient demographics: gender, date of birth, date of death.",
    "prescriptions": "Medications prescribed: drug name, dose, route and start/stop times.",
    "procedures_icd": "Procedures a patient received during a hospital stay, as ICD codes.",
    "transfers": "Patient movements between hospital wards and care units.",
}
TABLES = list(COLUMNS)


def card(table: str, with_description: bool) -> str:
    text = f"table {table}({COLUMNS[table]})"
    return f"{text}: {DESCRIPTIONS[table]}" if with_description else text


def gold_tables(sql: str) -> set[str]:
    return {t.name.lower() for t in sqlglot.parse_one(sql, read="sqlite").find_all(exp.Table)} & set(TABLES)


def load_items(answerable_only: bool) -> list[dict]:
    items = [json.loads(line) for line in SUITE.read_text().splitlines() if line.strip()]
    return [i for i in items if i["answerable"] or not answerable_only]


# --- methods: each returns {table: score} for one question ------------------------------

_WORD = re.compile(r"[a-z]+")
_STOP = {"the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "was", "were", "is", "what", "how",
         "many", "patient", "patients", "this", "that", "with", "their", "since", "last", "first", "id", "time",
         "hospital", "visit", "year", "day", "did", "been", "has", "have", "during", "after", "before", "be"}


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower().replace("_", " ")) if w not in _STOP and len(w) > 2}


def score_lexical(question: str) -> dict[str, float]:
    q = _words(question)
    return {t: len(q & _words(card(t, True))) / (1 + len(_words(card(t, True))) ** 0.5) for t in TABLES}


def s1_request(state, questions: dict) -> tuple[dict, float]:
    t0 = time.perf_counter()
    r = httpx.post(f"{S1_URL}/v1/systemone", json={"model": S1_MODEL, "state": state, "questions": questions},
                   headers={"Authorization": f"Bearer {S1_API_KEY}"} if S1_API_KEY else {}, timeout=600)
    r.raise_for_status()
    return r.json()["answers"], (time.perf_counter() - t0) * 1000


def score_laya(question: str, with_description: bool, as_choice: bool = False) -> tuple[dict[str, float], float]:
    # One request, 17 yes/no questions sharing the same state; the card goes in the (short)
    # question text, the user's request is the state. Laya truncates question text beyond
    # ~256 tokens, so cards are kept short (checked in check_lengths()).
    text = "Is this table needed to write the SQL query that answers the request? {}"
    if as_choice:
        questions = {t: {"type": "choice", "instructions": text.format(card(t, with_description)),
                         "criteria": {"yes": None, "no": None}} for t in TABLES}
    else:
        questions = {t: {"type": "noul", "instructions": text.format(card(t, with_description))} for t in TABLES}
    answers, ms = s1_request({"request": question}, questions)
    if as_choice:
        return {t: answers[t]["probabilities"]["yes"] for t in TABLES}, ms
    return {t: answers[t]["noul"] for t in TABLES}, ms


def score_laya_swap(question: str) -> tuple[dict[str, float], float]:
    # Laya is trained to judge the *state*; here each table card is the state being judged.
    scores, total = {}, 0.0
    for t in TABLES:
        answers, ms = s1_request(card(t, True), {"needed": {
            "type": "noul",
            "instructions": f"Is this table needed to write the SQL query that answers this request: {question}"}})
        scores[t], total = answers["needed"]["noul"], total + ms
    return scores, total


LLM_PROMPT = """You select database tables for a text-to-SQL system (SQLite, MIMIC-IV).
Tables:
{cards}

Question: {question}

List every table the SQL query needs, including tables needed only for joins.
Answer with JSON only: {{"tables": ["..."]}}"""


def score_llm(client: OpenRouterClient, question: str) -> tuple[dict[str, float], float]:
    cards = "\n".join(card(t, True) for t in TABLES)
    t0 = time.perf_counter()
    data = client.chat(get_model("gemma"), [{"role": "user", "content": LLM_PROMPT.format(cards=cards, question=question)}],
                       tools=None, max_tokens=400)
    ms = (time.perf_counter() - t0) * 1000
    text = data["choices"][0]["message"]["content"] or ""
    m = re.search(r"\{.*\}", text, re.S)
    chosen = set(json.loads(m.group(0)).get("tables", [])) if m else set()
    return {t: float(t in chosen) for t in TABLES}, ms


def score_coverage(question: str) -> tuple[float, float]:
    schema = "; ".join(f"{t}({COLUMNS[t]})" for t in TABLES)
    answers, ms = s1_request({"database_schema": schema, "request": question}, {"answerable": {
        "type": "noul",
        "instructions": "Can the request be answered with a SQL query over this database schema?",
        "criteria": {"true": "All information the request needs is stored in the schema.",
                     "false": "The request needs information the database does not contain."}}})
    return answers["answerable"]["noul"], ms


# --- metrics --------------------------------------------------------------------------------

def evaluate(rows: list[dict], selector) -> dict:
    """selector(scores) -> set of tables kept. Returns full coverage, table recall, avg kept."""
    full, hits, total, kept = 0, 0, 0, []
    for r in rows:
        chosen = selector(r["scores"])
        gold = set(r["gold"])
        full += gold <= chosen
        hits += len(gold & chosen)
        total += len(gold)
        kept.append(len(chosen))
    return {"full_coverage": full / len(rows), "table_recall": hits / total, "avg_kept": statistics.mean(kept)}


def top_k(k: int, hub: bool = False):
    def sel(scores):
        chosen = set(sorted(scores, key=lambda t: -scores[t])[:k])
        return chosen | {HUB} if hub else chosen
    return sel


def above(threshold: float, hub: bool = False):
    def sel(scores):
        chosen = {t for t, s in scores.items() if s >= threshold}
        return chosen | {HUB} if hub else chosen
    return sel


def auroc(pos: list[float], neg: list[float]) -> float:
    pairs = [(p > n) + 0.5 * (p == n) for p in pos for n in neg]
    return sum(pairs) / len(pairs)


def report(method: str, rows: list[dict], lines: list[str]) -> None:
    lat = [r["ms"] for r in rows if r.get("ms") is not None]
    lines.append(f"\n## {method}  (n={len(rows)}" + (f", median {statistics.median(lat):.0f} ms/question)" if lat else ")"))
    lines.append("| selection | full coverage | table recall | tables kept (of 17) |")
    lines.append("|---|---|---|---|")
    sels = ([(f"listed", above(0.5)), (f"listed + {HUB}", above(0.5, hub=True))] if method == "llm" else
            [(f"top-{k}" + (f" + {HUB}" if hub else ""), top_k(k, hub)) for hub in (False, True) for k in (2, 3, 4, 5, 6, 8)]
            + ([(f"p ≥ {t}", above(t)) for t in (0.3, 0.4, 0.5)] if method.startswith(("laya", "choice")) else []))
    for name, sel in sels:
        m = evaluate(rows, sel)
        lines.append(f"| {name} | {m['full_coverage']:.0%} | {m['table_recall']:.0%} | {m['avg_kept']:.1f} |")
    if method.startswith(("laya", "choice")):
        ranks = [max(sorted(r["scores"], key=lambda t: -r["scores"][t]).index(g) + 1 for g in r["gold"]) for r in rows]
        lines.append(f"\nTables needed from the top of the ranking to cover all gold tables: "
                     f"median {statistics.median(ranks)}, mean {statistics.mean(ranks):.1f}, max {max(ranks)}")


def check_lengths() -> None:
    """Guard against Laya's silent truncation: question text must fit its ~256-token head budget."""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("(transformers not installed here: skipping token-length check)")
        return
    tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-large")
    worst = max(len(tok(f"noul question: Is this table needed to write the SQL query that answers the request? "
                        f"{card(t, True)}", add_special_tokens=False)["input_ids"]) for t in TABLES)
    print(f"longest question text: {worst} tokens (Laya head budget 256 incl. ~20 option tokens)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="lexical,laya,laya_desc,laya_swap,llm,coverage")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default="", help="suffix for the run folder, e.g. the model name")
    args = ap.parse_args()
    methods = args.methods.split(",")

    out = OUT_ROOT / (datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    items = load_items(answerable_only=True)[: args.limit]
    for it in items:
        it["gold"] = sorted(gold_tables(it["gold_sql"]))
    print(f"{len(items)} answerable MIMIC questions, {len(TABLES)} tables; writing to {out}")
    if any(m.startswith("laya") for m in methods):
        check_lengths()

    lines = [f"# Table retrieval on MIMIC ({datetime.now():%Y-%m-%d %H:%M})",
             f"System-One model: {S1_MODEL} @ {S1_URL}. Gold = tables in gold SQL."]
    client = OpenRouterClient() if "llm" in methods else None
    for method in [m for m in methods if m != "coverage"]:
        rows = []
        for n, it in enumerate(items, 1):
            if method == "lexical":
                scores, ms = score_lexical(it["question"]), None
            elif method == "llm":
                scores, ms = score_llm(client, it["question"])
            elif method == "choice_desc":
                scores, ms = score_laya(it["question"], with_description=True, as_choice=True)
            elif method == "laya_swap":
                scores, ms = score_laya_swap(it["question"])
            else:
                scores, ms = score_laya(it["question"], with_description=(method == "laya_desc"))
            rows.append({"id": it["id"], "question": it["question"], "gold": it["gold"], "scores": scores, "ms": ms})
            print(f"\r{method}: {n}/{len(items)}", end="", flush=True)
        print()
        with open(out / f"{method}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        report(method, rows, lines)

    if "coverage" in methods:
        all_items = load_items(answerable_only=False)[: (args.limit * 2 if args.limit else None)]
        rows = []
        for n, it in enumerate(all_items, 1):
            p, ms = score_coverage(it["question"])
            rows.append({"id": it["id"], "answerable": it["answerable"], "p": p, "ms": ms})
            print(f"\rcoverage: {n}/{len(all_items)}", end="", flush=True)
        print()
        with open(out / "coverage.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        pos = [r["p"] for r in rows if r["answerable"]]
        neg = [r["p"] for r in rows if not r["answerable"]]
        acc = sum((r["p"] >= 0.5) == r["answerable"] for r in rows) / len(rows)
        lines.append(f"\n## coverage (answerable vs unanswerable, n={len(rows)})")
        lines.append(f"AUROC {auroc(pos, neg):.2f}, accuracy at 0.5: {acc:.0%}, "
                     f"mean p answerable {statistics.mean(pos):.2f} vs unanswerable {statistics.mean(neg):.2f}")

    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
