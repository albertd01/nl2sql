"""Table retrieval at scale: shortlist from ~500 tables, then rank the shortlist with a decision model.

    ~/.venvs/retrieval/bin/python experiments/large_schema_retrieval.py shortlist [--models ...]
    ~/.venvs/retrieval/bin/python experiments/large_schema_retrieval.py rerank --from <run> --k 30 --tag laya

Stage 1 (shortlist): BM25 and local embedding models rank all tables of evals/schemas/mimic_large.json
for each of the 100 answerable MIMIC questions. Metric: full coverage of the gold tables within the
top K, with and without the join rule.
Stage 2 (rerank): a System-One server (AKH_S1_URL / AKH_S1_MODEL, same API as table_retrieval.py)
answers "is this table needed?" for each shortlisted table; then top-k + join rule as before.

Questions and gold tables: evals/schemas/mimic_items_gold.json (exported from table_retrieval.py).
Runs go to runs/large_schema/<timestamp>[-tag]/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table_retrieval_closure import close  # noqa: E402  (stdlib only)

PROJECT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((PROJECT / "evals" / "schemas" / "mimic_large.json").read_text())
ITEMS = [i for i in json.loads((PROJECT / "evals" / "schemas" / "mimic_items_gold.json").read_text())["items"]
         if i["answerable"]]
TABLES = SCHEMA["tables"]
IDS = list(TABLES)
GOLD_IDS = SCHEMA["gold_ids"]              # EHRSQL name -> schema.table
GOLD_NAMES = {v: k for k, v in GOLD_IDS.items()}
OUT_ROOT = PROJECT / "runs" / "large_schema"
KS = (5, 10, 20, 30, 50)

EMBEDDERS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", None),
    "bge-small": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: "),
    "bge-base": ("BAAI/bge-base-en-v1.5", "Represent this sentence for searching relevant passages: "),
    "qwen3-emb-0.6b": ("Qwen/Qwen3-Embedding-0.6B",
                       "Instruct: Given a question about hospital data, retrieve the database tables needed "
                       "to answer it with SQL\nQuery: "),
}


def card(tid: str, max_cols: int | None = None) -> str:
    t = TABLES[tid]
    cols = t["columns"] if max_cols is None else t["columns"][:max_cols]
    more = f", … ({len(t['columns']) - max_cols} more)" if max_cols and len(t["columns"]) > max_cols else ""
    return f"table {tid}({', '.join(cols)}{more}): {t['description']}"


def gold(item) -> set[str]:
    return {GOLD_IDS[g] for g in item["gold"]}


def close_ids(ids: set[str]) -> set[str]:
    """The join rule, applied to schema.table ids (it only knows the EHRSQL tables)."""
    names = {GOLD_NAMES[i] for i in ids if i in GOLD_NAMES}
    return set(ids) | {GOLD_IDS[n] for n in close(names)}


# --- stage 1 ----------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower().replace("_", " ").replace(".", " "))


def bm25_scores(k1: float = 1.2, b: float = 0.75) -> list[dict[str, float]]:
    docs = {t: _tokens(card(t)) for t in IDS}
    avg = statistics.mean(len(d) for d in docs.values())
    df = Counter(w for d in docs.values() for w in set(d))
    idf = {w: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for w, n in df.items()}
    tf = {t: Counter(d) for t, d in docs.items()}
    out = []
    for it in ITEMS:
        q = set(_tokens(it["question"]))
        out.append({t: sum(idf.get(w, 0) * tf[t][w] * (k1 + 1) / (tf[t][w] + k1 * (1 - b + b * len(docs[t]) / avg))
                           for w in q if w in tf[t]) for t in IDS})
    return out


def embed_scores(name: str) -> tuple[list[dict[str, float]], float]:
    from sentence_transformers import SentenceTransformer
    import torch
    model_id, query_prefix = EMBEDDERS[name]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer(model_id, device=device)
    docs = model.encode([card(t) for t in IDS], normalize_embeddings=True, batch_size=16)
    t0 = time.perf_counter()
    qs = model.encode([(query_prefix or "") + it["question"] for it in ITEMS], normalize_embeddings=True)
    ms = (time.perf_counter() - t0) * 1000 / len(ITEMS)
    sims = qs @ docs.T
    return [{t: float(s) for t, s in zip(IDS, row)} for row in sims], ms


def rrf(*rankings: list[dict[str, float]], k: int = 60) -> list[dict[str, float]]:
    out = []
    for per_q in zip(*rankings):
        fused = dict.fromkeys(IDS, 0.0)
        for scores in per_q:
            for rank, t in enumerate(sorted(scores, key=scores.get, reverse=True), 1):
                fused[t] += 1 / (k + rank)
        out.append(fused)
    return out


def ranked(scores: dict[str, float]) -> list[str]:
    return sorted(scores, key=scores.get, reverse=True)


def shortlist_report(name: str, all_scores: list[dict[str, float]], ms: float | None) -> list[str]:
    cells = []
    for k in KS:
        plain = sum(gold(it) <= set(ranked(s)[:k]) for it, s in zip(ITEMS, all_scores))
        closed = sum(gold(it) <= close_ids(set(ranked(s)[:k])) for it, s in zip(ITEMS, all_scores))
        cells.append(f"{plain}% / {closed}%")
    worst = [max(ranked(s).index(g) + 1 for g in gold(it)) for it, s in zip(ITEMS, all_scores)]
    time_cell = f"{ms:.0f} ms" if ms is not None else "<1 ms"
    return [f"| {name} | " + " | ".join(cells) + f" | {statistics.median(worst):.0f} | {max(worst)} | {time_cell} |"]


def outranking_sources(all_scores: list[dict[str, float]], k: int) -> Counter:
    """For questions where the top k misses a gold table: sources of the tables ranked above it."""
    c = Counter()
    for it, s in zip(ITEMS, all_scores):
        order = ranked(s)
        missing = [g for g in gold(it) if order.index(g) >= k]
        if missing:
            cut = min(order.index(g) for g in missing)
            c.update(TABLES[t]["source"] for t in order[:cut] if t not in gold(it))
    return c


def cmd_shortlist(args) -> None:
    run = OUT_ROOT / (time.strftime("%Y%m%d-%H%M%S") + ("-" + args.tag if args.tag else ""))
    run.mkdir(parents=True)
    results = {"bm25": (bm25_scores(), None)}
    for name in args.models.split(","):
        print(f"embedding with {name} ...", flush=True)
        results[name] = embed_scores(name)
    best = max((n for n in results if n != "bm25"), key=lambda n: sum(
        gold(it) <= close_ids(set(ranked(s)[:30])) for it, s in zip(ITEMS, results[n][0])), default=None)
    if best:
        results[f"bm25 + {best} (RRF)"] = (rrf(results["bm25"][0], results[best][0]), None)
    lines = [f"# Shortlist from {len(IDS)} tables, {len(ITEMS)} questions",
             "", "Full coverage at top K, without / with the join rule. Worst gold rank: the rank of the lowest-ranked "
             "gold table, i.e. the K needed to cover every gold table for that question.", "",
             "| method | " + " | ".join(f"K={k}" for k in KS) + " | median worst gold rank | max | query time |",
             "|---|" + "---|" * (len(KS) + 3)]
    for name, (scores, ms) in results.items():
        lines += shortlist_report(name, scores, ms)
        with open(run / f"{re.sub(r'[^a-z0-9.-]+', '_', name.lower())}.jsonl", "w") as f:
            for it, s in zip(ITEMS, scores):
                top = ranked(s)[:100]
                f.write(json.dumps({"id": it["id"], "question": it["question"], "gold": sorted(gold(it)),
                                    "top100": [[t, round(s[t], 5)] for t in top]}) + "\n")
    lines += ["", "Sources of the tables ranked above a missed gold table (K=20):", ""]
    for name, (scores, _) in results.items():
        lines.append(f"- {name}: {dict(outranking_sources(scores, 20).most_common())}")
    (run / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n-> {run}")


# --- stage 2 ----------------------------------------------------------------------------

S1_URL = os.environ.get("AKH_S1_URL", "http://127.0.0.1:8000").rstrip("/")
S1_MODEL = os.environ.get("AKH_S1_MODEL", "convaiinnovations/laya")
S1_API_KEY = os.environ.get("AKH_S1_API_KEY", "")
PROMPT = "Is this table needed to write the SQL query that answers the request? "


def s1_scores(question: str, candidates: list[str], as_choice: bool, max_cols: int) -> tuple[dict[str, float], float]:
    if as_choice:
        qs = {f"t{i}": {"type": "choice", "instructions": PROMPT + card(t, max_cols), "criteria": {"yes": None, "no": None}}
              for i, t in enumerate(candidates)}
    else:
        qs = {f"t{i}": {"type": "noul", "instructions": PROMPT + card(t, max_cols)} for i, t in enumerate(candidates)}
    t0 = time.perf_counter()
    r = httpx.post(f"{S1_URL}/v1/systemone", json={"model": S1_MODEL, "state": question, "questions": qs},
                   headers={"Authorization": f"Bearer {S1_API_KEY}"} if S1_API_KEY else {}, timeout=900)
    r.raise_for_status()
    ans = r.json()["answers"]
    ms = (time.perf_counter() - t0) * 1000
    get = (lambda a: a["probabilities"]["yes"]) if as_choice else (lambda a: a["noul"])
    return {t: get(ans[f"t{i}"]) for i, t in enumerate(candidates)}, ms


def cmd_rerank(args) -> None:
    src = Path(args.src)
    shortlist = {r["id"]: [t for t, _ in r["top100"][:args.k]]
                 for r in map(json.loads, (src / f"{args.shortlist}.jsonl").read_text().splitlines())}
    run = OUT_ROOT / (time.strftime("%Y%m%d-%H%M%S") + "-rerank-" + args.tag)
    run.mkdir(parents=True)
    rows = []
    items = ITEMS[:args.limit] if args.limit else ITEMS
    for n, it in enumerate(items, 1):
        scores, ms = s1_scores(it["question"], shortlist[it["id"]], args.choice, args.max_cols)
        rows.append({"id": it["id"], "question": it["question"], "gold": sorted(gold(it)), "scores": scores, "ms": ms})
        if n % 10 == 0:
            print(f"{n}/{len(items)}  median {statistics.median(r['ms'] for r in rows):.0f} ms", flush=True)
    (run / "rerank.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    in_shortlist = sum(set(r["gold"]) <= close_ids(set(r["scores"])) for r in rows)
    lines = [f"# Rerank: {S1_MODEL} on the top {args.k} of {args.shortlist} ({src.name}), "
             f"{'yes/no as choice' if args.choice else 'yes/no'}, cards with ≤{args.max_cols} columns", "",
             f"Upper bound (all gold in the shortlist after the join rule): {in_shortlist}/{len(rows)}", "",
             "| selection | full coverage | tables kept |", "|---|---|---|"]
    for k in (1, 2, 3, 4, 6, 8):
        chosen = [close_ids(set(ranked(r["scores"])[:k])) for r in rows]
        full = sum(set(r["gold"]) <= c for r, c in zip(rows, chosen))
        lines.append(f"| top-{k} + join rule | {full / len(rows):.0%} | {statistics.mean(map(len, chosen)):.1f} |")
    lines.append(f"\nMedian time per question: {statistics.median(r['ms'] for r in rows):.0f} ms")
    (run / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n-> {run}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("shortlist")
    s.add_argument("--models", default="minilm,bge-small,bge-base,qwen3-emb-0.6b")
    s.add_argument("--tag", default="")
    r = sub.add_parser("rerank")
    r.add_argument("--from", dest="src", required=True, help="a shortlist run folder")
    r.add_argument("--shortlist", default="qwen3-emb-0.6b", help="which method's ranking to rerank")
    r.add_argument("--k", type=int, default=30)
    r.add_argument("--choice", action="store_true", help="ask yes/no as a two-option choice (needed for Qwen)")
    r.add_argument("--max-cols", type=int, default=20, help="columns per card (Laya reads ≤256 tokens per question)")
    r.add_argument("--limit", type=int)
    r.add_argument("--tag", required=True)
    args = ap.parse_args()
    (cmd_shortlist if args.cmd == "shortlist" else cmd_rerank)(args)


if __name__ == "__main__":
    main()
