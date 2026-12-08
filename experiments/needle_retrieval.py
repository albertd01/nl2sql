"""Needle 3 (https://huggingface.co/Cactus-Compute/needle3) on the MIMIC table-retrieval task.

Needle is a function-calling model: it returns calls plus one confidence per response, no
per-table probabilities. Two methods:
  needle_tool   one no-argument tool per table (description + columns); the called tables are the selection
  needle_embed  cosine similarity between Needle's embedding of the question and of each table card (a ranking)

Runs in its own venv (SDK 3.0.1: the 3.0.5 SDK pins engine 3.0.2, which the model repo doesn't have):
    ~/.venvs/needle/bin/python experiments/needle_retrieval.py <items.json> <run dir>
<items.json> is exported from table_retrieval.py (tables, cards, descriptions, columns, items with gold).
"""
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NEEDLE_TELEMETRY", "0")
import needle  # noqa: E402

SYSTEM = "Call every table tool whose table is needed to write the SQL query that answers the request."


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def main(items_path: str, run: str) -> None:
    D = json.load(open(items_path))
    T, out = D["tables"], Path(run)
    items = [i for i in D["items"] if i["answerable"]]
    tools = [{"name": f"use_{t}", "description": f"{D['desc'][t]} Columns: {D['cols'][t]}",
              "parameters": {"type": "object", "properties": {}, "required": []}} for t in T]
    agent = needle.Needle(tools=tools, system=SYSTEM)
    cards = {t: agent.embed(D["cards"][t]) for t in T}

    tool_rows, embed_rows = [], []
    for n, it in enumerate(items, 1):
        agent.reset()
        t0 = time.perf_counter()
        r = agent.complete(it["question"])
        ms = (time.perf_counter() - t0) * 1000
        called = {c["name"].removeprefix("use_") for c in r.get("function_calls") or []}
        tool_rows.append({"id": it["id"], "question": it["question"], "gold": it["gold"],
                          "scores": {t: (r.get("confidence") or 1.0) if t in called else 0.0 for t in T},
                          "confidence": r.get("confidence"), "reasoning": r.get("reasoning"), "ms": ms})
        t0 = time.perf_counter()
        q = agent.embed(it["question"])
        ms = (time.perf_counter() - t0) * 1000
        embed_rows.append({"id": it["id"], "question": it["question"], "gold": it["gold"],
                           "scores": {t: cosine(q, cards[t]) for t in T}, "ms": ms})
        if n % 20 == 0:
            print(f"{n}/{len(items)}", flush=True)
    for name, rows in (("needle_tool", tool_rows), ("needle_embed", embed_rows)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
