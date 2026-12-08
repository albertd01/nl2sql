"""Build a ~500-table schema around the 17 EHRSQL MIMIC tables, for testing table retrieval at scale.

    uv run python experiments/large_schema_build.py <dir with downloaded schema files>

Sources (public, real column lists):
  - the 17 EHRSQL MIMIC-IV demo tables the questions use (their EHRSQL columns)
  - the other MIMIC-IV tables (hosp, icu, ed, note)     github.com/MIT-LCP/mimic-code
  - eICU-CRD                                            github.com/MIT-LCP/eicu-code
  - OMOP CDM 5.4                                        github.com/OHDSI/CommonDataModel
  - Spider databases, sampled with a fixed seed until ~500 tables   github.com/taoyds/spider
Every table is named schema.table, gold tables included (hosp.labevents, icu.chartevents), so the
names don't give away which tables the questions come from. Every table, gold included, gets a
one-line description from the same LLM prompt, so the gold tables don't stand out by style.
Descriptions are generated via OpenRouter; the schemas are public, no AKH data is involved.

Writes evals/schemas/mimic_large.json: {tables: {id: {source, columns, description}}, gold_ids: {name: id}}
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import httpx
import sqlglot
from sqlglot import exp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table_retrieval import COLUMNS  # noqa: E402  (the 17 EHRSQL tables and their columns)

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "evals" / "schemas" / "mimic_large.json"
DESC_CACHE = PROJECT / "evals" / "schemas" / "mimic_large_descriptions.json"
TARGET_TABLES = 500
SEED = 7
ICU = {"chartevents", "inputevents", "outputevents", "d_items", "icustays"}
SCHEMA_NAMES = {"mimiciv_hosp": "hosp", "mimiciv_icu": "icu", "mimiciv_ed": "ed", "mimiciv_note": "note"}
DESC_MODEL = "google/gemma-4-31b-it"


def parse_ddl(path: Path) -> dict[tuple[str, str], list[str]]:
    out = {}
    for st in sqlglot.parse(path.read_text(), read="postgres", error_level=sqlglot.ErrorLevel.IGNORE):
        if isinstance(st, exp.Create) and st.kind == "TABLE" and isinstance(st.this, exp.Schema):
            t = st.this.this
            db = t.args["db"].name.lower() if t.args.get("db") else ""
            out[(db, t.name.lower())] = [c.name.lower() for c in st.this.expressions if isinstance(c, exp.ColumnDef)]
    return out


def collect(src: Path) -> tuple[dict[str, dict], dict[str, str]]:
    tables, gold_ids = {}, {}
    for name, cols in COLUMNS.items():
        tid = f"{'icu' if name in ICU else 'hosp'}.{name}"
        tables[tid] = {"source": "mimic-ehrsql", "columns": [c.strip() for c in cols.split(",")]}
        gold_ids[name] = tid
    for f in ("mimic4.sql", "mimic4_ed.sql", "mimic4_note.sql"):
        for (db, name), cols in parse_ddl(src / f).items():
            if name not in COLUMNS:  # same table as an EHRSQL one: keep the EHRSQL version
                tables[f"{SCHEMA_NAMES[db]}.{name}"] = {"source": "mimic-iv", "columns": cols}
    for (_, name), cols in parse_ddl(src / "eicu.sql").items():
        tables[f"eicu.{name}"] = {"source": "eicu", "columns": cols}
    for (_, name), cols in parse_ddl(src / "omop.sql").items():
        tables[f"omop.{name}"] = {"source": "omop", "columns": cols}
    spider = json.loads((src / "spider_tables.json").read_text())
    random.Random(SEED).shuffle(spider)
    for db in spider:
        if len(tables) >= TARGET_TABLES:
            break
        for i, name in enumerate(db["table_names_original"]):
            cols = [c.lower() for t, c in db["column_names_original"] if t == i]
            tables[f"{db['db_id'].lower()}.{name.lower()}"] = {"source": "spider", "columns": cols}
    return tables, gold_ids


def describe(tables: dict[str, dict], batch: int = 20) -> dict[str, str]:
    import os
    cache = json.loads(DESC_CACHE.read_text()) if DESC_CACHE.exists() else {}
    todo = [t for t in tables if t not in cache]
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        listing = "\n".join(f"{t}({', '.join(tables[t]['columns'])})" for t in chunk)
        prompt = ("For each database table below, write one line of at most 20 words: what one row represents "
                  "and what the table is used for. Use only the schema and table name and the columns. "
                  "Answer with a JSON object mapping each table id exactly as given to its description.\n\n" + listing)
        for attempt in range(3):
            r = httpx.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, timeout=180, json={
                "model": DESC_MODEL, "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_object"}, "temperature": 0})
            try:
                text = r.json()["choices"][0]["message"]["content"]
                got = json.loads(text[text.find("{"):text.rfind("}") + 1])
                cache.update({t: got[t].strip() for t in chunk if isinstance(got.get(t), str)})
                break
            except (KeyError, ValueError) as e:
                print(f"  retry {attempt + 1}: {e}", flush=True)
        DESC_CACHE.write_text(json.dumps(cache, indent=1))
        print(f"described {min(i + batch, len(todo))}/{len(todo)}", flush=True)
    return cache


def main(src: Path) -> None:
    tables, gold_ids = collect(src)
    desc = describe(tables)
    missing = [t for t in tables if t not in desc]
    if missing:
        sys.exit(f"{len(missing)} tables without a description, rerun to fill them: {missing[:5]}")
    for t in tables:
        tables[t]["description"] = desc[t]
    OUT.write_text(json.dumps({"tables": tables, "gold_ids": gold_ids}, indent=1))
    by_source = {}
    for t in tables.values():
        by_source[t["source"]] = by_source.get(t["source"], 0) + 1
    print(f"{len(tables)} tables {by_source} -> {OUT}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
