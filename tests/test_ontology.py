import json
import sqlite3

from nl2sql.agent.prompts import build_system_prompt
from nl2sql.config import AgentConfig
from nl2sql.db import Database, build_schema_card
from nl2sql.ontology import render

SNAP = {"terms": [{"name": "Lab Event", "description": "A lab result.", "synonyms": ["blood work"],
                   "tables": ["labevents"], "related": ["Patient"],
                   "columns": [{"column": "row_id", "name": "Row ID", "description": "Row id.",
                                "references": ["cost.event_id"]}]}]}


def test_render_lists_terms_columns_and_links():
    text = render(SNAP)
    assert "## Lab Event (table labevents)" in text
    assert "Synonyms: blood work" in text
    assert "- row_id: Row id. Linked to cost.event_id." in text


def test_prompt_includes_ontology_only_with_flag(tmp_path, monkeypatch):
    from nl2sql.ontology import _load
    _load.cache_clear()
    monkeypatch.setattr("nl2sql.db.introspect.CACHE_DIR", tmp_path / "cache")
    p = tmp_path / "o.json"
    p.write_text(json.dumps(SNAP))
    monkeypatch.setenv("NL2SQL_ONTOLOGY", str(p))
    con = sqlite3.connect(tmp_path / "t.db")
    con.executescript("CREATE TABLE labevents (row_id INTEGER PRIMARY KEY, valuenum REAL);")
    con.close()
    schema = build_schema_card(Database(f"sqlite:///{tmp_path / 't.db'}"), use_cache=False)
    assert "Semantic layer" not in build_system_prompt(schema, config=AgentConfig())
    assert "## Lab Event" in build_system_prompt(schema, config=AgentConfig(ontology=True))
