import sqlite3

import pytest

from nl2sql.config import AgentConfig
from nl2sql.db import Database, build_schema_card
from nl2sql.tools.clinical_terms import parse_candidates
from nl2sql.tools.toolbox import Toolbox, openai_tool_schemas


@pytest.fixture()
def parts(tmp_path, monkeypatch):
    monkeypatch.setattr("nl2sql.db.introspect.CACHE_DIR", tmp_path / "cache")
    path = tmp_path / "t.db"
    con = sqlite3.connect(path)
    con.executescript(
        "CREATE TABLE d_icd_diagnoses (icd_code TEXT PRIMARY KEY, long_title TEXT);"
        "INSERT INTO d_icd_diagnoses VALUES ('4561', 'esophageal varices without mention of bleeding'),"
        " ('4560', 'esophageal varices with bleeding'), ('4019', 'unspecified essential hypertension');")
    con.close()
    db = Database(f"sqlite:///{path}")
    return db, build_schema_card(db, use_cache=False)


def names(config):
    return [t["function"]["name"] for t in openai_tool_schemas(config)]


def test_tool_hidden_unless_flag_on():
    assert "clinical_terms" not in names(AgentConfig())
    on = names(AgentConfig(clinical_terms=True))
    assert "clinical_terms" in on and on[-1] == "final_answer"


def test_candidates_checked_against_column(parts):
    db, schema = parts
    tb = Toolbox(db, schema, AgentConfig(clinical_terms=True),
                 term_expander=lambda term, kind: (["esophageal varices", "oesophageal varix"], ""))
    res = tb.call("clinical_terms", {"term": "esoph varice", "kind": "diagnosis",
                                     "table": "d_icd_diagnoses", "column": "long_title"})
    assert res.ok
    assert set(res.data["found"]) == {"esophageal varices"}
    assert "esophageal varices with bleeding" in res.text


def test_disabled_without_flag_and_robust_to_failures(parts):
    db, schema = parts
    assert not Toolbox(db, schema).call("clinical_terms", {"term": "x", "kind": "drug"}).ok

    def boom(term, kind):
        raise RuntimeError("term model down")
    res = Toolbox(db, schema, AgentConfig(clinical_terms=True), term_expander=boom).call(
        "clinical_terms", {"term": "x", "kind": "drug"})
    assert not res.ok and "term model down" in res.text


def test_parse_candidates_tolerates_fences_and_dupes():
    text = 'Sure:\n```json\n{"candidates": ["Metoprolol", "metoprolol", " lopressor "], "note": "beta blocker"}\n```'
    assert parse_candidates(text) == (["Metoprolol", "lopressor"], "beta blocker")
