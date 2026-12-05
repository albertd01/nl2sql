"""clinical_terms: a medical model proposes the standard terminology for a clinical phrase.

The SQL agent stays in charge of the query. This tool only answers "what might this be called in a
clinical database?" (ICD long titles, generic drug names, lab labels, abbreviations). The toolbox
then checks the candidates against a real column, so the agent only filters on values that exist.
Enabled by AgentConfig.clinical_terms; the term model is a separate ModelSpec (default: medgemma).
"""
from __future__ import annotations

import json
import re
from typing import Callable

TERM_SPEC = {
    "name": "clinical_terms",
    "description": (
        "Ask a medical terminology model how a clinical phrase (diagnosis, procedure, drug, lab test, "
        "specimen, organism) is written in standard clinical vocabulary: ICD long titles, generic drug "
        "names, lab test labels, abbreviations and synonyms. Give table and column to get only the "
        "candidates that actually occur in that column. Use it for lay, abbreviated or misspelled "
        "clinical terms before filtering on them."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "term": {"type": "string", "description": "The clinical phrase as it appears in the question"},
            "kind": {"type": "string", "enum": ["diagnosis", "procedure", "drug", "lab", "specimen", "organism", "other"]},
            "table": {"type": "string", "description": "Optional: table to check the candidates against"},
            "column": {"type": "string", "description": "Optional: text column to check the candidates against"},
        },
        "required": ["term", "kind"],
    },
}

TERM_PROMPT = """You are a clinical terminology assistant for a hospital database (MIMIC-IV style: \
ICD-9/ICD-10 diagnosis and procedure long titles, generic drug names, lab test labels).

Give the ways the {kind} "{term}" is most likely written in such a database: the standard name, \
ICD long-title wording, generic and common brand names for drugs, abbreviations, and spelling \
variants. Short search strings work best (e.g. "esophageal varices", "varices", "metoprolol"). \
Do not give advice. Answer with JSON only:
{{"candidates": ["...", "..."], "note": "one short sentence, or empty"}}"""

MAX_CANDIDATES = 8


def parse_candidates(text: str) -> tuple[list[str], str]:
    """Candidates from the model's reply; tolerant of code fences and thinking text."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    seen, out = set(), []
    for c in data.get("candidates") or []:
        c = str(c).strip()
        if c and c.lower() not in seen:
            seen.add(c.lower())
            out.append(c)
    return out[:MAX_CANDIDATES], str(data.get("note") or "")


def make_expander(client, model) -> Callable[[str, str], tuple[list[str], str]]:
    """Returns expand(term, kind) -> (candidates, note), calling `model` through `client`."""
    def expand(term: str, kind: str) -> tuple[list[str], str]:
        prompt = TERM_PROMPT.format(term=term, kind=kind or "clinical term")
        data = client.chat(model, [{"role": "user", "content": prompt}], tools=None, max_tokens=1500)
        return parse_candidates(data["choices"][0]["message"].get("content") or "")
    return expand
