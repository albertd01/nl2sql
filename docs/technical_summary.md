# nl2sql — technical summary

*Status: 2026-09-15. Repository: https://github.com/albertd01/nl2sql*

## In short

- **Starting point:** the M3 paper connects LLMs to MIMIC-IV through an MCP server. We had reproduced its EHRSQL evaluation with open models via OpenRouter.
- **Goal:** a **general** natural-language-to-SQL agent for any database, built as a demo, compared across three OpenRouter models at their highest served precision.
- **What we built:**
  - a read-only database layer with automatic schema discovery,
  - six agent tools, including value lookup, SQL validation and a structured final answer,
  - our own tool-calling loop with switchable behaviors,
  - an evaluation harness (MIMIC-IV/EHRSQL plus BIRD mini-dev, execution match, LLM judge, error labels, paired significance tests),
  - a recorded demo page,
  - a live demo in Open WebUI with the tools served over MCP.
- **Baseline result:** Gemma 4 31B was the best model overall. It led on BIRD, where the difference was significant against DeepSeek, and was 4–10× faster than the others.
- **Experiments:** of five agent changes, only refined answerability rules clearly helped (8 questions fixed, 0 broken). The recommended configuration reaches BIRD 77.8%, MIMIC answerable 83.3% and MIMIC refusals 83.3% on the dev split (baseline: 76.5 / 81.7 / 76.7).

---

## 1. Background: the M3 paper

**M3** ("M3: Conversational LLMs Simplify Secure Clinical Data Access, Understanding, and Analysis", [arXiv 2507.01053](https://arxiv.org/html/2507.01053), [rafiattrach/m3](https://github.com/rafiattrach/m3), MIT license) makes the MIMIC-IV clinical database queryable in natural language:

- **Protocol:** an **MCP (Model Context Protocol) server** exposes MIMIC-IV to any MCP-capable chat client, such as Claude Desktop or LM Studio.
- **Tools (version 0.1.5, as evaluated):**
  - generic: `get_database_schema`, `get_table_info`, `execute_mimic_query`;
  - MIMIC-specific helpers: `get_icu_stays`, `get_lab_results`, `get_race_distribution`.
- **Backends (0.1.5):**
  - SQLite for the MIMIC-IV demo, built by `m3 init mimic-iv-demo` from PhysioNet's CSVs;
  - BigQuery for full MIMIC-IV.

  Newer M3 versions moved to DuckDB/Parquet.
- **Query safety:** keyword-based validation in the server (only SELECT and PRAGMA; blocklist of write keywords). Optional OAuth2.
- **Agent loop:** belongs to the chat client; M3 only provides tools.
- **Evaluation:** questions from **EHRSQL 2024** ([glee4810/ehrsql-2024](https://github.com/glee4810/ehrsql-2024)) on the MIMIC-IV demo database:
  - 100 answerable questions, answers assessed by humans against gold answers;
  - unanswerable questions, classified as correctly abstained, SQL-backed mismatch, general-knowledge answer, or other;
  - published model results include Claude Sonnet 4 and gpt-oss-20B (the latter locally in LM Studio).

**The idea we took from it:** an LLM that can inspect a schema and run SQL through tools can answer database questions conversationally. The hard parts are knowing how values are stored, getting logic right (joins, time, ties), and **recognizing when the data can't answer the question**.

## 2. Where we started: the M3 reproduction (`m3_repro`)

Before this project we had reproduced the paper's evaluation:

- **Harness:** `scripts/agent_harness.py` loads M3's MCP server (pinned `m3-mcp==0.1.5`, SQLite backend) directly in Python and drives it with OpenRouter models through a custom tool-calling loop. The model marks its final query with a `FINAL_SQL:` line.
- **Data:**
  - `answerable.json` (100 questions), `unanswerable.json` (100), `answerable_tiecheck.json` (17 "top-N" questions with ties);
  - `db/mimic_iv.sqlite`, the EHRSQL 2024 database (see §9).
- **Scoring:** an LLM judge (`score.py`) using the paper's criteria; `summarize.py` computes Wilson confidence intervals.

Results we had (full runs):

| Model | Answerable | Unanswerable, correctly declined |
|---|---|---|
| DeepSeek V4.1 Flash | 83.0% | 80.0% |
| Gemma 4 31B | 77.0% | — |
| Gemma 4 26B-A4B | 66.0% | 74.0% |
| Claude Sonnet 4 | 52.6% — not reliable: 38 harness/run errors | — |

**Tie-check subset (17 questions):** an explicit "include ties" hint raised Gemma 4 31B from 35% to 65% and DeepSeek V4.1 Flash from 29% to 53%.

**Lessons carried over:**
1. **Ties in "top N" questions are a major error source.**
2. **Wrong refusals** are mostly confident SQL answers, not answers from general knowledge.
3. **The agent guesses values** (codes, titles) instead of looking them up.

## 3. Goal and decisions

| # | Decision | Chosen | Why / consequence |
|---|---|---|---|
| D1 | Scope | **General agent** for any database, not MIMIC-only | Needs automatic schema discovery and dialect handling; generality tested with BIRD |
| D2 | Audience | **Demo** | Priorities: visible tool calls, clear answers, simple setup |
| D3 | Models | **OpenRouter**: Gemma 4 31B, Qwen 3.8 27B, DeepSeek **V4 Flash** (explicitly not V4.1) | Hosted, cheap, comparable |
| D4 | Precision | **Not quantized**: highest precision served, no fallback | Gemma bf16 (Venice, Novita, later Crusoe); Qwen bf16 (DeepInfra only, very slow); DeepSeek has no bf16 endpoint, so fp8. Requests fail visibly instead of silently degrading |
| D5 | Experiments | **Gemma only** for Milestone 3; Qwen and DeepSeek dropped for now | Gemma best overall and fastest; Qwen's single bf16 provider was far too slow |
| D6 | Comparison against M3's own tools | **Skipped for now** | Would show what our tools add beyond the paper's setup; possible later |
| D7 | Tie scoring | **Strict** (extra tied rows count as wrong) | EHRSQL and BIRD disagree on ties (§6.4) |
| D8 | Demo | **Simple**: 3–4 prompts showing the tool calls and output; recorded page on MIMIC-IV | A full experiment UI was too much; recording makes the page reliable |
| D9 | Live UI | **Open WebUI**, out of the box, tools over MCP | LM Studio ruled out: local models only (Gemma 31B doesn't fit a 16 GB M4); OpenRouter only via a community plugin |
| D10 | Publishing | Public GitHub repo `albertd01/nl2sql`, **MIT**, GitHub noreply email | Colleagues can clone it; no personal email exposed |
| D11 | Setup docs | README followable by **people or coding agents** | Headless end-to-end check, explicit expected outputs, troubleshooting |

## 4. How nl2sql works

### 4.1 Components

| Layer | File(s) | What it does |
|---|---|---|
| **Read-only DB access** | `db/connect.py` | SQLAlchemy URL → engine. **SQLite:** `file:...?mode=ro`, one connection per query (safe with concurrent agents). **Postgres:** `default_transaction_read_only=on` + `statement_timeout`. **MySQL:** read-only session + `max_execution_time`. SQL goes to the driver verbatim (no `:param` parsing). |
| **Schema cards** | `db/introspect.py` | Per table: columns, types, keys, row counts, 3 sample rows, and the **complete value set of low-cardinality text columns** (≤25 values within 20k scanned rows, e.g. `gender: ["m","f"]`). Cached by schema fingerprint. The full cards go into the prompt if ≤24k characters; otherwise an overview plus `describe_table`. |
| **Tools** | `tools/toolbox.py` | `list_tables`, `describe_table`, `search_values`, `check_sql`, `run_query`, `final_answer` (details below) |
| **SQL validation** | `tools/sql_check.py` | sqlglot parse in the right dialect; exactly one statement; SELECT/WITH only; no DML/DDL, `SELECT … INTO`, or risky functions (`pg_sleep`, `load_extension`, …); unknown tables/columns reported |
| **Agent loop** | `agent/loop.py` | OpenRouter chat completions (temperature 0, up to 16 turns); runs tool calls; one nudge if the model answers in plain text; replaces unparseable tool arguments in the history; records steps, tokens, cost and provider |
| **Prompts** | `agent/prompts.py` | Rules (facts only from queries, correct dialect, look up values, investigate empty results, decline when data is missing, give exact SQL) + reference time + schema; a chat variant for Open WebUI (no `final_answer`) |
| **Switches** | `config.py` | Experiment flags (§6.3). `recommended = abstain_rule_v2,force_final,self_check`, the default for `nl2sql ask` |
| **Models** | `agent/models.py` | Registry with OpenRouter provider pins: `{"quantizations": [...], "require_parameters": true}` |
| **Evaluation** | `eval/*` | Suites, gold checks, runner, scoring, labels, reports, run comparison (§5) |
| **MCP server** | `mcp_server.py` | The same 5 database tools (no `final_answer`) over MCP Streamable HTTP for chat UIs |
| **Live demo** | `openwebui/*` | `start.sh`, `stop.sh`, `configure.py` (Open WebUI preset), `check.py` (headless check) |
| **Recorded demo** | `demo/*` | `record.py` → `traces.json` → `build_page.py` + `template.html` → `sql_agent_demo.html` |

**Tool details:**
- **`search_values(table, column, term)`:** case-insensitive substring search, with `%`/`_` escaped. If nothing matches, fuzzy matching (rapidfuzz, letters and digits only, similarity ≥75, scores shown), so "acdc" finds "AC/DC". Table and column names come from the schema card, never from model text.
- **`run_query(sql)`:** validates, then executes with a timeout. Fetches at most 1,000 rows and shows 50. Flags empty results explicitly.
- **`final_answer(status, answer, sql)`:** ends the run with a structured result. `status` is `answered` or `unanswerable`.

**Safety:** two independent layers, the validator and a read-only connection. For shared Postgres/MySQL databases, also connect as a SELECT-only role.

### 4.2 nl2sql compared with M3

| Aspect | M3 (paper, 0.1.5) | nl2sql |
|---|---|---|
| Scope | MIMIC-IV only (BigQuery or SQLite demo) | Any SQLAlchemy database (tested: SQLite, Postgres), dialect-aware |
| Schema knowledge | Tools return schema and table info on request | Schema cards with keys, samples and **actual value sets**, in the prompt up front |
| Tools | schema, table info, execute query, 3 MIMIC-specific helpers | list/describe tables, **value lookup**, **SQL check**, run query, **structured final answer** |
| Query safety | Keyword-based checks in the server (SELECT, PRAGMA) | sqlglot parse-based validation **plus** read-only connections and timeouts |
| Agent loop | The chat client's (Claude Desktop, LM Studio, …) | **Our own loop**, with switches such as self-check and forced final answer; MCP mode for chat UIs |
| Output | Free text | `status` (answered/unanswerable) + answer + exact SQL, plus the full step trace |
| Declining | Left to the model | Explicit answerability rules (v2), measured |
| Models | Claude Sonnet 4, gpt-oss-20B (local) | Gemma 4 31B / Qwen 3.8 27B / DeepSeek V4 Flash via OpenRouter, precision-pinned |
| Evaluation | Human assessment, EHRSQL subset | Automated execution match + LLM judge + error labels; fixed dev/test splits; BIRD for generality; paired significance tests |

## 5. Evaluation method

**Suites** (`nl2sql eval prepare`): fixed, stratified splits (seed `20260915`). Tuning happens on **dev** only; **test** is untouched so far.

| Suite | Source | dev | test | Notes |
|---|---|---|---|---|
| `mimic` | EHRSQL questions from the M3 reproduction | 60 answerable (10 with ties) + 60 unanswerable | 40 + 40 | reference time 2100-12-31 23:59 |
| `bird` | BIRD mini-dev (Hugging Face canonical questions, SQLite databases) | 153 | 153 | stratified by database × difficulty; 194 in reserve; evidence hints passed (standard BIRD setting) |

**Gold checks** (`nl2sql eval check-gold`):
- **MIMIC:**
  - EHRSQL gold SQL uses SQLite's `current_time`, which has to be replaced with the benchmark's reference time.
  - After that, 99 of 100 queries reproduce their stored answers.
  - One stored answer contradicts its own SQL (stored 828, SQL gives 0.828 days). It's overridden, so the judge uses the executed result.
- **BIRD:** all 500 gold queries run (after the `:param` bug fix, §8).

**Scoring** (`nl2sql eval score`):
1. **Unanswerable questions** count as correct only if the agent returns `status = unanswerable`.
2. **EX (execution match):**
   - Run the gold SQL and the agent's final SQL, then compare the result *sets*: order and duplicates ignored, numbers to 4 significant figures, strings case-folded.
   - Extra columns are allowed if some choice of columns reproduces the gold result.
3. **LLM judge**, only when EX fails: **Claude Sonnet 5** (via OpenRouter) compares the answer text with the gold answer. It catches right answers with differently shaped SQL (yes/no, "April 2013" vs "04"). Explicit rules cover rounding and whole elapsed days (24.983 days → 24 or 25 accepted).
   - **Fixes:** the judge's token limit was raised from 400 to 4,000 with retries, after empty replies.
   - **Failed judge calls** are excluded, not counted as wrong.
4. **Error labels** (taxonomy v2), separate from verdicts:
   - Every label has a definition, and the labeler sees the gold SQL.
   - Answer errors: wrong filter value, wrong column/table, wrong join, time logic, aggregation, formula, ties/ordering, misread question, incomplete answer, questionable gold.
   - Refusal errors: substituted related field, nonexistent entity answered, advice/action answered, answered beyond the data, question seems answerable.

**Reports:** Wilson 95% intervals. `nl2sql eval compare A B` counts questions fixed and broken between two runs, with an exact McNemar test.

## 6. Milestones and experiments

### 6.1 Milestone 1 — core agent (smoke tests)

- **Chinook on Postgres:** "revenue of AC/DC and Led Zeppelin". All three models answered $15.84 and $86.13, confirmed with direct SQL.
- **MIMIC, 6 questions × 3 models:** all 18 answers matched the gold answers on manual review.
  - The first automatic check reported 9 of 18. The check was wrong: gold SQL still used the real `current_time`, and some correct results had a different shape.
  - That shaped the scorer design above.
- **Provider pins verified** on every request: Venice bf16, DeepInfra bf16, StreamLake fp8.

### 6.2 Milestone 2 — baseline (dev split, all flags off)

| | Gemma 4 31B | Qwen 3.8 27B | DeepSeek V4 Flash |
|---|---|---|---|
| BIRD answerable (153) — EX / **correct** | 71.9% / **76.5%** | 61.4% / 73.9% | 56.9% / 66.7% |
| MIMIC answerable (60) — EX / **correct** | 71.7% / 81.7% | 55.0% / 78.3% | 60.0% / **83.3%** |
| MIMIC unanswerable, correctly declined (60) | 76.7% | **85.0%** | 80.0% |
| MIMIC tie questions (10) | 40% | 40% | 50% |
| Median time per question | **~8 s** | 37–86 s (max 1,537 s) | ~35 s |
| Cost per question | $0.001–0.003 | ~$0.005 | ~$0.001 |
| Runs hitting the turn limit | 0 | 1 | 7 |

**Paired comparisons** (questions only one model got right):

| Pair | BIRD | MIMIC answerable | MIMIC refusals |
|---|---|---|---|
| Gemma vs Qwen | 14 vs 10, p=0.54 | 3 vs 1, p=0.63 | 1 vs 6, p=0.13 |
| Gemma vs DeepSeek | **21 vs 6, p=0.006** | 3 vs 4, p=1.0 | 2 vs 4, p=0.69 |

**Takeaways:**
- **Gemma was best overall:** best on BIRD, fastest, no failed runs.
- **Qwen was far too slow:** its single bf16 provider produced about 14 tokens/s on long runs.
- **DeepSeek and Qwen depend more on the judge** (14–19 accepted answers vs 6–7 for Gemma). They often answer correctly but in a different shape.
- **DeepSeek hit the turn limit** by searching endlessly on unanswerable questions, or by never calling `final_answer` after finding the answer.

### 6.3 Milestone 3 — agent changes (Gemma only, dev split)

**Method:** one switch per run, compared question by question against the baseline. An unchanged rerun flipped only **2 of 273** questions, so Gemma at temperature 0 is nearly deterministic and small differences are meaningful.

"Fixed / broken" counts questions compared with the baseline, per group:

| Run | What the switch does | BIRD | MIMIC answerable | MIMIC refusals | Verdict |
|---|---|---|---|---|---|
| rerun (no change) | — | 76.5→75.8 (0/1) | 81.7→81.7 (0/0) | 76.7→78.3 (1/0) | noise ≈ 2 flips |
| `value_check` | Prompt rule + `run_query` warns when a filter value doesn't exist in its column | 77.8 (4/2) | 78.3 (0/2) | 80.0 (2/0) | **no** — the warning fired **once** in 273 runs |
| `force_final` | Warning at 4 turns left; the last turn may only call `final_answer` | 77.1 (2/1) | 81.7 (0/0) | 80.0 (2/0) | keep as a safeguard; Gemma didn't hit the limit in the baseline (it did 1–2× in the tie-rule and self-check runs) |
| `abstain_rule` (v1) | Answerability rules | 78.4 (3/0) | 81.7 (0/0) | 76.7 (3/3) | superseded: "patient 5364 doesn't exist" was answered as "no records" |
| `tie_rule` | "Top N includes ties" (DENSE_RANK) | 73.2 (3/8) | 83.3 (1/0) | 78.3 (1/0) | **no**: MIMIC tie questions stayed at 4/10; BIRD broke where gold picks one tied row |
| `self_check` + `tie_check` | Final SQL re-run before accepting: fails? empty? tie cut by LIMIT? | 75.2 (3/5) | 80.0 (0/1) | 75.0 (0/1) | tie warnings fired 19×: 3 fixed, 4 broken |
| **`abstain_rule_v2`** | v2: missing data → decline, never use a stand-in column; nonexistent entity → decline; advice/actions → decline; "no matching rows" still an answer | **78.4 (3/0)** | **83.3 (1/0)** | **83.3 (4/0)** | **yes**: 8 fixed, 0 broken (p≈0.008 across all questions) |
| **combined (recommended)** | `abstain_rule_v2` + `force_final` + `self_check` (no tie warnings) | **77.8 (3/1)** | **83.3 (1/0)** | **83.3 (4/0)** | adopted as the default |

**Error labels after the switch to taxonomy v2** (Gemma baseline):
- **BIRD:** wrong column/table 6, wrong filter value 6, aggregation 5, join 4, incomplete answer 4, questionable gold 2.
- **MIMIC false answers to unanswerable questions:** substituted related field 8, advice/action answered 3, answered beyond the data 2.

**Lesson:** the v1 labels (bare names, no definitions) had made "wrong_value" look like the top error. It really meant "any wrong result value". Only 1 of 17 cases was a filter-value error. That misreading is why `value_check` targeted an error that barely existed.

### 6.4 Ties: why there's no single rule

- **EHRSQL gold answers include every row tied at the cutoff** (DENSE_RANK). BIRD gold answers usually cut ties with `LIMIT`, keeping one arbitrary row. Example: three events tie for "lowest cost", and only November counts as correct.
- **Consequence:** any fixed tie rule loses on one benchmark.
- **Decision:** strict scoring (D7). For the demo, the better experience would be to *mention* ties rather than silently choose a convention (not built yet).

## 7. Demos

### 7.1 Recorded demo page
- **What:** `demo/sql_agent_demo.html` shows four questions, each with its numbered tool calls, the SQL, what came back, the answer and the result table. Also published as a private claude.ai artifact.
- **Recording:** Gemma with the recommended configuration.

**Prompts and verified answers:**

| Question | Shows | Answer |
|---|---|---|
| How many female patients were admitted through the ER? | "ER" and "female" are stored as `'emergency room'` and `'f'` | 24 patients |
| Which 5 lab tests were performed most often? | Join with the dictionary table, ranking | glucose 1,113 · chloride 1,004 · sodium 1,001 · hemoglobin 985 · hematocrit 982 |
| Average ICU stay for patients with atrial fibrillation? | Finds all 11 ICD-9/10 codes, then date arithmetic | 4.09 days (17 stays) |
| Phone number of the doctor who treated patient 10004235? | Declines: no such data | declined |

**Considerations:**
- **A dropped prompt:** "How many patients have type 2 diabetes?" was dropped. Gemma answered 8, but the correct answer is 31, because ICD-9 spells it "type ii" and substring search can't bridge that. This is a real **value-lookup gap**: no synonym or abbreviation expansion.
- **The atrial fibrillation answer was better than my check:** Gemma's 4.09 days used all 11 codes, while my first check used only the exact title (2.86 days).

### 7.2 Live demo (Open WebUI)

**How it works:**
- **Open WebUI** (v0.11.3, installed with `uv tool install --python 3.11 open-webui`) is the chat UI and runs the tool loop.
- **Tools:** `nl2sql mcp` serves the 5 database tools over MCP (Streamable HTTP, port 8765). They're registered through `TOOL_SERVER_CONNECTIONS`.
- **Login:** none; the demo runs locally only.

**`configure.py` creates the preset "SQL Agent · MIMIC-IV":**
- Gemma 4 31B, with the connection limited to that one model;
- the chat system prompt (`nl2sql prompt --chat`);
- native tool calling, with the MCP tools on by default;
- the four example questions;
- the bf16 provider pin, passed as `custom_params` into the OpenRouter request;
- **Open WebUI's own built-in tools switched off.**

**Why built-in tools are off:** Open WebUI adds about 27 tools (memory, notes, web search, …). With our 5 that made 32, and Venice rejects Gemma requests with more than 20 tool definitions. Every chat failed with "Provider returned error" until we found the cause by routing requests through a temporary logging proxy.

**Verified:**
- The provider pin reaches OpenRouter: an invalid precision value was rejected by OpenRouter's validation.
- All four demo questions give the same answers as the recording.

**Difference from the evaluated agent:** Open WebUI's loop has no self-check and no forced final answer, so answers can differ slightly.

**Operations:**
- `start.sh`:
  - checks the prerequisites;
  - refuses ports used by other programs;
  - starts both servers fully detached;
  - fails fast if a process dies;
  - waits for readiness and configures Open WebUI.
- `stop.sh` stops only the demo's own processes.
- `check.py` asks one question headlessly and exits 0 or 1, so a coding agent can confirm success.
- **Tested:** following the README from a fresh clone works end to end, including with `start.sh`'s output piped.

## 8. Engineering issues found and fixed

| Issue | Symptom | Fix |
|---|---|---|
| iCloud-synced project folder | `import nl2sql` failed: iCloud marks `.venv` files hidden and Python 3.13 skips hidden `.pth` files | Virtual environment outside the project (`UV_PROJECT_ENVIRONMENT=~/.venvs/nl2sql`) |
| SQLAlchemy `text()` parameter parsing | `'12:30'` or `'_:%:__'` in SQL read as bind parameters; broke 3 BIRD gold queries and would have broken agent SQL | Driver-level execution with `no_parameters` |
| Malformed tool arguments | Gemma sometimes wrote invalid JSON; replaying it made providers return HTTP 400 for the rest of the run | Replace unparseable arguments with `{}` in the history; the error message stays for the model |
| Shared SQLite connection | Unsafe with concurrent agents | One connection per query (NullPool) |
| Fuzzy search | "acdc" matched "Motörhead" | Compare letters and digits only; cutoff 75; show scores |
| Judge | Empty replies (400-token limit); inconsistent rounding verdicts | 4,000 tokens + retries; explicit rounding rules |
| Memory | Background runs killed under system memory pressure (16 GB machine, browser using ~5 GB) | Scorer works question by question (peak 133 MB); runner releases finished results |
| Resume | Retried runs would have reused stale "failed" scores | Scores reused only if the run record is identical |
| Circular import | `nl2sql.tools` ↔ `nl2sql.agent` | Config moved to the top-level `nl2sql/config.py` |
| Postgres test server | Unix socket path too long in the temp folder | TCP on 127.0.0.1 |
| `start.sh` | Never returned when its output was piped (background servers kept the pipe open) | Launch servers fully detached (`< /dev/null > log 2>&1 &`, no subshell) |
| `stop.sh` | Would stop *any* program on ports 8080/8765 | Only stops processes belonging to the demo |

## 9. Data, licensing and safety considerations

**MIMIC-IV database provenance:**
- **Source:** `m3_repro/db/mimic_iv.sqlite` is **byte-for-byte identical** (SHA-256 `a26a6026…`) to `data/mimic_iv/mimic_iv.sqlite` in EHRSQL 2024 (commit `f9e1aa0`).
- **Reproducible:** rebuilding it from the MIMIC-IV Clinical Database Demo 2.2 (PhysioNet, ODbL) with EHRSQL's `preprocess.sh` (pandas 2.2.3, NumPy 1.26.4) gives identical contents in all 17 tables.
- **For colleagues:** `scripts/get_mimic_db.sh` downloads that pinned file and verifies the checksum; we don't redistribute it ourselves.
- **Upstream quirk:** the file contains a broken view `patient_treatment_response`, with a placeholder drug name.
  - It comes from EHRSQL 2024 itself, not from our runs. An earlier suspicion that a model created it was wrong.
  - Our schema discovery ignores views.

**Licenses:**
- MIMIC-IV demo: ODbL.
- EHRSQL 2024 repository: CC BY 4.0.
- M3: MIT.
- nl2sql: MIT.

**Full MIMIC-IV:** requires a PhysioNet data use agreement, which restricts sending data to third-party LLM APIs. Check PhysioNet's LLM guidance before connecting it. The demo database is open access.

**Benchmark noise:**
- **Hint vs. gold SQL:** BIRD gold SQL sometimes contradicts its own hint (bird-1482 divides by the 2012 value; the hint says 2013).
- **Questionable gold:** some gold answers look wrong (bird-1500).
- **Stored vs. executed answer:** one EHRSQL stored answer contradicts its SQL (overridden).

**Safety model:**
- **No writes:** read-only connections plus SQL validation.
- **Localhost only:** all demo services listen on 127.0.0.1.
- **API key:** read from `.env` (git-ignored) and never printed.
- **Committed data:** only demo traces; the benchmark files, run outputs and schema cache (which contains sample rows) are git-ignored.

## 10. Costs (OpenRouter)

| Item | Agent | Judge | Error labels | Total |
|---|---|---|---|---|
| Baseline, 3 models × 273 questions | $2.29 | $0.89 | $0.25 (Gemma only) | $3.43 |
| Milestone 3, 8 Gemma runs × 273 questions | $4.22 | $1.67 | $1.88 | $7.77 |
| **Total evaluation** | | | | **≈ $11.20** |

Smoke tests, demo recordings and live checks cost cents. A demo question costs about $0.002.

## 11. Limitations and open items

- **Test split not run yet.** All numbers are on dev; run test once on the final configuration.
- **Value lookup has no synonyms or abbreviations** ("type 2" vs "type ii", brand vs generic drug names).
- **Ties:** strict scoring; ideally the agent/UI mentions ties explicitly.
- **Other models:** Qwen and DeepSeek weren't re-evaluated with the new configuration. Qwen's bf16 provider is too slow for live use.
- **Open WebUI's loop** lacks our self-check and structured status, so its results aren't directly comparable to the evaluation.
- **M3 tool comparison** (same models, M3's tools vs ours) is still open.
- **BIRD is scored more leniently** than the official leaderboard (projection, rounding, judge), so numbers aren't comparable with it.
- **Platforms:** the demo scripts target macOS/Linux; a first start on a clean machine takes longer (Open WebUI downloads components).

---

## 12. Architecture sketches (PlantUML)

### 12.1 Components

```plantuml
@startuml nl2sql-components
!theme plain
skinparam componentStyle rectangle
left to right direction

actor "User / colleague" as user

package "Live demo (localhost)" {
  component "Open WebUI\n(chat UI + tool loop)\n:8080" as owui
  component "nl2sql MCP server\n(Streamable HTTP)\n:8765" as mcp
}

package "nl2sql (Python)" {
  component "CLI\nask · eval · mcp · prompt" as cli
  component "Agent loop\n(agent/loop.py)" as agent
  component "Prompts + switches\n(prompts.py, config.py)" as prompts
  component "Model registry\n(provider pins)" as models
  component "Toolbox\nlist_tables · describe_table\nsearch_values · check_sql\nrun_query · final_answer" as toolbox
  component "SQL validator\n(sqlglot)" as validator
  component "Self-check" as selfcheck
  component "Schema cards\n(db/introspect.py)" as cards
  component "Read-only DB layer\n(db/connect.py)" as dblayer
  component "Evaluation\nsuites · runner · scoring\nlabels · report · compare" as evaluation
}

database "MIMIC-IV demo\n(EHRSQL 2024 SQLite)" as mimic
database "BIRD mini-dev\n(11 SQLite DBs)" as bird
database "Any SQLAlchemy DB\n(e.g. Chinook / Postgres)" as otherdb

cloud "OpenRouter" as openrouter {
  component "Gemma 4 31B (bf16)" as gemma
  component "Qwen 3.8 27B (bf16)" as qwen
  component "DeepSeek V4 Flash (fp8)" as deepseek
  component "Claude Sonnet 5\n(judge, error labels)" as judge
}

user --> owui : browser
user --> cli : terminal
owui --> gemma : chat + tool calls\n(provider pin)
owui --> mcp : MCP tool calls
mcp --> toolbox

cli --> agent
cli --> evaluation
evaluation --> agent : runs questions
evaluation --> judge : verdicts + labels
evaluation --> dblayer : gold SQL
agent --> prompts
agent --> models
models --> gemma
models --> qwen
models --> deepseek
agent --> toolbox
agent --> selfcheck
toolbox --> validator
toolbox --> cards
toolbox --> dblayer
cards --> dblayer
dblayer --> mimic
dblayer --> bird
dblayer --> otherdb
@enduml
```

### 12.2 One agent run (nl2sql's own loop)

```plantuml
@startuml nl2sql-agent-run
!theme plain
actor User
participant "CLI / eval runner" as cli
participant "Agent loop" as agent
participant "OpenRouter\n(Gemma 4 31B)" as llm
participant "Toolbox" as tools
participant "SQL validator" as validator
database "Read-only DB" as db

User -> cli : question
cli -> agent : run(question, config)
agent -> agent : system prompt =\nrules + schema cards + reference time
agent -> llm : messages + tool schemas
llm --> agent : search_values(admissions, admission_location, "emergency")
agent -> tools : search_values
tools -> db : LIKE lookup (fuzzy fallback)
db --> tools : "emergency room" (59 rows)
tools --> agent : stored values
agent -> llm : tool result
llm --> agent : run_query(sql)
agent -> tools : run_query
tools -> validator : check_sql
validator --> tools : ok
tools -> db : SELECT (timeout, row cap)
db --> tools : rows
tools --> agent : preview
agent -> llm : tool result
llm --> agent : final_answer(answered, answer, sql)
opt self_check: final SQL fails or returns no rows
  agent -> db : re-run final SQL
  agent -> llm : "review before finishing"
  llm --> agent : final_answer (fixed or confirmed)
end
agent --> cli : status, answer, sql, steps,\ntokens, cost, provider
note over agent
  max 16 turns; force_final: warning at 4 turns left,
  last turn may only call final_answer
end note
@enduml
```

### 12.3 Live demo with Open WebUI

```plantuml
@startuml nl2sql-openwebui
!theme plain
actor Colleague
participant "start.sh" as start
participant "Open WebUI\n:8080" as owui
participant "nl2sql MCP server\n:8765" as mcp
participant "OpenRouter\n(Gemma 4 31B, bf16)" as llm
database "mimic_iv.sqlite\n(read-only)" as db

== Setup ==
Colleague -> start : openwebui/start.sh
start -> mcp : nl2sql mcp --db sqlite:///data/mimic_iv.sqlite
start -> owui : open-webui serve\n(TOOL_SERVER_CONNECTIONS, no login)
start -> owui : configure.py: preset "SQL Agent · MIMIC-IV"\n(prompt, MCP tools, provider pin,\nbuilt-in tools off, example questions)

== Chat ==
Colleague -> owui : question
loop until the model answers
  owui -> llm : chat completion + 5 database tools
  llm --> owui : tool call (e.g. mimic_run_query)
  owui -> mcp : call tool
  mcp -> db : validated SELECT
  db --> mcp : rows
  mcp --> owui : tool result
end
llm --> owui : answer + SQL
owui --> Colleague : answer with expandable tool calls
@enduml
```

---

## Appendix: key commands

```bash
# Demo
scripts/get_mimic_db.sh && openwebui/start.sh
uv run --no-project --with httpx python openwebui/check.py
openwebui/stop.sh

# Agent
uv run nl2sql ask --db sqlite:///data/mimic_iv.sqlite --reference-time "2100-12-31 23:59:00" "question"
uv run nl2sql prompt --db sqlite:///data/mimic_iv.sqlite --chat

# Evaluation
uv run nl2sql eval prepare && uv run nl2sql eval check-gold
uv run nl2sql eval run runs/eval/NAME --split dev --models gemma --config recommended
uv run nl2sql eval score runs/eval/NAME && uv run nl2sql eval report runs/eval/NAME
uv run nl2sql eval compare runs/eval/baseline_dev runs/eval/NAME --model gemma
```
