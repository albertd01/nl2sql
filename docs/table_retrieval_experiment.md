# Table retrieval with small System-One models (MIMIC)

*Experiment run 2026-09-23/24; Jev and Needle 3 added 2026-09-24. Code: `experiments/table_retrieval.py`, `experiments/table_retrieval_closure.py`, `experiments/nagi_server.py`, `experiments/needle_retrieval.py`. Raw results: `runs/table_retrieval/`.*

## Question

Can a small, locally running **System-One model** pick the tables a text-to-SQL question needs from a large schema? A System-One model returns typed decisions with probabilities; it doesn't generate text. The motivation is the AKH project, whose schema will be very large. A small model like this would sit behind the `get_schema_context(question)` interface in akh-mini, so the large model only sees the relevant part of the schema.

## Summary

- **Jev (TypeSafe, via OpenRouter) reaches the target.** 96% full coverage at top 3 + join rule (4.3 of 17 tables), 97% at top 4, in about 0.4 s per question, for a few cents for the whole run. The best local model reached 89% (Qwen 3.5 2B).
- **Jev also tells answerable from unanswerable questions** (AUROC 0.95), which Laya could not (0.68).
- **Splitting the work between model and code is what works.** The small model finds the table the question is about. A rule in code adds the dictionary and join tables that table depends on. This was the biggest single improvement for every model.
- **Descriptions matter.** Adding a one-line description to each table card raised Laya from 68% to 88%.
- **Bigger models did better.** Among local models, Qwen 3.5 0.8B reached 85% and Qwen 3.5 2B 89%, with a much better ranking.
- **CPU speed is not representative.** On a 16 GB Mac, models from 2B up swap heavily. A realistic setup needs a GPU.

## Setup

**Data.** The 100 answerable questions of the MIMIC suite (`evals/suites/mimic.jsonl`, from EHRSQL), on the MIMIC-IV demo database with 17 tables. The **gold tables** are the tables each gold SQL query references, extracted with sqlglot, so no manual labelling was needed. Each question needs 1–5 tables.

**Task.** Every method scores all 17 tables for each question. A table is represented by a short **card**: name, columns, and optionally a one-line description. The descriptions were written from general MIMIC-IV documentation before looking at any question.

**Metric.** A missing table breaks the query; an extra table only costs tokens. So the headline metric is **full coverage**: the share of questions where *every* gold table was retrieved. "Tables kept" shows how much schema is passed on.

**Join rule.** A fixed rule in code (`table_retrieval_closure.py`) that adds tables derived from the schema's ID columns:

| Selected table has… | Rule adds |
|---|---|
| `itemid` | its dictionary (`labevents` → `d_labitems`; chart/input/outputevents → `d_items`) |
| `icd_code` | `d_icd_diagnoses` / `d_icd_procedures` |
| `stay_id` | `icustays` |
| (any patient-level query) | `admissions`, the table every EHRSQL query joins through |

**Models.**

| Model | Size | How it ran |
|---|---|---|
| [Laya Typed Decisions](https://huggingface.co/convaiinnovations/laya) | ~395M (ModernBERT-large) | [simple-jev](https://github.com/featherless-ai/simple-jev) server, CPU |
| Qwen 3.5 0.8B / 2B | 0.8B / 2B | simple-jev server, CPU, `float32` |
| [Nagi-Smol v0](https://github.com/nagisanzenin/nagi) | 421M (ModernBERT-large) | nagi SDK behind a small HTTP wrapper, CPU |
| [Needle 3](https://huggingface.co/Cactus-Compute/needle3) | 121M (8–29 MB file) | `cactus-needle` SDK 3.0.1, CPU; a function-calling model, see below |
| Keyword matching | – | word overlap between question and table card |
| [Jev 1.13](https://openrouter.ai/docs/guides/community/jev) (`typesafe/jev-1.13`) | not published | OpenRouter `/v1/systemone`, same API as simple-jev |
| Gemma 4 31B (reference) | 31B | OpenRouter; lists the needed tables itself |

Each small model gets one yes/no question per table, e.g. *"Is this table needed to write the SQL query that answers the request? `<card>`"*, with the user's question as the state. The tables are ranked by the answers, and the top *k* are kept.

Needle 3 returns function calls, not per-table probabilities, so it was tested two ways: **as a tool caller** (one no-argument tool per table; the tables it calls are the selection) and **as an embedder** (tables ranked by the similarity of Needle's embedding of the question and of each table card). A third form, one tool taking a list of tables, returned nearly all 17 tables every time and was dropped after 3 questions.

## Results

Full coverage, with the number of tables kept, all with the join rule applied:

| Model | Top 1 | Top 2 | Top 3 | Top 4 | Median tables to cover all gold |
|---|---|---|---|---|---|
| **Jev 1.13, with descriptions (yes/no as choice)** | **75%** (2.5) | **88%** (3.3) | **96%** (4.3) | **97%** (5.3) | **5** |
| **Jev 1.13, with descriptions (yes/no)** | **76%** (2.5) | **87%** (3.3) | **94%** (4.3) | **96%** (5.3) | **5** |
| Jev 1.13, name + columns only (yes/no) | 79% (2.6) | 90% (3.7) | 91% (4.7) | 95% (5.7) | 8 |
| Jev 1.13, table card as state ("swap") | 79% (2.5) | 88% (3.4) | 91% (4.2) | 95% (5.1) | 6 |
| Qwen 3.5 2B (yes/no as choice) | 71% (2.3) | 83% (3.5) | 87% (4.9) | 89% (6.1) | 5 |
| Laya, with descriptions (yes/no) | 63% (2.8) | 75% (4.5) | 82% (6.2) | 88% (7.8) | 10 |
| Laya, with descriptions (yes/no as choice) | 56% (2.7) | 76% (4.7) | 80% (6.2) | 85% (7.5) | 9.5 |
| Qwen 3.5 0.8B (yes/no as choice) | 44% (2.8) | 64% (4.6) | 78% (6.2) | 85% (7.8) | 11 |
| Laya, table card as state ("swap") | 40% (2.1) | 53% (3.7) | 63% (5.1) | 69% (6.3) | 9 |
| Laya, name + columns only | 43% (2.7) | 58% (4.2) | 60% (5.7) | 68% (6.8) | 13 |
| Needle 3, embeddings | 31% (2.4) | 42% (3.8) | 58% (5.3) | 67% (6.7) | 13 |
| Keyword matching | 33% (2.2) | 49% (3.7) | 55% (4.8) | 55% (5.8) | – |
| Nagi-Smol v0 (yes/no as choice) | 15% (1.6) | 20% (3.1) | 23% (4.6) | 28% (5.9) | 11 |
| Nagi-Smol v0 (yes/no) | 13% (2.0) | 15% (3.1) | 20% (4.2) | 22% (5.4) | 12 |
| Needle 3, tool calls (tables it called) | 33% (2.2) | | | | |
| *Gemma 4 31B, listing its own tables* | *100% (2.9)* | | | | |
| *Full schema* | *100% (17)* | | | | |

Without the join rule every method is far lower. For example, Jev with descriptions reached 40% at top 4 (86% with `admissions` added, 91% at top 8), Laya's best was 59% (top 8 plus `admissions`), and Gemma's list alone gave 33%, or 88% with `admissions` added. All 12 of Gemma's remaining misses were `icustays`.

**Median time per question:** Jev ~0.4 s (API; 6.8 s for the swap variant, which needs 17 requests), Laya ~1.0–1.3 s, Qwen 0.8B ~17 s, Qwen 2B ~27 s, Nagi-Smol ~8 s, Needle 3 ~53 ms (tool call) and ~6 ms (embedding), Gemma ~4.4 s (API). All small models ran on an Apple M4 CPU. The 2B figure is distorted by heavy swapping (14 GB of swap in use), and Nagi's by sharing the CPU with the 2B run.

**Answerable or not?** The models were also asked, over all 200 questions (100 answerable, 100 not), whether the schema can answer each one. Laya failed: AUROC 0.68, mean probability 0.55 for answerable vs 0.53 for unanswerable questions. Jev separated them well: AUROC 0.95, 82% accuracy at 0.5, mean 0.63 vs 0.14.

## Findings

1. **The small models find the main table but miss the structural ones.** Laya ranks the table a question is about near the top (`chartevents` 1.0, `prescriptions` 1.5, `labevents` 2.6 on average), but dictionaries and join tables near the bottom (`d_items` 12, `d_labitems` 11). The join rule covers exactly this weakness, because those tables follow from the schema's ID columns.
2. **Qwen 3.5 2B's ranking is clearly better.** It covers all gold tables within a median of 5 tables, against 9.5–13 for the other small models. It ranks join tables higher (`admissions` 3.7, `patients` 3.3, `icustays` 4.1), and its probabilities spread from 0.09 to 0.99, so they could be used as thresholds. Qwen 0.8B squeezed everything into 0.49–0.89.
3. **Table metadata is the cheapest improvement.** One-line descriptions took Laya from 68% to 88%. For AKH, curated descriptions and synonyms, which clinicians can review, are worth more than a slightly better model.
4. **The phrasing hardly matters for Laya.** Native yes/no and yes/no-as-choice were within 3 points. Putting the table card in the state ("swap") was worse.
5. **Jev fails in the opposite place to Laya.** It ranks dictionaries near the top (`d_items` 1.6, `d_labitems` 2.3) and misses mainly the join tables (`admissions` 5.2, `icustays` 6.4), which the join rule adds. Its probabilities span 0–0.99. Adding descriptions helped Jev less than Laya (95% → 96% at top 4) but cut the tables needed to cover all gold from 8 to 5.
6. **Needle 3 is fast but doesn't do this task.** As a tool caller it picks about one table per question, and one of the needed tables in only 55 of 100. Its confidence was 0.81 on average whether the pick was right or wrong, so it can't flag its own mistakes. Its embeddings (67% at top 4) beat keyword matching (55%) but not Laya (88%). Needle is built for small tool catalogues; 17 table tools with descriptions may already be too many for its context.
7. **Nagi-Smol v0 isn't usable here.** It scored below keyword matching and got the sanity check wrong (it preferred microbiology over prescriptions for a question about drugs). Its authors describe Smol as an unchanged v0; their stronger Nagi-Big was not tested.

## Caveats

- **The join rule was designed after seeing the errors on these same 100 questions.** It's derived from the schema, but its results are tuned, not independently tested. The descriptions were written before looking at any question.
- **One benchmark, one convention.** EHRSQL's gold SQL always joins through `admissions`, and "needed" follows that convention.
- **17 tables is small.** Here, sending the full schema (about 1,200 tokens) would be fine. The experiment tests the relevance judgement, not the pre-filter step a schema with hundreds of tables needs.
- **100 questions**, so differences of a few points are within noise.
- **Jev is a hosted model.** Questions and schema cards leave the machine (to OpenRouter and TypeSafe). For AKH that needs a data-protection check, or a self-hosted alternative; the model size isn't published.
- **simple-jev's yes/no ("noul") scoring is broken for Qwen.** It returns about 0.01 for everything, including "Is Mia's dog named Max?" with the answer in the state. That's why Qwen was asked each yes/no as a two-option choice, and why an earlier Qwen test in akh-mini was invalid.
- **Hardware limits.** The Apple GPU crashed on loading. Qwen 2B in `float32` doesn't fit in 16 GB alongside other processes. Nagi-Big (4B) needs about 16 GB of GPU memory.

## Not tested

- **Nagi-Big v3** (Qwen 3.5 4B with a trained decision adapter). It needs a CUDA GPU.
- **Large schemas and the pre-filter step**, e.g. MIMIC-IV with all its modules, or the AKH schema once it's available.

## Recommendation

The design works (small model for relevance, code for join and dictionary tables, curated descriptions): with Jev it reaches the ~95% target at 4–5 tables. Next steps, in order:

1. Test on a **schema with hundreds of tables**, including the pre-filter step (keyword or embedding search before the model). 17 tables is too small to prove the point.
2. Check on a **second benchmark** (e.g. the BIRD suite) so the join rule and descriptions are evaluated on questions they weren't tuned on.
3. Clarify whether **sending AKH questions and schema to a hosted API** is acceptable. If not, run a **4B-class model on a GPU** (Nagi-Big v3, Qwen 3.5 4B) on this setup as the self-hosted option.
4. For AKH, plan **fine-tuning on the schema's own vocabulary**. Labels come free from any set of questions with gold SQL.

## Reproduce

```bash
cd nl2sql
export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/nl2sql

# Laya: start simple-jev (see akh-mini/README.md), then
uv run python experiments/table_retrieval.py                        # all methods, incl. Gemma and the answerable check
uv run python experiments/table_retrieval_closure.py runs/table_retrieval/<run>

# Qwen: simple-jev with --model Qwen/Qwen3.5-2B --device cpu --dtype float32 --port 8001
AKH_S1_URL=http://127.0.0.1:8001 AKH_S1_MODEL=Qwen/Qwen3.5-2B \
  uv run python experiments/table_retrieval.py --methods choice_desc --tag qwen2b

# Jev via OpenRouter (uses OPENROUTER_API_KEY)
AKH_S1_URL=https://openrouter.ai/api AKH_S1_MODEL=typesafe/jev-1.13 AKH_S1_API_KEY=$OPENROUTER_API_KEY \
  uv run python experiments/table_retrieval.py --methods laya,laya_desc,laya_swap,choice_desc,coverage --tag jev

# Needle 3: own venv, SDK 3.0.1 (3.0.5 asks for an engine build the model repo doesn't have).
# items.json = tables, cards, descriptions, columns and the questions with gold tables, exported from table_retrieval.py
~/.venvs/needle/bin/python experiments/needle_retrieval.py runs/table_retrieval/<run>/items.json runs/table_retrieval/<run>

# Nagi-Smol: ~/.venvs/nagi/bin/python experiments/nagi_server.py --port 8003
AKH_S1_URL=http://127.0.0.1:8003 AKH_S1_MODEL=nagi-smol-v0 \
  uv run python experiments/table_retrieval.py --methods laya_desc,choice_desc --tag nagi-smol
```
