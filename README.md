# IntelliHire RAG

The retrieval engine behind **IntelliHire**, an AI technical interviewer built by a student team at
NUS-ISS in 2026. The interviewer asks follow-up questions about a candidate's own projects. For that
it needs passages it can cite, a clear signal when the knowledge base has nothing useful, and a
guarantee that one candidate's résumé never reaches another candidate's interview.

- **Corpus:** 246 openly licensed sources, 95,053 chunks, with licence, version and permalink on each.
- **Search:** bge-m3 vectors and PostgreSQL full-text search, merged with weighted reciprocal rank
  fusion (RRF).
- **Honest answers:** every result carries a confidence level. A technology name that appears nowhere
  in the corpus is reported as "no evidence" instead of returning look-alike passages.
- **Small servers:** queries are encoded by an int8 ONNX model in 0.78 GB of memory, without PyTorch.

> **My part.** I built the RAG and knowledge engine in this repository. The interview agent, backend
> and frontend belong to the team project and are not included. See [Scope](#scope).

## Architecture

**Building the index**

```mermaid
flowchart LR
  S["sources.yaml<br/>246 sources,<br/>licence rules"] --> L["Loaders<br/>git, arXiv, HF,<br/>web, Wikipedia"]
  L --> C["Clean and chunk<br/>per-format profiles"]
  C --> E["bge-m3 embedding<br/>PyTorch"]
  E --> V[("PostgreSQL<br/>vectors")]
  C --> T[("PostgreSQL<br/>full-text index")]
```

**Answering a query**

```mermaid
flowchart LR
  Q["Query, role,<br/>candidate id"] --> A["Access scope<br/>fails closed"]
  A --> D["Dense search<br/>int8 ONNX encoder"]
  A --> X["Lexical search<br/>up to 6 terms"]
  D --> F["Weighted RRF"]
  X --> F
  F --> K["Confidence<br/>low, medium, high"]
  K --> R["Chunks with source,<br/>version and licence"]
```

## Results

Measured on 40 hand-written queries over the full 95,053-chunk index. Latency is end to end, including
query encoding, in a PostgreSQL 14 container limited to 2 cores and 1.5 GB on an Apple arm64 laptop.

![Quality against latency for five search setups](docs/img/quality-latency.png)

| Setup | nDCG@10 | Recall@10 | p50 ms | p95 ms |
|---|---|---|---|---|
| Dense only | 0.578 | 0.601 | 431 | 483 |
| Lexical only | 0.417 | 0.427 | 88 | 549 |
| Hybrid, up to 12 terms (before) | 0.602 | 0.634 | 573 | 1,248 |
| **Hybrid, up to 6 terms (chosen)** | **0.599** | **0.631** | **340** | **805** |
| Hybrid, up to 4 terms | 0.588 | 0.625 | 319 | 744 |

Hybrid search scores 0.021 above dense search. With only 40 queries, that gap is
[not statistically certain](docs/RETRIEVAL-STUDY.md#other-choices-tested). Hybrid is still the choice,
because exact names need the lexical side.

Cutting the lexical query from 12 terms to 6 cost 0.003 nDCG here. The p95 fell from 1,248 to 805 ms
in this run, but **I do not count that as a proven speed-up**: on the development machine both setups
take about the same time (766 and 758 ms), and p95 moves by 30 to 60 % between runs.

### Finding rare names

A teammate noticed that a query about TeaCache returned passages about PagedAttention with medium
confidence. An embedding model places an unknown name near something similar, and dense search had
twice the weight of lexical search, so correct exact matches were pushed out of the top 10. The fix
raises the lexical weight only when an identifier matches word for word **and** dense search is unsure.

| Check | Before | After |
|---|---|---|
| Rare identifiers with a matching chunk in the top 10 | 91 of 120 | **118 of 120** |
| nDCG@10 on 10 identifier queries | 0.553 | **0.647** |
| Invented names reported as low confidence | 11 of 15 | **15 of 15** |
| Off-topic queries reported as low confidence | 16 of 22 | 18 of 22 |
| nDCG@10 on the 40 main queries | 0.599 | 0.599 |

Always boosting exact matches finds all 120 rare identifiers, but it lowers the main score to 0.567,
because common names such as PostgreSQL then outrank better passages.

### Encoding queries without PyTorch

| | PyTorch bge-m3 | int8 ONNX |
|---|---|---|
| Peak memory | 2.05 GB or more | **0.78 GB** |
| Hybrid nDCG@10 (earlier 16,379-chunk index) | 0.595 | 0.594 |
| Mean cosine similarity to the PyTorch vector | 1 | 0.989 |

Identifier queries lose a little (0.640 to 0.623 on 10 queries). Every variant I tried is in the
[encoder report](rag/data/reports/encoder-onnx-int8-20261015.md).

## Keeping candidates apart

A résumé chunk can only be returned to its owner. The rule is enforced at several independent points:

1. A database constraint rejects a candidate chunk without an owner, and an owner on any other chunk.
2. Without a candidate id, the candidate namespace is removed before any SQL is built.
3. The SQL builder raises an error if it is asked for candidate chunks without an owner.
4. The retriever and the adapter each check the owner of every row again before returning it.

The tests cover two candidates, an SQL injection attempt and a deliberately leaky backend. The
remaining gap is that roles are enforced in Python, so anyone holding the database password can read
everything. Row-level security is the next step.

## Run it

```bash
pip install -r rag/requirements.txt                 # includes PyTorch
cp rag/.env.example rag/.env                        # local development defaults
docker compose -f rag/docker-compose.yml up -d      # PostgreSQL 17 + pgvector
python -m rag.cli migrate

# Start with one small source; `all --priority P0` builds the core set.
python -m rag.cli all --source paper-pagedattention-vllm
python -m rag.cli embed --source paper-pagedattention-vllm
python -m rag.cli index --source paper-pagedattention-vllm
python -m rag.cli search "How does PagedAttention reduce fragmentation?" --role question_planner
```

The corpus, the vectors and the ONNX model are not in Git. They are rebuilt from `sources.yaml` and
[`encoder_manifest.json`](rag/data/encoder_manifest.json).

## Tests

```bash
pip install pytest pytest-asyncio ruff
pytest
```

Database tests run against a real PostgreSQL in a throwaway database, and skip when none is running.
Tests that need the built corpus or the ONNX model skip without them.

## Limits

- The relevance labels are a draft written by one person, partly from looking at search results.
- 40 queries is a small set. The confidence thresholds were fitted on the same queries, with no
  held-out check.
- A manual check of 40 random top results found 30 good, 8 partial and 2 not covered. Six of the eight
  partial ones still had medium or high confidence, so confidence is not proof of relevance.
- Nothing was timed on an x86 server.
- Some sources allow non-commercial use only. Check the licences in `sources.yaml` before reusing a
  corpus built from them.

## Where to look

| Path | What it holds |
|---|---|
| `rag/loaders/`, `profiles.py`, `chunking.py` | Fetching, cleaning and chunking |
| `rag/index/` | Schema, migrations, embedding, ONNX build and encoder |
| `rag/retrieval/` | Access scope, SQL, fusion, confidence |
| `rag/adapter.py` | Async interface used by the interview agent |
| `rag/eval/`, `rag/data/eval/`, `rag/data/reports/` | Metrics, tuning, query sets, raw reports |
| [`docs/DESIGN.md`](docs/DESIGN.md) | Design decisions and configuration |
| [`docs/RETRIEVAL-STUDY.md`](docs/RETRIEVAL-STUDY.md) | Quality and latency study, including what I got wrong |

## Scope

This is my own part of a team repository, extracted with these changes: teammates' code and internal
documents are left out, the five shared interface types are restated in `rag/contracts.py`, three tests
that needed the team's agent were dropped, and the documents were rewritten. AI coding assistants were
used during development.

No licence has been chosen yet, so please ask before reusing the code.
