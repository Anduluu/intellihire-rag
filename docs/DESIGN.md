# Design notes

## Corpus

`rag/data/sources.yaml` is the registry. Each source records its licence, which files to include, how
to clean them, and why it was ingested or skipped.

| | Sources | Chunks |
|---|---|---|
| First index | 22 | 16,379 |
| After batch 1: web, DevOps, security, data | | 64,250 |
| After batch 2: mobile, vision, games, testing, embedded, LLM training | 246 | 95,053 |

- **Licences.** No-derivatives, proprietary and unlicensed material is registered as
  `reference_only: true` and never chunked. A test enforces this. Non-commercial licences are accepted,
  because the corpus served a private coursework project.
- **Versions.** Every chunk links to a commit, revision or dated snapshot, so a citation still points
  at the text that was indexed.
- **Quality checks.** Tests over the built chunks reject raw HTML, unbalanced code fences and unpinned
  links. `python -m rag.residue` counts leftover markup.

Batch 2 is listed source by source in [corpus-batch2.md](corpus-batch2.md).

## Search

**Dense search is exact.** After the corpus grew to about 64,000 chunks, PostgreSQL switched to the
approximate HNSW index, and top-10 overlap with the exact result fell to 0.93 on average and 0.2 on some
short queries. Index scans are therefore turned off for the dense query. This should be revisited near
300,000 chunks.

**Lexical search uses the `simple` configuration.** Without stemming or stop words, technical names
survive. An English configuration was tested and removed.

**Fusion is weighted RRF:** dense weight 2, lexical weight 1, k = 10. These values came from a 162-point
grid. The best setup won on the tuning queries, but its leave-one-out nDCG was 0.577, so the tuned score
is optimistic. The lexical weight rises from 1 to 3 in two cases:

- a code-like name matches word for word and the best dense similarity is below 0.62; or
- the best dense similarity is below 0.50 and one chunk contains every query term.

**Reranking is off.** A cross-encoder over the top 10 scored 0.017 higher, but the 95 % interval was
-0.028 to +0.068, and it needs PyTorch on the server.

## Confidence

Search always returns something, even for an unrelated question, so each call also reports a level.

| Level | Meaning |
|---|---|
| `low` | No good evidence in this corpus. It never means that a claim is false. |
| `medium` | Usable, but should be corroborated. |
| `high` | Words match and dense similarity is at least 0.62. |

A result is `low` when the best dense similarity is below 0.55 (0.45 if an identifier matches word for
word), or when a code-like name in the query appears in no chunk at all.

## Query encoder

| `RAG_ENCODER` | Runtime | Use |
|---|---|---|
| `torch` (default) | sentence-transformers | Development, and the only option that embeds the corpus |
| `onnx-int8` | onnxruntime, tokenizers, NumPy | Serving queries on a small CPU machine |

The int8 model is made from the official bge-m3 ONNX export at the same revision as the index:

```bash
python -m rag.cli encoder build-onnx       # 2.3 GB download, about 3.5 GB of memory
python -m rag.cli encoder verify --smoke   # hashes, reference vectors, latency and memory
```

Build it on a workstation and copy `rag/data/models/` to the server. On a serve-only install, run
`python -m rag.index.encoder_commands verify --smoke` instead. Similarity must be at least 0.97.

The index records which model produced its vectors. A query encoder made from another model or revision
is refused, and an int8 encoder can never write vectors into the index.

The chosen recipe uses unsigned 8-bit weights and activations, which avoids an overflow problem on older
x86 processors. Seven recipes were compared on the same 40 queries, so part of the choice is luck.

## Adapter behaviour

`RAGAdapter.retrieve()` is async and runs the database work in a thread.

- No result, an empty query, or a candidate request without an id returns an empty list.
- A database failure, a model mismatch or a forbidden namespace raises an error. It is never turned into
  an empty result, so the caller can tell "nothing found" from "search is broken".
- The database cancels a statement after 2.5 seconds, so an abandoned call cannot run forever.
- Returned text is marked `untrusted`, because it comes from third parties.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `RAG_DATABASE_URL` | from `rag/.env` | PostgreSQL connection. A general `DATABASE_URL` is ignored on purpose. |
| `RAG_ROLE` | `question_planner` | Decides which namespaces can be read |
| `RAG_ENCODER` | `torch` | `torch` or `onnx-int8` |
| `RAG_ENCODER_THREADS` | `2` | Threads for the ONNX encoder |
| `RAG_ENCODER_MODEL_DIR` | `rag/data/models/bge-m3-onnx-int8` | Where the ONNX files are |
| `RAG_ENCODER_VERIFY` | `true` | Check file hashes at start-up |
| `RAG_RERANK` | `false` | Rerank the top 10; needs PyTorch |
| `RAG_POOL_MIN`, `RAG_POOL_MAX` | `1`, `4` | Database connections |
| `RAG_STATEMENT_TIMEOUT_MS` | `2500` | Limit for one statement |
| `RAG_DROP_LOW_CONFIDENCE` | `false` | Return nothing instead of low-confidence chunks |
| `RAG_CRAWLER_CONTACT` | not set | Contact shown to websites when fetching sources |

The full list is in `rag/settings.py`.
