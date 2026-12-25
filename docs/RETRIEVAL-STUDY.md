# Quality against latency

**Decision:** hybrid search, at most 6 lexical terms, 50 candidates from each side, no reranking.

40 queries over 95,053 chunks, October 2026. Each query ran twice and the median was kept. Times are in
milliseconds and include about 15 ms of query encoding.

| Setup | nDCG@10 | Recall@10 | Laptop p50 / p95 | Server A p50 / p95 | Server B p50 / p95 |
|---|---|---|---|---|---|
| Dense only | 0.578 | 0.601 | 198 / 227 | 431 / 483 | 514 / 556 |
| Lexical only, 6 terms | 0.417 | 0.427 | 84 / 532 | 88 / 549 | 134 / 820 |
| Hybrid, 12 terms | 0.602 | 0.634 | 282 / 766 | 573 / 1,248 | 964 / 2,194 |
| **Hybrid, 6 terms** | **0.599** | **0.631** | **283 / 758** | **340 / 805** | **999 / 1,830** |
| Hybrid, 4 terms | 0.588 | 0.625 | 278 / 768 | 319 / 744 | 952 / 1,532 |
| Hybrid, 6 terms, 20 candidates | 0.594 | 0.625 | 286 / 799 | 338 / 1,349 | 932 / 1,720 |

Server A is a container with 2 cores and 1.5 GB; server B has 1 core and 700 MB. Both ran on an Apple
arm64 laptop, not on real server hardware. Server B is too slow for an agent that gives up after 2 s.

## What I got wrong the first time

**I measured the wrong search path.** My first study reported 4 to 6 ms for dense search and suggested it
for anything latency-sensitive. That copy of the code was using the approximate index, while the team's
code used exact search. Measured properly, dense search takes about 200 ms on the laptop and 400 ms on
server A. Its advantage over hybrid is less than a factor of two, not a hundred.

**I almost reported noise as a speed-up.** On server A, 6 terms looks 35 % faster than 12 at p95. On the
laptop the two are equal, p95 differs by 30 to 60 % between runs, and setups that ran later had a warmer
cache. I kept 6 terms because the query is simpler and quality is unchanged: in the first study the
difference was -0.001 nDCG, with a 95 % interval of -0.004 to +0.001.

**A larger corpus seemed to make search worse.** nDCG fell from 0.60 to 0.52 when the corpus grew from 22
to 246 sources. The labels only covered the first 22, so good new passages counted as errors. After
labelling new hits for 17 queries, the score returned to 0.60. Those labels were written while looking
at results, which favours the system, so they still need an independent check.

## Other choices tested

These come from the first study. Quality is comparable; its latency figures are not.

| Change from hybrid with 12 terms | nDCG difference | 95 % interval |
|---|---|---|
| Dense only | -0.028 | -0.057 to +0.001 |
| 6 terms | -0.001 | -0.004 to +0.001 |
| 4 terms | -0.012 | -0.025 to -0.002 |
| 20 candidates instead of 50 | -0.015 | -0.035 to -0.002 |
| Rerank the top 10 | +0.017 | -0.028 to +0.068 |
| Rerank the top 20 | -0.008 | -0.062 to +0.048 |

An interval that includes zero means that no difference was shown, not that there is none.

## Next

- Have someone else check the labels, grow the set to more than 100 queries, and keep a held-out part.
- Rewrite the lexical query. It ranks every chunk that contains any term, which causes the slow tail.
- Run dense and lexical search in parallel, and measure on an x86 server.
- Improve paraphrased questions, configuration questions and interview questions, which are the weakest.

## Reproduce

```bash
python -m rag.eval.studies.serving_latency_matrix
python -m rag.eval.studies.fusion_fix_eval
python -m rag.eval.studies.term_coverage
```

These need the built index. The first study's one-off script is not in this repository.
