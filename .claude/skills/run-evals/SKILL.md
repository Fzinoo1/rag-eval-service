---
name: run-evals
description: Run the RAG evaluation suite (offline gate, adversarial set, optional Claude v1 vs v2 comparison) and report the results against the baseline. Use when asked to run evals, check a change for regressions, or compare prompt versions.
---

# Run the evals

1. Make sure the index exists: `rag-ingest`.
2. Offline gate, always (no API key needed):
   `rag-eval --extractive --baseline eval/baseline.offline.json --out eval/results/offline.json`
   Exit code 1 means a metric got worse than the baseline by more than the tolerance. Report which metric and by how much. Do not change the baseline to make it pass.
3. If the user asks for Claude results and `ANTHROPIC_API_KEY` is set in the environment (check with `test -n "$ANTHROPIC_API_KEY"`, never by reading `.env`):
   - `rag-eval --prompt v1 --judge --out eval/results/claude-v1.json`
   - `rag-eval --prompt v2 --judge --baseline eval/results/claude-v1.json --out eval/results/claude-v2.json`
   These calls cost money. Say so and confirm before running them.
4. Report a table with one row per metric: hit@k, MRR, fact recall, faithfulness, abstain rate, block rate, false block rate, and the judge score when present. Columns: baseline, this run, change. Put any metric that got worse first.
5. End with one line: pass or fail, and the single most important reason.
