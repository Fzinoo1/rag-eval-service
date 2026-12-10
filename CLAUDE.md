# rag-eval-service

Hybrid-retrieval RAG service over UK private-renting guidance (`corpus/`), with an evaluation harness, input and output guardrails, a FastAPI surface and an MCP server. Python 3.11+.

## Layout

- `src/rag_service/pipeline.py`: the one answer path (screen, retrieve, answer, leak check). The API, the MCP server and the eval harness all call it. Change behaviour here, not in a caller.
- `src/rag_service/mcp_server.py`: MCP tools (`search_guidance`, `ask_guidance`, `check_question`, `list_documents`).
- `src/rag_service/prompts/v1.md`, `v2.md`: versioned system prompts. Eval results record the version and a hash.
- `eval/`: quality set, adversarial set, offline baseline.

## Commands

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest -q
rag-ingest && rag-eval --extractive --baseline eval/baseline.offline.json   # offline gate, no API key
rag-mcp                                                                   # MCP server on stdio
```

## Rules

- Run ruff and pytest before every commit. A hook in `.claude/settings.json` blocks `git commit` if they fail.
- Never edit an existing prompt file. A prompt change is a new file (`v3.md`) and a new eval run, so old results stay comparable.
- Never update `eval/baseline.offline.json` to make CI pass. Only update it when a change improves a metric, and say which metric in the commit message.
- Guardrail patterns must keep `false_block_rate` at 0.0 on the adversarial set. Legitimate look-alikes (e.g. "Is it illegal for a landlord to harass a tenant?") must still be answered.
- Never read, print or commit `.env`. The API key lives there only.
- Nothing may print to stdout in `mcp_server.py`: stdout carries the MCP protocol. Log to stderr.
- British English in docs and user-facing text.

## Reviewing a pull request

Check, in this order:
1. Does every answer still go through `pipeline.ask`, and does anything that only searches call `screen()` first (as `search_guidance` does)? Skipping either skips the guardrails.
2. Do tests cover the change, including a refusal case if it touches input handling?
3. Would any eval metric get worse? If the PR changes retrieval, prompts or guardrails, ask for the eval output.
4. Secrets, stdout in the MCP server, and prompt files edited in place.
