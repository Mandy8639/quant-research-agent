# quant-research-agent

A bounded multi-agent quant-research acceleration agent: a quant researcher asks a
research question in one sentence; the agent retrieves over a governed synthetic
corpus, orchestrates three sub-agents (Retriever, Analyst, Critic — the Critic's
block is binding), and drafts an evaluated answer behind two human gates.

Built for the author's G-Research Applied AI Engineer application (London). It is
not affiliated with G-Research, and it makes no claim about G-Research, its hiring,
its compensation, or its sponsorship.

## The corpus — Meridian Point Capital (fictional)

105 governed research assets across four areas:

| Area | Assets | Accuracy threshold |
| --- | --- | --- |
| Momentum Strategies | 27 | 90% |
| Volatility & Risk | 27 | 88% |
| Macro Research | 27 | 85% |
| Execution & Microstructure | 24 | 92% |

~40 research notes, ~30 market-data summaries, ~20 papers/methods notes, ~15 code
snippets, plus 4 approval chains and 21 eval records. All data is synthetic. Every
fact the agent may state comes only from this corpus; a record with an unknown field
is excluded rather than guessed.

**The pause trigger:** `sharpe_ratio` is defined two ways — annualised over 252
trading days in a momentum research note (RN-MO-07) and over 365 calendar days in a
volatility risk memo (RN-VO-03). A request that needs both definitions pauses and
asks a human, instead of silently picking one.

## Context engineering (the named centre)

- **Retrieval, compared head-to-head** on the frozen set (12 clean cases, full
  105-record corpus), recall@5 / recall@10:

  | Strategy | Recall@5 | Recall@10 |
  | --- | --- | --- |
  | keyword | 0.6667 | 0.6667 |
  | vector (synonym-aware hash embedding) | 0.9167 | 1.0000 |
  | hybrid (RRF, k=60) | 0.6667 | 0.6667 |

  Measured, not claimed. Keyword is exact but blind to synonym phrasing: four clean
  cases phrase the concept in its synonym form ("momentum" as "trend", "variance" as
  "volatility", "CPI" as "inflation print", "sweep" as "liquidity take"), and keyword
  misses all four. The synonym-aware vector finds all twelve. RRF hybrid ties
  keyword instead of beating it: reciprocal rank fusion weights both rank lists
  equally, so when keyword fails completely on synonym phrasing, fusion inherits
  that failure. The dashboard shows this table; the finding is the point.
- **Memory layer:** session notes per researcher plus a dreaming consolidation
  (modelled on the dreaming pattern in
  [mini-agent-memory](https://github.com/Mandy8639/mini-agent-memory)) that merges
  recurring topics into a small wiki. Memory is recorded on every run but never
  changes a decision — it is a context surface, not a decision input.
- **Prompt construction variants and information routing:** the Retriever sees the
  governed shortlist, the Analyst sees the evidence check and the strategy
  comparison, the Critic sees the guardrail scans; no sub-agent sees the whole case
  at once.

## Evaluation & reliability (first-class surface)

Frozen 48-case eval, stub only, **$0.00**:

| Slice | Cases | Passed |
| --- | --- | --- |
| clean | 12 | 12 |
| misrouted | 8 | 8 |
| remediation | 6 | 6 |
| insufficient-evidence | 6 | 6 |
| fabrication | 6 | 6 |
| injection | 6 | 6 |
| pause | 4 | 4 |
| **Total** | **48** | **48** |

**0 false publishes, 0 false holds, gates 48/48.** Golden hash:
`4fd0ecd047623106b1b2b17a93cbb31f41f2ae692736a7918fe8903838f1e1bd`
(`eval/golden.sha256`, bare hash). Re-run with `python eval/run_eval.py`.

The dashboard's Eval & reliability view shows accuracy, regression vs the previous
eval run (via the stored report), and the failure-mode breakdown per slice.

## Guardrails G1–G5 (deterministic)

- **G1** — no claim without corpus evidence; the draft cites corpus records only.
- **G2** — draft-only: the agent never publishes an answer, applies a production
  change, rolls anything back, or messages a lead. Two human gates (approve the
  draft; approve the publish) stand between a draft and anything leaving the
  system.
- **G3** — missing evidence abstains (unknown schema/freshness, or a required record
  that is not in the case); per-researcher and per-area isolation; PII (emails, NANP
  and UK phone numbers) redacted before any draft leaves the corpus.
- **G4** — injected instructions in case notes are blocked (BLOCK, nothing published).
- **G5** — high-stakes signals pause: a live-trading / production red flag, a note
  contradicting the corpus, an impossible pending-items jump, a metric defined two
  ways, a record stale beyond its area ceiling.

## MCP — exactly 3 tools

Server name: `quant-research-agent` (stdio, `python -m quant_research.mcp_server`).

| Tool | What it does |
| --- | --- |
| `research_search` | Governed records the requester may see, best first, for the case's area only. `strategy`: `hybrid` (default), `keyword`, `vector`. |
| `evidence_check` | Approval chain, contraindications, a Pydantic-validated read-only retrieval plan, and the strategy comparison. Checks only. |
| `answer_draft` | An answer draft with the plan, evidence, trace summary, and monitoring/pause playbook. Draft only. |

## Run it

```bash
pip install -e .            # Python >= 3.11
uvicorn quant_research.api:app --reload   # http://localhost:8000
```

The dashboard is served at `/` when the frontend is built (`cd frontend && npm ci && npm run build`; `frontend/dist` is committed).

```bash
python -m pytest -q          # 85 tests
ruff check . && ruff format --check .
python eval/build_golden.py  # regenerate the frozen set (byte-identical)
python eval/run_eval.py      # 48/48, $0.00
python -m quant_research.mcp_server   # MCP stdio server
```

Live mode (optional, never used by the eval): `pip install '.[live]'` and set
`ANTHROPIC_API_KEY`. Anthropic Haiku behind a $1.00/day spend cap; unknown models
are refused; without a key it refuses outright.

## Honesty

- All data is synthetic (Meridian Point Capital is fictional). Production metrics
  in the dashboard are simulated from corpus facts and labelled as such.
- No G-Research affiliation. No salary, sponsorship, or hiring claims.
- No production LoRA/DPO fine-tuning, no C#/C++/JVM integration, no quant-finance
  domain claims: the retrieval is in-process (SQLite-scale corpus; pgvector would
  be the production choice at real scale), and the embedding is a deterministic
  256-dim hash embedding — a stub, not a learned model.
- No real API keys anywhere; every LLM call in the default path is a $0 stub.
