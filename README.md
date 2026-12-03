# prior-auth-policy-agent

[![CI](https://github.com/gowthams96/prior-auth-policy-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/gowthams96/prior-auth-policy-agent/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A utilization-management assistant that checks a synthetic clinical vignette
against CMS coverage criteria, cites the criteria it used, and recommends an
outcome, but never denies: a human reviewer always decides.

**Topics:** `rag` · `langgraph` · `prior-authorization` · `health-insurance`

> **No real patient data is used.** Vignettes are synthetic, the v0.1 policy
> corpus is 10 made-up toy paragraphs (`data/toy/`, each labeled
> `SYNTHETIC TOY POLICY`), and later versions will use public CMS documents only.

## Status: v0.1 is the minimal graph

v0.1 ships the minimal graph (retrieve → grade → answer) over the toy corpus,
with traced model calls and SQLite checkpoints that let a crashed or killed run
resume. The full design is **planned, not built yet**: the rewrite, check-criteria,
interrupt and output nodes, the CMS NCD corpus and index, the synthetic vignettes,
and the evals (see [Roadmap](#roadmap)).

## Architecture

**Built in v0.1** (`src/prior_auth/graph_min.py`):

```mermaid
flowchart LR
    S([start]) --> R[retrieve<br/>BM25, top 2]
    R --> G{grade<br/>traced model call:<br/>relevant? yes/no}
    G -->|yes| A[answer<br/>traced model call<br/>+ 'a human decides']
    G -->|no| E(["end: insufficient evidence"])
    A --> E2([end])
```

**Target graph (planned; dashed = not built):**

```mermaid
flowchart LR
    S([vignette]) --> R[retrieve]
    R --> G{grade}
    G -->|not relevant| W[rewrite query]
    W --> R
    G -->|relevant| C[check criteria]
    C --> I[interrupt:<br/>human review]
    I --> O[output:<br/>recommendation<br/>+ citations]
    classDef planned stroke-dasharray: 5 5,color:#777
    class W,C,I,O planned
```

- **State is checkpointed after every node.** It's saved to SQLite
  (`checkpoints/graph_min.sqlite`, via `langgraph-checkpoint-sqlite`) with
  `durability="sync"`. Run again with the same thread ID and the graph resumes
  from the last finished node.
- **Only a clear "yes" counts as relevant.** Any other grade reply ends with
  `insufficient evidence`.
- **The model never makes the decision.** Every answer ends with a fixed line:
  "This is a recommendation only, not a coverage decision. A human reviewer decides."
- **Every model call is traced.** It goes through `traced_model_call` in
  `src/prior_auth/tracing.py` and writes one JSON line to
  `traces/<run_id>.jsonl`, with tokens, cost and latency. `tracing.py` and
  `config/prices.yaml` are copied unchanged from
  [benefits-concierge-agent](https://github.com/gowthams96/benefits-concierge-agent)
  (commit `710664f`), and a test checks that `tracing.py` stays byte-identical.

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/gowthams96/prior-auth-policy-agent.git
cd prior-auth-policy-agent
uv sync
uv run pytest            # offline: fake model, no API key, no network
```

Run an example. `--fake` uses a scripted model, so there's no API key and no
cost:

```sh
uv run python scripts/run_toy.py --thread-id demo-1 --fake \
  "Lumbar MRI after 8 weeks of low back pain despite physical therapy"
uv run python scripts/run_toy.py --thread-id demo-2 --fake --fake-grade no \
  "Hearing aids for age-related hearing loss"     # grade says no -> insufficient evidence
```

Crash a run and resume it:

```sh
uv run python scripts/run_toy.py --thread-id demo-3 --fake --crash-after-retrieve "Lumbar MRI ..."
uv run python scripts/run_toy.py --thread-id demo-3 --fake    # "Resuming thread 'demo-3' at ['grade']"
```

To kill a real process instead, add `--fake-delay 10` and press Control + C
about 5 seconds in, after startup and `retrieve` have finished. Then rerun with
the same `--thread-id`.

For real model calls (Claude, `claude-haiku-5-5` by default), copy the env file
and set your key, then run without `--fake`:

```sh
cp .env.example .env     # set ANTHROPIC_API_KEY; MODEL_NAME is optional
```

**Not available yet.** These commands don't exist in v0.1 (see [Roadmap](#roadmap)):

| Step | Status |
|---|---|
| Fetch CMS NCDs | not built: no fetch script or NCD corpus yet |
| Build the index | not built: v0.1 indexes the toy corpus in memory (BM25) |
| Run the evals | not built: no vignettes or eval harness yet |

## Results

No eval exists yet. Every cell below is a placeholder until an eval run's
numbers are pasted in; none of these values have been measured.

| Build | Metric | Value | 95% CI | n |
|---|---|---|---|---|
| TBD — paste from eval run | TBD | TBD | TBD | TBD |

## Limitations

- **Synthetic data only.** Vignettes (when added) are synthetic. The v0.1 corpus
  is 10 made-up toy policy paragraphs, not real CMS or payer policy.
- **Not medical advice**, and not for real patients.
- **Never a coverage decision.** The agent recommends, and a human reviewer
  decides. It has no deny path, and every answer says so.
- **Small corpus.** v0.1 has 10 toy paragraphs. The planned CMS NCD corpus will
  also be small, so retrieval can miss the relevant policy.
- **Simple retrieval and grading.** Retrieval is plain BM25 with no query
  rewrite yet. The relevance grade is a single yes/no model call, and only a
  clear "yes" passes.
- **No criteria check and no human-review step yet.** The v0.1 answer is a
  drafted recommendation, not a criterion-by-criterion check.

## Roadmap

- **Rewrite node:** reformulate the query when retrieved text isn't relevant.
- **Check-criteria node:** check each coverage criterion against the vignette,
  with citations.
- **Interrupt node:** a human-review step (LangGraph interrupt) before output.
- **Output node:** a structured recommendation with citations.
- **CMS NCD corpus:** a fetch script and a persistent index.
- **Synthetic vignettes and an eval harness:** with confidence intervals, to fill
  in the Results table.

## Development

- **CI.** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs
  `uv sync --locked`, `ruff check`, `ruff format --check` and `pytest` on every
  push and pull request, with no secrets and no real model calls.
- **Tests run offline.** An autouse fixture in `tests/conftest.py` fails any
  test that opens a network connection. Tests use `FakeAnthropic`, including a
  resume across two separate processes.
- **Secrets stay out of git.** `.env`, `traces/*` and `checkpoints/` are
  git-ignored. Never commit an API key.

## License

[MIT](LICENSE)
