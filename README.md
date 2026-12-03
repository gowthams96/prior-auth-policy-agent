# prior-auth-policy-agent

A prior-authorization assistant built with LangGraph. It retrieves coverage-policy
text, checks whether it's relevant, and drafts a recommendation that cites the
policy. **It never denies.** Every answer is a recommendation, and a human decides.

Only public CMS documents and synthetic data are used. There is no real patient
data. The toy corpus in `data/toy/` is 10 made-up policy paragraphs, each
labeled `SYNTHETIC TOY POLICY`.

## Minimal graph (`src/prior_auth/graph_min.py`)

```mermaid
flowchart LR
    S([start]) --> R[retrieve<br/>BM25, top 2]
    R --> G{grade<br/>traced model call:<br/>relevant? yes/no}
    G -->|yes| A[answer<br/>traced model call<br/>+ 'a human decides']
    G -->|no| E(["end: insufficient evidence"])
    A --> E2([end])
```

- **Checkpoints after every node.** State goes to SQLite
  (`checkpoints/graph_min.sqlite`, via `langgraph-checkpoint-sqlite`) with
  `durability="sync"`, so a crashed or killed run resumes from the last finished
  node when it's run again with the same thread ID.
- **Only a clear "yes" counts as relevant.** Anything else is not relevant, so
  the run ends with `insufficient evidence` rather than an answer.
- **Every model call is traced.** Each one goes through `traced_model_call` in
  `src/prior_auth/tracing.py` and writes one JSON line to
  `traces/<run_id>.jsonl`. `tracing.py` and `config/prices.yaml` are copied
  unchanged from
  [benefits-concierge-agent](https://github.com/gowthams96/benefits-concierge-agent)
  (commit `710664f`), and a test checks that `tracing.py` stays byte-identical.

## Quickstart

```sh
uv sync
uv run pytest                     # offline, fake model, no API key
cp .env.example .env              # then set ANTHROPIC_API_KEY for real runs
uv run python scripts/run_toy.py --thread-id demo-1 \
  "Lumbar MRI after 8 weeks of low back pain despite physical therapy"
```

Add `--fake` to use a scripted model, with no key and no cost. Use
`--fake no` to see the "insufficient evidence" path.

### Crash or kill a run, then resume it

```sh
# Simulated crash: raises right after retrieve's checkpoint is saved
uv run python scripts/run_toy.py --thread-id demo-2 --crash-after-retrieve "Lumbar MRI ..."
# Same thread ID, no request: resumes at 'grade' and finishes
uv run python scripts/run_toy.py --thread-id demo-2
```

Or kill a real run with Ctrl+C or `kill -9`. With `--fake --fake-delay 10` you
have time to kill it during `grade`. Then rerun with the same `--thread-id`.
The script prints `Resuming thread 'demo-2' at ['grade'] (retrieve already
done: [...])`.
