"""Run the minimal prior-auth graph on the toy corpus, with SQLite checkpoints.

    uv run python scripts/run_toy.py --thread-id demo-1 \\
        "Lumbar MRI after 8 weeks of back pain despite physical therapy"
    uv run python scripts/run_toy.py --thread-id demo-2 --crash-after-retrieve "Lumbar MRI ..."
    uv run python scripts/run_toy.py --thread-id demo-2      # resumes demo-2 and finishes

A thread with an unfinished checkpoint (after a crash or a killed process) is
resumed; the request argument is then not needed. Add --fake to use a scripted
model (no API key, no cost), --fake-grade no for the not-relevant path, and
--fake-delay 10 to have time to kill a run.
Real runs read ANTHROPIC_API_KEY / MODEL_NAME from .env and never print the key.
Each run writes traces/<run_id>.jsonl.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from prior_auth.graph_min import (
    BM25,
    CHECKPOINT_DB,
    DEFAULT_MODEL,
    CrashAfterRetrieve,
    build_graph,
    load_corpus,
    run,
    sqlite_checkpointer,
)
from prior_auth.tracing import Tracer

PLACEHOLDER = "your-key-here"


def real_client():
    import anthropic
    from dotenv import load_dotenv

    load_dotenv()
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key or key == PLACEHOLDER:
        sys.exit(
            "ANTHROPIC_API_KEY is missing or still the placeholder. Set it in .env, or use --fake."
        )
    return anthropic.Anthropic()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("request", nargs="?", help="prior-auth request (omit when resuming)")
    parser.add_argument("--thread-id", required=True)
    parser.add_argument(
        "--crash-after-retrieve",
        action="store_true",
        help="raise right after the retrieve node's checkpoint is saved",
    )
    parser.add_argument("--fake", action="store_true", help="scripted model: no API key, no cost")
    parser.add_argument(
        "--fake-grade", choices=["yes", "no"], default="yes", help="fake model's grade reply"
    )
    parser.add_argument(
        "--fake-delay", type=float, default=0.0, help="seconds per fake model call (to kill a run)"
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--db", type=Path, default=CHECKPOINT_DB)
    parser.add_argument("--traces-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.fake:
        from prior_auth.fake_model import FakeAnthropic

        client = FakeAnthropic(grade_reply=args.fake_grade, delay=args.fake_delay)
    else:
        client = real_client()
    model = args.model or os.environ.get("MODEL_NAME", DEFAULT_MODEL)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    tracer_kw = {"traces_dir": args.traces_dir} if args.traces_dir else {}
    tracer = Tracer(
        run_id=f"{args.thread_id}-{stamp}",
        task_id=args.thread_id,
        agent_name="graph_min",
        config={"model": model, "fake": bool(args.fake)},
        scenario="toy",
        **tracer_kw,
    )

    with sqlite_checkpointer(args.db) as saver:
        graph = build_graph(saver)
        config = {"configurable": {"thread_id": args.thread_id}}
        before = graph.get_state(config)
        if before.next:
            done = [d["id"] for d in before.values.get("retrieved", [])]
            print(
                f"Resuming thread {args.thread_id!r} at {list(before.next)} "
                f"(retrieve already done: {done})"
            )
        elif before.values:
            print(f"Thread {args.thread_id!r} already finished; starting a new run on it.")
        outcome = "unknown"
        try:
            state = run(
                graph,
                args.thread_id,
                args.request,
                client=client,
                tracer=tracer,
                index=BM25(load_corpus()),
                model=model,
                crash_after_retrieve=args.crash_after_retrieve,
            )
        except CrashAfterRetrieve as e:
            outcome = "error"
            nxt = list(graph.get_state(config).next)
            print(
                f"CRASH: {e}. Checkpoint saved; next node {nxt}.\n"
                f"Resume with: uv run python scripts/run_toy.py --thread-id {args.thread_id}"
                + (" --fake" if args.fake else "")
            )
            return 1
        except ValueError as e:
            outcome = "error"
            print(e)
            return 2
        finally:
            tracer.run_end(outcome=outcome)
            print(f"(trace: {tracer.path})", file=sys.stderr)

    print("Retrieved:", [d["id"] for d in state.get("retrieved", [])])
    print("Relevant:", state.get("relevant"))
    print("Answer:\n" + state["answer"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
