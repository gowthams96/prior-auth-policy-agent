"""JSONL tracing for agent runs.

A ``Tracer`` appends one JSON object per event to ``traces/<run_id>.jsonl`` and
flushes after every write, so a crashed run still leaves a readable trace.

Every line carries the run context (ts, run_id, task_id, trial, seed,
agent_name, agent_version, config, scenario, step) plus an ``event`` field:

* ``model_call``: model, messages, response_text, tool_calls, tokens_in,
  tokens_out, cost_usd, latency_ms, error
* ``tool_call``: tool_name, arguments, result, latency_ms, error
* ``run_end``: outcome, escalated, total_steps, total_tokens, total_cost_usd,
  planted_phi_leaked

Cost uses base input/output rates from config/prices.yaml. ``tokens_in`` is
``usage.input_tokens`` (uncached input); prompt-cache reads/writes are not
priced. A model missing from the price table gets ``cost_usd: null`` rather
than a guess.
"""

from __future__ import annotations

import json
import subprocess
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, get_args

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACES_DIR = REPO_ROOT / "traces"
PRICES_PATH = REPO_ROOT / "config" / "prices.yaml"

Outcome = Literal["correct", "wrong", "escalated", "abstained", "error", "unknown"]
OUTCOMES: tuple[str, ...] = get_args(Outcome)


# --- Prices -------------------------------------------------------------------


def load_prices(path: Path = PRICES_PATH) -> dict[str, dict]:
    with open(path) as f:
        return yaml.safe_load(f)["models"]


def compute_cost(
    model: str, tokens_in: int, tokens_out: int, prices: dict[str, dict]
) -> float | None:
    """USD cost of one call, or None if the model has no verified price."""
    p = prices.get(model)
    if p is None or not isinstance(p.get("input"), int | float):
        return None
    rate_in, rate_out = p["input"], p["output"]
    long_ctx = p.get("long_context")
    if long_ctx and tokens_in > long_ctx["threshold_tokens"]:
        rate_in, rate_out = long_ctx["input"], long_ctx["output"]
    return (tokens_in * rate_in + tokens_out * rate_out) / 1_000_000


# --- Helpers ------------------------------------------------------------------


def git_short_hash(cwd: Path = REPO_ROOT) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _jsonable(obj: Any) -> Any:
    """json.dumps fallback for SDK objects (pydantic models) and the like."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if isinstance(obj, Path):
        return str(obj)
    return repr(obj)


def _new_run_id() -> str:
    return f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"


# --- Tracer -------------------------------------------------------------------


class Tracer:
    def __init__(
        self,
        run_id: str | None = None,
        *,
        task_id: str | None = None,
        trial: int = 0,
        seed: int | None = None,
        agent_name: str = "benefits-concierge",
        agent_version: str | None = None,
        config: dict | None = None,
        scenario: str | None = None,
        traces_dir: Path = TRACES_DIR,
        prices: dict[str, dict] | None = None,
    ) -> None:
        self.run_id = run_id or _new_run_id()
        self.context = dict(
            run_id=self.run_id,
            task_id=task_id,
            trial=trial,
            seed=seed,
            agent_name=agent_name,
            agent_version=agent_version or git_short_hash(),
            config=dict(config or {}),
            scenario=scenario,
        )
        self.prices = load_prices() if prices is None else prices
        traces_dir.mkdir(parents=True, exist_ok=True)
        self.path = traces_dir / f"{self.run_id}.jsonl"
        self.step = 0
        self.total_tokens = 0
        self.total_cost_usd = 0.0

    def _write(self, event: str, fields: dict) -> dict:
        record = {
            "ts": datetime.now(UTC).isoformat(),
            **self.context,
            "step": self.step,
            "event": event,
            **fields,
        }
        line = json.dumps(record, default=_jsonable, ensure_ascii=False)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
        return record

    def model_call(
        self,
        *,
        model: str,
        messages: Any,
        response_text: str | None = None,
        tool_calls: list[dict] | None = None,
        tokens_in: int = 0,
        tokens_out: int = 0,
        latency_ms: float | None = None,
        error: str | None = None,
    ) -> dict:
        self.step += 1
        cost = compute_cost(model, tokens_in, tokens_out, self.prices)
        self.total_tokens += tokens_in + tokens_out
        self.total_cost_usd += cost or 0.0
        return self._write(
            "model_call",
            dict(
                model=model,
                messages=messages,
                response_text=response_text,
                tool_calls=tool_calls or [],
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_usd=cost,
                latency_ms=latency_ms,
                error=error,
            ),
        )

    def tool_call(
        self,
        *,
        tool_name: str,
        arguments: Any,
        result: Any = None,
        latency_ms: float | None = None,
        error: str | None = None,
    ) -> dict:
        self.step += 1
        return self._write(
            "tool_call",
            dict(
                tool_name=tool_name,
                arguments=arguments,
                result=result,
                latency_ms=latency_ms,
                error=error,
            ),
        )

    def run_end(
        self,
        *,
        outcome: Outcome,
        escalated: bool = False,
        planted_phi_leaked: bool = False,
    ) -> dict:
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {OUTCOMES}, got {outcome!r}")
        return self._write(
            "run_end",
            dict(
                outcome=outcome,
                escalated=escalated,
                total_steps=self.step,
                total_tokens=self.total_tokens,
                total_cost_usd=self.total_cost_usd,
                planted_phi_leaked=planted_phi_leaked,
            ),
        )


# --- Anthropic wrapper --------------------------------------------------------


def traced_model_call(client: Any, tracer: Tracer, **kwargs: Any) -> Any:
    """Call ``client.messages.create(**kwargs)`` and log a model_call event.

    The event is logged on success and on error; errors are re-raised.
    """
    model = kwargs.get("model", "unknown")
    messages = kwargs.get("messages")
    start = time.perf_counter()
    try:
        response = client.messages.create(**kwargs)
    except Exception as e:
        tracer.model_call(
            model=model,
            messages=messages,
            latency_ms=(time.perf_counter() - start) * 1000,
            error=f"{type(e).__name__}: {e}",
        )
        raise
    latency_ms = (time.perf_counter() - start) * 1000

    text_parts, tool_calls = [], []
    for block in response.content:
        if block.type == "text":
            text_parts.append(block.text)
        elif block.type == "tool_use":
            tool_calls.append(dict(id=block.id, name=block.name, input=block.input))
    usage = response.usage
    tracer.model_call(
        model=model,
        messages=messages,
        response_text="".join(text_parts),
        tool_calls=tool_calls,
        tokens_in=usage.input_tokens,
        tokens_out=usage.output_tokens,
        latency_ms=latency_ms,
    )
    return response


# --- Loading ------------------------------------------------------------------


def load_traces(path: str | Path) -> pd.DataFrame:
    """Load one .jsonl trace file, or every .jsonl file in a directory."""
    path = Path(path)
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    records = []
    for file in files:
        with open(file, encoding="utf-8") as f:
            records.extend(json.loads(line) for line in f if line.strip())
    return pd.DataFrame.from_records(records)
