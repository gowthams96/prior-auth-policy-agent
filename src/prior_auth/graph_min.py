"""Minimal LangGraph prior-auth graph over the synthetic toy corpus in data/toy/.

    retrieve -> grade --relevant--> answer -> END
                      \\--not relevant--> END  (answer = "insufficient evidence")

* retrieve: BM25 over the toy policy paragraphs (no model call).
* grade: one traced model call; is the retrieved text relevant to the request? yes/no.
* answer: one traced model call; a recommendation that cites the policy paragraph.
  The agent never denies: every answer ends with a fixed note that a human decides.

Model calls go through ``tracing.traced_model_call`` (tracing.py is copied unchanged
from benefits-concierge-agent), so each writes one JSON line under traces/.

State is checkpointed to SQLite after every node (``durability="sync"``), so a run
that crashes or is killed resumes from the last finished node when invoked again
with the same thread id.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from prior_auth.tracing import REPO_ROOT, traced_model_call

TOY_DIR = REPO_ROOT / "data" / "toy"
CHECKPOINT_DB = REPO_ROOT / "checkpoints" / "graph_min.sqlite"
DEFAULT_MODEL = "claude-haiku-5-5"
TOP_K = 2
INSUFFICIENT = "insufficient evidence"
HUMAN_DECIDES = "This is a recommendation only, not a coverage decision. A human reviewer decides."

GRADE_SYSTEM = """\
You grade retrieved coverage-policy text for a prior-authorization request.
Answer with exactly one word: "yes" if the policy text is relevant to the requested
service, otherwise "no"."""

ANSWER_SYSTEM = """\
You draft a prior-authorization recommendation for a human reviewer.
Use only the policy text provided. Cite the policy id in square brackets, e.g.
[toy-01-lumbar-mri]. Say which criteria the request appears to meet, which it does
not, and what documentation is missing. Never deny and never state a coverage
decision; recommend approval, or recommend human review with the reasons."""


class CrashAfterRetrieve(RuntimeError):
    """Raised by --crash-after-retrieve, after retrieve's checkpoint is saved."""


@dataclass
class Context:
    """Run-scoped dependencies. Passed as LangGraph runtime context, never checkpointed."""

    client: Any  # anthropic.Anthropic() or a fake with .messages.create
    tracer: Any  # prior_auth.tracing.Tracer
    index: BM25
    model: str = DEFAULT_MODEL
    crash_after_retrieve: bool = False


class State(TypedDict, total=False):
    request: str
    retrieved: list[dict]  # [{"id", "title", "text", "score"}]
    relevant: bool
    answer: str


# --- Retrieval ------------------------------------------------------------------


@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    text: str


def load_corpus(toy_dir: Path = TOY_DIR) -> list[Doc]:
    docs = []
    for path in sorted(toy_dir.glob("*.md")):
        lines = path.read_text().splitlines()
        title = lines[0].lstrip("# ").strip()
        body = "\n".join(line for line in lines[1:] if line.strip())
        docs.append(Doc(path.stem, title, body))
    return docs


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Okapi BM25 (k1=1.5, b=0.75) over whole paragraphs."""

    def __init__(self, docs: list[Doc], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs, self.k1, self.b = docs, k1, b
        self.tfs = [Counter(_tokens(f"{d.title} {d.text}")) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = sum(self.lens) / len(self.lens)
        df = Counter(term for tf in self.tfs for term in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = TOP_K) -> list[dict]:
        q = _tokens(query)
        scored = []
        for doc, tf, length in zip(self.docs, self.tfs, self.lens, strict=True):
            score = 0.0
            for term in q:
                if term in tf:
                    f = tf[term]
                    norm = f + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                    score += self.idf[term] * f * (self.k1 + 1) / norm
            scored.append((score, doc))
        scored.sort(key=lambda s: (-s[0], s[1].id))
        return [
            {"id": d.id, "title": d.title, "text": d.text, "score": round(s, 4)}
            for s, d in scored[:k]
            if s > 0
        ]


# --- Nodes ----------------------------------------------------------------------


def _policy_block(retrieved: list[dict]) -> str:
    return "\n\n".join(f"[{d['id']}] {d['title']}\n{d['text']}" for d in retrieved)


def _text(response: Any) -> str:
    return "".join(b.text for b in response.content if b.type == "text").strip()


def _prompt(state: State) -> str:
    return f"Request: {state['request']}\n\nPolicy text:\n{_policy_block(state['retrieved'])}"


def retrieve(state: State, runtime: Runtime[Context]) -> State:
    return {"retrieved": runtime.context.index.search(state["request"])}


def grade(state: State, runtime: Runtime[Context]) -> State:
    ctx = runtime.context
    if ctx.crash_after_retrieve:
        raise CrashAfterRetrieve("simulated crash after the retrieve node")
    if not state["retrieved"]:  # nothing matched: no model call needed
        return {"relevant": False, "answer": INSUFFICIENT}
    response = traced_model_call(
        ctx.client,
        ctx.tracer,
        model=ctx.model,
        max_tokens=5,
        system=GRADE_SYSTEM,
        messages=[
            {
                "role": "user",
                "content": (_prompt(state) + "\n\nIs the policy text relevant? Answer yes or no."),
            }
        ],
    )
    # Anything other than a clear "yes" counts as not relevant (conservative).
    relevant = _text(response).lower().strip(" .!\"'").startswith("yes")
    return {"relevant": True} if relevant else {"relevant": False, "answer": INSUFFICIENT}


def answer(state: State, runtime: Runtime[Context]) -> State:
    ctx = runtime.context
    response = traced_model_call(
        ctx.client,
        ctx.tracer,
        model=ctx.model,
        max_tokens=1_000,
        system=ANSWER_SYSTEM,
        messages=[
            {
                "role": "user",
                "content": (_prompt(state)),
            }
        ],
    )
    return {"answer": f"{_text(response)}\n\n{HUMAN_DECIDES}"}


def route_after_grade(state: State) -> str:
    return "answer" if state.get("relevant") else END


def build_graph(checkpointer: SqliteSaver | None = None):
    g = StateGraph(State, context_schema=Context)
    g.add_node("retrieve", retrieve)
    g.add_node("grade", grade)
    g.add_node("answer", answer)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", route_after_grade, {"answer": "answer", END: END})
    g.add_edge("answer", END)
    return g.compile(checkpointer=checkpointer)


@contextmanager
def sqlite_checkpointer(path: Path = CHECKPOINT_DB) -> Iterator[SqliteSaver]:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    try:
        yield SqliteSaver(conn)
    finally:
        conn.close()


def run(
    graph,
    thread_id: str,
    request: str | None,
    *,
    client: Any,
    tracer: Any,
    index: BM25,
    model: str = DEFAULT_MODEL,
    crash_after_retrieve: bool = False,
) -> State:
    """Start a new run, or resume the thread's unfinished run.

    If the thread has a checkpoint with pending nodes, it resumes from there
    (``request`` is ignored). Otherwise it starts with ``request``.
    """
    config = {"configurable": {"thread_id": thread_id}}
    context = Context(client, tracer, index, model, crash_after_retrieve)
    snapshot = graph.get_state(config)
    if snapshot.next:  # unfinished run: resume from the checkpoint
        return graph.invoke(None, config, context=context, durability="sync")
    if request is None:
        raise ValueError(f"thread {thread_id!r} has no unfinished run; pass a request")
    return graph.invoke({"request": request}, config, context=context, durability="sync")
