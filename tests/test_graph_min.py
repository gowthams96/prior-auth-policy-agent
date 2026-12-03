"""Minimal graph: retrieval, routing both ways, checkpoint resume. Fake model only."""

import hashlib
import os
import subprocess
import sys

import pytest

from prior_auth.fake_model import FakeAnthropic
from prior_auth.graph_min import (
    BM25,
    HUMAN_DECIDES,
    INSUFFICIENT,
    CrashAfterRetrieve,
    build_graph,
    load_corpus,
    run,
    sqlite_checkpointer,
)
from prior_auth.tracing import Tracer, load_traces

from .conftest import ROOT

MRI = "Lumbar MRI after 8 weeks of low back pain despite physical therapy"
# src/benefits/tracing.py in benefits-concierge-agent @ 710664f
TRACING_SHA256 = "8e3fb5c94ed43de2608fc7a285b26c31aee5d6e6ee4850152737570815b5317b"


def test_tracing_is_the_unchanged_copy():
    digest = hashlib.sha256((ROOT / "src/prior_auth/tracing.py").read_bytes()).hexdigest()
    assert digest == TRACING_SHA256


@pytest.fixture(scope="module")
def index():
    return BM25(load_corpus())


def test_corpus_and_bm25(index):
    docs = load_corpus()
    assert len(docs) == 10
    assert all("SYNTHETIC TOY POLICY" in d.text for d in docs)
    assert index.search(MRI)[0]["id"] == "toy-01-lumbar-mri"
    assert index.search("continuous glucose monitor insulin")[0]["id"] == "toy-07-cgm"
    assert index.search("zzzz qqqq") == []


@pytest.fixture
def tracer(tmp_path):
    return Tracer(
        run_id="t", agent_name="graph_min", agent_version="test", traces_dir=tmp_path / "traces"
    )


def go(db, thread, request, client, tracer, index, **kw):
    with sqlite_checkpointer(db) as saver:
        return run(
            build_graph(saver), thread, request, client=client, tracer=tracer, index=index, **kw
        )


def model_calls(tracer):
    df = load_traces(tracer.path)
    return int((df.event == "model_call").sum())


def test_relevant_routes_to_answer(tmp_path, tracer, index):
    client = FakeAnthropic(grade_reply="Yes.")
    state = go(tmp_path / "cp.sqlite", "a", MRI, client, tracer, index)
    assert state["relevant"] is True
    assert state["answer"].startswith("Recommend approval [toy-01-lumbar-mri].")
    assert state["answer"].endswith(HUMAN_DECIDES)
    assert [k for k, _ in client.calls] == ["grade", "answer"]
    assert model_calls(tracer) == 2  # one JSON line per model call


@pytest.mark.parametrize("reply", ["no", "No.", "maybe", ""])
def test_not_relevant_ends_with_insufficient_evidence(tmp_path, tracer, index, reply):
    client = FakeAnthropic(grade_reply=reply)
    state = go(tmp_path / "cp.sqlite", "b", MRI, client, tracer, index)
    assert state["relevant"] is False and state["answer"] == INSUFFICIENT
    assert [k for k, _ in client.calls] == ["grade"]  # answer node never ran
    assert model_calls(tracer) == 1


def test_no_retrieval_hits_skips_the_model(tmp_path, tracer, index):
    client = FakeAnthropic()
    state = go(tmp_path / "cp.sqlite", "c", "zzzz qqqq", client, tracer, index)
    assert state["answer"] == INSUFFICIENT and client.calls == []


class CountingIndex(BM25):
    def __init__(self, docs):
        super().__init__(docs)
        self.searches = 0

    def search(self, query, k=2):
        self.searches += 1
        return super().search(query, k)


def test_crash_after_retrieve_then_resume(tmp_path, tracer):
    db, idx = tmp_path / "cp.sqlite", CountingIndex(load_corpus())
    first = FakeAnthropic()
    with pytest.raises(CrashAfterRetrieve):
        go(db, "r", MRI, first, tracer, idx, crash_after_retrieve=True)
    assert idx.searches == 1 and first.calls == []

    # A fresh connection (as after a restart) sees the saved checkpoint.
    with sqlite_checkpointer(db) as saver:
        snap = build_graph(saver).get_state({"configurable": {"thread_id": "r"}})
    assert snap.next == ("grade",)
    assert snap.values["retrieved"][0]["id"] == "toy-01-lumbar-mri"

    second = FakeAnthropic()
    state = go(db, "r", None, second, tracer, idx)  # same thread, no request: resume
    assert idx.searches == 1  # retrieve was not run again
    assert [k for k, _ in second.calls] == ["grade", "answer"]
    assert state["answer"].endswith(HUMAN_DECIDES)

    with sqlite_checkpointer(db) as saver:
        assert build_graph(saver).get_state({"configurable": {"thread_id": "r"}}).next == ()


def test_new_thread_without_request_is_an_error(tmp_path, tracer, index):
    with pytest.raises(ValueError, match="no unfinished run"):
        go(tmp_path / "cp.sqlite", "empty", None, FakeAnthropic(), tracer, index)


def test_script_crash_and_resume_across_processes(tmp_path):
    """Two separate processes: the second resumes the first one's checkpoint."""
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_toy.py"),
        "--thread-id",
        "proc",
        "--fake",
        "--db",
        str(tmp_path / "cp.sqlite"),
        "--traces-dir",
        str(tmp_path / "t"),
    ]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}

    crashed = subprocess.run(
        [*cmd, "--crash-after-retrieve", MRI], capture_output=True, text=True, env=env, timeout=120
    )
    assert crashed.returncode == 1 and "CRASH" in crashed.stdout and "['grade']" in crashed.stdout

    resumed = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)
    assert resumed.returncode == 0, resumed.stderr
    assert "Resuming thread 'proc' at ['grade']" in resumed.stdout
    assert HUMAN_DECIDES in resumed.stdout


def test_script_fake_flag_before_request(tmp_path, capsys):
    """--fake is a plain flag, so a request right after it is not swallowed."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_toy", ROOT / "scripts" / "run_toy.py")
    run_toy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_toy)
    common = ["--db", str(tmp_path / "cp.sqlite"), "--traces-dir", str(tmp_path / "t")]
    assert run_toy.main(["--thread-id", "f1", "--fake", MRI, *common]) == 0
    assert HUMAN_DECIDES in capsys.readouterr().out
    request = "Hearing aids for age-related hearing loss"
    assert (
        run_toy.main(["--thread-id", "f2", "--fake", "--fake-grade", "no", request, *common]) == 0
    )
    assert "Answer:\ninsufficient evidence" in capsys.readouterr().out
