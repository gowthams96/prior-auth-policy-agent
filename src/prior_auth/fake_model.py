"""Offline stand-in for ``anthropic.Anthropic()``: scripted replies, no API calls."""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

from prior_auth.graph_min import ANSWER_SYSTEM, GRADE_SYSTEM


class FakeAnthropic:
    """Answers the grade prompt with ``grade_reply`` and the answer prompt with ``answer_reply``.

    Records every call in ``self.calls`` (system prompt kind + kwargs).
    """

    def __init__(
        self,
        grade_reply: str = "yes",
        answer_reply: str = "Recommend approval [toy-01-lumbar-mri].",
        delay: float = 0.0,
    ) -> None:
        self.grade_reply, self.answer_reply = grade_reply, answer_reply
        self.delay = delay  # seconds per call, to leave time to kill a run
        self.calls: list[tuple[str, dict]] = []
        self.messages = self

    def create(self, **kwargs: Any) -> SimpleNamespace:
        system = kwargs.get("system")
        kind = {GRADE_SYSTEM: "grade", ANSWER_SYSTEM: "answer"}.get(system, "unknown")
        self.calls.append((kind, kwargs))
        time.sleep(self.delay)
        text = self.grade_reply if kind == "grade" else self.answer_reply
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=200, output_tokens=20),
        )
