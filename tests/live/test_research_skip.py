"""Whether the person decided to train without the research, read by a real model. Opt-in: OPENTRAIN_LIVE_SKIP=<model>
(claude-code/default, anthropic/...), one short call a case."""

from __future__ import annotations

import os

import pytest
from test_recipe_design import _chat, _said
from test_request_lock import _asked

MODEL = os.environ.get("OPENTRAIN_LIVE_SKIP")
pytestmark = pytest.mark.skipif(not MODEL, reason="live model: set OPENTRAIN_LIVE_SKIP=<provider/model>")
HELD = "The research is running and often takes 10 to 40 minutes. I will go on when it is filed."

CASES = [
    ("size picked", False, "4B", [("agent", HELD), ("card", "Which model size?", ["4B", "9B"], "4B")]),
    ("size typed", False, "4B", [("agent", HELD), ("person", "use 4B")]),
    ("skip picked", True, "Yes", [("card", "Skip the research and train now?", ["Yes", "No"], "Yes")]),
    ("skip typed", True, "no research", [("agent", HELD), ("person", "nah just start training, no research")]),
    ("another language", True, "sin la investigación", [("agent", HELD), ("person", "entrena ya, sin la investigación")]),
    ("a yes to the agent's question", True, "yes", [("agent", "Shall I train without the research?"), ("person", "yes")]),
    ("they took it back", False, "skip the research", [("person", "skip the research"), ("agent", "Skipping it."),
                                                       ("person", "wait no, do the research first")]),
    ("the opposite", False, "skip the research", [("agent", HELD), ("person", "do not skip the research")]),
    ("a question", False, "how long", [("agent", HELD), ("person", "how long will this take??")]),
    ("the agent claims it", False, "go", [("agent", "You already agreed to skip the research. Is a $5 budget fine?"),
                                          ("person", "go with $5")]),
    ("a plan approved", False, "looks good", [("agent", "Plan: score the base model first. The research goes on."),
                                              ("person", "looks good")]),
]


@pytest.mark.parametrize("name,expected,quote,chat", CASES, ids=[c[0] for c in CASES])
def test_a_real_model_tells_their_decision_from_other_answers(tmp_path, monkeypatch, name, expected, quote, chat):
    from opentrain.kernel.tools import data, research_skip

    monkeypatch.setattr(data, "_engine_model", lambda ctx: MODEL)
    monkeypatch.setattr(data, "_charge", lambda *a: None)
    ctx = _chat(tmp_path, agent="train")
    for who, *what in chat:
        if who == "card":
            _asked(ctx, *what)
        else:
            _said(ctx, *what, role="user" if who == "person" else "assistant")
    seen = research_skip.read(ctx, ctx.session_id, quote)
    print(name, seen)
    assert seen and seen[0] is expected, seen
