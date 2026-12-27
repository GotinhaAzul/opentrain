"""An approval and the message that sets the agent to work on it are one server action.

bandr-grep, 2026-12-25 17:59:53: the plan was approved, the browser's second request (the message to the agent) was
lost, and nothing happened in the chat for 70 minutes."""

from __future__ import annotations

import pytest

from opentrain.app.client import ClientError
from opentrain.kernel import plan
from opentrain.kernel.engines.scripted import ScriptedProvider

STEPS = [{"kind": "command", "label": "Train the reader", "estimate_usd": 14.0},
         {"kind": "eval", "label": "Score it", "estimate_usd": 1.0}]
TOLD = "Plan approved. Dropped: Score it. Run the approved steps."


def _chat(live, name, turns=(["on it"],), delay=0.0):
    c = live.client(live.proj)
    engine = ScriptedProvider.register(name, [list(t) for t in turns], delay=delay)
    s = c.post("/api/session", {"model": f"scripted/{name}", "agent": "train"})
    project = live.hub.project(live.proj)
    plan.set_plan(project, s["id"], "own-model", STEPS)
    return c, s["id"], project, engine


def _messages(c, sid, timeout=20):
    c.post(f"/api/session/{sid}/wait", {"timeout": timeout})
    return c.get(f"/api/session/{sid}/message")


def _told(c, sid):
    return [m for m in _messages(c, sid) if m["role"] == "user" and m["parts"][0]["text"].startswith("Plan approved")]


def test_the_approval_alone_wakes_the_agent_with_the_message_the_app_used_to_send(live):
    c, sid, project, engine = _chat(live, "wake1")
    got = c.post(f"/api/session/{sid}/plan/approve", {"skip": ["s2"], "revision": 1})
    assert got["approved"] and got["approved_by"] == "person"
    told = _told(c, sid)
    assert [m["parts"][0]["text"] for m in told] == [TOLD] and len(engine.requests) >= 1
    # the app's words, never quoted as the person's; the steps they kept back `approved:`
    assert told[0]["said"] == "" and told[0]["approved"] == ["Train the reader"]


def test_two_clicks_or_a_request_sent_again_wake_it_once(live):
    c, sid, project, engine = _chat(live, "wake2")
    first = c.post(f"/api/session/{sid}/plan/approve", {"skip": ["s2"], "revision": 1})
    again = c.post(f"/api/session/{sid}/plan/approve", {"skip": ["s2"], "revision": 1})
    assert len(_told(c, sid)) == 1
    assert again["approved_at"] == first["approved_at"] and len(again["approvals"]) == 1
    # a job of the step and a check beside it joined the plan meanwhile: the same approval still says nothing new
    for smoke in (False, True):
        step = plan.require(project, sid, "command", smoke=smoke, prefer="s1", named=True)
        plan.link(project, sid, step, project.store.create("job", {"session_id": sid, "kind": "command",
                                                                   "state": "running"})["id"])
    c.post(f"/api/session/{sid}/plan/approve", {"skip": ["s2"], "revision": 1})
    assert len(_told(c, sid)) == 1


def test_a_request_sent_again_never_approves_a_plan_set_since(live):
    c, sid, project, _ = _chat(live, "wake3")
    c.post(f"/api/session/{sid}/plan/approve", {"skip": [], "revision": 1})
    plan.set_plan(project, sid, "own-model", [{**STEPS[0], "estimate_usd": 400.0}])
    with pytest.raises(ClientError) as e:
        c.post(f"/api/session/{sid}/plan/approve", {"skip": [], "revision": 1})
    assert e.value.status == 409 and "changed after you opened it" in e.value.message
    assert not plan.show(project, sid)["approved"] and len(_told(c, sid)) == 1


def test_a_different_go_ahead_is_told(live):
    """They approve again with a step dropped, or a plan autonomous mode approved: both say something new."""
    c, sid, project, _ = _chat(live, "wake4", [["a"], ["b"], ["c"]])
    plan.approve(project, sid, by="autonomous")
    c.post(f"/api/session/{sid}/plan/approve", {})
    assert plan.show(project, sid)["approved_by"] == "person" and len(_told(c, sid)) == 1
    c.post(f"/api/session/{sid}/plan/approve", {"skip": ["s2"]})
    assert [m["parts"][0]["text"] for m in _told(c, sid)][-1] == TOLD


def test_an_agent_already_at_work_gets_it_in_the_same_chat(live):
    c, sid, project, engine = _chat(live, "wake5", [["one two three four five six"], ["ok"]], delay=0.4)
    c.post(f"/api/session/{sid}/prompt", {"text": "how big is the test?"})
    assert project.services["runner"].busy(sid)
    c.post(f"/api/session/{sid}/plan/approve", {"skip": ["s2"]})
    assert len(_told(c, sid)) == 1
    assert any(TOLD in str(r.messages) for r in engine.requests)  # it read it


def test_a_chat_held_by_stop_goes_on_when_they_approve(live):
    c, sid, project, engine = _chat(live, "wake6")
    project.store.update("session", sid, {"metadata": {"autonomous": True}})
    project.services["runner"].hold(sid)
    assert (project.session(sid)["metadata"]).get("auto_held")
    c.post(f"/api/session/{sid}/plan/approve", {})
    assert len(_told(c, sid)) == 1 and engine.requests
    assert not (project.session(sid)["metadata"]).get("auto_held")
