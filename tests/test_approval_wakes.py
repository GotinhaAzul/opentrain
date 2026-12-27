"""An approval and the message that sets the agent to work on it are one server action.

bandr-grep, 2026-12-25 17:59:53: the plan was approved, the browser's second request (the message to the agent) was
lost, and nothing happened in the chat for 70 minutes."""

from __future__ import annotations

import time
import types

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


# ------------------------------------------------------------------ a decision on a page


def _page(project, sid, **decision):
    from opentrain.app import artifacts

    d = {"question": "Ship v2?", "options": ["Ship it", "Keep v1"], **decision}
    return artifacts.save(project.state, kind="release", title="Release", session_id=sid, decision=d,
                          blocks=[{"type": "text", "text": "v2 beats v1"}])


def _said(c, sid):
    return [(m["parts"][0]["text"], m["said"]) for m in _messages(c, sid) if m["role"] == "user" and "said" in m]


def test_a_decision_on_a_page_reaches_the_agent_with_the_decision_itself(live):
    c, sid, project, engine = _chat(live, "page1", [["a"], ["b"], ["c"]])
    a = _page(project, sid, approves={"needs": ["spend"], "cost_usd": 0.65})
    c.post(f"/api/artifacts/{a['id']}/decide", {"option": "Ship it", "note": "tonight", "version": 1})
    assert _said(c, sid) == [(f"Ship v2? Ship it. tonight This approves the whole plan (spend, up to about $0.65): do all of "
                              f"it now without asking again. (decided on Release, #/a/{a['id']})", "Ship it. tonight")]
    with pytest.raises(ClientError):  # the same click again: already decided, so nothing is sent twice
        c.post(f"/api/artifacts/{a['id']}/decide", {"option": "Ship it", "note": "tonight", "version": 1})
    b = _page(project, sid)
    c.post(f"/api/artifacts/{b['id']}/decide", {"option": "", "note": "test it on tickets first"})
    got = _said(c, sid)
    assert len(got) == 2 and got[1][1] == "test it on tickets first"
    assert "They answered in their own words instead of picking an option: test it" in got[1][0]


def test_a_decision_goes_to_the_chat_it_was_made_in_and_a_page_with_no_chat_is_only_decided(live):
    c, sid, project, _ = _chat(live, "page2")
    other = c.post("/api/session", {"model": "scripted/page2"})["id"]
    a = _page(project, sid)
    c.post(f"/api/artifacts/{a['id']}/decide", {"option": "Keep v1", "session": other})
    assert not _said(c, sid) and [s for _, s in _said(c, other)] == ["Keep v1."]
    b = _page(project, None)
    assert c.post(f"/api/artifacts/{b['id']}/decide", {"option": "Keep v1"})["decision"]["chosen"] == "Keep v1"
    gone = _page(project, "ses_deleted")
    assert c.post(f"/api/artifacts/{gone['id']}/decide", {"option": "Keep v1"})["decision"]["chosen"] == "Keep v1"


# ------------------------------------------------------------------ an app page opened before the update


def _old_plan_page(c, sid, skip=()):
    """What the page sent for an approval before the server handed it over: two requests."""
    p = c.post(f"/api/session/{sid}/plan/approve", {"skip": list(skip)})
    return lambda: c.post(f"/api/session/{sid}/prompt", {
        "text": "Plan approved. Dropped: none. Run the approved steps.", "decided": True, "said": "",
        "approved": [s["label"] for s in p["steps"] if not s.get("skipped")]})


def test_a_page_opened_before_the_update_wakes_the_agent_once(live):
    c, sid, project, _ = _chat(live, "old1", [["a"], ["b"], ["c"]])
    one, two = _old_plan_page(c, sid), _old_plan_page(c, sid)  # two such tabs
    plan.set_plan(project, sid, "own-model", STEPS)  # the agent, already at work, sets the plan again in between
    one()
    two()
    assert len(_told(c, sid)) == 1 and not plan.show(project, sid)["approved"]


def test_an_approval_saved_without_its_message_reaches_the_agent_when_it_is_sent_again(live):
    """The old server took the approval, or this one stopped, before the message was sent."""
    c, sid, project, _ = _chat(live, "old2")
    second = _old_plan_page(types.SimpleNamespace(post=lambda url, b: plan.approve(project, sid)
                            if url.endswith("approve") else c.post(url, b)), sid)
    assert not _told(c, sid)
    second()
    c.post(f"/api/session/{sid}/plan/approve", {})
    told = _told(c, sid)
    assert len(told) == 1 and told[0]["approved"] == ["Train the reader", "Score it"]


def test_a_decision_from_a_page_opened_before_the_update_is_told_once_and_never_lost(live):
    c, sid, project, _ = _chat(live, "old3", [["a"], ["b"], ["c"]])
    other = c.post("/api/session", {"model": "scripted/old3"})["id"]

    def old_page(a, chat):
        c.post(f"/api/artifacts/{a['id']}/decide", {"option": "Keep v1", "note": "", "version": 1})
        c.post(f"/api/session/{chat}/prompt", {"text": f"Ship v2? Keep v1. (decided on Release, #/a/{a['id']})",
                                               "decided": True, "said": "Keep v1."})

    old_page(_page(project, sid), sid)
    assert len(_said(c, sid)) == 1
    old_page(_page(project, sid), other)  # opened beside another chat: the page's own chat is told
    assert len(_said(c, sid)) == 2 and not _said(c, other)
    time.sleep(1.1)  # decisions are dated to the second
    old_page(_page(project, None), other)  # nobody was told of this one: the page's own message is the only one
    assert len(_said(c, sid)) == 2 and len(_said(c, other)) == 1
