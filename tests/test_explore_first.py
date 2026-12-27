"""The recipe is designed from every round of research, and an early end sees what it leaves.

Plans and training wait for the recipe (``train.research_hold``), so the lead's follow-ups run before it is
designed: a recipe filed from a first look, then overturned by a follow-up the run never read, is what the wait is
for. Runs ended with research's options untried and money left: `plan end` still ends the run, and its answer lists
both as facts."""

from __future__ import annotations

import asyncio
import types

import pytest
from test_recipe_design import _filing
from test_worklist import RECIPE, _project

from opentrain.kernel import worklist

pytestmark = pytest.mark.no_recipe


def _fake_team(ctx, reviews):
    """A lead whose reviews are ``reviews`` in order, and researchers that find nothing."""
    seen, left = [], list(reviews)

    async def fake(c, agent, text, description="", session_id=None):
        seen.append((agent, description, text))
        meta = {"research_plan": [{"question": "q1", "goal": "g"}], "research_found": {"findings": []}}
        if description.startswith("recipe: research review"):
            meta["research_review"] = left.pop(0)
        sid = ctx.project.store.create("session", {"title": agent, "metadata": meta})["id"]
        return types.SimpleNamespace(metadata={"session_id": sid}, output="")

    return fake, seen


def _research(ctx, monkeypatch, reviews):
    from opentrain.kernel.tools import general
    from opentrain.kernel.tools import recipe_design as RD

    fake, seen = _fake_team(ctx, reviews)

    async def no_search(*a, **k):
        return []

    monkeypatch.setattr(general, "_subagent", fake)
    monkeypatch.setattr(RD, "first_search", no_search)
    return RD, seen, asyncio.run(RD.research(ctx, ctx.session_id, [], {}, ["Improve the model."]))


def test_the_follow_ups_run_before_the_recipe_and_its_brief_has_every_round(tmp_path, monkeypatch):
    ctx = _filing(tmp_path)
    ask = {"question": "which mix", "known": "k", "missing": "m", "affects": "the data"}
    RD, seen, lines = _research(ctx, monkeypatch, [
        {"follow_ups": [ask], "summary": "first look"}, {"follow_ups": [], "summary": "settled"}])
    ran = [d for _, d, _ in seen]
    assert ran.index("recipe: research review 1") < ran.index("recipe: research 2.1") < ran.index(
        "recipe: research review 2")
    assert any("settled" in x for x in lines) and not any("first look" in x for x in lines)  # the last review's
    review_brief = next(t for _, d, t in seen if d == "recipe: research review 1")
    assert "nothing trains before it" in review_brief and "follow-ups run after" not in review_brief


def test_no_follow_ups_means_one_round(tmp_path, monkeypatch):
    ctx = _filing(tmp_path)
    _, seen, lines = _research(ctx, monkeypatch, [{"follow_ups": [], "summary": "done"}])
    assert any("done" in x for x in lines)
    assert not any(d.startswith("recipe: research 2.") for _, d, _ in seen)


def test_follow_ups_stop_after_the_last_round_the_lead_may_ask(tmp_path, monkeypatch):
    from opentrain.kernel.tools import recipe_design as RD

    ctx = _filing(tmp_path)
    ask = {"question": "more", "known": "k", "missing": "m", "affects": "x"}
    reviews = [{"follow_ups": [ask], "summary": f"round {n}"} for n in range(RD.REVIEW_ROUNDS + 3)]
    _, seen, lines = _research(ctx, monkeypatch, reviews)
    rounds = {d.split(" ")[-1].split(".")[0] for _, d, _ in seen if d.startswith("recipe: research ") and "." in d}
    assert rounds == {str(n) for n in range(1, RD.REVIEW_ROUNDS + 2)}
    assert any(f"round {RD.REVIEW_ROUNDS}" in x for x in lines)


def test_plan_end_ends_the_run_and_lists_what_research_proposed_that_has_no_outcome(tmp_path):
    from opentrain.kernel.tools.train import what_is_left

    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    left = what_is_left(p, "ses_a")
    titles = " ".join(left["not_tried"])
    assert "org/other" in titles and "Main plan" in titles
    assert SHIP not in titles  # the ship step is the delivery, not an idea left untried
    out = worklist.end(p, "ses_a", "nothing left worth running")
    assert out["reason"] == "nothing left worth running" and worklist.ended(p, "ses_a")


SHIP = worklist.SHIP_TITLE


def test_an_end_with_no_work_list_still_ends_and_lists_nothing(tmp_path):
    from opentrain.kernel.tools.train import what_is_left

    p = _project(tmp_path)
    assert "not_tried" not in what_is_left(p, "ses_a")
    assert worklist.end(p, "ses_a", "the base already meets their bar")["reason"]


def test_the_long_list_of_leads_goes_to_the_lead_and_not_to_every_researcher(tmp_path, monkeypatch):
    from opentrain.kernel.tools import general
    from opentrain.kernel.tools import recipe_design as RD

    ctx = _filing(tmp_path)
    fake, seen = _fake_team(ctx, [{"follow_ups": [], "summary": "done"}])

    async def found(*a, **k):
        return ["What a first search found:", "- First (https://a.example/1)", RD.MORE_LEADS, "- github: a clone"]

    monkeypatch.setattr(general, "_subagent", fake)
    monkeypatch.setattr(RD, "first_search", found)
    asyncio.run(RD.research(ctx, ctx.session_id, [], {}, ["Improve the model."]))
    text = {d: t for _, d, t in seen}
    assert "- github: a clone" in text["recipe: research plan"]
    assert "https://a.example/1" in text["recipe: research 1.1"] and "a clone" not in text["recipe: research 1.1"]
