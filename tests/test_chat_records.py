"""A chat opens only its own records: the server says whose a record is, and sends nothing of another chat's."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from opentrain.kernel.store import Store
from opentrain.server import app, data_routes, routes


@pytest.fixture
def world(tmp_path, monkeypatch):
    state = tmp_path / ".opentrain"
    store = Store(state)

    def session(sid):
        if (s := store.get("session", sid)) is None:
            raise KeyError(sid)
        return s

    p = SimpleNamespace(store=store, state=state, directory=tmp_path, session=session)
    p.services = {"jobs": SimpleNamespace(get=lambda i: store.get("job", i), active_at=lambda j: None)}
    p.mine, p.other = (store.create("session", {"title": t})["id"] for t in ("Mine", "Theirs"))
    p.kid = store.create("session", {"parent_id": p.mine})["id"]
    for m in (routes, data_routes):
        monkeypatch.setattr(m, "project_of", lambda r: p)
    yield p
    store.close()


def _ask(handler, sid, **match):
    out = asyncio.run(handler(SimpleNamespace(query={"session": sid} if sid else {}, match_info=match)))
    return json.loads(out.body)


def test_a_job_opens_in_its_chat_and_in_the_chat_its_subagent_worked_for(world):
    for owner, sid, open_ in ((world.mine, world.mine, True), (world.kid, world.mine, True), (world.other, world.mine, False), (world.other, None, True)):
        j = world.store.create("job", {"session_id": owner, "kind": "command", "state": "running", "title": "Secret"})
        got = _ask(routes.job, sid, jid=j["id"])
        if open_:
            assert got["title"] == "Secret" and got["chat_id"] == (world.mine if owner == world.kid else owner)
        else:
            assert got == {"elsewhere": {"chat": world.other, "title": "Theirs"}}
    world.store.delete("session", world.other)
    assert (_ask(routes.job, world.mine, jid=j["id"])) == {"elsewhere": {"chat": world.other, "title": None}}


def test_a_score_opens_where_it_was_taken_or_reused(world):
    (world.state / "evals").mkdir(parents=True)
    for name, owner in (("e_kid", world.kid), ("e_other", world.other), ("e_cli", None)):
        (world.state / "evals" / f"{name}.json").write_text(json.dumps({
            "id": name, "dataset": "d", "target": "m", "split": "heldout", "time": 1, "rows": [], "summary": {"mean_score": 1}, "session_id": owner}))
    assert (_ask(data_routes.get_eval, world.mine, eid="e_kid"))["id"] == "e_kid"
    assert (_ask(data_routes.get_eval, world.mine, eid="e_cli"))["id"] == "e_cli"
    assert set(_ask(data_routes.get_eval, world.mine, eid="e_other")) == {"elsewhere"}
    world.store.create("job", {"session_id": world.kid, "kind": "eval", "state": "succeeded", "result": {"eval": "e_other"}})
    assert (_ask(data_routes.get_eval, world.mine, eid="e_other"))["id"] == "e_other"


def test_whose_record_it_is_never_depends_on_the_browser(world):
    ask = lambda sid: SimpleNamespace(query={"session": sid})  # noqa: E731
    assert app.elsewhere(world, ask(world.kid), world.mine) is None and app.elsewhere(world, ask(world.mine), None) is None
    assert app.elsewhere(world, ask(world.mine), world.other) is not None
