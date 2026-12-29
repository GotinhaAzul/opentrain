"""A chat opens only its own records: the server says whose a record is, and sends nothing of another chat's."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from opentrain import scope
from opentrain.data.datasets import DatasetError, Datasets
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


def test_a_score_opens_only_where_it_was_taken(world):
    (world.state / "evals").mkdir(parents=True)
    for name, owner in (("e_kid", world.kid), ("e_other", world.other), ("e_cli", None)):
        (world.state / "evals" / f"{name}.json").write_text(json.dumps({
            "id": name, "dataset": "d", "target": "m", "split": "heldout", "time": 1, "rows": [], "summary": {"mean_score": 1}, "session_id": owner}))
    assert (_ask(data_routes.get_eval, world.mine, eid="e_kid"))["id"] == "e_kid"
    assert (_ask(data_routes.get_eval, world.mine, eid="e_cli"))["id"] == "e_cli"
    assert set(_ask(data_routes.get_eval, world.mine, eid="e_other")) == {"elsewhere"}


def test_whose_record_it_is_never_depends_on_the_browser(world):
    ask = lambda sid: SimpleNamespace(query={"session": sid})  # noqa: E731
    assert app.elsewhere(world, ask(world.kid), world.mine) is None and app.elsewhere(world, ask(world.mine), None) is None
    assert app.elsewhere(world, ask(world.mine), world.other) is not None


ROWS = [{"prompt": f"q{i}", "answer": str(i)} for i in range(6)]


def _add(world, sid, name, rows=ROWS):
    with scope.chat(world, sid):
        return Datasets(world.state).add(name, rows, input_key="prompt", output_key="answer", heldout=0.0)


def test_a_chat_lists_its_own_datasets_and_never_changes_another_chats(world):
    ds = Datasets(world.state)
    _add(world, world.kid, "mine")
    _add(world, world.other, "theirs")
    _add(world, None, "uploaded")  # by the person, on the Datasets page: everyone's
    with scope.chat(world, world.mine):
        assert ds.mine() == ["mine", "uploaded"]
        assert len(ds.rows("theirs")) == 6  # named, it can be read
        for change in (lambda: ds.add("theirs", [{"prompt": "x", "answer": "y"}], input_key="prompt", output_key="answer"),
                       lambda: ds.update_meta("theirs", system="s"), lambda: ds.delete("theirs")):
            with pytest.raises(DatasetError, match="another chat's dataset"):
                change()
    assert ds.mine() == ds.names() and len(ds.rows("theirs")) == 6
    ds.update_meta("theirs", description="edited")  # the person, on its page
    world.store.create("job", {"session_id": world.mine, "kind": "train", "dataset": "theirs"})
    with scope.chat(world, world.mine):
        assert ds.mine() == ["mine", "theirs", "uploaded"]  # it was told to train on it
        with pytest.raises(DatasetError):
            ds.delete("theirs")


def test_a_dataset_from_before_chats_were_recorded_goes_to_the_chat_that_made_it(world):
    ds = Datasets(world.state)
    for name in ("old", "gone"):
        _add(world, None, name)
        p = world.state / "datasets" / name / "meta.json"
        p.write_text(json.dumps({k: v for k, v in json.loads(p.read_text()).items() if k != "session_id"}))
    for at, sid, tool in ((1, world.mine, "data_sample"), (2, world.other, "dataset_import")):  # read before it was there
        world.store.create("part", {"session_id": sid, "type": "tool", "tool": {"state": "completed", "name": tool, "input": {"name": "old"}, "time": {"start": at}}})
    with scope.chat(world, world.mine):
        assert ds.mine() == []
        assert len(ds.rows("gone")) == 6  # still there by name, and on the person's page
    with scope.chat(world, world.other):
        assert ds.mine() == ["old"]
    assert ds.names() == ["gone", "old"] and len(ds.rows("old")) == 6


def test_a_version_is_listed_only_in_the_chat_that_made_it(world):
    from opentrain.evals.registry import Registry

    reg = Registry(world.state)
    make = lambda **k: reg.add(run_id=None, base_model="b", backend="fake", checkpoint="fake://1", **k)  # noqa: E731
    with scope.chat(world, world.kid):
        a = make()
    b = make(training_job_id="far-1")
    world.store.create("job", {"session_id": world.other, "kind": "train", "backend_job": "far-1"})
    make()  # its chat is gone
    for sid, want in ((world.mine, [a.version]), (world.other, [b.version])):
        with scope.chat(world, sid):
            assert [v.version for v in scope.own_versions(reg.versions())] == want


def test_what_is_better_is_decided_on_the_chats_own_scores(world):
    from opentrain.evals.datasets import _own_scored, latest, list_evals

    _add(world, None, "d")
    (world.state / "evals").mkdir(parents=True)
    for i, owner in enumerate((world.other, world.kid)):
        (world.state / "evals" / f"eval_{i}.json").write_text(json.dumps({
            "id": f"eval_{i}", "dataset": "d", "target": f"m{i}", "split": "heldout", "time": i, "grader": {"type": "judge"},
            "rows": [], "summary": {"mean_score": 1, "rows": 5, "pass_rate": 1}, "session_id": owner}))
    with scope.chat(world, world.mine):
        assert latest(world.state, "d", "m0") is None and latest(world.state, "d", "m1")["id"] == "eval_1"
        assert [e["id"] for e in list_evals(world.state, "d")] == ["eval_1"]
    with scope.chat(world, world.store.create("session", {"title": "New"})["id"]):
        assert not list_evals(world.state) and _own_scored(world.state, "d")  # yet its rows stay fixed: they were scored on
    assert len(list_evals(world.state)) == 2


def test_a_tool_and_the_job_it_starts_read_only_their_chat(world):
    import threading

    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.tool import Tool, ToolContext, run

    seen, done = {}, threading.Event()
    jobs = Jobs(world)

    def work(job):
        seen["job"] = scope.current()
        done.set()

    def execute(ctx):
        seen["tool"] = scope.current()
        jobs.start_local(ctx.session_id, "check", "t", work)
        return "ok"

    async def go():
        ctx = ToolContext(world, world.kid, "m", "c", None)
        await run(Tool("t", "t", {"type": "object", "properties": {}}, execute), ctx, {})

    asyncio.run(go())
    assert done.wait(5) and seen == {"tool": world.mine, "job": world.mine} and scope.current() is None


def test_what_another_chat_measured_never_picks_a_recipe_here(world, monkeypatch, tmp_path):
    from opentrain.recipes import ledger, library

    monkeypatch.setattr(ledger, "_home_path", lambda: tmp_path / "home.jsonl")
    monkeypatch.setattr(library, "library_dir", lambda: tmp_path / "library")
    library.save({"id": "r1", "goal": "answer support tickets", "kind": "short"})
    with scope.chat(world, world.other):
        ledger.record(world.state, {"version": "v1", "baseline": "b", "task_kind": "short", "delta": 0.2, "dataset": "d"})
        assert len(ledger.priors("short", None)) == 1
    with scope.chat(world, world.mine):
        assert not ledger.priors("short", None) and not ledger.rows_of(world.state)
        assert "r1" not in [r["id"] for r in library.existing("answer support tickets", "short", "")["saved"]]
    assert len(ledger.priors("short", None)) == 1  # the person's own pages


def test_a_dataset_page_opens_in_its_chat(world):
    _add(world, world.other, "theirs")
    assert _ask_name(world, world.mine) == {"elsewhere": {"chat": world.other, "title": "Theirs"}}
    assert _ask_name(world, world.other)["total"] == 6 == _ask_name(world, None)["total"]


def _ask_name(world, sid):
    return _ask(data_routes.get_dataset, sid, name="theirs")


def test_a_final_test_and_a_gate_are_decided_only_by_their_own_chat(world):
    from opentrain.evals import frozen
    from opentrain.evals.registry import Registry

    d = Datasets(world.state).sealed
    d.mkdir(parents=True, exist_ok=True)
    (d / "d.test.json").write_text(json.dumps({"id": "t1", "dataset": "d", "session_id": world.other, "practice": [], "final": ["1"]}))
    reg = Registry(world.state)
    theirs, gone = (reg.add(run_id=None, base_model="b", backend="fake", checkpoint="fake://1", session_id=s) for s in (world.other, None))
    with scope.chat(world, world.mine):
        with pytest.raises(frozen.FrozenError, match="another chat's test"):
            frozen.claim_final(world.state, "d", "m", [])
        assert scope.others_version(theirs) and not scope.others_version(gone)
    with scope.chat(world, world.other):
        assert frozen.claim_final(world.state, "d", "m", [])["pick"] == "m" and not scope.others_version(theirs)


def test_coding_scores_are_read_from_the_chat_that_took_them(world):
    from opentrain.evals.scores import file_stem, path

    folder = world.state / "heldout" / "scores"

    def save(sid, name, n):
        body = json.dumps({"name": name, "session_id": sid or "", "n": n})
        for p in [folder / f"{name}.json"] + ([folder / "by-chat" / file_stem(sid) / f"{name}.json"] if sid else []):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body)

    n = lambda name: json.loads(p.read_text())["n"] if (p := path(world.state, name)).is_file() else None  # noqa: E731
    save(world.kid, "v1", 1)
    save(world.other, "v1", 2)  # the last to score it, so the shared file is this one's
    save(world.other, "v2", 3)
    save(None, "v3", 4)
    with scope.chat(world, world.mine):
        assert (n("v1"), n("v2"), n("v3")) == (1, None, 4)
    assert (n("v1"), n("v2"), n("v3")) == (2, 3, 4)


def test_a_review_and_the_prices_say_nothing_of_another_chats_work(world):
    from opentrain.kernel import costs, review

    _add(world, world.mine, "mine")
    _add(world, world.other, "theirs")
    ds = Datasets(world.state)
    assert review._here(world, world.mine, ds, None) == ["mine"]
    assert review._here(world, world.mine, ds, ["theirs"]) == ["theirs"]  # a step names it
    for sid, title in ((world.mine, "my sweep"), (world.other, "their secret sweep")):
        world.store.create("job", {"session_id": sid, "kind": "command", "state": "succeeded", "title": title, "cost_usd": 1.0, "time": {"started": 0, "ended": 60}})
    with scope.chat(world, world.mine):
        assert [r.get("title") for r in costs.measured(world).values()] == ["my sweep"]


def test_a_score_of_this_chats_model_taken_elsewhere_never_marks_its_work_scored(world):
    from opentrain.kernel import worklist

    (world.state / "evals").mkdir(parents=True)
    (world.state / "evals" / "eval_x.json").write_text(json.dumps({"id": "eval_x", "dataset": "d", "target": "v1", "split": "heldout",
                                                                  "time": 1, "rows": [], "summary": {}, "session_id": world.other}))
    j = world.store.create("job", {"session_id": world.mine, "kind": "train", "state": "succeeded", "version": "v1"})
    world.store.create("work", {"session_id": world.mine, "items": [{"id": "a", "status": "running", "jobs": [j["id"]]}]})
    assert worklist._synced(world, world.mine)["items"][0]["status"] == "done"


def test_the_general_check_is_every_chats_and_no_chats_to_change(world, monkeypatch):
    from opentrain.evals import frozen, general

    monkeypatch.setattr(general, "rows", lambda: [{**r, "meta": {"skill": "knowledge"}} for r in ROWS])
    ds = Datasets(world.state)
    with scope.chat(world, world.mine):
        with pytest.raises(DatasetError, match="own general check"):
            ds.add("general-check-thinking", ROWS)
    for sid in (world.mine, world.other):  # whichever needs it first makes it, and the next is not refused
        with scope.chat(world, sid):
            name = general.ensure(world.state, None)
            assert ds.heldout_ids(name) and name not in ds.mine()
            for change in (lambda n=name: ds.delete(n), lambda n=name: ds.update_meta(n, system="s"), lambda n=name: ds.add(n, ROWS)):
                with pytest.raises(DatasetError, match="every chat scores on"):
                    change()
            with pytest.raises(DatasetError, match="every chat scores on"):
                frozen.freeze(world.state, world.state, name)
    p = world.state / "datasets" / name / "meta.json"
    p.write_text(json.dumps({k: v for k, v in json.loads(p.read_text()).items() if k != "session_id"}))
    with scope.chat(world, world.mine):  # from before owners were recorded
        ds.mine()
    assert ds.meta(name)["session_id"] == ds.KEPT


def test_each_chat_has_its_own_personal_eval_and_one_seal(world):
    from opentrain.evals import personal

    names = {}
    for sid, rule in ((world.mine, "short"), (world.other, "long")):
        with scope.chat(world, sid):
            assert personal.spec(world.state)["rules"] == []
            names[sid] = personal.add_items(world.state, [{"prompt": f"write {rule}", "reference": "x"}])["dataset"]
            personal.set_focus(world.state, rules=[rule])
    ds = Datasets(world.state)
    assert names[world.mine] != names[world.other]
    for sid, rule in ((world.kid, "short"), (world.other, "long")):
        with scope.chat(world, sid):
            assert personal.spec(world.state)["rules"] == [rule]
            assert rule in json.dumps(ds.meta(personal.datasets(world.state)["custom"])["grader"])
            assert personal.report(world.state)["tracks"]["custom"]["sealed"] == 1
    personal._save(world.state, "sealed_sessions.json", ["s1"])
    with scope.chat(world, world.other):
        assert personal.sealed_sessions(world.state) == {"s1"}


def test_a_chat_does_not_freeze_another_chats_dataset(world):
    from opentrain.evals import frozen

    _add(world, world.other, "theirs")
    with scope.chat(world, world.mine), pytest.raises(DatasetError, match="another chat's dataset"):
        frozen.freeze(world.state, world.state, "theirs")


def test_two_agents_changing_two_old_datasets_at_once_never_wait_for_each_other(world):
    import threading

    ds = Datasets(world.state)
    for n in ("a", "b"):
        _add(world, None, n)
        p = world.state / "datasets" / n / "meta.json"
        p.write_text(json.dumps({k: v for k, v in json.loads(p.read_text()).items() if k != "session_id"}))
    both = threading.Barrier(2)
    real = ds._may_change

    def slow(name):
        if scope.current():
            both.wait(5)  # each holds its own dataset's lock
        real(name)

    ds._may_change = slow

    def edit(n):
        with scope.chat(world, world.mine):
            ds.update_meta(n, description="x")

    ts = [threading.Thread(target=edit, args=(n,), daemon=True) for n in ("a", "b")]
    [t.start() for t in ts]
    [t.join(5) for t in ts]
    assert not any(t.is_alive() for t in ts) and ds.meta("a")["description"] == ds.meta("b")["description"] == "x"


def test_a_final_another_chat_scored_is_not_this_chats_result(world):
    from opentrain.evals import frozen

    d = Datasets(world.state).sealed
    d.mkdir(parents=True, exist_ok=True)
    (d / "d.test.json").write_text(json.dumps({"id": "t1", "dataset": "d", "session_id": world.mine, "practice": [], "final": ["1"]}))
    f = frozen._final_file(world.state, "d")
    f.parent.mkdir(parents=True, exist_ok=True)
    (world.state / "evals").mkdir(parents=True)
    for owner, want in ((world.other, False), (world.kid, True)):
        (world.state / "evals" / "eval_1.json").write_text(json.dumps({"id": "eval_1", "dataset": "d", "target": "m", "split": "final", "slice": "final",
                                                                      "time": 1, "rows": [], "summary": {"mean_score": 1}, "session_id": owner}))
        f.write_text(json.dumps({"pick": "m", "picks": ["m"], "evals": {"m": "eval_1"}, "scored": True}))
        r = frozen.report_of(world, world.mine)
        assert r["verified"] is want and bool(r["tests"][0]["final"]["scores"]) is want


def test_a_final_another_chat_began_is_scored_again_and_not_finished_with_its_scores(world):
    from opentrain.evals import frozen

    d = Datasets(world.state).sealed
    d.mkdir(parents=True, exist_ok=True)
    (d / "d.test.json").write_text(json.dumps({"id": "t1", "dataset": "d", "session_id": world.mine, "practice": [], "final": ["1"]}))
    (world.state / "evals").mkdir(parents=True)
    (world.state / "evals" / "eval_1.json").write_text(json.dumps({"id": "eval_1", "dataset": "d", "target": "base", "split": "final", "slice": "final",
                                                                  "time": 1, "rows": [], "summary": {"mean_score": 1}, "session_id": world.other}))
    f = frozen._final_file(world.state, "d")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"pick": "x", "picks": ["x"], "evals": {"base": "eval_1"}}))
    with scope.chat(world, world.mine):
        assert frozen.claim_final(world.state, "d", "m", ["base"])["evals"] == {}


def test_an_old_dataset_is_not_given_to_a_chat_whose_try_made_nothing(world):
    _add(world, None, "d")
    p = world.state / "datasets" / "d" / "meta.json"
    p.write_text(json.dumps({**{k: v for k, v in json.loads(p.read_text()).items() if k != "session_id"}, "created": 10}))
    for at, sid, tool, key in ((1, world.other, "dataset_generate", "into"), (9, world.mine, "dataset_import", "name"),
                               (20, world.other, "dataset_add", "name")):
        world.store.create("part", {"session_id": sid, "type": "tool", "tool": {"state": "completed", "name": tool,
                                    "input": {key: "d"}, "time": {"start": at}}})
    with scope.chat(world, world.mine):
        assert Datasets(world.state).mine() == ["d"]


def test_a_chat_keeps_its_personal_eval_when_another_chats_goes_or_changes(world):
    from opentrain.evals import personal

    personal._save(world.state, "spec.json", {"rules": ["old"], "repos": [], "updated": "2026-01-01T00:00:00+00:00"})
    old = 1767225600.0  # that moment
    for at, sid in ((old, world.mine), (old + 99, world.other)):
        world.store.create("part", {"session_id": sid, "type": "tool", "tool": {"state": "completed", "name": "personal_eval",
                                    "input": {"step": "focus"}, "time": {"start": at}}})
    names = {}
    for sid, want in ((world.mine, ["old"]), (world.other, [])):
        with scope.chat(world, sid):
            assert personal.spec(world.state)["rules"] == want
            names[sid] = personal.add_items(world.state, [{"prompt": f"do {sid}", "reference": "x"}])["dataset"]
    Datasets(world.state).delete(names[world.mine])  # the person, on the Datasets page
    with scope.chat(world, world.other):
        assert personal.datasets(world.state)["custom"] == names[world.other]


def test_a_dataset_only_named_like_the_general_check_stays_its_chats(world):
    from opentrain.evals import general

    ds = Datasets(world.state)
    ds.add("general-check", ROWS, source={"hf": "cais/mmlu"})
    ds.update_meta("general-check", session_id=world.mine)
    with scope.chat(world, world.mine):
        assert "general-check" in ds.mine()
        with pytest.raises(ValueError, match="only named like it"):
            general.ensure(world.state, None)


def test_a_glance_reads_the_last_thing_the_agent_said_and_only_that(world):
    from opentrain.server.app import last_said

    msgs = [{"role": "assistant", "parts": [{"type": "text", "text": "first"}]},
            {"role": "assistant", "parts": [{"type": "text", "text": "so far"}, {"type": "tool"}, {"type": "text", "text": "done: 71 of 80"}]},
            {"role": "assistant", "parts": [{"type": "tool"}, {"type": "text", "text": " "}]},  # nothing said yet in this one
            {"role": "user", "parts": [{"type": "text", "text": "thanks"}]}]
    assert last_said(msgs) == "done: 71 of 80" and last_said([]) == ""
