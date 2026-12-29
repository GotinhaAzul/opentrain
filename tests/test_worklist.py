"""The work list: what a filed recipe proposed to try gets an item, and every item ends with a status the record backs."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from opentrain.kernel import plan, worklist
from opentrain.kernel.store import Store
from opentrain.recipes import design as D

RECIPE = {"id": "r1", "base_model": "org/base", "training": {"method": "sft", "settings": {"lr": 1e-4}, "why": "w"},
          "options": [{"choice": "base model", "values": ["org/base", "org/other", "other/family"]}],
          "data_steps": ["generate rows with a teacher"], "baseline": {"option": "the base with a prompt"},
          "eval": "held-out rows, exact match", "unread": {"training.reward": "-1 to +2 per turn"}}


def _project(tmp_path):
    store = Store(tmp_path / ".opentrain")
    p = SimpleNamespace(state=tmp_path / ".opentrain", store=store, session=lambda sid: store.get("session", sid),
                        services={})
    store.create("session", {"id": "ses_a", "title": "a"})
    return p


def _eval(p, eid, score, rows=None, **summary):
    d = p.state / "evals"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{eid}.json").write_text(json.dumps({"id": eid, "dataset": "d", "target": eid, "split": "train",
                                               "summary": {"mean_score": score, **summary}, "rows": rows or []}))


def _say(p, text):
    m = p.store.create("message", {"session_id": "ses_a", "role": "user"})
    p.store.create("part", {"session_id": "ses_a", "message_id": m["id"], "type": "text", "text": text})


def test_what_the_recipe_proposes_is_an_item_and_unsupported_fields_are_not_run(tmp_path):
    p = _project(tmp_path)
    fit = {"not_applied": [{"setting": "num_generations", "value": 8, "why": "not on this trainer"}]}
    w = worklist.build(p, "ses_a", RECIPE, fit)
    kinds = [(i["kind"], i["status"]) for i in w["items"]]
    # data steps, settings, the baseline and the eval run anyway: they are not items to tick off
    assert kinds == [("main", "proposed"), ("option", "proposed"), ("option", "proposed"),
                     ("unsupported", "not_run"), ("unsupported", "not_run"), ("final", "proposed")]
    assert w["items"][3]["reason"] == "unsupported: training.reward"
    assert w["items"][4]["reason"] == "unsupported: settings.num_generations"
    assert w["items"][5]["title"] == worklist.SHIP_TITLE
    assert "all the" not in worklist.SHIP_DETAIL.lower()  # the delivery step prescribes no method or data share
    lines = worklist.report_lines(p, "ses_a")
    assert lines[0] == "Delivered: nothing scored; delivery step not done: not started"
    # the chat's own eval script scored the model: said as self-scored, not "nothing scored"
    from opentrain.evals.frozen import record_self_scored

    record_self_scored(p.state, "job_9", ['{"metric": "pass@1", "value": 0.61, "higher_is_better": true}'],
                       session_id="ses_a")
    record_self_scored(p.state, "job_0", ['{"metric": "pass@1", "value": 0.2}'], session_id="ses_other")
    first = worklist.report_lines(p, "ses_a")[0]
    assert first.startswith("Delivered: no recorded score; self-scored by its own scripts (not frozen): "
                            "pass@1 0.61 (run job_9)") and "job_0" not in first
    assert "w1 Main plan: sft on org/base: not done" in lines[2]
    assert any("not_run (unsupported: training.reward)" in ln for ln in lines)


def test_the_recipe_check_keeps_the_fields_it_does_not_read():
    payload = {"goal": "g", "datasets": [{"name": "d", "url": "https://x.org/d", "format": "multi-turn"}],
               "training": {"method": "rl", "why": "w", "reward": {"ok": 2, "bad": -1}},
               "sources": [{"claim": "c", "url": "https://x.org/p"}], "eval": "held-out rows", "rollouts": 4}
    r = D.check(payload)
    assert set(r.unread) == {"rollouts", "training.reward", "datasets[0].format"}
    assert "training.reward" in D.render(r)


def test_scored_needs_something_behind_it_and_nothing_else_needs_proof(tmp_path):
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    with pytest.raises(worklist.WorkError, match="nothing bound to this item"):
        worklist.update(p, "ses_a", "w1", "scored")
    with pytest.raises(worklist.WorkError, match="nothing bound to this item"):
        worklist.update(p, "ses_a", "w1", "scored", evidence=["eval:eval_none"])
    _eval(p, "eval_a", 0.7)
    it = worklist.update(p, "ses_a", "w1", "scored", evidence=["eval:eval_a"], outcome="won")
    assert it["status"] == "scored" and it["evidence"][0]["mean_score"] == 0.7
    # every other status takes one plain sentence: no refs, no type checks, no budget or time rule
    with pytest.raises(worklist.WorkError, match="say why in a sentence"):
        worklist.update(p, "ses_a", "w2", "not_run")
    assert worklist.update(p, "ses_a", "w2", "not_run", reason="plateaued at two sizes")["status"] == "not_run"
    it = worklist.update(p, "ses_a", "w3", "deferred", reason="budget", evidence=["spend", "said:whatever"])
    assert it["status"] == "deferred" and [e["type"] for e in it["evidence"]] == ["note", "note"]
    assert worklist.update(p, "ses_a", "w4", "replaced", reason="their own rows are better")["status"] == "replaced"
    assert worklist.update(p, "ses_a", "w1", "failed", reason="the trainer rejected the setting")["status"] == "failed"
    assert worklist.update(p, "ses_a", "w5", "inconclusive", reason="too few rows to tell")["status"] == "inconclusive"
    assert worklist.update(p, "ses_a", "w2", "done")["status"] == "done"  # done needs no reason


def test_statuses_follow_the_jobs_bound_to_each_item(tmp_path):
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    job = p.store.create("job", {"session_id": "ses_a", "kind": "train", "state": "running"})
    assert worklist.job_started(p, "ses_a", "w2", job["id"]) == "w2"
    assert worklist.shown(p, "ses_a")["items"][1]["status"] == "running"
    _eval(p, "eval_a", 0.6)
    p.store.update("job", job["id"], {"state": "succeeded", "result": {"eval": "eval_a"}})
    it = worklist.shown(p, "ses_a")["items"][1]
    assert it["status"] == "scored" and it["evidence"][0]["eval"] == "eval_a"
    bad = p.store.create("job", {"session_id": "ses_a", "kind": "train", "state": "failed"})
    worklist.job_started(p, "ses_a", "w3", bad["id"])
    assert worklist.shown(p, "ses_a")["items"][2]["status"] == "failed"
    # an item the agent set aside runs again when a job of its starts; a success with no eval is done, not scored
    worklist.update(p, "ses_a", "w1", "deferred", reason="later")
    again = p.store.create("job", {"session_id": "ses_a", "kind": "command", "state": "succeeded"})
    worklist.job_started(p, "ses_a", "w1", again["id"])
    assert worklist.shown(p, "ses_a")["items"][0]["status"] == "done"
    # a bound job that succeeded is enough for the agent's own scored
    assert worklist.update(p, "ses_a", "w1", "scored", outcome="kept")["status"] == "scored"


@pytest.mark.parametrize("item", ["w1", "final"])
@pytest.mark.parametrize("said,then", [("item done", "done"), ("job done", "done"), ("job failed", "failed"), ("ran again", "done")])
def test_an_exit_0_whose_log_ends_in_an_error_leaves_its_item_open_until_it_is_settled(tmp_path, item, said, then):
    """Laxman's review of #294: the plan step stayed open, and the work item of the same job was marked done."""
    from opentrain.evals.registry import Registry

    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    item = worklist.shown(p, "ses_a")["items"][-1]["id"] if item == "final" else item

    def now():
        return next(i for i in worklist.shown(p, "ses_a")["items"] if i["id"] == item)

    def run(**result):
        j = p.store.create("job", {"session_id": "ses_a", "kind": "train", "state": "succeeded", "result": result})
        worklist.job_started(p, "ses_a", item, j["id"])
        Registry(p.state).add(run_id=None, base_model="org/base", backend="modal", checkpoint="c", training_job_id=j["id"])
        return j["id"]

    job = run(log_ends_in="ValueError: no rows")
    assert now()["status"] == "running" and not now()["done"] and now()["unsettled"] == [job]
    assert item in [i["id"] for i in worklist.open_items(p, "ses_a")]
    assert f"run {job} ended without its outcome being seen" in "\n".join(worklist.report_lines(p, "ses_a"))
    if said == "item done":
        worklist.update(p, "ses_a", item, "done")
    elif said == "ran again":
        run()
    else:
        p.store.update("job", job, {"judged": {"status": said.split()[1], "reason": "no rows were read"}})
    assert now()["status"] == then and "unsettled" not in now()
    assert "without its outcome being seen" not in "\n".join(worklist.report_lines(p, "ses_a"))


def test_the_delivery_step_closes_on_a_registered_version_or_a_sentence(tmp_path):
    from opentrain.evals.registry import Registry

    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    final = worklist.shown(p, "ses_a")["items"][-1]
    assert final["kind"] == "final" and not final["done"] and "bring_back" not in final
    assert final["id"] in [i["id"] for i in worklist.open_items(p, "ses_a")]
    job = p.store.create("job", {"session_id": "ses_a", "kind": "train", "state": "succeeded"})
    worklist.job_started(p, "ses_a", final["id"], job["id"])
    final = worklist.shown(p, "ses_a")["items"][-1]
    assert final["status"] == "running" and not final["done"] and final["unshipped"]  # no version yet
    v = Registry(p.state).add(run_id=None, base_model="org/base", backend="modal", checkpoint="c",
                              training_job_id=job["id"])
    final = worklist.shown(p, "ses_a")["items"][-1]
    # registered is not evaluated: delivered and closed, never "scored" without an eval of it
    assert final["status"] == "done" and final["done"] and final["version"] == v.version
    assert worklist.report_lines(p, "ses_a")[0] == f"Delivered: delivery step ({v.version}), with no eval of it recorded"
    p.store.update("job", job["id"], {"result": {"eval": "eval_final"}})  # an eval of it recorded: scored
    final = worklist.shown(p, "ses_a")["items"][-1]
    assert final["status"] == "scored" and final["version"] == v.version
    assert worklist.report_lines(p, "ses_a")[0] == f"Delivered: delivery step ({v.version})"


def test_a_delivery_step_marked_done_closes_it(tmp_path):
    """``done`` (a success with no eval) is one of the statuses the agent may set: on the delivery step it closes
    it, so the run is not woken for it and the report does not call it not started."""
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    final = worklist.shown(p, "ses_a")["items"][-1]
    worklist.update(p, "ses_a", final["id"], "done")
    assert worklist.shown(p, "ses_a")["items"][-1]["done"]
    assert final["id"] not in [i["id"] for i in worklist.open_items(p, "ses_a")]
    line = worklist.report_lines(p, "ses_a")[0]
    # closed by the agent's call, but nothing shows a delivered model: never reported as delivered
    assert "Delivered: delivery step" not in line and "not started" not in line
    assert "delivery step not done: marked done by the agent, with no model version registered by it" in line


def test_a_skipped_delivery_step_says_nothing_is_live_the_scores_and_why(tmp_path):
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    _eval(p, "eval_a", 0.6)
    worklist.update(p, "ses_a", "w2", "scored", evidence=["eval_a"])
    final = worklist.shown(p, "ses_a")["items"][-1]["id"]
    worklist.update(p, "ses_a", final, "not_run", reason="the pilot is the best model: more data hurt it")
    assert final not in [i["id"] for i in worklist.open_items(p, "ses_a")]
    line = worklist.report_lines(p, "ses_a")[0]
    assert line.startswith("Delivered: no version of this chat is live through the gate; ")
    assert any(ln.startswith("Scores recorded here: 1, ") for ln in worklist.report_lines(p, "ses_a"))
    assert line.endswith("delivery step not done: the pilot is the best model: more data hurt it")


def test_a_job_binds_only_to_the_item_its_call_names_never_by_its_name_or_command(tmp_path):
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    assert not hasattr(worklist, "infer")
    job = p.store.create("job", {"session_id": "ses_a", "kind": "command", "state": "running"})
    # a command naming an option's value, a final run, or an item id binds nothing
    for hint in ("python train.py --base other/family", "the final run, all the data", "rerun of w3"):
        assert worklist.job_started(p, "ses_a", None, job["id"], hint=hint) is None
    assert all(not i["jobs"] for i in worklist.record(p, "ses_a")["items"])
    assert worklist.job_started(p, "ses_a", "w2", job["id"]) == "w2"
    # a plan step binds the one item that runs under it, and nothing when none or several do
    assert worklist.job_started(p, "ses_a", "s9", job["id"]) is None
    first = p.store.create("job", {"session_id": "ses_a", "kind": "train", "state": "running"})
    assert worklist.job_started(p, "ses_a", "w2", first["id"], step="s2") == "w2"  # w2 runs under step s2
    again = p.store.create("job", {"session_id": "ses_a", "kind": "train", "state": "running"})
    assert worklist.job_started(p, "ses_a", "s2", again["id"]) == "w2"
    assert again["id"] in next(i for i in worklist.record(p, "ses_a")["items"] if i["id"] == "w2")["jobs"]
    other = p.store.create("job", {"session_id": "ses_a", "kind": "train", "state": "running"})
    worklist.job_started(p, "ses_a", "w1", other["id"], step="s2")  # now two items run under s2
    assert worklist.job_started(p, "ses_a", "s2", other["id"]) is None


def test_planned_settings_show_beside_what_was_built_and_no_number_is_read_from_prose(tmp_path):
    p = _project(tmp_path)
    recipe = {**RECIPE, "data_steps": ["generate 2,000 rows with a teacher"],
              "training": {**RECIPE["training"], "settings": {"lr": 1e-4, "epochs": 3, "rows": 2000}}}
    worklist.build(p, "ses_a", recipe)
    main = worklist.record(p, "ses_a")["items"][0]
    # from the structured settings only, every number (lr too); "2,000 rows" in a data step's words is not read
    assert main["planned"] == [{"what": "lr", "value": 0.0001}, {"what": "epoch", "value": 3},
                               {"what": "row", "value": 2000}]
    job = p.store.create("job", {"session_id": "ses_a", "kind": "command", "state": "succeeded",
                                 "result": {"rows": 1990}, "summary": "built 5 epochs"})
    worklist.job_started(p, "ses_a", "w1", job["id"])
    # shown whatever the gap: information, no cutoff; the job's summary words are not read
    assert worklist.shown(p, "ses_a")["items"][0]["short"] == ["planned 2000 row, built 1990"]
    it = worklist.update(p, "ses_a", "w1", "scored", evidence=[job["id"]], built={"epochs": 1})
    assert it["short"] == ["planned 3 epoch, built 1", "planned 2000 row, built 1990"]
    assert any("planned 3 epoch, built 1" in ln for ln in worklist.report_lines(p, "ses_a"))
    said = worklist.update(p, "ses_a", "w1", "scored", evidence=[job["id"]], built="1 epoch of 900 rows")
    assert said["built_said"] == "1 epoch of 900 rows" and said["built"] == []  # kept as said, never parsed


def test_gaps_the_recipe_lists_become_proposed_items_and_prose_is_never_split_into_items(tmp_path):
    p = _project(tmp_path)
    w = worklist.build(p, "ses_a", {**RECIPE, "gaps": ["The system prompt is unknown", "Label noise not measured"]})
    gaps = [i for i in w["items"] if i["kind"] == "gap"]
    assert [(i["title"], i["status"]) for i in gaps] == [("Gap: The system prompt is unknown", "proposed"),
                                                         ("Gap: Label noise not measured", "proposed")]
    w = worklist.build(p, "ses_b", {**RECIPE, "gaps": "Assumed the 4B. The system prompt is unknown."})
    assert not [i for i in w["items"] if i["kind"] == "gap"]


def test_best_lists_each_tests_leader_and_reads_direction_from_the_record(tmp_path):
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    d = p.state / "evals"
    d.mkdir(parents=True, exist_ok=True)
    recs = (("eval_a", "test", 0.30, 1, {"direction": "lower"}), ("eval_b", "test", 0.20, 2, {"direction": "lower"}),
            # a scorer-command test: its own higher_is_better says lower is better (a word error rate)
            ("eval_c", "wer", 9.0, 3, {"summary_extra": {"metric": "wer", "higher_is_better": False}}),
            ("eval_d", "wer", 4.0, 4, {"summary_extra": {"metric": "wer", "higher_is_better": False}}))
    for eid, ds, score, t, extra in recs:
        summary = {"mean_score": score, **extra.pop("summary_extra", {})}
        (d / f"{eid}.json").write_text(json.dumps({"id": eid, "dataset": ds, "target": eid, "split": "heldout",
                                                   "time": t, "summary": summary, "rows": [], **extra}))
    for item, eid in (("w1", "eval_a"), ("w2", "eval_b"), ("w3", "eval_c"), ("w5", "eval_d")):
        worklist.update(p, "ses_a", item, "scored", evidence=[eid])
    got = [(s["dataset"], s["eval"], s["higher_is_better"]) for s in worklist.scores(p, "ses_a")]
    assert got == [("wer", "eval_d", False), ("wer", "eval_c", False),  # every one, each way said, newest first
                   ("test", "eval_b", False), ("test", "eval_a", False)]


def test_a_loss_within_noise_is_inconclusive_and_carries_to_next_to_try(tmp_path, monkeypatch):
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    _eval(p, "eval_a", 0.70)
    _eval(p, "eval_b", 0.68)
    _eval(p, "eval_c", 0.70, graded=10)  # per-row means: higher is better
    _eval(p, "eval_d", 0.68, graded=10)
    monkeypatch.setattr(worklist, "within_noise", lambda project, a, b: {a, b} == {"eval_d", "eval_c"})
    # lost or not is read from the scores in the record's direction, never from the agent's word for it
    it = worklist.update(p, "ses_a", "w2", "scored", evidence=["eval:eval_d"], outcome="better", against="eval:eval_c")
    assert it["status"] == "inconclusive" and it["outcome"] == "lost by less than noise (two-sided paired test, p > 0.05)"
    won = worklist.update(p, "ses_a", "w2", "scored", evidence=["eval:eval_c"], outcome="lost", against="eval:eval_d")
    assert won["status"] == "scored"
    # no direction on the record: no claim of a loss
    monkeypatch.setattr(worklist, "within_noise", lambda project, a, b: True)
    assert worklist.update(p, "ses_a", "w2", "scored", evidence=["eval:eval_b"], against="eval:eval_a")["status"] == "scored"
    it = worklist.update(p, "ses_a", "w2", "scored", evidence=["eval:eval_d"], against="eval:eval_c")
    assert [e["title"] for e in worklist.next_to_try(p, "ses_a")] == [it["title"], "training.reward: -1 to +2 per turn"]
    # the next recipe filed in this chat keeps what is left to try, with the items left open
    worklist.build(p, "ses_a", {**RECIPE, "id": "r2", "options": []})
    nxt = worklist.next_to_try(p, "ses_a")
    carried = [e for e in nxt if e["from"] == "r1"]
    assert carried[0] == {"title": "Main plan: sft on org/base", "status": "not done", "from": "r1"}
    assert {"title": it["title"], "status": "inconclusive", "from": "r1"} in carried


def _scored(p, eid, target, t, groups, dataset="d", sid="ses_a"):
    """An eval of the chat on held-out rows: ``groups`` is {field: {value: (passed, rows)}}."""
    cells = {f: {v: {"rows": n, "graded": n, "passed": ok, "pass_rate": round(ok / n, 4), "mean_score": round(ok / n, 4)}
                 for v, (ok, n) in g.items()} for f, g in groups.items()}
    ok, n = (sum(c[i] for c in next(iter(groups.values())).values()) for i in (0, 1))
    _eval(p, eid, round(ok / n, 4), graded=n, passed=ok, pass_rate=round(ok / n, 4), errors=0, groups=cells)
    f = p.state / "evals" / f"{eid}.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), "dataset": dataset, "target": target, "time": t,
                             "split": "heldout", "session_id": sid}))


def _closing(p):
    """What the closing brief says of the scores: its scores line and the work report."""
    from opentrain.kernel import autonomy

    return autonomy.scores(p, "ses_a"), "\n".join(worklist.report_lines(p, "ses_a"))


def test_running_out_picks_no_version_and_a_mean_goes_with_its_groups(tmp_path):
    """Ghost, Dec 26: "best so far" named v1 (0 of 376 call rows right, first of the work list's evidence) after v3 to
    v5 were scored, and the deliverable led with v5's 0.878 on a test where it got 0 of 144 call rows right."""
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    worklist.hand_over(p, "ses_a", "the time is up")
    lines = worklist.report_lines(p, "ses_a")
    assert lines[0].startswith("Delivered: nothing scored") and "The work stopped with items open: the time is up." in lines
    _scored(p, "eval_1", "v1", 1, {"has_target": {"calls": (0, 376), "none": (3224, 3254)}})
    worklist.update(p, "ses_a", "w1", "scored", evidence=["eval_1"])
    _scored(p, "eval_4", "v4", 4, {"has_target": {"calls": (3, 144), "none": (1000, 1034)}})  # tied to no item
    _scored(p, "eval_5", "v5", 5, {"has_target": {"calls": (0, 144), "none": (1034, 1034)}})
    _scored(p, "eval_9", "v9", 9, {"has_target": {"calls": (9, 144), "none": (9, 1034)}}, sid="ses_other")
    line, work = _closing(p)
    assert "Scores recorded here: 3, of 3 model(s) on 1 test(s), none ranked; each with its groups is in `eval results`" in work
    assert "v5 on d 0.878 (eval_5; has_target: calls 0/144, none 1034/1034)" in line
    assert "calls 3/144" in line and "calls 0/376" in line and "v9" not in line + work
    assert "best" not in (line + work).lower()  # nothing names a leader


@pytest.mark.parametrize(("versions", "tests", "values"), [(5, 4, 2), (10, 1, 30), (10, 4, 30), (30, 8, 2), (30, 8, 30)])
def test_the_closing_report_is_bounded_whatever_was_scored(tmp_path, versions, tests, values):
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    for v in range(1, versions + 1):
        for d in range(tests):
            _scored(p, f"eval_{v:03d}_{d}", f"v{v}", v * 100 + d, dataset=f"set-{d}",
                    groups={"tool": {f"tool_{k}": (0 if k == 7 else 5, 10) for k in range(values)}})
    line, work = _closing(p)
    assert len(line) < 4200 and len(work) < 1500
    assert f"Scores recorded here: {versions * tests}, of {versions} model(s) on {tests} test(s)" in work
    # no tools are left to look a score up with: the newest are always here, a group at zero with them
    listed = [f"eval_{v:03d}_{d}" in line for v in range(versions, 0, -1) for d in range(tests - 1, -1, -1)]
    n = sum(listed)
    assert n >= min(8, versions * tests) and all(listed[:n])
    assert n == versions * tests or f"{versions * tests - n} more not listed here: each score is in `eval results`" in line
    assert values == 2 or "tool_7 0/10" in line


def _finals(monkeypatch, tests, models, values, others=0):
    """The report line of ``tests`` frozen tests with ``models`` scored on each final, beside ``others`` newer evals."""
    from opentrain.evals import frozen

    cells = {"tool": {f"tool_{k}": {"passed": 5, "graded": 10, "mean_score": 0.5, "pass_rate": 0.5} for k in range(values)}}
    many = [{"eval": f"eval_{i}", "dataset": "other", "model": f"v{i}", "mean_score": 0.5, "time": i} for i in range(others)]
    ts = [{"id": f"test_{t}", "dataset": f"main-{t}", "final_rows": 90, "final": {
        "scored": True, "pick": "v3", "picks": ["v3"], "scores": {
            f"v{m}": {"eval": f"eval_f{t}_{m}", "mean_score": 0.61, "groups": cells} for m in range(models)}}}
        for t in range(tests)]
    monkeypatch.setattr(frozen, "report", lambda state, sid: {
        "tests": ts, "self_scored": [], "data_checks": [], "recorded": {"evals": many, "tasks": [], "gates": []}})
    return frozen.report_line


@pytest.mark.parametrize(("tests", "models", "values"), [(1, 4, 2), (8, 5, 2), (8, 5, 30), (10, 4, 5)])
def test_every_final_score_is_in_the_report_beside_more_evals_than_fit(tmp_path, monkeypatch, tests, models, values):
    line = _finals(monkeypatch, tests, models, values, others=300)(tmp_path / ".opentrain", "ses_a")
    assert all(f"v{m}{' (pick)' if m == 3 else ''} 0.610 (eval_f{t}_{m}" in line for t in range(tests) for m in range(models))
    assert " more not listed here" in line and len(line) < 4200
    assert "v299 on other 0.500 (eval_299)" in line or tests > 1  # then the newest


@pytest.mark.parametrize("status", ["running", "not_run", "done"])
def test_the_version_the_gate_put_live_is_said_when_the_delivery_step_names_another(tmp_path, status):
    from opentrain.evals.registry import Registry

    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    _scored(p, "eval_1", "v1", 1, {"kind": {"a": (1, 2)}})
    reg = Registry(p.state)
    first, second = (reg.add(run_id=None, base_model="m", backend="fake", checkpoint=f"fake://{x}", session_id="ses_a").version
                     for x in "ab")

    def line():
        w = worklist.shown(p, "ses_a")
        w["items"][-1] = {**w["items"][-1], "version": second, "status": status, "done": status != "running"}
        return worklist.shipped_line(p, "ses_a", w)

    assert "the gate put" not in line()
    assert status == "done" or "no version of this chat is live through the gate" in line()
    reg.promote(first, "gate passed")
    assert f"the gate put {first} live" in line() and "no version of this chat" not in line()


STEPS = [{"kind": "eval", "label": "Score the base", "estimate_usd": 1.0},
         {"kind": "train", "label": "SFT, recipe's pick", "estimate_usd": 2.0},
         {"kind": "train", "label": "SFT, option b", "estimate_usd": 2.0}]


def test_a_job_is_bound_to_the_step_or_item_that_launched_it(tmp_path):
    p = _project(tmp_path)
    plan.set_plan(p, "ses_a", "r", STEPS)
    plan.approve(p, "ses_a")
    assert plan.require(p, "ses_a", "train", prefer="s3") == "s3"  # not the first open train step
    worklist.build(p, "ses_a", RECIPE)
    job = p.store.create("job", {"session_id": "ses_a", "kind": "train", "state": "running"})
    plan.link(p, "ses_a", "s3", job["id"])
    worklist.job_started(p, "ses_a", "w2", job["id"], "s3")
    it = worklist.record(p, "ses_a")["items"][1]
    assert it["status"] == "running" and it["jobs"] == [job["id"]] and it["step"] == "s3"
    assert worklist.step_for(p, "ses_a", "w2") == "s3" and worklist.step_for(p, "ses_a", "s2") == "s2"
    again = plan.require(p, "ses_a", "train", prefer="s3")  # its step has a job: one more run of it, never another step
    assert next(s for s in plan._record(p, "ses_a")["steps"] if s["id"] == again)["of"] == "s3"


def test_paid_operations_take_an_item_argument():
    from opentrain.kernel.tool import Registry
    from opentrain.kernel.tools import add_all

    reg = add_all(Registry())
    for name in worklist.BINDS:
        t = reg.tools[name]
        assert t.binds and "item" in t.schema["properties"], name
    assert "item" in reg.tools["plan"].actions


def test_an_unpaid_job_still_binds_to_the_item_its_call_named(tmp_path):
    """No plan step (a free job): the item the call named still gets the job, and one with no item and no match
    binds to nothing."""
    from opentrain.kernel.tools.train import _plan_link

    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    named = p.store.create("job", {"session_id": "ses_a", "kind": "command", "state": "running", "title": "probe"})
    _plan_link(SimpleNamespace(project=p, session_id="ses_a", for_item="w5"), None, named)
    loose = p.store.create("job", {"session_id": "ses_a", "kind": "command", "state": "running", "title": "probe"})
    _plan_link(SimpleNamespace(project=p, session_id="ses_a", for_item=None), None, loose, hint="python probe.py")
    by = {i["id"]: i["jobs"] for i in worklist.record(p, "ses_a")["items"]}
    assert by["w5"] == [named["id"]] and not any(loose["id"] in j for j in by.values())


def test_a_lower_is_better_loss_within_noise_reads_the_direction_from_the_record(tmp_path, monkeypatch):
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    _eval(p, "wer_new", 0.31, higher_is_better=False)
    _eval(p, "wer_old", 0.22, higher_is_better=False)
    monkeypatch.setattr(worklist, "within_noise", lambda project, a, b: True)
    # a higher error rate is the loss, though the number is bigger
    assert worklist.update(p, "ses_a", "w2", "scored", evidence=["eval:wer_new"],
                           against="eval:wer_old")["status"] == "inconclusive"
    assert worklist.update(p, "ses_a", "w2", "scored", evidence=["eval:wer_old"],
                           against="eval:wer_new")["status"] == "scored"


def test_an_out_of_memory_launch_keeps_its_item_in_next_to_try_with_the_reason(tmp_path):
    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    job = p.store.create("job", {"session_id": "ses_a", "kind": "train", "state": "failed",
                                 "failure": {"kind": "oom"}})
    worklist.job_started(p, "ses_a", "w2", job["id"])
    item = next(i for i in worklist.shown(p, "ses_a")["items"] if i["id"] == "w2")
    assert item["status"] == "failed" and "oom" in item["reason"]
    nxt = [e for e in worklist.next_to_try(p, "ses_a") if e["title"] == item["title"]]
    assert nxt and nxt[0]["status"] == "failed" and "oom" in nxt[0]["reason"]
    # a later run of it that works clears the launch failure as its reason
    ok = p.store.create("job", {"session_id": "ses_a", "kind": "train", "state": "succeeded"})
    worklist.job_started(p, "ses_a", "w2", ok["id"])
    item = next(i for i in worklist.shown(p, "ses_a")["items"] if i["id"] == "w2")
    assert item["status"] == "done" and "reason" not in item


def test_a_version_promoted_through_the_gate_closes_the_delivery_step(tmp_path):
    from opentrain.evals.registry import Registry

    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    job = p.store.create("job", {"kind": "train", "state": "succeeded", "session_id": "ses_a"})
    v = Registry(p.state).add(run_id=None, base_model="org/base", backend="modal", checkpoint="c",
                              training_job_id=job["id"])
    assert worklist.shown(p, "ses_a")["items"][-1]["status"] != "scored"  # registered, not live: not delivered
    Registry(p.state).promote(v.version, "gate passed")
    final = worklist.shown(p, "ses_a")["items"][-1]
    assert final["status"] == "scored" and final["version"] == v.version and final["done"]
    assert worklist.report_lines(p, "ses_a")[0].startswith(f"Delivered: {v.version}, promoted by the gate")


def test_the_end_summary_names_the_promoted_version_the_chat_registered_not_a_higher_scored_reject(tmp_path):
    """R6 tool-agent: the summary called a rejected fine-tune "best so far" when the chat had shipped another one."""
    from opentrain.evals.registry import Registry

    p = _project(tmp_path)
    worklist.build(p, "ses_a", RECIPE)
    worklist.update(p, "ses_a", worklist.shown(p, "ses_a")["items"][-1]["id"], "done")
    reg = Registry(p.state)
    reg.add(run_id=None, base_model="m", backend="fake", checkpoint="fake://a", decision="rejected: over-cautious")
    v = reg.add(run_id=None, base_model="m", backend="fake", checkpoint="fake://b", session_id="ses_a")
    reg.record_gate(v.version, "promoted", {"candidate_score": 0.67, "baseline_score": 0.55, "baseline": "base",
                                            "judged_on": "t"})
    reg.promote(v.version, "gate passed")
    line = worklist.report_lines(p, "ses_a")[0]
    assert line.startswith(f"Delivered: {v.version}, promoted by the gate (0.67 against base at 0.55 on t")
