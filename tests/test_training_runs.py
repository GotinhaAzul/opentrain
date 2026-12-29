"""Training runs (``kernel.training_runs``): which jobs belong together, what a script says it made, and whether a
run's model beat the base. The shapes are those of real jobs; nothing here is told from a title."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from opentrain.kernel import training_runs as tr
from opentrain.kernel.store import Store


@pytest.fixture
def project(tmp_path):
    p = SimpleNamespace(state=tmp_path / "state", directory=tmp_path)
    p.state.mkdir()
    p.store = Store(p.state)
    p.sid = p.store.create("session", {"title": "Goal"})["id"]
    p.clock = 1000.0
    yield p
    p.store.close()


def job(p, kind="train", state="succeeded", **extra):
    p.clock += 100
    extra = {"backend_job": f"run-{int(p.clock)}", "base_model": "org/base", "dataset": "rows", "method": "sft",
             **extra} if kind == "train" else extra
    return p.store.create("job", {"session_id": p.sid, "kind": kind, "title": kind, "state": state, "cost_usd": 1.0,
                                  "time": {"created": p.clock, "started": p.clock, "ended": p.clock + 50}, **extra})


def shape(p):
    """Each run as its jobs' ids, oldest run first."""
    return [[j["id"] for j in r["jobs"]] for r in reversed(tr.runs(p)["runs"])]


def test_a_smoke_run_and_its_full_run_are_one_training_run(project):
    a, b = job(project, smoke=True), job(project)
    assert shape(project) == [[a["id"], b["id"]]]
    run = tr.runs(project)["runs"][0]
    assert run["main_job"] == b["id"] and run["cost_usd"] == 2.0 and run["state"] == "trained"


def test_a_crashed_run_carried_on_from_what_it_saved_is_the_same_run(project):
    wrote = {"places": [{"folder": "/private/tmp/w/out", "files": [{"path": "step_40.pt"}]}]}
    a = job(project, "command", "failed", method="grpo", wrote=wrote)
    b = job(project, "command", method="grpo", lineage={"inputs": [{"path": "/tmp/w/out/step_40.pt"}]})
    assert shape(project) == [[a["id"], b["id"]]]
    assert "step_40.pt" in tr.runs(project)["runs"][0]["jobs"][1]["why"]


def test_training_on_from_a_finished_model_is_a_new_run_that_names_the_first(project):
    a = job(project)
    b = job(project, settings={"from": a["backend_job"]})
    runs = {r["main_job"]: r for r in tr.runs(project)["runs"]}
    assert len(runs) == 2 and runs[b["id"]]["parent"] == runs[a["id"]]["id"]


def test_the_same_call_after_a_failure_is_a_retry_and_after_a_success_a_new_run(project):
    a, b = job(project, state="failed", fingerprint="f"), job(project, fingerprint="f")
    c = job(project, fingerprint="f")
    assert shape(project) == [[a["id"], b["id"]], [c["id"]]]


def test_a_job_that_scores_two_runs_is_in_both_and_its_cost_is_counted_once(project):
    a, b = job(project), job(project)
    job(project, "command", command=f"python score.py {a['backend_job']} {b['backend_job']}")
    runs = tr.runs(project)["runs"]
    assert [len(r["jobs"]) for r in runs] == [2, 2] and sum(r["cost_usd"] for r in runs) == 3.0
    assert all(r["jobs"][1]["shared"] for r in runs)


def test_work_that_names_no_run_is_other_work_whatever_its_title_says(project):
    a = job(project)
    b = job(project, "command", title=f"Score the model from {a['title']} rows")
    out = tr.runs(project)
    assert [o["id"] for o in out["other"]] == [b["id"]] and len(out["runs"][0]["jobs"]) == 1


def test_the_run_written_at_the_end_is_the_one_worked_out_before_and_outlives_a_new_plan(project):
    a, b = job(project, state="failed", plan_step_id="s1"), job(project, plan_step_id="s1")
    before = shape(project)
    assert before == [[a["id"], b["id"]]]
    for j in (a, b):
        tr.stamp(project, j["id"])
    assert shape(project) == before
    project.store.update("job", b["id"], {"plan_step_id": "another"})  # the plan moved on
    assert shape(project) == before
    assert project.store.get("job", b["id"])["run_links"][0]["run"] == tr.runs(project)["runs"][0]["id"]


def script(p, tmp_path, body, **extra):
    out = tmp_path / f"out{p.clock}"
    out.mkdir()
    if body is not None:
        (out / "outputs.json").write_text(body if isinstance(body, str) else json.dumps(body))
    return job(p, "command", method="dpo", outputs=str(out), workdir=str(tmp_path), **extra), out


def test_what_a_script_says_it_made_shows_with_its_score_marked_as_its_own(project, tmp_path):
    (tmp_path / "adapter").mkdir()
    j, _ = script(project, tmp_path, {"model": "adapter", "base_model": "org/base", "dataset": "gone.jsonl",
                                      "scores": [{"metric": "accuracy", "value": 0.7, "base": 0.5}, {"metric": "x", "value": "high"}]})
    run = tr.runs(project)["runs"][0]
    assert [m["name"] for m in run["models"]] == [str((tmp_path / "adapter").resolve())]
    assert run["data"] == []  # the file is not there, so it is not claimed
    assert run["score"] is None and [s["value"] for s in run["own_scores"]] == [0.7]
    assert "not checked by OpenTrain" in tr.said(run)
    assert tr.unrecorded(j) == ""


def test_outputs_written_after_the_job_ended_still_count_and_a_broken_file_hides_nothing(project, tmp_path):
    j, out = script(project, tmp_path, None)
    assert "outputs.json" in tr.unrecorded(j)
    tr.stamp(project, j["id"])
    (out / "outputs.json").write_text("{not json")
    assert len(tr.runs(project)["runs"]) == 1 and "outputs.json" in tr.unrecorded(j)
    (out / "outputs.json").write_text(json.dumps({"model": "tinker://run/1"}))
    assert [m["name"] for m in tr.runs(project)["runs"][0]["models"]] == ["tinker://run/1"]


def score(p, name, target, good, n=40, higher=True, **extra):
    d = p.state / "evals"
    d.mkdir(exist_ok=True)
    rows = [{"id": str(i), "score": float(i < good)} for i in range(n)]
    (d / f"{name}.json").write_text(json.dumps({
        "id": name, "dataset": "test", "split": "heldout", "slice": "final", "target": target, "time": p.clock,
        "grader": {"type": "exact"}, "rows": rows,
        "summary": {"mean_score": good / n, "graded": n, "metric": "accuracy", "higher_is_better": higher}, **extra}))


@pytest.mark.parametrize(("good", "higher", "verdict"), [
    (36, True, "better"), (36, False, "worse"), (11, True, "unclear"), (0, True, "worse")])
def test_better_means_clearly_better_than_the_base_on_the_same_test(project, good, higher, verdict):
    job(project, declared={"model": "mine"})
    score(project, "eval_1", "org/base", 10, higher=higher)
    score(project, "eval_2", "mine", good, higher=higher)
    run = tr.runs(project)["runs"][0]
    assert run["state"] == "scored" and run["score"]["verdict"] == verdict and run["score"]["base"] == 0.25


def test_a_base_scored_on_another_test_is_not_compared_with(project):
    job(project, declared={"model": "mine"})
    score(project, "eval_1", "org/base", 10, heldout_sha="other rows")
    score(project, "eval_2", "mine", 36)
    assert tr.runs(project)["runs"][0]["score"]["verdict"] == "no_base"


def test_evaluations_put_models_side_by_side_only_on_the_same_test(project):
    from opentrain.server.training_routes import _evaluations

    job(project, declared={"model": "mine"})
    score(project, "eval_1", "org/base", 10, untrained=True)
    score(project, "eval_2", "mine", 36)
    score(project, "eval_3", "mine", 5, heldout_sha="other rows")
    tests = _evaluations(project)
    assert [[m["name"] for m in t["models"]] for t in tests] == [["mine"], ["mine", "org/base"]]
    mine = tests[1]["models"][0]
    assert mine["verdict"] == "better" and mine["run"] == tr.runs(project)["runs"][0]["id"]


def test_only_the_model_the_run_started_from_is_its_base(project):
    job(project, declared={"model": "mine"})
    score(project, "eval_1", "org/base", 30, untrained=True)
    score(project, "eval_2", "mine", 10, untrained=True)  # a script's model is marked untrained too
    score(project, "eval_3", "mine", 18, untrained=True)
    score(project, "eval_4", "other/tiny", 4, untrained=True)
    s = tr.runs(project)["runs"][0]["score"]
    assert s["base"] == 0.75 and s["verdict"] != "better" and s["model"] == "mine"


def test_an_eval_of_another_model_is_never_this_runs_score(project):
    a, b = job(project, declared={"model": "mA"}), job(project, declared={"model": "mB"})
    score(project, "eval_1", "org/base", 4)
    score(project, "eval_2", "mB", 36)
    job(project, "command", command=f"score {a['backend_job']} {b['backend_job']}", result={"eval": "eval_2"})
    job(project, "command", command=f"score {a['backend_job']}", result={"eval": "eval_1"})
    runs = {r["main_job"]: r for r in tr.runs(project)["runs"]}
    assert runs[a["id"]]["score"] is None and runs[b["id"]]["score"]["verdict"] == "better"


def test_scores_on_different_rows_are_different_tests(project):
    job(project, declared={"model": "m1"})
    job(project, declared={"model": "m2"})
    score(project, "eval_1", "m1", 30)
    score(project, "eval_2", "m2", 36, heldout_sha="other rows")
    a, b = (r["score"]["test"] for r in tr.runs(project)["runs"])
    assert a != b


def test_a_ladders_cost_is_not_counted_on_top_of_its_jobs(project):
    top = job(project, "ladder", method="sft")
    project.store.update("job", top["id"], {"cost_usd": 3.0})
    for _ in range(3):
        job(project, under=top["id"])
    assert tr.runs(project)["runs"][0]["cost_usd"] == 3.0


def test_a_path_that_cannot_be_read_is_missing_and_breaks_no_page(project, tmp_path, monkeypatch):
    from pathlib import Path

    script(project, tmp_path, {"model": "/root/out/model"})
    real = Path.exists
    def exists(self, **kw):
        if str(self).startswith("/root"):
            raise PermissionError(13, "denied")
        return real(self, **kw)
    monkeypatch.setattr(Path, "exists", exists)
    assert tr.runs(project)["runs"][0]["models"] == []


def test_a_full_run_joins_the_smoke_run_with_its_own_settings_and_scripts_that_say_nothing_stay_apart(project):
    s1, s2 = job(project, smoke=True, settings={"lr": 1}), job(project, smoke=True, settings={"lr": 2})
    f1, f2 = job(project, settings={"lr": 1}), job(project, settings={"lr": 2})
    a = job(project, "command", method="grpo", smoke=True, plan_step_id="s1")
    b = job(project, "command", method="grpo", plan_step_id="s9")
    assert shape(project) == [[s1["id"], f1["id"]], [s2["id"], f2["id"]], [a["id"]], [b["id"]]]


def test_a_chats_evaluations_are_its_own_and_the_base_it_is_measured_against(project):
    from opentrain.server.training_routes import _evaluations

    job(project, declared={"model": "mine"})
    score(project, "eval_1", "org/base", 20, session_id="ses_elsewhere")
    score(project, "eval_2", "mine", 30, session_id="ses_here")
    score(project, "eval_3", "theirs", 36, session_id="ses_elsewhere")
    score(project, "eval_4", "theirs", 36, session_id="ses_elsewhere", heldout_sha="other rows")
    assert [[m["name"] for m in t["models"]] for t in _evaluations(project, "ses_here")] == [["mine", "org/base"]]
    assert len(_evaluations(project)) == 2
