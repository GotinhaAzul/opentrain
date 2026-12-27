"""What an eval says about where its rows and the training rows came from.

Shaped on a real run: test rows and training rows were written to two files by the agent's own script, and the data
recipe's mix also named ``traces``, so the person's raw sessions went into training with no word at launch. Some
of those sessions were in the test. Every eval said "record no source in common": it had compared two file paths, and
had dropped the session rows because no dataset holds them."""
from __future__ import annotations

import json

import pytest

from opentrain.data import datasets as dsm
from opentrain.evals.overlap import at_freeze, provenance_for_eval, provenance_said


def _sessions(state, names):
    """The person's sessions as ``traces import`` leaves them: two pieces of each."""
    (state / "traces").mkdir(parents=True, exist_ok=True)
    (state / "traces" / "examples.jsonl").write_text("".join(json.dumps({
        "messages": [{"role": "user", "content": f"in {s} do part {k}"}, {"role": "assistant", "content": "done"}],
        "tools": [{"name": "bash"}], "meta": {"trace": s, "agent": "claude-code"}}) + "\n" for s in names for k in "ab"))


def _rows(what, n):
    return [{"prompt": f"{what} step {i}", "completion": "ls"} for i in range(n)]


def _built(tmp_path, ds, name, recipe):
    out = tmp_path / "snap" / "train.jsonl"
    out.parent.mkdir(exist_ok=True)
    out.with_name("manifest.json").write_text(json.dumps(ds.training_file(name, out, recipe)))
    return out


def _said(ds, test, *files):
    rec = {"dataset": test, "split": "heldout", "rows": [{"id": r["id"]} for r in ds.heldout_rows(test)]}
    return provenance_said(provenance_for_eval(ds.state, rec, {"files": list(files), "text": ""}))


MIX = {"filters": ["dedup"], "mix": {"traces": 1}}


def _two_files(tmp_path):
    ds = dsm.Datasets(tmp_path / "state")
    ds.add("test", _rows("next", 6), heldout=1.0, source={"file": "sets/person_test.jsonl"})
    ds.add("train", _rows("public", 4), heldout=0.0, source={"file": "sets/train.jsonl"})
    _sessions(ds.state, ["s1", "s2", "s9"])
    return ds


def test_two_import_paths_are_no_evidence_and_the_raw_sessions_are_named(tmp_path):
    ds = _two_files(tmp_path)
    line = _said(ds, "test", _built(tmp_path, ds, "train", MIX))
    assert "no source in common" not in line
    assert "sets/person_test.jsonl (6)" in line and "sets/train.jsonl (4)" in line
    assert "the person's own agent sessions) (6)" in line
    assert "is not known: 0 of 6 eval rows and 6 of 10 training rows record the session" in line


def test_two_files_with_nothing_recorded_say_only_that_it_is_not_known(tmp_path):
    ds = _two_files(tmp_path)
    line = _said(ds, "test", _built(tmp_path, ds, "train", {"filters": ["dedup"]}))
    assert line.endswith("Whether both were cut from the same sessions or documents is not known.")


@pytest.mark.parametrize("source", [{"hf": "org/reviews", "split": "train"}, {"agent": "main"}, {"file": "a.jsonl"}])
def test_an_ordinary_split_of_one_dataset_gets_no_word_about_what_is_not_known(tmp_path, source):
    ds = dsm.Datasets(tmp_path / "state")
    ds.add("d", _rows("review", 40), heldout=0.3, source=source)
    for line in (_said(ds, "d", _built(tmp_path, ds, "d", {"filters": ["dedup"]})), provenance_said(at_freeze(ds.state, "d"))):
        assert "come from a source" in line and "not known" not in line and "session" not in line


def test_the_train_and_test_split_of_one_benchmark_get_no_word_about_what_is_not_known(tmp_path):
    ds = dsm.Datasets(tmp_path / "state")
    ds.add("tr", _rows("train", 30), heldout=0.0, source={"hf": "org/bench", "split": "train"})
    ds.add("te", _rows("test", 10), heldout=1.0, source={"hf": "org/bench", "split": "test"})
    line = _said(ds, "te", _built(tmp_path, ds, "tr", {"filters": ["dedup"]}))
    assert "same dataset, eval split test, training split train" in line and "not known" not in line


def test_a_field_an_imported_row_calls_session_is_not_taken_for_the_persons(tmp_path):
    ds = dsm.Datasets(tmp_path / "state")
    ds.add("d", [{**r, "session": f"s{i}"} for i, r in enumerate(_rows("log", 40))], heldout=0.3, source={"hf": "org/web-logs"})
    assert "record the session" not in _said(ds, "d", _built(tmp_path, ds, "d", {"filters": ["dedup"]}))


def test_a_removed_training_row_whose_id_has_a_slash_is_no_error(tmp_path):
    ds = dsm.Datasets(tmp_path / "state")
    ds.add("tr", [{**r, "id": f"Repo_A/file{i}"} for i, r in enumerate(_rows("fix", 6))], heldout=0.0, source={"hf": "org/bench"})
    ds.add("te", _rows("test", 4), heldout=1.0, source={"hf": "org/bench"})
    out = _built(tmp_path, ds, "tr", {"filters": ["dedup"]})
    before = _said(ds, "te", out)
    ds.remove_rows("tr", ["Repo_A/file0"])
    assert _said(ds, "te", out) == before and "4 of the 4 eval rows come from a source" in before


def _tracks(ds, train, test):
    """The person's own eval as OpenTrain builds it: rows it cut from their sessions, whole sessions on each side."""
    from opentrain.evals import tracks

    def rows(names):
        return [{"id": f"{s}{k}", "prompt": f"which files does {s} {k} edit", "answer": "a.py", "session": s}
                for s in names for k in "ab"]
    tracks.save(ds.state, {"tracks": {"files": {"train": rows(train), "test": rows(test)}}}, {"files": "mine"})


def test_raw_sessions_mixed_in_are_matched_with_the_persons_own_eval(tmp_path):
    ds = dsm.Datasets(tmp_path / "state")
    _tracks(ds, ["s5", "s6"], ["s1", "s2", "s3"])
    apart = _said(ds, "mine", _built(tmp_path, ds, "mine", {"filters": ["dedup"]}))
    assert "No session is on both sides: 6 of 6 eval rows and 4 of 4 training rows" in apart
    _sessions(ds.state, ["s1", "s2", "s9"])
    out = _built(tmp_path, ds, "mine", MIX)
    line = _said(ds, "mine", out)
    assert "4 eval rows and 4 training rows were cut from the same 2 of the person's sessions" in line
    assert not any(s in line for s in ("s1", "s2"))  # the test's rows are sealed: counted, not named
    _sessions(ds.state, ["s7", "s8", "s3", "s1"])  # the next import numbers the pieces anew
    assert _said(ds, "mine", out) == line


def test_the_launch_reply_says_which_rows_the_training_set_holds(live, monkeypatch):
    from opentrain.kernel.state import state_dir
    from opentrain.kernel.tool import ToolResult
    from opentrain.kernel.tools import train as train_tools

    monkeypatch.setenv("OPENTRAIN_FAKE_BACKEND", "1")
    (live.proj / "Trainfile").write_text("trainer      fake\nbase model   Qwen/Qwen2.5-0.5B-Instruct\n")
    c = live.client(live.proj)

    def call(tool, **a):
        r = c.post("/api/outside/call", {"name": tool, "input": a})
        assert not r["is_error"], r["output"]
        return r["output"]

    async def launched(ctx, *a, **kw):  # the launch itself is not under test
        return ToolResult("Started.", metadata={})

    monkeypatch.setattr(train_tools, "job_start", launched)
    monkeypatch.setattr("opentrain.kernel.tools.data._plan_step", lambda *a, **kw: None)  # nor its place in a plan
    call("trainer_set", base_model="Qwen/Qwen2.5-0.5B-Instruct")
    state = state_dir(live.proj)
    dsm.Datasets(state).add("cook", [{"prompt": f"public step {i}", "completion": f"ls {i}"} for i in range(30)], heldout=0.0)
    assert "30 examples from cook (data recipe" in call("dataset_train", name="cook", method="sft")
    _sessions(state, ["s1", "s2"])
    call("recipe_set", data={"name": "mine", "recipe": {"filters": ["dedup"], "mix": {"traces": 1}}})
    said = call("dataset_train", name="cook", method="sft")
    assert "34 examples (30 from cook, 4 from traces (the person's own agent sessions)) (data recipe" in said
