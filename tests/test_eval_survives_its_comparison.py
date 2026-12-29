"""A finished eval is its own result: a comparison worked out from it afterwards cannot fail the job, and the paired
test holds at any number of rows. Ghost, Dec 26: 3,630 rows graded (mean 0.4479), saved, then recorded as a failed
job because the comparison with another model overflowed a float at about 1,030 changed rows."""

from __future__ import annotations

import json
import time
from fractions import Fraction
from math import comb

import pytest

from opentrain.data import datasets as dsm
from opentrain.evals import datasets as evals
from opentrain.evals.harness.decisions import stats
from opentrain.kernel.engines.scripted import ScriptedProvider
from opentrain.kernel.state import state_dir


def _exact_tail(k, n, p):
    a, d = Fraction(p).numerator, Fraction(p).denominator
    return Fraction(sum(comb(n, i) * a ** i * (d - a) ** (n - i) for i in range(k, n + 1)), d ** n)


@pytest.mark.parametrize("n", [1, 9, 40, 300, 1100])
def test_the_binomial_tail_is_the_exact_one_at_every_size_and_far_out(n):
    for k in {1, n // 2 or 1, n}:
        for p in (1e-12, 0.05, 0.5, 0.95, 1 - 1e-12):
            want = _exact_tail(k, n, p)
            if want > Fraction(1, 10 ** 300):
                assert abs(Fraction(stats._upper_tail(k, n, p)) / want - 1) < 1e-10, (k, n, p)


@pytest.mark.parametrize("fixed,lost", [(700, 400), (400, 700), (1815, 1815), (6_000, 5_700)])
def test_the_paired_test_holds_past_a_thousand_changed_rows(fixed, lost):
    t = stats.paired_test([1.0] * fixed + [0.0] * lost, [0.0] * fixed + [1.0] * lost, chance=0.025)
    assert t["better"] == (fixed > lost) == (t["interval"][0] > 0)
    assert t["interval"][0] < t["gain"] < t["interval"][1]


def _wait(c, r):
    assert not r["is_error"], r["output"]
    jid = r["output"].split("run ")[1].split(" ")[0]
    return json.loads(c.post("/api/outside/call", {"name": "job_wait", "input": {"job_id": jid, "timeout": 60}})["output"])


def _call(c, tool, **inp):
    return c.post("/api/outside/call", {"name": tool, "input": inp})


def _told(c, jid):
    """What the chat is told when the job ends (stored a moment after its state)."""
    until = time.time() + 20
    while time.time() < until:
        if said := (c.get(f"/api/job/{jid}").get("news") or {}).get("summary"):
            return said
        time.sleep(0.05)
    raise AssertionError("the run's end was never told")


def _predictions(proj, name, answer, n):
    ids = [r["id"] for r in dsm.Datasets(state_dir(proj)).rows(name)]
    f = proj / f"{answer}.jsonl"
    f.write_text("".join(json.dumps({"id": i, "answer": answer}) + "\n" for i in ids[:n]))
    return str(f)


def test_a_large_eval_ends_with_its_score_and_the_comparison(live):
    c, n = live.client(live.proj), 1100
    dsm.Datasets(state_dir(live.proj)).add(
        "big", [{"prompt": f"q {i}", "completion": "yes" if i % 2 else "no"} for i in range(n)], heldout=0.0)
    c.patch("/api/dataset/big", {"grader": {"type": "exact"}})
    for answer in ("no", "yes"):  # every row changes between the two
        job = _wait(c, _call(c, "dataset_eval", name="big", model=f"says-{answer}", split="train",
                             predictions=_predictions(live.proj, "big", answer, n)))
    assert job["state"] == "succeeded", job.get("error")
    (p,) = job["result"]["compared"]["paired"]
    assert p["rows_better"] == p["rows_worse"] == n // 2 and p["difference"] == 0.0


def test_what_fails_after_the_eval_is_said_beside_its_score_and_kept_on_its_record(live, monkeypatch):
    c = live.client(live.proj)
    dsm.Datasets(state_dir(live.proj)).add("d", [{"prompt": f"q {i}", "completion": "done"} for i in range(6)], heldout=0.0)
    c.patch("/api/dataset/d", {"grader": {"type": "exact"}})
    ScriptedProvider.register("one", [])

    def broken(*a, **k):
        raise ArithmeticError("no such number")

    monkeypatch.setattr(evals, "paired_with_others", broken)
    calls = [{"model": "scripted/one"}, {"model": "mine", "predictions": _predictions(live.proj, "d", "done", 6)}]
    for call in calls:
        job = _wait(c, _call(c, "dataset_eval", name="d", split="train", **call))
        r = job["result"]
        assert job["state"] == "succeeded" and r["graded"] == 6
        assert r["not_computed"] == {"compared": "ArithmeticError: no such number"}
        assert evals.get(state_dir(live.proj), r["eval"])["not_computed"] == r["not_computed"]
        said = _told(c, job["id"])
        assert "mean score 1.000" in said and "ArithmeticError: no such number" in said.split("Per group")[0]
        assert said.index("mean score") < said.index("Not computed") < 400  # beside the score, not at the end


def test_the_final_slice_keeps_its_one_result_when_its_comparison_fails(live, monkeypatch):
    c = live.client(live.proj)
    dsm.Datasets(state_dir(live.proj)).add("f", [{"prompt": f"q {i}", "completion": "done"} for i in range(12)], heldout=1.0)
    c.patch("/api/dataset/f", {"grader": {"type": "exact"}})
    assert not _call(c, "test_freeze", name="f")["is_error"]
    ScriptedProvider.register("pick", [])
    ScriptedProvider.register("base", [])
    monkeypatch.setattr(stats, "paired_test", lambda *a, **k: 1 / 0)
    job = _wait(c, _call(c, "dataset_eval", name="f", model="scripted/pick", split="final", base=["scripted/base"]))
    assert job["state"] == "succeeded", job.get("error")
    assert set(job["result"]["final"]) == {"scripted/pick", "scripted/base"}
    failed = job["result"]["final"]["scripted/pick"]["not_computed"]
    assert failed == {"scripted/pick against scripted/base": "ZeroDivisionError: division by zero"}
    assert "scripted/pick against scripted/base (ZeroDivisionError" in _told(c, job["id"])
