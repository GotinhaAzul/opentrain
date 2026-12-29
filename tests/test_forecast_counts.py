"""What a script job's progress lines say of the time left: each count on its own, under the name its lines gave it,
with the age of its reading. Shaped on saved jobs of Dec 26 and 27."""

from __future__ import annotations

import datetime as dt
import time
from types import SimpleNamespace

import pytest

from opentrain.kernel import failures
from opentrain.kernel.jobs import JobContext
from opentrain.kernel.project import Project
from opentrain.kernel.remote import LogStream
from opentrain.kernel.script_run import ScriptRun
from opentrain.kernel.tools.command import _Progress, read_new


@pytest.fixture
def job(tmp_path):
    p = Project(tmp_path)
    j = p.store.create("job", {"kind": "command", "title": "score", "state": "running", "time": {"started": 0.001},
                               "expected_minutes": 70, "runtime": {"usd_per_hour": 2.0}})
    jobs = SimpleNamespace(store=p.store, moved={}, get=lambda i: p.store.get("job", i), say_warnings=lambda *a: None)
    return SimpleNamespace(ctx=JobContext(jobs, j["id"]), get=lambda: p.store.get("job", j["id"]), dir=tmp_path)


def _said(job, now, **more):
    j = {**job.get(), **more}
    return [w["text"] for w in failures.forecast(j, failures.observe(j, now), now)]


def test_a_burst_of_modals_log_is_timed_by_when_each_line_was_printed(job):
    """The lines came in one burst, and Modal's time on each was thrown away: "0.0 s/step"."""
    prog, t0 = _Progress(job.ctx, job.dir, None, None, None).follow(), int(time.time()) - 200
    stamp = lambda t: dt.datetime.fromtimestamp(t).astimezone().isoformat(sep=" ", timespec="seconds")  # noqa: E731
    lines = [f"{stamp(t0 + 3 * i)} OPENTRAIN_METRIC phase=train step={i} total=320".encode() for i in range(1, 41)]
    stream = LogStream(job.ctx, SimpleNamespace(provider="modal"), {"app_id": "ap-1"},
                       lambda text, *at: prog.line(text, **({"at": at[0]} if at else {})))
    stream._pump(SimpleNamespace(stdout=lines, wait=lambda: 0))
    prog.tick()
    assert "measured 3.0 s/step; 280 of 320 steps" in _said(job, t0 + 125)[0]


def _count(run, phase, steps, total, start, pace):
    for k, step in enumerate(steps):
        run.declared(step, total, phase, start + k * pace)
    run.flush()
    return start + (len(steps) - 1) * pace


def test_a_second_loop_that_first_reports_a_higher_step_is_read_on_its_own(job):
    """Two models scored one after the other; the first also reported its step 1, so the second never went back to it."""
    run = ScriptRun(job.ctx)
    end = _count(run, "explore", [1, *range(10, 81, 10)], 80, 60, 100)
    _count(run, "explore", (10, 20), 160, end + 300, 216)
    assert job.get()["detail"] == "explore step 20/160"
    assert "21.6 s/step; 140 of 160 steps of phase explore left ≈ 50 min more" in _said(job, end + 516)[0]
    end = _count(run, "explore", range(30, 161, 10), 160, end + 732, 216)
    _count(run, "explore", (10, 20), 160, end + 300, 50)  # the third has the second's total too
    assert job.get()["detail"] == "explore step 20/160" and job.get()["progress"] == 0.125
    assert "5.0 s/step; 140 of 160" in _said(job, end + 350)[0]


def test_a_count_keeps_its_percent_and_time_left_under_its_phases_name(job):
    run = ScriptRun(job.ctx)
    _count(run, "generate", range(1, 121), 120, 60, 2)
    _count(run, "score", range(1, 61), 120, 400, 6)  # every bar and forecast went once a second loop ran
    j = job.get()
    assert (j["progress"], j["progress_of"], j["detail"]) == (0.5, "score", "score step 60/120")
    (text,) = _said(job, 754, estimate_usd=5.0)
    assert "60 of 120 steps of phase score left ≈ 6 min more, read 0 s ago" in text
    assert ("this count of phase score (120 steps) ends about 19 min into the run (its lines do not say whether more "
            "follows), against 70 min") in text
    assert " in all" not in text and "to go in this count" in text


def test_a_count_with_no_phase_is_said_as_the_jobs(job):
    end = _count(ScriptRun(job.ctx), None, range(1, 21), 120, 60, 6)
    assert job.get().get("progress_of") is None and "about 13 min in all" in _said(job, end)[0]


def test_counts_that_run_side_by_side_keep_their_own_pace(job):
    """Two workers, each on a file of its own length, printing in turn."""
    run = ScriptRun(job.ctx)
    for k in range(1, 8):
        run.declared(50 * k, 944, "vod", 60.0 * k)
        run.declared(100 * k, 1386, "vod", 60.0 * k + 30)
        if k == 3:  # what the second took over from the first is gone once the first goes on
            assert run.count.first[1] == 100
    run.declared(400, 944, "vod", 480.0)
    run.flush()
    assert "1.2 s/step; 544 of 944 steps of phase vod left ≈ 11 min more" in _said(job, 480)[0]


def test_two_workers_on_one_count_and_lines_out_of_order_still_have_a_time_left(job):
    run = ScriptRun(job.ctx)
    for k in range(1, 30):
        run.declared(10 * k, 1000, "vod", 60.0 * k)
        run.declared(10 * k - 5, 1000, "vod", 60.0 * k + 30)
    run.flush()
    assert "6.0 s/step; 710 of 1,000 steps" in _said(job, 1770)[0]
    order = [i for b in range(1, 41, 4) for i in (b + 2, b, b + 3, b + 1)]
    _count(run, "score", order, 200, 2000, 10)
    assert "160 of 200 steps of phase score left" in _said(job, 2390)[0]


def test_the_last_lines_of_a_pool_come_late_and_the_count_stays_done(job):
    run = ScriptRun(job.ctx)
    _count(run, "score", [*range(1, 18), 20, 18, 19], 20, 60, 10)
    assert job.get()["detail"] == "score step 20/20"
    assert _said(job, 260) == []  # no step is left, so there is no time left to say


def test_a_total_that_grows_with_every_line_is_one_count(job):
    run = ScriptRun(job.ctx)
    for k in range(1, 61):  # a queue still being filled
        run.declared(k, 100 + k, "crawl", 10.0 * k)
    run.flush()
    assert "10.0 s/step; 100 of 160 steps of phase crawl left ≈ 17 min more" in _said(job, 600)[0]
    assert len(run.counts) <= 12


def test_an_old_reading_says_its_age_and_time_alone_repeats_nothing(job):
    """At 00:26 and, word for word, at 00:48: "80 of 160 left, about 15 min more". No step had come for 22 min."""
    end = _count(ScriptRun(job.ctx), "explore", range(10, 81, 10), 160, 60, 114)
    j = job.get()
    (first,) = failures.forecast(j, failures.observe(j, end), end)
    late = end + 22 * 60
    assert "read 22 min ago" in _said(job, late)[0]
    assert _said(job, late, warned=["forecast_1"], forecast_said_s=first["total_s"]) == []


def test_a_stalled_trainers_total_counts_the_time_it_has_stood_still():
    j = {"kind": "train", "state": "running", "time": {"started": 1000.0}, "expected_minutes": 30,
         "runtime": {"clock": {"first": [5.0, 1, 100], "last": [205.0, 41, 4100], "recent": [], "total": 200}},
         "steps_seen": {"first": [1010.0, 1], "last": [1190.0, 41], "total": 200}}
    (w,) = failures.forecast(j, failures.observe(j, 2415.0), 2415.0)
    assert "about 37 min in all" in w["text"] and "read 20 min ago" in w["text"]


def test_lines_read_in_one_go_are_no_pace(job, monkeypatch):
    """A script's output that came in blocks was timed at "0.0 s/step ≈ 0 min more"."""
    prog, out, now = _Progress(job.ctx, job.dir, None, None, None).follow(), job.dir / "out.txt", [1000.0]
    monkeypatch.setattr(time, "time", lambda: now.__setitem__(0, now[0] + 0.001) or now[0])
    out.write_text("".join(f"OPENTRAIN_METRIC phase=train step={i} total=320\n" for i in range(1, 41)))
    at = read_new(out, 0, prog.line, prog=prog)
    prog.tick()
    assert _said(job, now[0]) == []
    now[0] = 1120.0
    with open(out, "a") as f:
        f.writelines(f"OPENTRAIN_METRIC phase=train step={i} total=320\n" for i in range(41, 81))
    read_new(out, at, prog.line, prog=prog)
    prog.tick()
    assert "3.0 s/step; 240 of 320 steps of phase train left ≈ 12 min more" in _said(job, now[0])[0]
