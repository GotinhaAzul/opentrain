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
from opentrain.kernel.tools.command import _Progress


@pytest.fixture
def job(tmp_path):
    p = Project(tmp_path)
    j = p.store.create("job", {"kind": "command", "title": "score", "state": "running", "time": {"started": 0.0},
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
