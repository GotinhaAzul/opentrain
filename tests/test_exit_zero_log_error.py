"""An exit 0 is what happened, and an error its log ends in is a fact beside it.

The record is rageprompt's, Dec 24: job PKe2yirxSp ran four voice models on Modal, generated for two, printed step 120 of
120, saved 250 files, lost one model to a missing program, printed "=== done" and exited 0. It was recorded as failed.
Its last lines, the exit record Modal kept and the call's own words are the ones used here."""

from __future__ import annotations

import datetime as dt
import json
import shlex
import subprocess
import time

import pytest
from test_stopped_job_outputs import FakeModal, _ended, _launch, _use, env  # noqa: F401 - the fixture

from opentrain.app import delivery
from opentrain.evals import candidates
from opentrain.kernel import managed_job as mj
from opentrain.kernel import plan, remote
from opentrain.kernel.tools import command

ERROR = "FileNotFoundError: [Errno 2] No such file or directory: 'vllm-omni'"
TAIL = ["generate step 119/120", "generate step 120/120", "Traceback (most recent call last):",
        '  File "/root/work/gen.py", line 96, in load_higgs3', '    srv = subprocess.Popen(["vllm-omni", "serve",',
        "    raise child_exception_type(errno_num, err_msg, err_filename)", ERROR, "=== higgs3: FAILED (1)", "=== done"]


class Ends(FakeModal):
    """An app that prints ``lines`` and whose call then returned ``code``."""

    def __init__(self, files, lines, code=0):
        super().__init__({**files, mj.EXIT_FILE: json.dumps({"code": code, "ended": 1798199913.2, "starts": 1}).encode()})
        self.lines, self.code, self.looks = lines, code, 0

    def call(self, fc):
        self.looks += 1
        if self.looks < 3:
            return remote.Seen("running", said=f"call {fc} has not returned")
        self.stop()
        return remote.Seen("stopped", said=f"call {fc} returned exit {self.code}", exit={"code": self.code})

    def logs(self, app):
        now = dt.datetime.now(dt.UTC)
        stamped = "".join(f"{(now + dt.timedelta(seconds=i)).isoformat(sep=' ', timespec='seconds')} {x}\n"
                          for i, x in enumerate(self.lines))
        return subprocess.Popen(["sh", "-c", f"printf %s {shlex.quote(stamped)}; sleep 30"], stdout=subprocess.PIPE,
                                start_new_session=True)


@pytest.mark.parametrize("restarted", [False, True], ids=["launched here", "followed after a restart"])
def test_the_exit_code_is_the_state_and_every_reader_sees_the_error(env, monkeypatch, restarted):  # noqa: F811
    modal = Ends({"voxcpm2/config.json": b"{}", "voxcpm2/model.safetensors": b"x" * 900}, TAIL)
    _use(monkeypatch, modal)
    monkeypatch.setattr(remote, "call_state", modal.call)
    monkeypatch.setattr(command, "app_logs", modal.logs)
    monkeypatch.setattr(command, "REMOTE_POLL", 0.5)
    monkeypatch.setattr(remote, "DRAIN", 2.0)
    plan.set_plan(env.project, env.sid, "x", [{"kind": "command", "label": "Train Qwen3.5-4B", "estimate_usd": 5.0},
                                              {"kind": "command", "label": "Pick a voice", "estimate_usd": 0.0}])
    plan.approve(env.project, env.sid)
    jid = _launch(env, monkeypatch, restarted)
    plan.refile(env.project, env.sid, jid, plan.show(env.project, env.sid)["steps"][0]["id"])
    job, news = _ended(env, jid)

    assert job["state"] == "succeeded" and job["result"]["exit"] == 0 and not job.get("failure")
    assert job["result"].get("log_ends_in") == ERROR, env.jobs.logs(jid)
    assert ERROR in news.split("Last log lines")[0] and "2 files" in news  # the message that wakes the agent
    (kept,) = candidates.listed(env.project.state)  # the report's model folders
    assert kept["used_by"][0]["log_ends_in"] == ERROR
    shown = plan.show(env.project, env.sid)  # the plan
    step = shown["steps"][0]
    assert step["state"] == "succeeded" and step["verified"] is False and ERROR in step["check"]
    assert shown["progress"]["done"] == 0


def test_the_report_says_the_error_beside_the_folder():
    c = {"where": "voxcpm2", "kind": "model", "base": None, "used_by": [
        {"by": "job", "job": "job_1", "title": "Bake-off", "ended": time.time(), "job_state": "succeeded", "log_ends_in": ERROR}]}
    assert f"its log ends in an error: {ERROR}" in delivery.render({"live": None, "best_recorded": [], "versions": [], "candidates": [c]})
