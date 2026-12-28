"""Why a job failed is read from what the job printed, or known where OpenTrain raised it: never from OpenTrain's own words.

Four records of Dec 24 to 26. Jobs aEtfnLvzwB and 1eOVHTF1rA: Modal said the app had stopped and there was no record of its
entry; pip had printed the packages it installed, so both were filed as a FlashInfer crash. Jobs BosQTqxpKc and
YeBuyTG55n ended with exit code 143; the evidence kept was the last line of OpenTrain's own report on them."""

from __future__ import annotations

import pytest
from test_exit_zero_log_error import Ends
from test_stopped_job_outputs import _ended, _launch, _use, env  # noqa: F401 - the fixture

from opentrain.kernel import managed_job as mj
from opentrain.kernel import remote
from opentrain.kernel.tools import command
from opentrain.kernel.tools.command import job_command

PIP = "Successfully installed aiohttp-3.14.5 flashinfer-python-0.6.4 jiter-0.12.0 torch-2.9.1 vllm-0.14.0"


@pytest.mark.parametrize("restarted", [False, True], ids=["launched here", "followed after a restart"])
def test_work_the_provider_stopped_is_that_and_not_a_package_pip_named(env, monkeypatch, restarted):  # noqa: F811
    modal = Ends({}, [PIP])
    del modal.files[mj.EXIT_FILE]  # no record of its entry ending
    _use(monkeypatch, modal)

    def call(fc):
        seen = modal.call(fc)
        return seen if seen.state == "running" else remote.Seen("stopped", said="app ap-1 is stopped")

    monkeypatch.setattr(remote, "call_state", call)
    monkeypatch.setattr(command, "app_logs", modal.logs)
    monkeypatch.setattr(command, "REMOTE_POLL", 0.5)
    monkeypatch.setattr(remote, "DRAIN", 2.0)
    jid = _launch(env, monkeypatch, restarted)
    job, _ = _ended(env, jid)
    assert PIP in env.jobs.logs(jid)
    assert job["state"] == "failed" and job["failure"]["kind"] == "provider_stopped"
    assert job["failure"]["facts"]["provider_state"] == "stopped"


@pytest.mark.parametrize("printed,evidence", [("echo 'explore step 80 of 80'; ", "explore step 80 of 80"), ("", "exit code 143")])
def test_the_evidence_of_an_exit_is_the_job_s_last_line_not_opentrains_report(env, printed, evidence):  # noqa: F811
    jid = job_command(env.ctx, title="explore", command=printed + "exit 143").metadata["job_id"]
    job, _ = _ended(env, jid)
    assert job["state"] == "failed" and "exit code 143" in job["error"] and "Wrote (" in job["error"]
    assert job["failure"]["evidence"] == evidence and job["failure"]["facts"] == {"exit_code": 143}
