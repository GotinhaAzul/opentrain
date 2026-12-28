"""A Modal app is a job's when OpenTrain launched it for the job or the job printed its page, never because it appeared
while the job ran. One with no link is shown as "owner not known" and left alone."""

from __future__ import annotations

import types

import pytest
from test_job_command import _call, _job_id, _wait
from test_job_truth import _run, env  # noqa: F401
from test_job_truth import _wait as _ended
from test_managed_job import NO_GRAPH, fake_modal  # noqa: F401

from opentrain.kernel import billing
from opentrain.kernel import managed_job as mj
from opentrain.kernel.tool import ToolError
from opentrain.kernel.tools.ops import _gpu_stop, _gpus
from opentrain.serve import gpus


def _app(aid, name, **more):
    return {"app_id": aid, "description": name, "state": "ephemeral", "tasks": "1", **more}


@pytest.fixture
def account(monkeypatch, tmp_path):
    """One Modal account: what it lists, and what was stopped in it."""
    acc = types.SimpleNamespace(apps=[], stopped=[], asked=0)

    def listing(*a):
        acc.asked += 1
        return [a for a in acc.apps if a["app_id"] not in acc.stopped]

    monkeypatch.setenv("OPENTRAIN_GPUS_FILE", str(tmp_path / "gpus.json"))
    monkeypatch.setattr(gpus, "_modal_apps", listing)
    monkeypatch.setattr(gpus, "_runpod_pods", lambda: None)
    monkeypatch.setattr(gpus, "_processes", lambda: [])
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (acc.stopped.append(a), (True, "stopped"))[1])
    return acc


def test_apps_that_appear_while_a_local_page_runs_are_not_its(env, account, monkeypatch):  # noqa: F811
    """rageprompt's gallery page (CFtOJbSA): a page served on this machine was billed $0.777 for four opentrain-eval apps
    of another home, which appeared while it was the only job here."""
    monkeypatch.setattr(gpus.ModalWatch, "EVERY", 0.0)
    marker = env.dir / "up"
    real = gpus._modal_apps
    evals = [_app(f"ap-eval{n}00", "opentrain-eval") for n in range(4)]
    monkeypatch.setattr(gpus, "_modal_apps", lambda *a: real() + (evals if marker.exists() else []))
    jid = _run(env, title="gallery", command=f"sleep 0.5; touch {marker}; sleep 2; echo served")
    _ended(env, jid)
    assert not env.project.store.get("job", jid).get("modal_apps")


def test_a_launch_that_left_no_ref_keeps_its_apps(live, fake_modal, account, monkeypatch):  # noqa: F811
    """C8n76LRJ ($0.89) and lgeQgMcX ($0.013) were cancelled before the launch exited, so no ref was kept; CQvMYRpn lost
    its app altogether, as another job ran."""
    from opentrain.kernel import remote

    monkeypatch.setattr(remote.ModalJob, "launched", lambda self, out: None)
    store = live.hub.project(live.proj).store

    def listing(*a):
        keys = [j["run_key"] for j in store.find("job") if j.get("run_key")]
        return [_app(f"ap-{k}{n}", mj.app_name(k) + n, state="stopped") for k in keys for n in ("", "-kernels")]

    monkeypatch.setattr(gpus, "_modal_apps", listing)
    gpus.ModalWatch("job_other", "/tmp/x").start()
    (live.proj / "a.py").write_text("print('hi')\n")
    c = live.client(live.proj)
    jid = _job_id(_call(c, "job_command", view=NO_GRAPH, title="screen", command="python3 a.py", gpu="L4",
                        expected_minutes=5))
    _wait(c, jid)
    j = store.get("job", jid)
    assert sorted(j["modal_apps"]) == [f"ap-{j['run_key']}", f"ap-{j['run_key']}-kernels"]


def test_a_launch_cut_by_a_restart_is_linked_by_name_when_the_bill_is_read(account, tmp_path):
    from test_metered_cost import H13, _pending, _project

    project = _project(tmp_path)
    j = _pending(project, H13, H13 + 1800, entry="train.py", run_key="abc123")
    made = {"state": "stopped", "stopped_at": "2025-12-01 13:29:00+00:00"}
    listing = [_app("ap-1", "opentrain-job-abc123", **made), _app("ap-2", "opentrain-job-abc123-kernels", **made),
               _app("ap-3", "opentrain-job-abc1234", **made)]
    rows = [{"object_id": a, "description": "", "interval_start": "2025-12-01T13:00:00", "cost": "1"}
            for a in ("ap-1", "ap-2", "ap-3")]
    assert billing.reconcile(project, now=H13 + 7200, report=lambda **k: rows, apps=listing) == 1
    got = project.store.get("job", j["id"])
    assert got["modal_apps"] == ["ap-1", "ap-2"] and got["cost_usd"] == 2.0


def test_an_app_the_job_only_looked_at_is_not_its(account):
    """The page of an app that was there before, and the id of a new one in a listing it printed."""
    account.apps = [_app("ap-before1", "theirs")]
    watch = gpus.ModalWatch("job_a", "/tmp/x").start()
    account.apps += [_app("ap-listed1", "a-teammates"), _app("ap-mine1234567", "mine")]
    for line in ("https://modal.com/apps/me/main/ap-before1", "ap-listed1  a-teammates  ephemeral",
                 "https://modal.com/apps/me/main/ap-mine12345"):  # Modal's client cut its line at 80 columns
        watch.line(line)
    assert watch.check(force=True) == ["ap-mine1234567"]


def test_an_app_two_jobs_print_the_page_of_is_billed_once(account, tmp_path):
    """A job that shows another job's log prints its app's page too: each was booked the whole bill."""
    from test_metered_cost import H13, _pending, _project

    project = _project(tmp_path)
    (project.state / "jobs").mkdir(parents=True, exist_ok=True)
    pair = [_pending(project, H13, H13 + 1800), _pending(project, H13 + 60, H13 + 1700)]
    for j in pair:
        (project.state / "jobs" / f"{j['id']}.log").write_text("https://modal.com/apps/me/main/ap-shared123\n")
    account.apps = [_app("ap-shared123", "run", state="stopped", created_at="2025-12-01 13:02:00+00:00",
                         stopped_at="2025-12-01 13:29:00+00:00")]
    rows = [{"object_id": "ap-shared123", "description": "", "interval_start": "2025-12-01T13:00:00", "cost": "1"}]
    billing.reconcile(project, now=H13 + 7200, report=lambda **k: rows, apps=account.apps)
    has = [bool(project.store.get("job", j["id"]).get("modal_apps")) for j in pair]
    assert sorted(has) == [False, True]
    # and while they run: an app that has stopped is no longer in the registry, but is on the first job's record
    owner = pair[has.index(True)]["id"]
    other = gpus.ModalWatch("job_c", str(project.state), taken=lambda: billing.claimed_apps(project.store, "job_c"))
    other.before, other.printed = set(), {"ap-shared123"}
    assert other.check(force=True) == [] and billing.claimed_apps(project.store, owner) == set()


def test_a_page_that_reaches_the_log_after_the_job_ended_links_no_later_app(account, tmp_path):
    from test_metered_cost import H13, _pending, _project

    project = _project(tmp_path)
    (project.state / "jobs").mkdir(parents=True, exist_ok=True)
    j = _pending(project, H13, H13 + 1800)
    (project.state / "jobs" / f"{j['id']}.log").write_text("https://modal.com/apps/me/main/ap-later123\n")
    late = _app("ap-later123", "x", state="stopped", created_at="2025-12-01 20:00:00+00:00",
                stopped_at="2025-12-01 21:00:00+00:00")
    rows = [{"object_id": "ap-later123", "description": "", "interval_start": "2025-12-01T20:00:00", "cost": "7"}]
    billing.reconcile(project, now=H13 + 12 * 3600, report=lambda **k: rows, apps=[late])
    assert not project.store.get("job", j["id"]).get("modal_apps")


def test_an_app_with_no_known_owner_is_listed_and_stopped_only_by_its_id(account, tmp_path, capsys):
    account.apps = [_app("ap-stray", "ot-deslop-merge"), _app("ap-home2", "opentrain-eval"),
                    _app("ap-idle", "a-site", state="deployed", tasks="0")]
    ctx = types.SimpleNamespace(project=types.SimpleNamespace(state=tmp_path / ".opentrain"))
    assert {i["id"]: i["owner_known"] for i in _gpus(ctx)["items"]} == {"ap-stray": False, "ap-home2": False}
    assert account.asked == 1  # one listing call, and nothing else is asked
    for how in ({"all": True}, {"id": "ot-deslop-merge"}):
        with pytest.raises(ToolError, match="nothing"):
            _gpu_stop(ctx, **how)
    # as before, the person's own stop of all takes an opentrain-* app another home on the account started
    assert gpus.cmd(types.SimpleNamespace(stop=True, json=False)) == 0 and account.stopped == ["ap-home2"]
    assert "ot-deslop-merge [ap-stray] (owner not known)" in capsys.readouterr().out
    assert _gpu_stop(ctx, id="ap-stray")["still_billing"] == [] and account.stopped == ["ap-home2", "ap-stray"]


def test_an_app_with_no_known_owner_is_stopped_in_the_account_it_was_listed_in(account, monkeypatch):
    from opentrain.serve import modal_account

    monkeypatch.setattr(modal_account, "active", lambda: "new")
    gpus.remember("modal", "command", "ap-ours", name="run", modal_profile="old")
    monkeypatch.setattr(gpus, "_modal_apps", lambda *a: [
        _app("ap-ours", "run"), _app("ap-stray", "x"), _app("ap-home2", "opentrain-eval")]
        if modal_account.pinned() == "old" else [])
    items = {i.id: i for i in gpus.inventory()[0]}
    assert set(items) == {"ap-ours", "ap-stray"}
    asked = []
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (asked.append(modal_account.pinned()), (False, "no"))[1])
    gpus.stop(items["ap-stray"])
    assert asked == ["old"]
