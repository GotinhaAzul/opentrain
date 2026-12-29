"""Costs as the provider bills them: an estimate while running, then Modal's own figure."""

from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

import pytest

from opentrain.kernel import billing
from opentrain.kernel.store import Store

H13 = dt.datetime(2026, 12, 1, 13, tzinfo=dt.UTC).timestamp()


def _report(rows):
    return lambda **kw: rows


def test_a_job_alone_on_the_server_pays_each_hour_it_used_and_shares_hours_with_others():
    rows = [{"object_id": "ap-1", "description": "opentrain-serve-x", "interval_start": "2026-12-01T13:00:00",
             "cost": "4.00"},
            {"object_id": "ap-1", "description": "opentrain-serve-x", "interval_start": "2026-12-01T14:00:00",
             "cost": "2.00"},
            {"object_id": "ap-9", "description": "someone-else", "interval_start": "2026-12-01T13:00:00", "cost": "9"}]
    # 13:30 to 14:15, alone on the server: all of hour 13 and all of hour 14 (its start and idle included)
    usd = billing.modal_cost(start=H13 + 1800, end=H13 + 3600 + 900, app_name="opentrain-serve-x",
                             report=_report(rows))
    assert usd == 6.0
    # another job used the server 14:00-14:45: hour 14 is split 15 min to 45 min
    usd = billing.modal_cost(start=H13 + 1800, end=H13 + 3600 + 900, app_name="opentrain-serve-x",
                             others=[(H13 + 3600, H13 + 3600 + 2700)], report=_report(rows))
    assert usd == 4.5


def test_reconcile_replaces_the_estimate_once_the_hours_are_billed(tmp_path):
    store = Store(tmp_path / ".opentrain")
    project = SimpleNamespace(store=store, state=tmp_path / ".opentrain", directory=tmp_path)
    j = store.create("job", {"kind": "eval", "state": "succeeded", "cost_usd": 3.1, "cost_source": "estimate",
                             "serving_app": "opentrain-serve-x", "time": {"started": H13, "ended": H13 + 3600}})
    rows = [{"object_id": "ap-1", "description": "opentrain-serve-x", "interval_start": "2026-12-01T13:00:00",
             "cost": "2.51"}]
    assert billing.reconcile(project, now=H13 + 3600 + 60, report=_report(rows)) == 0  # too soon: hour not settled
    assert billing.reconcile(project, now=H13 + 3600 + 3600, report=_report(rows)) == 1
    got = store.get("job", j["id"])
    assert got["cost_usd"] == 2.51 and got["cost_source"] == "modal" and got["estimate_usd_was"] == 3.1
    assert billing.reconcile(project, now=H13 + 7200 + 60, report=_report(rows)) == 0  # done once


def test_an_unreadable_report_keeps_the_estimate():
    def broken(**kw):
        raise RuntimeError("billing reports need the Team plan")

    assert billing.modal_cost(start=H13, end=H13 + 60, app_name="x", report=broken) is None


def test_runpod_cost_from_its_hourly_pod_billing():
    body = {"records": [{"podId": "p1", "startTime": "2026-12-01T13:00:00Z", "endTime": "2026-12-01T14:00:00Z",
                         "totalAmount": 1.6}]}
    assert billing.runpod_cost(pod_id="p1", start=H13 + 600, end=H13 + 1800, fetch=lambda pid: body) == 1.6


def test_a_runpod_bill_with_no_record_of_the_pod_is_not_a_bill_of_zero(tmp_path, monkeypatch):
    from opentrain.kernel import cost
    from opentrain.recipes.backends import JobStore

    store = Store(tmp_path / ".opentrain")
    project = SimpleNamespace(store=store, state=tmp_path / ".opentrain", directory=tmp_path)
    j = store.create("job", {"kind": "train", "state": "succeeded", "backend": "runpod", "backend_job": "b1",
                             "cost_usd": 1.2, "cost_source": "accrued", "time": {"started": H13, "ended": H13 + 1800},
                             "cost": {"accrued": {"usd": 1.2, "basis": "30 min at $2.4/h, to its end"}}})
    monkeypatch.setattr(JobStore, "load", lambda self, jid: {"pod": "p1"})
    real, records = billing.runpod_cost, []
    monkeypatch.setattr(billing, "runpod_cost", lambda **k: real(**k, fetch=lambda pid: {"records": records}))
    assert billing.reconcile(project, now=H13 + 7200, report=_report([]), apps=[]) == 0
    got = store.get("job", j["id"])
    assert (got["cost_usd"], got["cost_source"]) == (1.2, "accrued")
    assert "RunPod's bill does not name p1" in cost.how(got["cost"], "accrued")
    records.append({"podId": "p1", "startTime": "2026-12-01T13:00:00Z", "endTime": "2026-12-01T14:00:00Z",
                    "totalAmount": 1.6})  # the record comes later: it is the bill
    assert billing.reconcile(project, now=H13 + 9000, report=_report([]), apps=[]) == 1
    assert (store.get("job", j["id"])["cost_usd"], store.get("job", j["id"])["cost_source"]) == (1.6, "runpod")


# bandr-grep, Dec 24 2026: job ...fnLvzwB as its record says it. Its GPU ran 21.8 minutes; Modal's report, read hours
# later, had other apps' rows and none for this one. It was booked "$0.0000 billed by modal", -$0.7895 in the ledger.
UNNAMED_START, UNNAMED_END = 1798126529.736793, 1798127839.586333


def _unnamed_job(tmp_path, apps=("ap-zi4xkB5HpRzDFXV9cgQEXC",)):
    from opentrain.kernel.cost import ACCRUED
    from opentrain.kernel.spend import Ledger

    store = Store(tmp_path / ".opentrain")
    project = SimpleNamespace(store=store, state=tmp_path / ".opentrain", directory=tmp_path)
    led = Ledger(project.state)
    rid = led.reserve(3.5, "Screen 3 untrained small models on 80 dev tasks", "r")
    led.settle(rid, 0.7895, ACCRUED)
    j = store.create("job", {
        "kind": "command", "state": "failed", "cost_usd": 0.7895, "cost_source": "accrued", "reservation": rid,
        "estimate_usd": 3.5, "usd_per_hour": 2.17, "modal_apps": list(apps),
        "modal_apps_stopped": {a: 1798127780.0 for a in apps},
        "cost": {"quote": 3.5, "accrued": {"usd": 0.7895, "basis": "21.8 min at $2.17/h, to its end"}},
        "time": {"started": UNNAMED_START, "ended": UNNAMED_END}})
    return project, j


def _row(app, usd, hour="2026-12-24T16:00:00"):
    return {"object_id": app, "description": "x", "interval_start": hour, "cost": str(usd)}


def test_a_bill_that_does_not_name_the_app_is_not_a_bill_of_zero(tmp_path):
    from opentrain.kernel import cost
    from opentrain.kernel.spend import summary

    project, j = _unnamed_job(tmp_path)
    app = j["modal_apps"][0]
    hour = dt.datetime.fromtimestamp(UNNAMED_START, dt.UTC).strftime("%Y-%m-%dT%H:00:00")
    rows = [_row("ap-someone-else", "9.00", hour)]
    later = UNNAMED_END + 7 * 3600  # past the time Modal's report may lag
    assert billing.reconcile(project, now=later, report=_report(rows), apps=[]) == 0
    got = project.store.get("job", j["id"])
    assert (got["cost_usd"], got["cost_source"]) == (0.7895, "accrued")
    s = summary(project.state, "r")
    assert (s["accrued_usd"], s["billed_usd"]) == (0.7895, 0.0)
    assert got["cost"]["not_in_bill"]["apps"] == [app]
    assert f"Modal's bill does not name {app}" in cost.how(got["cost"], "accrued")
    # a later report names it: that is the bill, and a row of $0 is a bill too
    assert billing.reconcile(project, now=later + 600, report=_report([*rows, _row(app, "0", hour)]), apps=[]) == 1
    got = project.store.get("job", j["id"])
    assert (got["cost_usd"], got["cost_source"]) == (0.0, "modal") and not got["cost"].get("not_in_bill")
    assert summary(project.state, "r")["billed_usd"] == 0.0 == summary(project.state, "r")["accrued_usd"]


def test_a_bill_that_names_only_some_of_a_jobs_apps_is_not_final(tmp_path):
    project, j = _unnamed_job(tmp_path, ("ap-named", "ap-unnamed"))
    hour = dt.datetime.fromtimestamp(UNNAMED_START, dt.UTC).strftime("%Y-%m-%dT%H:00:00")
    later = UNNAMED_END + 7 * 3600
    billing.reconcile(project, now=later, report=_report([_row("ap-named", "0.10", hour)]), apps=[])
    got = project.store.get("job", j["id"])
    assert got["cost_usd"] == 0.7895 and got["cost"]["not_in_bill"]["apps"] == ["ap-unnamed"]
    # what is billed so far already passes the estimate: the spend takes it, still open
    billing.reconcile(project, now=later, report=_report([_row("ap-named", "1.50", hour)]), apps=[])
    got = project.store.get("job", j["id"])
    assert got["cost_usd"] == 1.5 and got["cost_source"] == "estimate"


def test_a_served_jobs_server_missing_from_the_bill_keeps_its_measured_cost(tmp_path):
    store = Store(tmp_path / ".opentrain")
    project = SimpleNamespace(store=store, state=tmp_path / ".opentrain", directory=tmp_path)
    many = store.create("job", {"kind": "label", "state": "succeeded", "cost_usd": 1.0, "cost_source": "measured",
                                "serving_apps": ["opentrain-serve-x"], "time": {"started": H13, "ended": H13 + 3600}})
    one = store.create("job", {"kind": "train", "state": "succeeded", "cost_usd": 2.0, "cost_source": "estimate",
                               "modal_app": "ap-1", "time": {"started": H13, "ended": H13 + 3600}})
    assert billing.reconcile(project, now=H13 + 9 * 3600, report=_report([_row("ap-9", "9", "2026-12-01T13:00:00")])) == 0
    assert store.get("job", many["id"])["cost_usd"] == 1.0 and store.get("job", one["id"])["cost_usd"] == 2.0


def test_the_bill_of_a_job_nobody_priced_is_its_chats_spend(tmp_path):
    """rageprompt's gallery page had no price, so no spend entry: its bill went to no chat at all."""
    from opentrain.kernel.project import Project
    from opentrain.kernel.spend import chat_summary

    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    project.store.update("session", sid, {"metadata": {"run_id": "r"}})
    project.store.create("job", {"session_id": sid, "kind": "command", "state": "succeeded", "cost_source": "quote",
                                 "cost_usd": 0.0, "modal_apps": ["ap-1"], "modal_apps_stopped": {"ap-1": H13 + 600},
                                 "time": {"started": H13, "ended": H13 + 600}})
    billing.reconcile(project, now=H13 + 7200, report=_report([_row("ap-1", "0.30", "2026-12-01T13:00:00")]), apps=[])
    assert chat_summary(project, sid)["billed_usd"] == 0.3


def test_a_bill_for_a_script_nobody_priced_is_its_chats_spend(tmp_path):
    """The chat's first cost was a bill: with no run yet it was booked under no chat, and the chat said $0."""
    from opentrain.kernel.spend import Ledger, chat_run_id, chat_summary, summary

    state = tmp_path / ".opentrain"
    store = Store(state)
    p = SimpleNamespace(store=store, state=state, directory=tmp_path, session=lambda s: store.get("session", s))
    sid, other = (store.create("session", {"title": t})["id"] for t in ("Mine", "Other"))
    kid = store.create("session", {"parent_id": sid})["id"]
    j = store.create("job", {"session_id": kid, "kind": "command", "state": "succeeded", "cost_usd": 3.0, "cost_source": "metered"})
    assert chat_summary(p, sid)["total_usd"] == chat_summary(p, sid)["measured_usd"] == 3.0  # on the job, not booked yet
    Ledger(state).correct(f"bill:{j['id']}", 5.0, "an old bill, under no chat")
    store.update("job", j["id"], {"cost_usd": 5.0, "cost_source": "modal"})
    assert chat_summary(p, sid)["total_usd"] == 5.0
    k = store.create("job", {"session_id": sid, "kind": "command", "state": "succeeded", "cost_usd": 1.0, "cost_source": "metered"})
    billing._correct(p, k, 4.0, "modal")
    assert summary(state, chat_run_id(p, sid))["total_usd"] == 4.0, "in the ledger in full, so a limit counts it"
    Ledger(state).charge(2.0, "a grade", chat_run_id(p, sid), kind="api")
    assert chat_summary(p, sid)["total_usd"] == 11.0 and chat_summary(p, other)["total_usd"] == 0.0
    billing._correct(p, store.get("job", k["id"]), 4.5, "modal")
    assert chat_summary(p, sid)["total_usd"] == 11.5
    billing._correct(p, store.get("job", j["id"]), 5.0, "modal")  # the old bill, read again: it moves to its chat
    assert chat_summary(p, sid)["total_usd"] == 11.5 == summary(state, chat_run_id(p, sid))["total_usd"]


def test_a_script_nobody_priced_is_booked_when_it_is_metered_so_a_limit_counts_it(tmp_path):
    from opentrain.kernel import cost
    from opentrain.kernel.spend import Ledger, LimitReached, chat_run_id, chat_summary, room, set_limit

    state = tmp_path / ".opentrain"
    store = Store(state)
    p = SimpleNamespace(store=store, state=state, directory=tmp_path, session=lambda s: store.get("session", s))
    sid = store.create("session", {"title": "Mine"})["id"]
    j = store.create("job", {"session_id": sid, "kind": "command", "state": "succeeded"})
    cost.book(p, j["id"], metered={"usd": 4.0, "complete": True, "how": "its containers"})
    run = chat_run_id(p, sid)
    set_limit(state, run, 5.0)
    assert room(state, run) == 1.0 and chat_summary(p, sid)["measured_usd"] == 4.0
    with pytest.raises(LimitReached):
        Ledger(state).reserve(2.0, "more", run)
    billing._correct(p, store.get("job", j["id"]), 4.0, "modal")  # the same figure, now from the bill
    s = chat_summary(p, sid)
    assert (s["total_usd"], s["billed_usd"], s["measured_usd"]) == (4.0, 4.0, 0.0)


def test_a_chat_never_says_less_than_its_jobs_were_billed(tmp_path):
    from opentrain.kernel.spend import API, Ledger, chat_summary, open_chat_run

    state = tmp_path / ".opentrain"
    store = Store(state)
    p = SimpleNamespace(store=store, state=state, directory=tmp_path, session=lambda s: store.get("session", s))
    sid = store.create("session", {"title": "Mine"})["id"]
    Ledger(state).charge(6.5, "an eval's servers", open_chat_run(p, sid))
    store.create("job", {"session_id": sid, "kind": "eval", "state": "succeeded", "cost_usd": 7.8, "cost_source": "modal"})
    assert chat_summary(p, sid)["total_usd"] == 7.8
    Ledger(state).charge(2.0, "a judge", open_chat_run(p, sid), kind=API)  # another cost never hides what is missing
    s = chat_summary(p, sid)
    assert (s["gpu_usd"], s["api_usd"], s["total_usd"]) == (7.8, 2.0, 9.8)
    ladder = store.create("job", {"session_id": sid, "kind": "ladder", "state": "succeeded", "cost_usd": 10.0})
    store.create("job", {"session_id": sid, "kind": "train", "under": ladder["id"], "state": "succeeded", "cost_usd": 0.0, "cost_source": "modal"})
    assert chat_summary(p, sid)["total_usd"] == 9.8  # the ladder's old estimate is not money of its own


def test_two_first_costs_at_once_open_one_run(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from opentrain.kernel.spend import open_chat_run

    state = tmp_path / ".opentrain"
    store = Store(state)
    p = SimpleNamespace(store=store, state=state)
    sid = store.create("session", {"title": "Mine"})["id"]
    kid = store.create("session", {"parent_id": sid})["id"]
    with ThreadPoolExecutor(8) as pool:
        assert len(set(pool.map(lambda i: open_chat_run(p, (sid, kid)[i % 2]), range(16)))) == 1
