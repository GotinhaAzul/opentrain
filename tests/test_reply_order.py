"""The calls an agent writes in one reply: what may run together, and what waits.

On 26 Dec 2026 one reply rewrote a benchmark script in the shell and started a job on it. Both ran at once, so the job
ran the old file for an hour. In the same three projects 141 of 605 replies with several calls had one that started
before an earlier call that could change something had ended."""

import json
import os
import subprocess
import sys
import time

import pytest
from test_asking import _until
from test_job_command import NO_GRAPH, _call, _job_id, _wait

from opentrain.kernel import bridge, engines
from opentrain.kernel.engines.scripted import ScriptedProvider
from opentrain.kernel.tool import Tool, schema


class _Open:
    """An agent CLI whose turn stays open until the test ends it: its calls come through the bridge."""
    kind = "agent"

    def __init__(self):
        self.over = False

    async def run_turn(self, runner, turn, agent, ref):
        import asyncio

        msg = runner.store.create("message", {"session_id": turn.session_id, "role": "assistant", "agent": agent.name,
                                              "model": ref, "time": {"created": time.time()},
                                              "tokens": {"input": 0, "output": 0}, "cost": 0.0})
        turn.message_id = msg["id"]
        while not self.over:
            await asyncio.sleep(0.02)
        runner.store.update("message", msg["id"], {"finish": "stop", "time": {"completed": time.time()}})


class _Chat:
    """A chat of such a CLI with the real bridge process beside it."""

    def __init__(self, live, agent):
        self.c, self.agent = live.client(live.proj), agent
        self.project = live.hub.project(live.proj)
        self.sid = self.c.post("/api/session", {"model": "fake/open", "agent": "train"})["id"]
        self.c.post(f"/api/session/{self.sid}/prompt", {"text": "go"})
        runner = self.project.services["runner"]
        _until(lambda: (t := runner.turns.get(self.sid)) and t.message_id)
        self.mcp = subprocess.Popen(
            [sys.executable, "-m", "opentrain.kernel.bridge"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            env={**os.environ, "OPENTRAIN_SERVER": self.c.url, "OPENTRAIN_SERVER_PASSWORD": self.c.password,
                 "OPENTRAIN_SESSION": self.sid, "OPENTRAIN_DIRECTORY": str(live.proj),
                 "PYTHONPATH": os.pathsep.join(sys.path)})
        self.n = 0

    def reply(self, *calls):
        """One reply's calls, sent as Claude Code sends them: all at once, in order."""
        first = self.n
        for name, args in calls:
            self.mcp.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": "tools/call", "params": {
                "name": name, "arguments": args, "_meta": {"claudecode/toolUseId": f"toolu_{self.n}"}}}) + "\n")
            self.n += 1
        self.mcp.stdin.flush()
        return range(first, self.n)

    def results(self, ids):
        got = {}
        while set(got) != set(ids):
            r = json.loads(self.mcp.stdout.readline())
            got[r["id"]] = r["result"]["content"][0]["text"]
        return [got[i] for i in ids]

    def tools(self):
        return [p["tool"] for m in self.c.get(f"/api/session/{self.sid}/message") for p in m["parts"] if p["type"] == "tool"]


@pytest.fixture
def chat(live, monkeypatch):
    agent, real = _Open(), engines.get
    monkeypatch.setattr(engines, "get", lambda ref: agent if ref == "fake/open" else real(ref))
    chat = _Chat(live, agent)
    yield chat
    agent.over = True
    chat.mcp.kill()


def _slow(chat, name, ran, seconds=0.6):
    def go(ctx, **kw):
        ran.append((name, "start", time.time()))
        time.sleep(seconds)
        ran.append((name, "end", time.time()))
        return f"{name} done"
    chat.project.services["tools"].add(Tool(name, f"{name}.", schema({}), go, permission=lambda a: []))


EDIT = "sleep 1; echo 'echo models: new-4bit' > bench.sh"


def test_a_job_started_after_an_edit_in_the_same_reply_runs_the_new_file(live, chat):
    (live.proj / "bench.sh").write_text("echo models: old\n")
    ids = chat.reply(("shell", {"command": EDIT}),
                     ("run", {"action": "command", "view": NO_GRAPH, "title": "score", "command": "bash bench.sh"}))
    job = _job_id({"output": chat.results(ids)[1], "is_error": False})
    _wait(chat.c, job)
    assert "models: new-4bit" in _call(chat.c, "job_logs", job_id=job)["output"]


def test_so_it_does_on_an_api_model(live):
    (live.proj / "bench.sh").write_text("echo models: old\n")
    ScriptedProvider.register("order", [[{"tool": "shell", "input": {"command": EDIT}},
                                         {"tool": "shell", "input": {"command": "bash bench.sh"}}], ["done"]])
    c = live.client(live.proj)
    sid = c.post("/api/session", {"model": "scripted/order", "agent": "train"})["id"]
    c.post(f"/api/session/{sid}/prompt", {"text": "go"})
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    tools = [p["tool"] for m in c.get(f"/api/session/{sid}/message") for p in m["parts"] if p["type"] == "tool"]
    assert "models: new-4bit" in tools[1]["output"]
    assert tools[1]["time"]["start"] >= tools[0]["time"]["end"]  # its own time, not its wait


def test_reads_and_subagents_of_a_reply_run_together(chat):
    ran = []
    for name in ("subagent", "webfetch", "grep"):
        _slow(chat, name, ran)
    t0 = time.time()
    chat.results(chat.reply(*[(n, {}) for n in ("subagent", "webfetch", "subagent", "grep", "subagent")]))
    assert time.time() - t0 < 1.5  # 3 s one after another


def test_calls_that_change_something_run_in_the_order_written(live, chat):
    """Their threads in the bridge race to the server: 31 of the 605 replies reached it in another order."""
    ids = chat.reply(*[("shell", {"command": f"echo {i} >> order.txt"}) for i in range(12)])
    chat.results(ids)
    assert (live.proj / "order.txt").read_text().split() == [str(i) for i in range(12)]


def test_a_message_is_heard_at_once_and_what_waited_does_not_run(live, chat):
    ids = chat.reply(("shell", {"command": "sleep 2; echo built"}), ("shell", {"command": "touch launched"}))
    _until(lambda: len(chat.tools()) == 2)
    t0 = time.time()
    chat.c.post(f"/api/session/{chat.sid}/prompt", {"text": "do not launch it", "interrupt": True})
    first, second = chat.results(ids)
    assert time.time() - t0 < 1 and "do not launch it" in first + second
    assert first.startswith("Still running, not stopped") and second.startswith("Not run yet: the person wrote")
    # the agent answers and goes on: its next call does not wait for the one it knows is still running
    assert "hi" in chat.results(chat.reply(("shell", {"command": "echo hi"})))[0] and time.time() - t0 < 1.8
    _until(lambda: "built" in (chat.tools()[0].get("output") or ""))
    assert not (live.proj / "launched").exists()


def test_stop_ends_what_waits_too(live, chat):
    chat.reply(("shell", {"command": "sleep 30"}), ("shell", {"command": "touch launched"}))
    _until(lambda: len(chat.tools()) == 2)
    t0 = time.time()
    chat.c.post(f"/api/session/{chat.sid}/interrupt", {"stop_subagents": True})
    _until(lambda: all(t["state"] == "error" for t in chat.tools()))
    assert time.time() - t0 < 5 and not (live.proj / "launched").exists()


def test_a_failed_call_does_not_hold_the_next(chat):
    out = chat.results(chat.reply(("edit", {"path": "nope", "old": "a", "new": "b"}), ("nonsense", {}),
                                  ("shell", {"command": "echo on"})))
    assert "on" in out[2]


def test_codex_is_told_which_tools_can_change_something(monkeypatch):
    """It has a shell of its own, which the server cannot order. Claude Code is not: the server orders its calls."""
    def tool(name, *actions):
        return {"name": name, "description": "", "schema": {"properties": {"action": {"enum": list(actions)}} if actions else {}}}

    b = bridge.Bridge.__new__(bridge.Bridge)
    b.outside, b.session = False, "ses_x"
    listed = [tool("read"), tool("subagent"), tool("shell"), tool("jobs", "list", "logs", "help"), tool("jobs", "list", "stop")]
    b.client = type("C", (), {"get": lambda self, path: listed})()
    monkeypatch.setenv("OPENTRAIN_ENGINE", "codex")
    assert [t["annotations"]["readOnlyHint"] for t in b.tools()] == [True, True, False, True, False]
    monkeypatch.setenv("OPENTRAIN_ENGINE", "claude-code")
    assert all(t["annotations"]["readOnlyHint"] for t in b.tools())
