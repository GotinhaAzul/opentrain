"""Whose work is being read: inside a chat's tool call or job, only that chat's. The person's pages and the command line,
which are in no chat, see the whole project.

Every chat stands on its own: a score, a dataset or a version another chat made is not listed for it, does not decide what
is better in it, and is not changed by it. What was made in no chat (an upload on the Datasets page, ``opentrain`` on the
command line) is everyone's. A chat may still be told to read another chat's dataset or model by its name."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Any

_CHAT: ContextVar[tuple[Any, str] | None] = ContextVar("chat", default=None)


def root(store: Any, sid: str) -> str:
    """The chat a session's work belongs to: itself, or the one that started this subagent."""
    seen: set[str] = set()
    while sid not in seen and (up := (store.get("session", sid) or {}).get("parent_id")):
        seen.add(sid)
        sid = up
    return sid


@contextlib.contextmanager
def chat(project: Any, sid: str | None) -> Iterator[None]:
    """Work done here is this chat's."""
    store = getattr(project, "store", None)
    token = _CHAT.set((store, root(store, sid)) if sid and store is not None else None)
    try:
        yield
    finally:
        _CHAT.reset(token)


@contextlib.contextmanager
def everyone() -> Iterator[None]:
    """A look at the whole project from inside a chat: whether rows were ever scored, a leak between datasets."""
    token = _CHAT.set(None)
    try:
        yield
    finally:
        _CHAT.reset(token)


def current() -> str | None:
    here = _CHAT.get()
    return here[1] if here else None


def made_here(sid: Any) -> bool:
    """Whether a record's session is in this chat. In no chat, every record is."""
    here = _CHAT.get()
    return here is None or bool(sid) and root(here[0], str(sid)) == here[1]


def ours(sid: Any) -> bool:
    """``made_here``, or made in no chat."""
    return not sid or made_here(sid)


def sessions() -> list[str]:
    """This chat's sessions: itself and its subagents; none in no chat."""
    here = _CHAT.get()
    return [s["id"] for s in here[0].find("session") if root(here[0], s["id"]) == here[1]] if here else []


def same(sid: Any, asked: str | None) -> bool:
    """Whether a record's session is the chat asked for: in a chat, any session of it."""
    return made_here(sid) if current() else sid == asked


def others_version(v: Any) -> bool:
    """Whether another chat made a registered version. One whose chat is gone is free to take up."""
    return (here := _CHAT.get()) is not None and bool(sid := _version_sessions(here[0], [v])[v.version]) and not made_here(sid)


def _version_sessions(store: Any, versions: list[Any]) -> dict[str, Any]:
    by = {str(k): j.get("session_id") for j in store.find("job") for k in (j["id"], j.get("backend_job"), j.get("version")) if k}
    return {v.version: v.session_id or by.get(str(v.training_job_id)) or by.get(v.version) for v in versions}


def own_versions(versions: list[Any]) -> list[Any]:
    """Of the registered versions, this chat's: it registered them, or their training job was one of its own. One from a
    chat that is gone is nobody's."""
    if (here := _CHAT.get()) is None:
        return versions
    of = _version_sessions(here[0], versions)
    return [v for v in versions if made_here(of[v.version])]


def datasets_used() -> set[str]:
    """The datasets this chat's jobs name."""
    if (here := _CHAT.get()) is None:
        return set()
    return {str(j["dataset"]) for j in here[0].find("job") if j.get("dataset") and made_here(j.get("session_id"))}


MAKES = {"dataset_import": "name", "dataset_add": "name", "dataset_generate": "into"}
"""The calls that make a dataset, and the argument that names it."""


def _calls() -> list[tuple[float, str, str, dict[str, Any]]]:
    """Every tool call of the project that did not fail, oldest first: when, whose session, which tool, with what."""
    if (here := _CHAT.get()) is None:
        return []
    out = []
    for p in here[0].find("part"):
        tool = p.get("tool") or {}
        if tool.get("state") == "completed" and isinstance(tool.get("input"), dict):
            out.append((float((tool.get("time") or {}).get("start") or 0), p["session_id"], str(tool.get("name")), tool["input"]))
    return sorted(out, key=lambda c: c[0])


def makers(created: dict[str, float]) -> dict[str, str]:
    """The chat that made each dataset (name -> when it was created): the last call to make it that had started by then. An
    earlier one made nothing, or the dataset would be older. One no chat here made is left out."""
    out: dict[str, str] = {}
    for at, sid, tool, args in _calls():
        if tool == "personal_eval":
            names = {"add": ["personal-custom"], "build": ["personal-files", "personal-command"]}.get(str(args.get("step")), [])
        else:
            names = [str(args.get(MAKES[tool]))] if tool in MAKES else []
        out.update({n: sid for n in names if n in created and at <= created[n]})
    return {n: root(_CHAT.get()[0], sid) for n, sid in out.items()}  # type: ignore[index]


def last_to(tool: str, by: float, **args: Any) -> str | None:
    """The chat that last made a call with these arguments, by a time."""
    sids = [sid for at, sid, name, got in _calls() if at <= by and name == tool and all(got.get(k) == v for k, v in args.items())]
    return root(_CHAT.get()[0], sids[-1]) if sids else None  # type: ignore[index]
