"""Score names: one place that says where a model's held-out scores live.

The evaluator writes a score file per scored model under ``heldout/scores/``; the comparison page, the
board and the gate read them. They must agree on the name. ``base`` (the untrained student) is scored
as ``base:<base model>`` and ``frontier`` as ``frontier:<runtime>``, so a project that changes its base
model keeps the old score under its own name. Every reader resolves the short names through here.
"""

from __future__ import annotations

import re
from pathlib import Path

ALIASES = ("base", "frontier")


def file_stem(name: str) -> str:
    """The score file's name for a full score name (``base:Qwen/Qwen3.8-27B`` -> ``base_Qwen_Qwen3.8-27B``)."""
    safe = re.sub(r"[^A-Za-z0-9._@+-]", "_", name).lstrip(".")
    if not safe:
        raise ValueError(f"bad score name {name!r}")
    return safe


def full_name(state: Path, name: str) -> str:
    """``base`` and ``frontier`` as the evaluator names them for this project; anything else unchanged."""
    if name not in ALIASES:
        return name
    from opentrain.kernel.home import repo_of
    from opentrain.kernel.trainfile import for_project

    tf = for_project(repo_of(state))
    return _base(state, tf.base_model) if name == "base" else f"frontier:{tf.runtime}"


def _base(state: Path, named: str | None) -> str:
    """``base``: the model the newest version was trained from (each version keeps it), else the Trainfile's
    ``base model``, else the base scored last; the first of these with saved scores, else the first. Never a
    model nothing here names."""
    import json

    from opentrain import scope
    from opentrain.evals.registry import Registry

    reg = state / "models" / "registry.json"
    trained = [v.base_model for v in reversed(scope.own_versions(Registry(state).versions()))] if reg.is_file() else []
    names = [f"base:{m}" for m in dict.fromkeys([*trained, named]) if m]
    folder = state / "heldout" / "scores"
    for p in sorted(folder.glob("base_*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            got = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(got, dict) and scope.ours(got.get("session_id")) and str(got.get("name") or "").startswith("base:"):
            names.append(got["name"])
    for n in names:
        if _here(state, file_stem(n)).is_file():
            return n
    return names[0] if names else "base"


def path(state: Path, name: str) -> Path:
    """Where a model's scores are read: in a chat, the copy it or a subagent of its made (or one made in no chat); a file
    that is not there when only another chat scored it."""
    return _here(state, file_stem(full_name(state, name)))


def _here(state: Path, stem: str) -> Path:
    import json

    from opentrain import scope

    folder = state / "heldout" / "scores"
    shared = folder / f"{stem}.json"
    if (chat := scope.current()) is None:
        return shared
    own = [p for s in scope.sessions() if (p := folder / "by-chat" / file_stem(s) / f"{stem}.json").is_file()]
    if own:
        return max(own, key=lambda p: p.stat().st_mtime)
    try:
        if not json.loads(shared.read_text()).get("session_id"):
            return shared
    except (OSError, ValueError, AttributeError):
        pass
    return folder / "by-chat" / file_stem(chat) / f"{stem}.json"
