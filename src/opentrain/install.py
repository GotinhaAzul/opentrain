"""How this copy of OpenTrain was installed, and the command that adds a package to it.

``uvx opentrain-cli web`` runs from an environment uv made for that one command, so ``pip install`` would add a
package somewhere else. ``add_extra`` gives the command that works for the copy that is running.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

PROVIDES = {"modal": "modal", "local": "trl", "tinker": "tinker", "river": "river_client"}
"""A trainer's extra, and a module only that extra brings."""


def method() -> str:
    """``uvx`` (a one-off environment in uv's cache), ``uv`` (``uv tool install``), ``pip`` or ``source``."""
    here = Path(__file__).resolve().as_posix()
    if "/archive-v" in here and "/site-packages/" in here:
        return "uvx"
    if "/uv/" in here or "/.uv/" in here:
        return "uv"
    if "site-packages" in here or "dist-packages" in here:
        return "pip"
    return "source"


def origin() -> str:
    """Where the package came from: ``pypi`` (a package index), ``git`` or ``local`` (a checkout or a file).

    Installers record a package that did not come from an index in ``direct_url.json`` (PEP 610)."""
    from importlib.metadata import PackageNotFoundError, distribution

    if method() == "source":
        return "local"
    try:
        text = distribution("opentrain-cli").read_text("direct_url.json")
        if text is None:
            return "pypi"
        return "git" if "vcs_info" in json.loads(text) else "local"
    except (PackageNotFoundError, OSError, ValueError, TypeError):
        return "local"


def add_extra(extra: str) -> str:
    """The command that adds ``extra`` to this copy. uv replaces the whole environment, so the trainers already
    in it are named again; the background server then starts from the new one."""
    how = method()
    if how not in ("uvx", "uv"):
        return f"pip install 'opentrain-cli[{extra}]'"
    have = [e for e, module in PROVIDES.items() if e != extra and importlib.util.find_spec(module) is not None]
    spec = f"'opentrain-cli[{','.join([extra, *have])}]'"
    if how == "uvx":
        return f"uvx {spec} restart"
    return f"uv tool install --force {spec} && opentrain restart"
