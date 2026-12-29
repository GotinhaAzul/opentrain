"""What really trained a run: the framework, its version and the libraries under it.

For OpenTrain's own trainers the trainer's job file says it (``recipes.backends.JobStore``): the job in the project's
store keeps the framework that was *asked for*, which is wrong once a default framework failed and the run was
trained by OpenTrain's own loop instead. For a script the agent wrote it is what the script imports, read from the
files its command names, and only from files that have not changed since the job started. Unknown stays unknown."""

from __future__ import annotations

import ast
import re
import shlex
from functools import lru_cache
from pathlib import Path
from typing import Any

NAMES = {
    # what sets the training up comes first: a script that imports Unsloth and TRL trains with Unsloth
    "unsloth": "Unsloth", "verl": "verl", "skyrl": "SkyRL", "skyrl_train": "SkyRL", "openrlhf": "OpenRLHF", "slime": "slime",
    "areal": "AReaL", "prime_rl": "prime-rl", "nemo_rl": "NeMo RL", "art": "ART", "axolotl": "Axolotl",
    "llamafactory": "LLaMA-Factory", "swift": "ms-swift", "torchtune": "torchtune", "tinker": "Tinker", "tinker_cookbook": "Tinker",
    "fireworks": "Fireworks", "river": "River", "trl": "TRL", "mlx_lm": "MLX LM", "mlx_tune": "Unsloth MLX",
    "peft": "PEFT", "transformers": "Transformers", "torch": "PyTorch",
}
"""The name a person knows each by, the strongest answer first."""
LIBS = ("unsloth", "trl", "peft", "transformers", "torch", "vllm", "accelerate", "bitsandbytes")
FILES = 12
"""A script and what it calls are read this far, so an odd command never walks a repo."""


def name_of(framework: str) -> str:
    return NAMES.get(framework, framework)


def _versions(raw: Any) -> dict[str, str]:
    """``{"trl": "1.19.0"}`` as reported, or read from an external framework's pins (``trl[peft]==1.19.0``, or a
    commit: ``unsloth @ https://.../archive/<commit>.tar.gz``)."""
    if not isinstance(raw, dict):
        return {}
    out = {str(k): str(v) for k, v in raw.items() if isinstance(v, str) and k != "framework"}
    for pin in raw.get("pip") or []:
        name, _, rest = re.sub(r"\[[^\]]*\]", "", str(pin)).partition("==")
        if rest:
            out[name.strip()] = rest.strip()
        elif " @ " in name and (commit := re.search(r"[0-9a-f]{40}", name)):
            out[name.split(" @ ")[0].strip()] = commit[0][:8]
    return out


def by_trainer(record: dict[str, Any], job: dict[str, Any]) -> dict[str, Any] | None:
    """From a trainer's job file (``record``); the project's job only says what was asked for."""
    asked = str(job.get("framework") or "")
    used = str(record.get("framework") or asked)
    if not used:
        return None
    versions = _versions((record.get("runtime") or {}).get("versions"))
    # OpenTrain's own loop is TRL's trainer for SFT, and its own trainer for the rest
    # (a computer's own runs report no versions; their SFT is TRL's as well: ``backends/local.py``)
    trl = "trl" in versions or (record.get("backend") == "local" and job.get("method") == "sft" and "gpu_train" not in str(record.get("trained_with")))
    name = ("TRL" if trl else "OpenTrain trainer") if used == "own" else name_of(used)
    key = "trl" if name == "TRL" else used
    out: dict[str, Any] = {"name": name, "version": versions.get(key), "by": "opentrain" if record.get("framework") or versions or record.get("backend") in ("tinker", "fireworks", "river") else "asked",
                           "libs": {k: versions[k] for k in LIBS if k in versions and k != key}}
    fell = record.get("framework_fallback") or {}
    if fell.get("from") and fell["from"] != used:
        out["instead_of"] = {"name": name_of(str(fell["from"])), "why": str(fell.get("error") or fell.get("note") or "")[:300]}
    return out


def by_script(job: dict[str, Any]) -> dict[str, Any] | None:
    """From what the job's script imports, else from the service it says it runs on."""
    found = _imports(job)
    ranked, by = [m for m in NAMES if m in found], "script"
    if not ranked:
        said = str(job.get("provider") or "").lower().split()
        ranked, by = said[:1] if said and said[0] in ("tinker", "fireworks", "river") else [], "service"
    if not ranked:
        return None
    first = NAMES[ranked[0]]
    return {"name": first, "version": None, "by": by, "libs": {}, "also": list(dict.fromkeys(
        NAMES[m] for m in ranked[1:] if NAMES[m] != first))}


def _imports(job: dict[str, Any]) -> set[str]:
    command = re.sub(r"&&|\|\|?|;|\n", " ; ", str(job.get("command") or ""))
    try:
        words = shlex.split(command)
    except ValueError:
        words = command.split()
    root = Path(str(job.get("workdir") or ".")).expanduser()
    since = (job.get("time") or {}).get("started") or (job.get("time") or {}).get("created")
    # a framework run as the program itself (`trl sft …`, `python -m axolotl.cli.train`), never one only named in a path
    # or installed
    before = [";", *words]
    run = [w for was, w in zip(before, words, strict=False) if was in (";", "-m", "launch") or re.fullmatch(r"[A-Z_][A-Z0-9_]*=.*", was)]
    found = {n for w in run if (n := Path(w).name.split(".")[0]) in ("trl", "axolotl", "torchtune", "unsloth")}
    todo, seen = _named(words, [root]), set()
    while todo and len(seen) < FILES:
        path = todo.pop(0)
        if path in seen:
            continue
        seen.add(path)
        try:
            changed = path.stat().st_mtime
        except OSError:
            continue
        if since and changed > float(since):
            continue  # not the file that ran
        modules, more = _read(str(path), changed, str(root))
        found |= modules
        todo += [Path(p) for p in more]
    return found


def _named(words: list[str], roots: list[Path]) -> list[Path]:
    out = []
    for w in words:
        if w.endswith((".py", ".sh")):
            p = Path(w).expanduser()
            out += [q for q in ([p] if p.is_absolute() else [r / p for r in roots]) if _file(q)][:1]
    return out


def _file(p: Path) -> bool:
    try:
        return p.is_file() and p.stat().st_size < 500_000
    except (OSError, ValueError):
        return False


@lru_cache(maxsize=512)
def _read(path: str, changed: float, root: str) -> tuple[frozenset[str], tuple[str, ...]]:
    """The modules a file imports, anywhere in it, and the project's own files it runs or imports. ``changed`` is in
    the key, so an edited file is read again."""
    p = Path(path)
    try:
        text = p.read_text(errors="replace")
    except OSError:
        return frozenset(), ()
    if p.suffix == ".sh":
        lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
        words = re.split(r"[\s;|&()\"'=]+", "\n".join(lines))
        return frozenset(), tuple(str(q) for q in _named(words, [p.parent, Path(root)]))
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return frozenset(), ()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module)
    own = [q for n in sorted(names) for r in (p.parent, Path(root)) if _file(q := r / (n.replace(".", "/") + ".py"))]
    local = {q.stem for q in own}  # a file of the project called art.py is not the ART framework
    return frozenset(t for n in names if (t := n.split(".")[0]) not in local), tuple(dict.fromkeys(str(q) for q in own))
