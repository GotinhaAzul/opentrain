"""``opentrain export``: the task store and training data in open formats, for any other tool.

    <out>/tasks/<id>/      each accepted training task as a self-contained Harbor task (runs with `harbor run -p`)
    <out>/train.jsonl      the training data, if it has been built: the given chat's own set
                           (.opentrain/data/drafts/<run_id>/), else the project's (.opentrain/data/)
    <out>/evals.jsonl      held-out tasks (id, instruction, test command): only with include_heldout
    <out>/heldout/<id>/    their Harbor folders: only with include_heldout
    <out>/weights/<version>/  a trained version's LoRA adapter (PEFT files and opentrain.json), only when one is
                           named: downloaded from the Modal volume (``modal://<job>``) or from Fireworks, or copied from a local folder
    <out>/manifest.json    what is in the export, with digests, counts and the opentrain version

``push_weights`` uploads such a folder to a Hugging Face model repo (private unless asked), after the person's
approval. Merged weights, GGUF and MLX are built from this adapter by ``serve.local`` (``opentrain model export
--as gguf``), which also runs a version on this machine (``opentrain model run``).

Held-out tasks are left out by default. The held-out set is only a fair test while no model has
trained on it, and an export is made to leave this machine and be fed to other tools, which
may well train on whatever they are given. Include it only for an evaluator you control.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentrain import __version__
from opentrain.data.tasks import HeldoutStore, Store

_OURS = ("tasks", "heldout", "train.jsonl", "evals.jsonl", "manifest.json", "weights")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _folder_digest(folder: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(folder)).encode() + b"\0" + _sha256(p).encode() + b"\n")
    return h.hexdigest()


def _prepare(out: Path) -> None:
    """Refuse to write into a folder that holds anything but an earlier export."""
    if out.exists() and any(out.iterdir()):
        if not (out / "manifest.json").is_file():
            raise ValueError(f"{out} is not empty and is not an opentrain export; choose an empty folder")
        for name in _OURS:
            p = out / name
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
    out.mkdir(parents=True, exist_ok=True)


def export(state: Path, out: Path, include_heldout: bool = False, run_id: str | None = None,
           version: str | None = None) -> dict[str, Any]:
    """Write the export under ``out`` and return its manifest. ``state`` is the .opentrain folder; ``run_id``
    picks the chat whose training set goes out (without one, the project-level set); ``version`` adds that trained
    version's adapter (``export_weights``)."""
    out = Path(out)
    _prepare(out)
    train, held = Store(state), HeldoutStore(state)

    def copy(store: Store, dest: str) -> list[dict[str, Any]]:
        rows = []
        from opentrain.evals.harbor import HarborError, materialize

        for tid in store.ids():
            target = out / dest / tid
            try:  # a self-contained Harbor task: Dockerfile, manifests and the repo snapshot
                materialize(store.folder(tid), out / dest)
                runnable = True
            except (HarborError, OSError, subprocess.CalledProcessError):
                shutil.copytree(store.folder(tid), target)  # the repo is gone: the folder as stored
                runnable = False
            t = store.get(tid)
            rows.append({"task_id": tid, "digest": t.digest(), "folder_sha256": _folder_digest(target),
                         "family": t.family, "created_at": t.created_at, "runnable": runnable})
        return rows

    manifest: dict[str, Any] = {
        "opentrain": __version__,
        "exported_at": datetime.now(UTC).isoformat(),
        "include_heldout": include_heldout,
        "tasks": copy(train, "tasks"),
        "files": {},
    }
    counts = {"tasks": len(manifest["tasks"]), "heldout_withheld": 0, "heldout_exported": 0, "train_records": 0}

    if include_heldout:
        manifest["heldout"] = copy(held, "heldout")
        with (out / "evals.jsonl").open("w") as fh:
            for t in held:
                fh.write(json.dumps({"task_id": t.task_id, "instruction": t.instruction,
                                     "test_command": t.test_command}) + "\n")
        counts["heldout_exported"] = len(manifest["heldout"])
    else:
        counts["heldout_withheld"] = len(held.ids())

    from opentrain.kernel.runspace import training_set

    src, mpath = training_set(state, run_id)
    built_on = {t["task_id"] for t in json.loads(mpath.read_text()).get("tasks", [])} if mpath.is_file() else None
    # A set built before the split moved, or with no manifest to check, may contain held-out work.
    clean = built_on is not None and not built_on & set(HeldoutStore(state).ids())
    if src.is_file() and not clean:
        counts["train_skipped"] = "stale: rebuild with `opentrain data build`"
    if src.is_file() and clean:
        shutil.copyfile(src, out / "train.jsonl")
        with (out / "train.jsonl").open("rb") as fh:
            counts["train_records"] = sum(1 for line in fh if line.strip())

    for name in ("train.jsonl", "evals.jsonl"):
        if (out / name).is_file():
            manifest["files"][name] = _sha256(out / name)
    if version:
        manifest["weights"] = export_weights(state, version, out / "weights")
    manifest["counts"] = counts
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


MODAL_VOLUME = "opentrain"
"""The Modal volume adapters land on, under ``adapters/<job>`` (``opentrain_modal.VOLUME`` and ``ADAPTERS``)."""


def export_weights(state: Path, version: str, out: Path) -> dict[str, Any]:
    """Put a version's weights in ``out/<version>``: its LoRA adapter's PEFT files (``adapter_config.json``,
    ``adapter_model.safetensors``, the tokenizer), or the whole model it was registered as, and ``opentrain.json``
    (base model, rank, where it came from). Resumable saves (``checkpoints/``) stay behind. Returns ``{"folder",
    "files", "base_model", ...}``."""
    from opentrain.evals.registry import Registry

    v = Registry(state).get(version)
    if v.is_prompt:
        raise ValueError(f"{version} is a prompt version: it has no weights (its prompt is in the registry)")
    dest = Path(out) / v.version
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    ck = v.checkpoint or ""
    if ck.startswith("modal://"):
        from opentrain.recipes.backends import JobStore
        from opentrain.serve.modal_account import using

        jid = ck.removeprefix("modal://")
        try:
            account = JobStore(state).load(jid).get("modal_profile")
        except (KeyError, OSError, ValueError):
            account = None  # no record of the job here: the account active now
        with using(account):
            files = _from_modal(f"adapters/{jid}", dest)
    elif ck.startswith("modal-volume://"):
        files = _from_modal(ck.removeprefix("modal-volume://").strip("/"), dest)
    elif ck.startswith("fireworks-sampler://"):
        from opentrain.recipes.backends import JobStore
        from opentrain.recipes.backends.fireworks import download

        store = JobStore(state)
        jid = next((j["job_id"] for j in store.jobs() if j.get("checkpoint") == ck), None)
        if jid is None:
            raise ValueError(f"{version} has no training job in this project: download it from the Fireworks app")
        files = download(store, jid, dest)
    elif Path(ck).is_dir():
        shutil.copytree(ck, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("checkpoints"))
        files = sorted(str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file())
    else:
        raise ValueError(f"{version}'s weights are at {ck} ({v.backend}); only weights on Modal's volume, on Fireworks "
                         "or on this machine download here so far. Hosted trainers keep the weights on their side: use "
                         "their own export.")
    info = {"version": v.version, "base_model": v.base_model, "backend": v.backend, "checkpoint": ck,
            "lora_rank": (v.serving or {}).get("lora_rank"), "kind": "model" if v.is_whole else "peft-lora-adapter"}
    if v.is_whole:
        load = f"AutoModelForCausalLM.from_pretrained('{dest}')"
        if why := missing_weights(top_files(dest), lambda n: (dest / n).read_bytes(), dest):
            raise ValueError(f"{version}'s model at {ck} is not whole: {why}")
    else:
        load = f"PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained('{v.base_model}'), '{dest}')"
        if "adapter_config.json" not in files:
            raise ValueError(f"no adapter_config.json in {ck}: the adapter is missing or incomplete ({len(files)} files)")
        if shared_outer(dest):
            info["layout"] = "shared-outer"
            load = ("experts in Fireworks' shared-outer layout, which PEFT does not load: vLLM 0.36 has "
                    "enable_moe_shared_loras for it")
    (dest / "opentrain.json").write_text(json.dumps(info, indent=2) + "\n")
    return {"folder": str(dest), "files": [*files, "opentrain.json"], **info,
            "load": load}


def _header(path: Path) -> bytes:
    """A safetensors file's header (its tensors' names and places, as JSON), read without its weights."""
    with path.open("rb") as fh:  # 8 bytes of length, then the header
        return fh.read(min(int.from_bytes(fh.read(8), "little"), path.stat().st_size))


def shared_outer(folder: Path) -> bool:
    """Whether an adapter keeps its experts in Fireworks' shared-outer layout (one matrix for a layer's experts):
    PEFT skips those tensors, so a merge would lose them without a word."""
    return any(b".moe.experts." in _header(p) for p in Path(folder).glob("*.safetensors"))


def top_files(folder: Path) -> dict[str, int]:
    """The files at a folder's top level: name to bytes."""
    return {p.name: p.stat().st_size for p in Path(folder).iterdir() if p.is_file()}


def missing_weights(files: dict[str, int], read: Callable[[str], bytes], folder: Path | None = None) -> str | None:
    """Why ``files`` (a folder's top level: name to bytes) are not all of a model's weights, or None when they are:
    ``config.json`` with one weights file, every file the weights' index lists, or every numbered shard. ``read``
    gives a small file's content. With ``folder``, on this machine, each safetensors header is read too: a file cut
    short, or without a tensor the index lists, is said. The weights themselves are never read."""
    if "config.json" not in files:
        return "it has no config.json"
    need: list[str] = []
    named: set[str] = set()
    for one in ("model.safetensors", "pytorch_model.bin"):  # what transformers looks for, in its order
        index = f"{one}.index.json"
        if one in files:
            need = [one]
        elif index in files:
            try:
                listed = json.loads(read(index))["weight_map"]
                need, named = sorted(set(listed.values())), set(listed)
            except (KeyError, ValueError, TypeError, AttributeError):
                return f"its {index} lists no weights"
        if need:
            break
    if not need:
        for name in sorted(files):
            if m := re.fullmatch(r"((?:model|pytorch_model)\b.*)-(\d+)-of-(\d+)(\.(?:safetensors|bin))", name):
                stem, digits, total, ext = m.groups()
                need = [f"{stem}-{i:0{len(digits)}d}-of-{total}{ext}" for i in range(1, int(total) + 1)]
                break
    if not need:
        return "it has no model.safetensors or pytorch_model.bin, nor numbered parts of one"
    if gone := [n for n in need if not files.get(n)]:
        return f"{len(gone)} of its {len(need)} weight files missing or empty ({', '.join(gone[:3])})"
    if folder is None or not need[0].endswith(".safetensors"):
        return None
    found: set[str] = set()
    for n in need:
        raw = _header(folder / n)
        try:
            head = {k: t["data_offsets"][1] for k, t in json.loads(raw).items() if k != "__metadata__"}
        except (ValueError, KeyError, TypeError, AttributeError, IndexError):
            return f"{n} is not a readable safetensors file"
        if not head:
            return f"{n} holds no tensors"
        if 8 + len(raw) + max(head.values()) > files[n]:
            return f"{n} is cut short"
        found |= set(head)
    if lost := sorted(named - found):
        return f"{len(lost)} tensors its index lists are in none of its files ({', '.join(lost[:3])})"
    return None


def _modal_volume():
    import modal

    from opentrain.serve.modal_account import sdk

    return modal.Volume.from_name(MODAL_VOLUME, **sdk())


def _from_modal(prefix: str, dest: Path) -> list[str]:
    """Download the folder ``prefix`` from the Modal volume into ``dest``, leaving its resumable saves behind."""
    vol = _modal_volume()
    files = []
    for entry in vol.listdir(prefix, recursive=True):
        path = str(entry.path).lstrip("/")
        rel = path[len(prefix) + 1:] if path.startswith(prefix + "/") else path
        if rel.startswith("checkpoints") or getattr(entry.type, "name", "") == "DIRECTORY":
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as fh:
            for chunk in vol.read_file(path):
                fh.write(chunk)
        files.append(rel)
    if not files:
        raise ValueError(f"nothing at {prefix} on the Modal volume {MODAL_VOLUME!r}: the job saved no weights there")
    return sorted(files)


def push_weights(folder: Path, repo: str, private: bool = True) -> str:
    """Upload an exported weights folder to the Hugging Face model repo ``repo`` (created if missing, private
    unless ``private`` is False). Needs ``huggingface_hub`` and a token (/connect huggingface). Returns its URL."""
    try:
        from huggingface_hub import HfApi
    except ImportError:
        raise ValueError("pushing to Hugging Face needs huggingface_hub: pip install huggingface_hub") from None
    api = HfApi()
    api.create_repo(repo, private=private, exist_ok=True, repo_type="model")
    api.upload_folder(folder_path=str(folder), repo_id=repo, repo_type="model",
                      commit_message="weights exported by OpenTrain")
    return f"https://huggingface.co/{repo}"
