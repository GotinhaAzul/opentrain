"""How many of an eval's rows a version learned from, and which sources the two sides share: facts recorded with
the eval, never a gate. What a version learned from is ``kernel.tools.data.trained_on`` (its job's frozen training
set, the files declared for outside weights, the system prompts of the prompt versions on the way); a base model
was trained on none of this chat's data, so its eval gets no overlap.

A row overlaps by the one measure the build's ``decontaminate`` step and the gate use (``evals.datasets.leaked``,
``integrity.leaks``): its own 13-grams covered half or more, its prompt equal to a training prompt, or a short
prompt's own words copied. The held-out pool is the dataset's whole held-out side (practice and final slices are
in it), as the gate reads it, so the count here is the gate's count on these rows.

Two sets cut from the same sessions or documents need not share a word, and two import paths say nothing about it.
Only a row OpenTrain cut from a session itself records which one (``_session``)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from opentrain.data.datasets import Datasets


def _pool(ds: Datasets, rec: dict[str, Any]) -> list[dict[str, Any]]:
    """The rows an eval was drawn from: the held-out side for any test slice (held-out, practice, final), the
    training rows for a look at training rows."""
    return ds.rows(rec["dataset"]) if rec.get("split") == "train" else ds.heldout_rows(rec["dataset"])


def _against(seen: dict[str, Any]) -> str:
    built = []
    for f in seen.get("files") or []:
        try:
            name = json.loads((Path(f).parent / "manifest.json").read_text()).get("dataset")
        except (OSError, ValueError, AttributeError):
            name = None
        built.append(f"training set from {name}" if name else Path(f).name)
    return "; ".join(built + (["its system prompt"] if seen.get("text") else [])) or "nothing recorded"


def for_eval(state: Path, rec: dict[str, Any], seen: dict[str, Any] | None) -> dict[str, Any] | None:
    """The overlap of a finished eval's rows with what its model learned from (``seen``: ``trained_on``'s
    ``{files, text}``), saved on its record; None, nothing saved, when there is nothing to compare with."""
    from opentrain.evals.datasets import annotate, leaked

    if not seen or not (seen.get("files") or seen.get("text")):
        return None
    want = {r["id"] for r in rec.get("rows") or []}
    if not want:
        return None
    found = {i: rule for i, rule in leaked(state, rec["dataset"], seen, split=rec.get("split", "heldout")).items()
             if i in want}
    ov = {"rows": len(found), "of": len(want), "rules": dict(Counter(found.values())), "against": _against(seen)}
    rec["overlap"] = ov
    annotate(state, rec["id"], overlap=ov)
    return ov


def said(ov: dict[str, Any] | None) -> str:
    """The overlap in one plain sentence (empty without one)."""
    if not ov:
        return ""
    where = f"what the model learned from ({ov['against']})"
    if not ov["rows"]:
        return f" None of the {ov['of']} rows overlap {where}."
    by = ", ".join(f"{n} by {rule}" for rule, n in ov.get("rules", {}).items())
    return (f" {ov['rows']} of the {ov['of']} rows overlap {where} ({by}; the gate's measure); the score on them "
            "is not a score on unseen inputs.")


def _source(row: dict[str, Any]) -> str | None:
    """Which dataset or file a row was imported from (its ``provenance`` without the model that wrote it or the split
    it was read from) in a few words, or None: a train and a test split of one Hugging Face dataset are one source."""
    p = {k: v for k, v in (row.get("provenance") or {}).items() if k not in ("teacher", "split")}
    return ", ".join(f"{k} {v}" for k, v in sorted(p.items())) or None


def _session(row: dict[str, Any]) -> str | None:
    """The person's agent session a row was cut from, when OpenTrain cut it (``Datasets.SESSIONS``, ``evals.tracks``);
    a field an imported row happens to call ``session`` is not read."""
    return (row.get("meta") or {}).get("session") if "traces" in (row.get("provenance") or {}) else None


def _split(row: dict[str, Any]) -> str | None:
    return (row.get("provenance") or {}).get("split")


def _labellers(row: dict[str, Any]) -> set[str]:
    """The models (or agents) that wrote the row's reference: the teacher that generated it, and each labelling."""
    out = {str(x["by"]) for x in row.get("labels") or [] if isinstance(x, dict) and x.get("by")}
    if (row.get("provenance") or {}).get("teacher"):
        out.add(str(row["provenance"]["teacher"]))
    return out


def shared(train: list[dict[str, Any]], test: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Which sources, sessions and labelling models ``test`` rows share with ``train`` rows, from each row's
    ``provenance`` and labelling history: per shared source, the eval rows from it and the splits each side read it
    from. Facts about the two sets, never a verdict; None when neither side records any. The eval rows are sealed, so
    shared sessions are counted and not named."""
    t_src: dict[str, set[str]] = {}
    for r in train:
        if (s := _source(r)) is not None:
            t_src.setdefault(s, set()).add(_split(r) or "")
    t_ses, e_ses = [s for r in train if (s := _session(r))], [s for r in test if (s := _session(r))]
    both = set(t_ses) & set(e_ses)
    e_src: dict[str, int] = {}
    e_split: dict[str, set[str]] = {}
    for r in test:
        if (s := _source(r)) is not None:
            e_src[s] = e_src.get(s, 0) + 1
            e_split.setdefault(s, set()).add(_split(r) or "")
    t_lab = set().union(*map(_labellers, train)) if train else set()
    e_lab = set().union(*map(_labellers, test)) if test else set()
    if not (t_src or e_src or t_lab or e_lab):
        return None
    common = sorted(set(e_src) & set(t_src))
    return {"eval_rows": len(test), "training_rows_read": len(train),
            "eval_sources": e_src,
            "training_sources": dict(Counter(s for r in train if (s := _source(r)) is not None)),
            "sessions": {"eval_rows": len(e_ses), "training_rows": len(t_ses), "shared": len(both),
                         "shared_eval_rows": sum(s in both for s in e_ses),
                         "shared_training_rows": sum(s in both for s in t_ses)},
            "shared_sources": {s: e_src[s] for s in common},
            "splits": {s: {"eval": sorted(x for x in e_split[s] if x), "training": sorted(x for x in t_src[s] if x)}
                       for s in common if e_split[s] - {""} or t_src[s] - {""}},
            "eval_labellers": sorted(e_lab), "training_labellers": sorted(t_lab),
            "shared_labellers": sorted(e_lab & t_lab)}


def _training_rows(ds: Datasets, files: list[Any]) -> list[dict[str, Any]]:
    """The rows a training set was built from, as each file's manifest names them. A row no dataset holds any more is
    left out; the person's agent sessions are no dataset, so the manifest says which session each piece is from."""
    names = set(ds.names())
    held: dict[str, dict[str, dict[str, Any]]] = {}

    def row(name: str, rid: str) -> dict[str, Any] | None:
        if name not in held:  # an id may hold a slash without naming a dataset before it
            held[name] = {r["id"]: r for r in ds.rows(name)} if name in names else {}
        return held[name].get(rid)

    out = []
    for f in files:
        try:
            manifest = json.loads((Path(f).parent / "manifest.json").read_text())
        except (OSError, ValueError):
            continue
        built = manifest.get("dataset")
        for i in manifest.get("rows") or [] if built else []:
            if not isinstance(i, str):
                continue
            name, _, rid = i.partition("/")
            found = row(built, i) or (row(name, rid) if rid else None)
            if found is None and name == ds.TRACES and rid and name not in names:
                found = {"provenance": ds.SESSIONS, "meta": {"session": (manifest.get("sessions") or {}).get(i)}}
            if found is not None:
                out.append(found)
    return out


def provenance_for_eval(state: Path, rec: dict[str, Any], seen: dict[str, Any] | None) -> dict[str, Any] | None:
    """``shared`` for an eval's rows and the rows the model's training sets were built from (``seen``:
    ``trained_on``'s files, each with its manifest)."""
    if not seen or not seen.get("files"):
        return None
    ds = Datasets(state)
    want = {r["id"] for r in rec.get("rows") or []}
    return shared(_training_rows(ds, seen["files"]), [r for r in _pool(ds, rec) if r["id"] in want])


def at_freeze(state: Path, dataset: str) -> dict[str, Any] | None:
    """``shared`` for a test's held-out rows and every training row in the project, when it is frozen: whatever
    trains on this project's data (a script or a built-in run) and a base model scored on it get the fact."""
    ds = Datasets(state)
    train = [r for n in ds.names() for r in ds.rows(n)]
    return shared(train, ds.heldout_rows(dataset))


def _listed(sources: dict[str, int]) -> str:
    """Sources with their rows, the largest first."""
    top = sorted(sources.items(), key=lambda kv: (-kv[1], kv[0]))
    return ", ".join(f"{s} ({n:,})" for s, n in top[:4]) + (f" and {len(top) - 4} more" if len(top) > 4 else "")


def provenance_said(pv: dict[str, Any] | None, train: str = "the training rows") -> str:
    """``provenance_for_eval`` in plain sentences (empty without one). Different import paths are never called
    unrelated: what is said of sessions comes from the rows that record one, with how many do."""
    if not pv:
        return ""
    out, apart = [], False
    if pv["shared_sources"]:
        n = sum(pv["shared_sources"].values())
        splits = pv.get("splits") or {}
        out.append(f" {n} of the {pv['eval_rows']} eval rows come from a source {train} also come from ("
                   + "; ".join(s + (f": same dataset, eval split {'/'.join(splits[s]['eval']) or '?'}, training "
                                    f"split {'/'.join(splits[s]['training']) or '?'}" if s in splits else "")
                               for s in pv["shared_sources"]) + ").")
    elif pv["eval_sources"] and pv["training_sources"]:
        out.append(f" The eval rows were imported from {_listed(pv['eval_sources'])}; {train} from "
                   f"{_listed(pv['training_sources'])}.")
        apart = True
    ses, rows, read = pv["sessions"], pv["eval_rows"], pv["training_rows_read"]
    recorded = (f"{ses['eval_rows']:,} of {rows:,} eval rows and {ses['training_rows']:,} of {read:,} training rows "
                "record the session they were cut from")
    if ses["shared"]:
        out.append(f" {ses['shared_eval_rows']:,} eval rows and {ses['shared_training_rows']:,} training rows were cut "
                   f"from the same {ses['shared']:,} of the person's sessions ({recorded}).")
    elif rows and read and ses["eval_rows"] == rows and ses["training_rows"] == read:
        out.append(f" No session is on both sides: {recorded}.")
    elif apart or ses["eval_rows"] or ses["training_rows"]:
        out.append(" Whether both were cut from the same sessions or documents is not known"
                   + (f": {recorded}" if ses["eval_rows"] or ses["training_rows"] else "") + ".")
    if pv["shared_labellers"]:
        out.append(f" The eval rows' references and {train}' were both written by "
                   + ", ".join(pv["shared_labellers"]) + ".")
    return "".join(out)
