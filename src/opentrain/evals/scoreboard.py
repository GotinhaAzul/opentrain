"""Recorded scores side by side: per test, every model's newest score with the groups its dataset names.

A whole-set mean can be led by a model that gets nothing right in the group that matters (always answering the
commonest answer), so nothing here is ranked and no leader is named: which scores matter is the agent's and the
person's to judge, and the gate alone puts a version live. The deliverable holds the whole table; the work report at a
run's end counts what is in it and says where it is.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any


def scoreboard(records: list[dict[str, Any]], name: Callable[[dict[str, Any]], str | None]) -> list[dict[str, Any]]:
    """One row per test and model, from eval records given newest first: a model's older evals on the same test
    (dataset, slice, frozen test, held-out rows) are left out. ``name``: what to call a record's model (None: the
    record is not listed)."""
    from opentrain.evals.candidates import shown_name
    from opentrain.kernel import metric

    out: dict[tuple[Any, ...], dict[str, Any]] = {}
    for r in records:
        s, who = r.get("summary") or {}, name(r)
        test = (r.get("dataset"), r.get("slice") or r.get("split"), r.get("test"), r.get("heldout_sha"))
        if who is None or (*test, who) in out:
            continue
        out[(*test, who)] = {
            "model": who, "eval": r["id"], "dataset": test[0], "split": test[1], "test": test[2], "rows_sha": test[3],
            "recorded_as": shown_name(r.get("target")), "value": metric.value(r),
            "metric": s.get("metric") or "mean score",
            "higher_is_better": metric.higher_better(r), "graded": s.get("graded"), "time": r.get("time"),
            **({"groups": s["groups"]} if s.get("groups") else {}),
            **({"not_comparable": s["mismatch"]} if s.get("mismatch") else {})}
    return list(out.values())


def table_at(state: Path) -> str:
    """Where every score with its groups can be read: the deliverable, once there is one, and the evals themselves."""
    from opentrain.app.delivery import where

    out = where(state)
    return (f"{out / 'README.md'} and " if out and (out / "delivery.json").is_file() else "") + "`eval results`"


def groups_said(groups: dict[str, dict[str, dict[str, Any]]] | None, ends: bool = False) -> str:
    """An eval's ``breakdown`` in a few words: the rows passed per group, with the mean where it is not the pass rate.
    ``ends``: of a field with more than two values only the lowest and the highest mean, and how many there are."""
    out = []
    for field, values in (groups or {}).items():
        each = {v: f"{v} {g['passed']}/{g['graded']}"
                + (f" (mean {g['mean_score']:.3f})" if g.get("mean_score") != g.get("pass_rate") else "")
                for v, g in values.items()}
        by = sorted((v for v in values if values[v].get("mean_score") is not None),
                    key=lambda v: values[v]["mean_score"])
        out.append(f"{field}: " + (f"lowest {each[by[0]]}, highest {each[by[-1]]}, of {len(values)} values"
                                   if ends and len(by) > 2 else ", ".join(each.values())))
    return "; ".join(out)


def said(row: dict[str, Any]) -> str:
    """One row's score in words, its groups with it."""
    way = {True: "higher is better", False: "lower is better"}.get(row["higher_is_better"],
                                                                  "which way is better is not recorded")
    value = f"{row['value']:.4g}" if isinstance(row["value"], (int, float)) else "-"
    groups = groups_said(row.get("groups"))
    return (f"{row['metric']} {value} ({way})" + (f" over {row['graded']} rows" if row.get("graded") else "")
            + (f"; {groups}" if groups else "")
            + (f" (recorded as {row['recorded_as']})" if row["recorded_as"] not in (None, row["model"]) else "")
            + (f" (not comparable: {row['not_comparable']})" if row.get("not_comparable") else "")
            + f", eval {row['eval']}")


def lines(rows: list[dict[str, Any]]) -> list[str]:
    """``scoreboard`` as text: a line per test, then one per model scored on it, both newest first."""
    tests: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        tests.setdefault((row["dataset"], row["split"], row["test"], row["rows_sha"]), []).append(row)
    out = []
    for (dataset, split, test, _), on in tests.items():
        out.append(f"- {dataset} ({split}{', ' + test if test else ''}):")
        out += [f"  - {row['model']}: {said(row)}" for row in on]
    return out
