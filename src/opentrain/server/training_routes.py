"""The project's training runs and evaluations, read from the records (``kernel.training_runs``)."""

from __future__ import annotations

import asyncio
from typing import Any

from aiohttp import web

from opentrain.server.app import ok, project_of

routes = web.RouteTableDef()


@routes.get("/api/training")
async def training(request: web.Request):
    """Every training run of the project, or of one chat (``session``), and the jobs that are in none."""
    from opentrain.kernel.training_runs import runs

    return ok(await asyncio.to_thread(runs, project_of(request), request.query.get("session") or None))


@routes.get("/api/evaluations")
async def evaluations(request: web.Request):
    return ok(await asyncio.to_thread(_evaluations, project_of(request), request.query.get("session") or None))


def _evaluations(p: Any, sid: str | None = None) -> list[dict[str, Any]]:
    """Every recorded eval, grouped by the test it ran: the same dataset, slice, grader, settings and rows, so only
    scores that can be compared share a table. Newest test first; each model's newest score on it. For one chat (``sid``):
    its own scores only (``training_runs.chats_own``)."""
    from opentrain.evals.candidates import shown_name
    from opentrain.evals.datasets import _cancelled, _records
    from opentrain.kernel import metric
    from opentrain.kernel.autonomy import _alike
    from opentrain.kernel.training_runs import chats_own, runs, untrained_base

    found, recs = runs(p, sid)["runs"], _records(p.state)
    recs = list(filter(chats_own(p, sid), recs)) if sid else recs
    of_eval = {s["eval"]: (r["id"], s) for r in found for s in r["scores"] if s["eval"]}
    bases = {r["base_model"] for r in found} | {None}
    tests: list[dict[str, Any]] = []
    for rec in recs:
        if _cancelled(rec):
            continue
        base = any(untrained_base(rec, b) for b in bases)
        t = next((t for t in tests if t["slice"] == rec.get("slice") and _alike(t["rec"], rec)), None)
        if t is None:
            s = rec.get("summary") or {}
            t = {"rec": rec, "id": rec["id"], "dataset": rec.get("dataset"), "split": rec.get("split"),
                 "slice": rec.get("slice"), "metric": s.get("metric") or "average score",
                 "higher_is_better": metric.higher_better(rec), "graded": s.get("graded"), "at": rec.get("time"), "models": [], "mine": False}
            tests.append(t)
        t["mine"] = t["mine"] or bool(rec.get("session_id"))
        name = str(rec.get("version") or rec.get("target") or "")
        if any(m["name"] == name for m in t["models"]):
            continue
        run, said = of_eval.get(rec["id"], (None, {}))
        t["models"].append({"name": name, "shown": shown_name(name) or name.rstrip("/").split("/")[-1], "eval": rec["id"],
                            "value": metric.value(rec), "at": rec.get("time"), "graded": (rec.get("summary") or {}).get("graded"),
                            "untrained": base, "run": run, "verdict": said.get("verdict"),
                            # what the verdict compares with: another run on the same test may have another base
                            "base": said.get("base"), "base_eval": said.get("base_eval")})
    return [{k: v for k, v in t.items() if k not in ("rec", "mine")} for t in tests if t["mine"] or not sid]
