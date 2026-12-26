"""The graphs a person sees for a job, as the agent designed them.

The agent writes each graph (``view``): what it asks, what kind of marks, which printed fields go on x and y, what
splits the colours, what lies over what. Nothing here chooses any of that. This module checks that a graph can be
drawn (``check``), draws it onto the job's rows (``resolve``: the same points go to Live and to the picture the agent
gets), and says what the numbers show as facts (a field never printed, a line broken where its x went back). It never
joins points that do not follow each other: a line breaks where the job, the start or the direction of x changes.
"""

from __future__ import annotations

import bisect
import json
import logging
import math
import re
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any

from opentrain.kernel import rows as rowlog
from opentrain.kernel.tool import ToolError, mismatch

KINDS = ("line", "area", "points", "bars", "spread", "histogram", "table")
AGGS = ("mean", "median", "sum", "min", "max", "count", "last")
VIEWS_MAX, LAYERS_MAX, SERIES_MAX, PANELS_MAX = 12, 8, 24, 12
PIECES_MAX = 300  # stretches of broken line drawn on one panel
POINTS_MAX = 3000  # drawn per graph; every row stays in the job's rows
COLOURS_MAX = 7  # series told apart by a colour of their own; later ones are grey unless the agent gives one
TABLE_MAX = 200
CATS_MAX = 60

_STR = {"type": "string"}
_NAMES = {"type": ["string", "array"], "items": _STR}
_RANGE = {"type": "array", "items": {"type": "number"}}
_LAYER: dict[str, Any] = {
    "kind": {"type": "string", "enum": [*KINDS, "none"]},
    "x": {**_STR, "description": "a printed field, number or text; or t (seconds in), n (order), start, job"},
    "y": {**_NAMES, "description": "one field or several"},
    "color_by": {**_STR, "description": "one colour per value of this field"},
    "where": {"type": "object", "description": "only rows where field = value (or one of a list)"},
    "agg": {"type": "string", "enum": list(AGGS), "description": "one value per x and colour"},
    "smooth": {"type": "boolean", "description": "the trend, with the readings faint behind it"},
    "jobs": {"type": "array", "items": _STR,
             "description": "ids of other jobs whose rows join this one's (an earlier or failed run)"},
}
SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {"type": "object", "required": ["kind"], "additionalProperties": False, "properties": {
        "title": {**_STR, "description": "the question it answers"},
        **_LAYER,
        "layers": {"type": "array", "description": "drawn over each other on the same axes; each takes from the "
                   "graph what it leaves out. axis right: its own scale",
                   "items": {"type": "object", "additionalProperties": False, "properties": {
                       **_LAYER, "label": _STR, "axis": {"type": "string", "enum": ["left", "right"]}}}},
        "split_by": {**_STR, "description": "one small graph per value, same scales"},
        "stack": {"type": "boolean"},
        "sort": {"type": "string", "enum": ["printed", "name", "value"], "description": "order of text on x"},
        "marks": {"type": "array", "description": "reference lines: {x or y, label}",
                  "items": {"type": "object", "additionalProperties": False, "properties": {
                      "x": {"type": ["number", "string"]}, "y": {"type": "number"}, "label": _STR}}},
        "x_label": _STR, "y_label": _STR, "y2_label": _STR,
        "x_range": _RANGE, "y_range": _RANGE, "x_log": {"type": "boolean"}, "y_log": {"type": "boolean"},
        "colors": {"type": "object", "description": "{value: \"#rrggbb\"}"},
        "columns": {"type": "array", "items": _STR, "description": "for a table"},
        "open": {**_STR, "description": "the field holding the path of the file a row is about, "
                 "saved under $OT_OUT: clicking the row's mark plays or shows it in Live"},
        "wide": {"type": "boolean", "description": "the full width; else graphs sit side by side when there is room"},
        "note": {**_STR, "description": "a line under it; for kind none, why there is no graph"},
    }}}
"""One graph per item. Shown to the model with ``run command`` and ``jobs charts``."""


# ------------------------------------------------------------------------------------------------ the design

def names(v: Any) -> list[str]:
    return [str(x) for x in v] if isinstance(v, list) else [str(v)] if v not in (None, "") else []


def layers_of(view: dict[str, Any]) -> list[dict[str, Any]]:
    """The graph's layers, each filled in with what it takes from the graph itself."""
    base = {k: view[k] for k in _LAYER if view.get(k) is not None}
    return [{**base, **{k: v for k, v in (layer or {}).items() if v is not None}} for layer in view.get("layers") or [{}]]


def check(views: Any, known: Any = None) -> list[dict[str, Any]]:
    """The agent's graphs, or a ToolError naming what cannot be drawn and why. A field is never refused for not
    having been printed yet: the agent is told once rows come in. ``known(job id)``: whether that job exists."""
    if isinstance(views, dict):
        views = [views]
    if not isinstance(views, list) or not views:
        raise ToolError("view: at least one graph, or [{\"kind\": \"none\", \"note\": why}] when this job has "
                        "nothing to draw")
    if len(views) > VIEWS_MAX:
        raise ToolError(f"view: at most {VIEWS_MAX} graphs on one job")
    return [_check(v, f"view[{i}]", known) for i, v in enumerate(views)]


def drawable(views: Any, known: Any = None) -> tuple[list[dict[str, Any]], list[str]]:
    """The graphs of a job about to start that can be drawn, and what is wrong with the others: how a job is drawn
    never keeps it from starting."""
    if views is None:
        return [], ["no `view` was given, so none is drawn"]
    views = [views] if isinstance(views, dict) else views
    if not isinstance(views, list):
        what = "a string" if isinstance(views, str) else f"of type {type(views).__name__}"
        return [], [f"`view` is {what}, so none is drawn: give a list of graphs, each an object with a `kind`"]
    if not views:
        return [], ["`view` holds no graph"]
    out, notes = [], []
    for i, v in enumerate(views[:VIEWS_MAX]):
        at = f"view[{i}]"
        if isinstance(v, dict) and v.get("kind") == "none" and not str(v.get("note") or "").strip():
            out.append({"kind": "none"})
            notes.append(f"{at}: kind none has no `note` saying why there is no graph")
            continue
        try:
            if wrong := mismatch(v, SCHEMA["items"], at):
                raise ToolError(wrong)
            out.append(_check(v, at, known))
        except ToolError as exc:
            notes.append(f"not drawn: {exc}")
    if len(views) > VIEWS_MAX:
        notes.append(f"only the first {VIEWS_MAX} graphs are drawn")
    return out, notes


def notes_text(notes: list[str], whose: str = "Its") -> str:
    """What the agent reads about them when the job has started."""
    return f" {whose} graphs: " + "; ".join(n.rstrip(".") for n in notes) + ". `jobs charts` with `view` draws them at any " \
        "time, also from the rows already printed." if notes else ""


def _check(view: dict[str, Any], at: str, known: Any) -> dict[str, Any]:
    view = {k: v for k, v in view.items() if v is not None}
    if view.get("kind") == "none":
        if not str(view.get("note") or "").strip():
            raise ToolError(f"{at}: kind none needs `note`, why this job has no graph")
        return view
    if len(view.get("layers") or []) > LAYERS_MAX:
        raise ToolError(f"{at}: at most {LAYERS_MAX} layers")
    layers = layers_of(view)
    kinds = {la["kind"] for la in layers}
    for alone in ("table", "histogram"):
        if alone in kinds and len(kinds) > 1:
            raise ToolError(f"{at}: a {alone} is a graph of its own, not a layer over another kind")
    for la in layers:
        kind = la["kind"]
        if kind == "none":
            raise ToolError(f"{at}: a layer cannot be kind none")
        if kind in ("line", "area", "points") and not (la.get("x") and names(la.get("y"))):
            raise ToolError(f"{at}: {kind} needs x and y, each the name of a field the script prints")
        if kind in ("spread", "histogram") and not names(la.get("y")):
            raise ToolError(f"{at}: {kind} needs y, the field whose values it spreads out")
        for other in la.get("jobs") or []:
            if known is not None and not known(other):
                raise ToolError(f"{at}: no job {other}")
    for k in ("x_range", "y_range"):
        r = view.get(k)
        if r is not None and not (len(r) == 2 and r[0] < r[1]):
            raise ToolError(f"{at}: {k} is [low, high]")
        if r is not None and view.get(k.replace("range", "log")) and r[0] <= 0:
            raise ToolError(f"{at}: {k} starts at {r[0]:g}, which has no place on a log scale")
    if view.get("stack") and (view.get("y_log") or not kinds & {"bars"}):
        raise ToolError(f"{at}: stack puts bars on top of each other, on a scale that is not log")
    for name, colour in (view.get("colors") or {}).items():
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", str(colour)):
            raise ToolError(f"{at}: colors.{name} is \"#rrggbb\"")
    return view


def fields_in(view: dict[str, Any]) -> list[str]:
    """Every field a graph reads."""
    if view.get("kind") == "none":
        return []
    got = [*names(view.get("split_by")), *names(view.get("open")), *names(view.get("columns"))]
    for la in layers_of(view):
        got += [*names(la.get("x")), *names(la.get("y")), *names(la.get("color_by")), *(la.get("where") or {})]
    return list(dict.fromkeys(got))


# ------------------------------------------------------------------------------------------------ the rows

def _joined(project: Any, job: dict[str, Any], others: list[str]) -> dict[str, tuple[str, dict[str, Any]]]:
    """The jobs a graph draws, oldest first and the job itself last, each with its own name: reruns often keep their
    title."""
    jobs = [j for o in dict.fromkeys(others) if o != job["id"] and (j := project.store.get("job", o))]
    jobs.sort(key=lambda j: (j.get("time") or {}).get("created") or 0)
    out: dict[str, tuple[str, dict[str, Any]]] = {}
    titles: dict[str, int] = {}
    for j in [*jobs, job]:
        title = str(j.get("title") or j["id"])
        titles[title] = titles.get(title, 0) + 1
        out[j["id"]] = (title if titles[title] == 1 else f"{title} ({titles[title]})", j)
    return out


def _flat(r: dict[str, Any], n: int, name: str, jid: str) -> dict[str, Any]:
    """A job's ``n``th row as flat fields. The fields OpenTrain adds never replace one the script printed."""
    start = r.get("start", 1)
    return {"t": r.get("t"), "at": r.get("at"), "n": n, "start": start, "job": name, **r["f"], "_from": (jid, start)}


_LEAD = re.compile(r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(%|[A-Za-z/]{1,8})?$")
_NO_NUMBER = {"", "nan", "inf", "+inf", "-inf", "infinity", "-infinity", "none", "null"}
"""How a script prints a number it did not have."""


def number(v: Any) -> float | None:
    """A y value as a number: the number itself, or one printed with its unit (``14.4s``, ``45%``)."""
    if isinstance(v, bool) or v is None:
        return None
    if not isinstance(v, (int, float)):
        m = _LEAD.match(str(v))
        if not m:
            return None
        v = float(m.group(1))
    return float(v) if abs(v) < 1e300 else None  # past it a sum or a margin is no number any more


def say(v: Any) -> str:
    return f"{v:.15g}" if isinstance(v, float) else rowlog.say_bool(v) if isinstance(v, bool) else str(v)


def _keep(row: dict[str, Any], where: dict[str, Any] | None) -> bool:
    for k, want in (where or {}).items():
        have = row.get(k)
        if not any(have == w or (have is not None and say(have) == say(w))
                   for w in (want if isinstance(want, list) else [want])):
            return False
    return True


# ------------------------------------------------------------------------------------------------ drawing them

def smoothed(ys: list[float]) -> list[float]:
    """An exponential moving average over about a 25th of the readings, corrected for its start."""
    a = 2 / (max(5, round(len(ys) / 25)) + 1)
    m = w = 0.0
    out = []
    for y in ys:
        m, w = (1 - a) * m + a * y, (1 - a) * w + a
        out.append(m / w)
    return out


_AGG: dict[str, Any] = {
    "mean": lambda ys: sum(ys) / len(ys), "median": lambda ys: _q(sorted(ys), 0.5), "sum": sum, "min": min, "max": max,
    "count": lambda ys: float(len(ys)), "last": lambda ys: ys[-1]}


def _q(s: list[float], q: float) -> float:
    i = (len(s) - 1) * q
    lo = int(i)
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (i - lo)


def _thin(pts: list[list[Any]], most: int) -> list[list[Any]]:
    """At most ``most`` points of one stretch: its ends, and the lowest and highest of each even slice between, so a
    spike is never thinned away."""
    if len(pts) <= most or most < 4:
        return pts if len(pts) <= most else [pts[0], pts[-1]]
    slices, inner = (most - 2) // 2, pts[1:-1]
    out = [pts[0]]
    for i in range(slices):
        part = inner[i * len(inner) // slices:(i + 1) * len(inner) // slices]
        if part:
            ends = {id(p): p for p in (min(part, key=lambda p: p[1]), max(part, key=lambda p: p[1]))}
            out += sorted(ends.values(), key=lambda p: p[0])
    return [*out, pts[-1]]


def ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    """Round values from at or below ``lo`` to at or above ``hi``."""
    raw = (hi - lo or abs(hi) or 1) / max(1, n)
    mag = 10 ** math.floor(math.log10(raw))
    f = raw / mag
    step = (1 if f < 1.5 else 2 if f < 3 else 5 if f < 7 else 10) * mag
    first, last = math.floor(lo / step + 1e-9), math.ceil(hi / step - 1e-9)
    places = max(0, 2 - math.floor(math.log10(step)))
    return [round(i * step, places) for i in range(first, max(last, first + 1) + 1)]


FINE_MAX = 2 * POINTS_MAX
"""Runs of readings one stretch of line is kept as: twice what a graph draws, so what is thinned again stays even."""


class _Stretch:
    """The readings of one unbroken stretch, in order: each of them up to ``FINE_MAX``, past it the lowest, the highest
    and the mean of each even run of them, so a stretch that grows costs the same to draw and never loses a spike."""

    __slots__ = ("first", "n", "runs", "size")

    def __init__(self) -> None:
        self.runs: list[list[Any]] = []  # [its lowest point, its highest, the sum, how many, its latest point]
        self.n, self.size, self.first = 0, 1, None

    def add(self, p: list[Any]) -> None:
        if self.first is None:
            self.first = p
        if self.n % self.size == 0:
            if len(self.runs) == FINE_MAX:
                self.runs = [[min(a[0], b[0], key=_y), max(a[1], b[1], key=_y), a[2] + b[2], a[3] + b[3], b[4]]
                             for a, b in zip(self.runs[::2], self.runs[1::2])]
                self.size *= 2
            self.runs.append([p, p, p[1], 1, p])
        else:
            run = self.runs[-1]
            run[0], run[1] = min(run[0], p, key=_y), max(run[1], p, key=_y)
            run[2], run[3], run[4] = run[2] + p[1], run[3] + 1, p
        self.n += 1

    def points(self) -> list[list[Any]]:
        if self.size == 1:
            return [run[4] for run in self.runs]
        out = {id(self.first): self.first}
        for lo, hi, *_ in self.runs:
            out.update((id(p), p) for p in sorted((lo, hi), key=_x))
        last = self.runs[-1][4]
        out.pop(id(last), None)
        return [*out.values(), last]

    def trend(self) -> list[list[Any]]:
        ys = smoothed([run[2] / run[3] for run in self.runs])
        return [[run[4][0], y, *run[4][2:]] for run, y in zip(self.runs, ys)]


def _x(p: list[Any]) -> float:
    return p[0]


def _y(p: list[Any]) -> float:
    return p[1]


class _Stood:
    """What stands on each place, as its rows come in: a job's all before the next job's, its starts in order.
    ``newest``: of a job the provider ran again, a place holds only the rows of the latest start that has any there.
    What a start repeats counts once, and what it went on from stays."""

    def __init__(self, newest: bool):
        self.newest = newest
        self.at: dict[Any, list[Any]] = {}
        self.n = self.left = 0  # held, and left out for a later start's
        self.source: Any = None
        self.others: dict[Any, int] = {}  # how many on each place are of the jobs before this one
        self.again: set[Any] | None = None  # the places this start has come to, once it is not its job's first

    def add(self, x: Any, v: Any, source: tuple[str, int]) -> None:
        if self.newest and source != self.source:
            if self.source and self.source[0] == source[0]:
                self.again = set()
            else:
                self.others, self.again = {k: len(had) for k, had in self.at.items()}, None
            self.source = source
        had = self.at.setdefault(x, [])
        if self.again is not None and x not in self.again:
            self.again.add(x)
            old = len(had) - self.others.get(x, 0)
            del had[len(had) - old:]
            self.n, self.left = self.n - old, self.left + old
        had.append(v)
        self.n += 1

    def held(self) -> int:
        """About how many bytes it takes."""
        return 10 * self.n + 230 * len(self.at)


class _Series:
    """The values of one number of one colour, kept as its rows come in. ``at``: them by their place on x, for a mark
    that stands for several rows; ``stretches`` or, on a text x, ``pairs``: one by one, for a line or points."""

    def __init__(self, la: dict[str, Any], y: str | None, text: bool, newest: bool):
        self.la, self.y, self.text = la, y, text
        self.line = la["kind"] in ("line", "area", "points")
        self.stood = _Stood(newest)
        self.at: dict[Any, list[float]] = self.stood.at
        self.rows = _Stood(newest)  # of a spread: the row of each value
        self.refs: dict[Any, list[Any]] = self.rows.at
        self.made: dict[Any, Any] = {}  # what ``at`` came to, until a row lands there again
        self.stretches: list[_Stretch] = []
        self.pairs: list[tuple[str, float, Any, Any]] = []
        self.values: list[float] = []
        self.binned: tuple[list[float], list[int], int] | None = None
        self.last: tuple[Any, float] | None = None
        self.n = self.back = 0

    def add(self, r: dict[str, Any], ref: tuple[int, int]) -> None:
        v = 1.0 if self.y is None else number(r.get(self.y))
        if v is None:
            return
        if self.la["kind"] == "histogram":
            self.values.append(v)
            return
        x = _place(r, self.la.get("x"))
        x = None if x is None else say(x) if self.text else number(x)
        if x is None:
            return
        if not self.line or self.la.get("agg"):
            self.stood.add(x, v, r["_from"])
            if self.la["kind"] == "spread":
                self.rows.add(x, ref, r["_from"])
            elif not self.line:
                self.refs[x] = [ref]
            self.made.pop(x, None)
        elif self.text:
            self.pairs.append((x, v, ref, r["_from"]))
        else:
            self._point(self.stretches, x, v, ref, r["_from"])
        self.n += 1

    def held(self) -> int:
        """About how many bytes it takes, as measured on CPython 3.13."""
        return (8 * len(self.values) + self.stood.held() + 100 * self.rows.n + 230 * len(self.pairs)
                + sum(600 * len(stretch.runs) for stretch in self.stretches))

    def _point(self, stretches: list[_Stretch], x: float, v: float, ref: Any, source: Any) -> None:
        if self.la["kind"] == "points":
            if not stretches:
                stretches.append(_Stretch())
        elif self.last is None or self.last[0] != source or x < self.last[1]:
            self.back += self.last is not None and self.last[0] == source
            stretches.append(_Stretch())
        stretches[-1].add([x, v, ref])
        self.last = (source, x)

    def _came_to(self, x: Any, make: Any) -> Any:
        if x not in self.made:
            self.made[x] = make(self.at[x])
        return self.made[x]

    def drawn(self, s: dict[str, Any], places: dict[str, float] | None, facts: list[str]) -> dict[str, Any] | None:
        """The series ``s`` with its marks, or None without any."""
        kind, agg = self.la["kind"], self.la.get("agg")
        if kind == "histogram":
            return {**s, "n": len(self.values), "values": self} if self.values else None
        xs = [(places[x], x) for x in self.at if x in places] if places is not None else [(x, x) for x in self.at]
        xs.sort(key=lambda q: q[0])
        if self.line:
            return self._lines(s, places, xs, facts)
        if not xs:
            return None
        n = sum(len(self.at[x]) for _, x in xs)
        if kind == "spread":
            return {**s, "n": n, "boxes": [self._box(at, x) for at, x in xs]}
        most = max(len(self.at[x]) for _, x in xs)
        if not agg and self.y is not None and most > 1:
            facts.append(f"\"{s['name']}\": a bar is the mean of up to {most} rows (no agg was given)")
        make = _AGG[agg or ("count" if self.y is None else "mean")]
        return {**s, "n": n, "bars": [[at, self._came_to(x, make), len(self.at[x]),
                                       *(self.refs[x] if len(self.at[x]) == 1 else [])] for at, x in xs]}

    def _box(self, at: float, x: Any) -> dict[str, Any]:
        vs = self._came_to(x, sorted)
        return {"x": at, "n": len(vs), "lo": vs[0], "q1": _q(vs, 0.25), "mid": _q(vs, 0.5), "q3": _q(vs, 0.75),
                "hi": vs[-1], "pts": (self.at[x], self.refs[x])}

    def _lines(self, s: dict[str, Any], places: dict[str, float] | None, xs: list[tuple[float, Any]],
               facts: list[str]) -> dict[str, Any] | None:
        n, segs = self.n, self.stretches
        if self.la.get("agg"):
            made = _Stretch()
            for at, x in xs:
                made.add([at, self._came_to(x, _AGG[self.la["agg"]])])
            segs, n = [made] if xs else [], sum(len(self.at[x]) for _, x in xs)
        elif self.text:  # where each text stands can change with every new one
            self.last, self.back, segs, n = None, 0, [], 0
            for x, v, ref, source in self.pairs:
                if places is not None and x in places:
                    self._point(segs, places[x], v, ref, source)
                    n += 1
        if not n:
            return None
        if self.back:
            facts.append(f"`{self.la['x']}` went back {self.back} time{'s' if self.back > 1 else ''} along the line "
                         f"\"{s['name']}\": it is broken there")
        return {**s, "n": n, "last": segs[-1].runs[-1][4][1], "segs": segs,
                "smooth": bool(self.la.get("smooth")) and self.la["kind"] != "points"}

    def bins(self, edges: list[float]) -> list[list[float]]:
        had, counts, upto = self.binned or ([], [], 0)
        if had != edges:
            counts, upto = [0] * (len(edges) - 1), 0
        for v in self.values[upto:]:
            counts[min(len(counts) - 1, max(0, bisect.bisect_right(edges, v) - 1))] += 1
        self.binned = (edges, counts, len(self.values))
        return [[edges[i], edges[i + 1], c] for i, c in enumerate(counts)]


def _place(row: dict[str, Any], field: str | None) -> Any:
    """Where a row stands on x, None for nowhere: a number the script did not have is no place. Without an x, every
    row stands on the one there is."""
    v = row.get(field) if field else ""
    return None if field and isinstance(v, str) and v.strip().lower() in _NO_NUMBER else v


def _finish(view: dict[str, Any], series: list[dict[str, Any]], bins: list[float] | None,
            facts: list[str]) -> list[dict[str, Any]]:
    """One panel's series named apart, binned and thinned to what is drawn."""
    meant: dict[str, set[str]] = {}
    for s in series:
        meant.setdefault(s["name"], set()).add(s["y"])
    for s in series:
        y = s.pop("y")
        if len(meant[s["name"]]) > 1:  # two layers split by the same field: say which number each one is
            s["name"] += f" · {y}"
    if len(series) > SERIES_MAX:
        facts.append(f"{SERIES_MAX} of its {len(series)} series are drawn")
        series = series[:SERIES_MAX]
    for s in series:
        if "values" in s:
            s["bins"] = s.pop("values").bins(bins)
    boxes = [b for s in series for b in s.get("boxes") or []]
    for b in boxes:  # its box and whiskers are of every row; the dots over them of an even part
        every = max(1, math.ceil(b["n"] / max(1, min(150, POINTS_MAX // len(boxes)))))
        b["pts"] = [[v, ref] for v, ref in zip(*(q[::every] for q in b["pts"]))]
    lines = [s for s in series if "segs" in s]
    pieces = sum(len(s["segs"]) for s in lines)
    if pieces > PIECES_MAX:
        facts.append(f"the lines are broken into {pieces} pieces; {PIECES_MAX} are drawn")
        every = pieces / PIECES_MAX
        for s in lines:
            s["segs"] = [s["segs"][i] for i in sorted({int(i * every)
                                                       for i in range(math.ceil(len(s["segs"]) / every))})]
    room = max(4, POINTS_MAX // max(1, sum(len(s["segs"]) for s in lines)))
    for s in lines:
        segs = s["segs"]
        s["segs"] = [_thin(seg.points(), room) for seg in segs]
        if s.pop("smooth"):
            s["raw"], s["segs"] = s["segs"], [_thin(seg.trend(), room) for seg in segs]
        if s["kind"] == "points" and (left := sum(map(len, s["segs"]))) < (had := sum(seg.n for seg in segs)):
            facts.append(f"\"{s['name']}\": {left} of {had} points are drawn, the highest and lowest kept")
    return series


class _Places:
    """The values of x one layer has printed: what a text x is made of, and whether it is one."""

    def __init__(self, la: dict[str, Any], sort: bool, newest: bool):
        self.la, self.sort = la, sort
        self.seen: dict[str, Any] = {}
        self.n = self.texts = 0
        self.text: str | None = None  # the first one
        self.tall = _Stood(newest)  # by place and colour

    def add(self, r: dict[str, Any], keep: bool) -> None:
        la = self.la
        if (v := _place(r, la.get("x"))) is None:
            return
        self.n += 1
        if isinstance(v, str):
            self.texts += 1
            self.text = v if self.text is None else self.text
        if keep:
            self.seen.setdefault(say(v), v)
        if self.sort and (at := number(r.get(y[0])) if (y := names(la.get("y"))) else 1.0) is not None:
            self.tall.add((say(v), say(r.get(la.get("color_by")))), at, r["_from"])


def _text_x(view: dict[str, Any], layers: list[_Places], facts: list[str]) -> list[str] | None:
    """The places of a text x, in order; None when x is a scale of numbers. Bars and spreads stand on places
    whatever their x is; lines and points only when one of its values is text (a number the script did not have,
    ``nan``, is no text: that row has no place)."""
    first = layers[0].la
    placed = any(p.la["kind"] in ("bars", "spread") for p in layers)
    n, texts = sum(p.n for p in layers), sum(p.texts for p in layers)
    if not n or not (texts or placed):
        return None
    if texts and not placed and texts < n:
        said = next(p.text for p in layers if p.text is not None)
        facts.append(f"`{first.get('x')}` is text on {texts} of {n} rows (\"{said[:40]}\"), so its "
                     "values stand side by side and not on a scale")
    seen: dict[str, Any] = {}
    for p in layers:
        for k, v in p.seen.items():
            seen.setdefault(k, v)
    cats = list(seen) if texts else sorted(seen, key=lambda k: seen[k])
    if view.get("sort") == "name":
        cats.sort()
    elif view.get("sort") == "value":
        how = _AGG[first.get("agg") or ("count" if not names(first.get("y")) else
                                        "median" if first["kind"] == "spread" else "mean")]
        tall: dict[str, list[list[float]]] = {}
        for (c, _), vs in layers[0].tall.at.items():
            tall.setdefault(c, []).append(vs)

        def height(c: str) -> float:
            by = tall.get(c) or []
            if view.get("stack"):
                return sum(map(how, by))
            return how([v for vs in by for v in vs]) if by else -math.inf

        cats.sort(key=lambda c: -height(c))
    if len(cats) > CATS_MAX:
        newest = not texts and view.get("sort") is None  # a count that goes on: its newest end is what is watched
        facts.append(f"x has {len(cats)} different values; the {'last' if newest else 'first'} {CATS_MAX} are drawn")
        cats = cats[-CATS_MAX:] if newest else cats[:CATS_MAX]
    return cats


class _Field:
    """What one field held on the rows so far."""

    def __init__(self) -> None:
        self.n = self.nums = 0
        self.lo, self.hi = math.inf, -math.inf
        self.bad: str | None = None  # the first value that is no number
        self.units: set[str] = set()
        self.bare = False  # some were numbers with no text around them

    def add(self, v: Any) -> None:
        self.n += 1
        if not isinstance(v, str):
            self.bare = True
        elif m := _LEAD.match(v):
            self.units.add(m.group(2) or "")
        if (x := number(v)) is None:
            self.bad = str(v) if self.bad is None else self.bad
        else:
            self.nums, self.lo, self.hi = self.nums + 1, min(self.lo, x), max(self.hi, x)


class _Pool:
    """Every row of the jobs a layer draws, before its ``where``: what its fields hold, as facts."""

    def __init__(self, view: dict[str, Any]):
        self.view, self.n = view, 0
        self.fields = {f: _Field() for f in fields_in(view)}
        self.file: str | None = None  # the job's own newest file

    def add(self, r: dict[str, Any], own: bool) -> None:
        self.n += 1
        for f, had in self.fields.items():
            if (v := r.get(f)) is not None:
                had.add(v)
        if own and self.view.get("open") and (file := _file(self.view, r)):
            self.file = file[1]

    def facts(self, printed: list[str]) -> list[str]:
        if not self.n:
            return ["no row has been printed yet"]
        out = []
        drawn = {y for la in layers_of(self.view) if la["kind"] != "table" for y in names(la.get("y"))}
        for f, had in self.fields.items():
            if not had.n and f == "total" and "step" in printed:  # ``_Progress.line`` takes it off
                out.append("`total` beside `step` says where the steps end, so it is not kept as a value: print it "
                           "under another name to graph it")
                continue
            if not had.n:
                out.append(f"`{f}` was never printed (printed: {', '.join(printed) or 'nothing'})")
                continue
            if had.n < self.n:
                out.append(f"`{f}` is on {had.n} of {self.n} rows")
            if f in drawn:
                if had.bad is not None:
                    out.append(f"`{f}` is not a number on {had.n - had.nums} of {had.n} rows (\"{had.bad[:40]}\")")
                if len(had.units | ({""} if had.bare else set())) > 1:
                    out.append(f"`{f}` is printed in different units ({', '.join(sorted(u or 'none' for u in had.units))}"
                               "): its numbers are drawn as printed, not converted")
                if had.nums > 1 and had.lo == had.hi:
                    out.append(f"all {had.nums} values of `{f}` are {had.lo:g}")
        return out


def _range(view: dict[str, Any], panels: list[dict[str, Any]], axis: str) -> list[float] | None:
    """What the y axis spans, the same on every panel: all that is drawn, from zero for bars and areas."""
    vals: list[float] = []
    zero = False
    for p in panels:
        tops: dict[tuple[float, bool], float] = {}
        for s in p["series"]:
            if s["axis"] != axis:
                continue
            zero = zero or s["kind"] in ("bars", "area", "histogram")
            vals += [q[1] for k in ("segs", "raw") for seg in s.get(k) or [] for q in seg]
            vals += [v for b in s.get("boxes") or [] for v in (b["lo"], b["q1"], b["mid"], b["q3"], b["hi"],
                                                              *(q[0] for q in b["pts"]))]
            for x, v in [(b[0], b[1]) for b in s.get("bars") or []] + [(b[0], b[2]) for b in s.get("bins") or []]:
                tops[(x, v < 0)] = tops.get((x, v < 0), 0.0) + v if view.get("stack") else v
                vals.append(tops[(x, v < 0)])
    if axis == "left":
        vals += [m["y"] for m in view.get("marks") or [] if m.get("y") is not None]
        if r := view.get("y_range"):
            return [float(r[0]), float(r[1])]
    if not vals:
        return None
    lo, hi = min(vals), max(vals)
    if view.get("y_log") and axis == "left":
        vals = [v for v in vals if v > 0]
        if not vals:
            return None
        lo, hi = min(vals), max(vals)
        if zero or lo == hi:  # a bar stands on the power of ten below the lowest
            lo = 10 ** (math.ceil(math.log10(lo)) - 1)
        return [lo, hi]
    if zero:
        lo, hi = min(0.0, lo), max(0.0, hi)
    pad = (hi - lo or abs(hi) or 1) * 0.06
    return [lo if zero and lo == 0 else lo - pad, hi if zero and hi == 0 else hi + pad]


def _file(view: dict[str, Any], row: dict[str, Any]) -> list[str] | None:
    """The file a row is about: the job that made it and its path as printed."""
    said = row.get(view["open"]) if view.get("open") else None
    return [row["_from"][0], said] if isinstance(said, str) and said else None


class _Layer:
    """One layer of a graph: its rows sorted into series as they come in."""

    def __init__(self, li: int, la: dict[str, Any], view: dict[str, Any], ids: list[str], text: bool, own_start: bool):
        self.li, self.la, self.view, self.ids, self.text = li, la, view, ids, text
        self.parts: dict[str | None, dict[str, list[_Series]]] = {}
        self.n = 0
        self.newest: deque[tuple[list[Any], Any]] = deque(maxlen=TABLE_MAX)
        self.keys: dict[str, None] = {}
        # one mark for many rows: which runs of the work they are from has to be chosen, and said
        self.pools = la["kind"] in ("bars", "spread", "histogram") or bool(la.get("agg"))
        by = {la.get("x"), la.get("color_by"), view.get("split_by")}
        self.starts_apart, self.jobs_apart = own_start and "start" in by, "job" in by
        newest = self.pools and not self.starts_apart and not (own_start and "start" in (la.get("where") or {}))
        # a start that went on from where the last one ended has no rows on the places before it, so which start counts
        # is asked at each place; without places, of all the rows
        self.by_place = newest and bool(la.get("x")) and la["kind"] != "histogram"
        self.latest_only = newest and not self.by_place
        self.own_start = own_start
        self.places = _Places(la, li == 0 and view.get("sort") == "value", self.by_place)
        self.sources: dict[str, dict[int, str]] = {}  # {job: {start: the job's name}} its marks are made of
        self.starts: set[int] = set()  # every one that has rows here, drawn or not
        self.earlier = 0  # rows of earlier starts not drawn

    def add(self, r: dict[str, Any], ref: tuple[int, int], latest: dict[str, int]) -> None:
        la, by = self.la, self.view.get("split_by")
        if not _keep(r, la.get("where")):
            return
        jid, start = r["_from"]
        self.starts.add(start)
        if self.latest_only and start < latest[jid]:
            self.earlier += 1
            return
        self.n += 1
        if self.pools:
            self.sources.setdefault(jid, {})[start] = r["job"]
        if la["kind"] == "table":
            cols = names(self.view.get("columns"))
            self.newest.append(([r.get(c) for c in cols] if cols else r, _file(self.view, r)))
            self.keys.update(dict.fromkeys(r) if not cols else {})
            return
        if la["kind"] != "histogram":
            self.places.add(r, self.text)
        part = say(r[by]) if by and r.get(by) is not None else None  # None: drawn only while no row has a part
        colour = la.get("color_by")
        groups = self.parts.setdefault(part, {})
        if colour and r.get(colour) is None:
            return
        g = say(r[colour]) if colour else ""
        if g not in groups:
            groups[g] = [_Series(la, y, self.text, self.by_place) for y in names(la.get("y")) or [None]]
        for s in groups[g]:
            s.add(r, ref)

    def drawn(self, part: str | None, places: dict[str, float] | None, facts: list[str],
              coloured: set[str]) -> list[dict[str, Any]]:
        la, given = self.la, self.view.get("colors") or {}
        ys = names(la.get("y")) or [None]
        groups = self.parts.get(part) or {}
        label = la.get("label") or ""
        out = []
        for i, y in enumerate(ys):
            for g, series in groups.items():
                said = f"start {g}" if self.starts_apart and la.get("color_by") == "start" else g
                name = " · ".join(x for x in (label, said, (y or "count") if len(ys) > 1 or not (g or label) else "") if x)
                hue = next((given[k] for k in (name, g, label, y) if k in given), None)
                coloured |= {k for k in (name, g, label, y) if k in given}
                s = {"name": name, "group": (g if len(ys) == 1 else "") or name, "kind": la["kind"], "hue": hue,
                     "layer": self.li, "y": y or "count", "axis": la.get("axis") or "left"}
                if got := series[i].drawn(s, places, facts):
                    out.append(got)
        return out

    def held(self) -> int:
        return self.places.tall.held() + sum(s.held() for groups in self.parts.values() for ss in groups.values() for s in ss)

    def made_of(self) -> list[str]:
        """Which runs of the work its marks are made of, where that is not every row or not one run."""
        out = []
        starts = sorted(self.starts)
        back = f" (`where: {{\"start\": {starts}}}` counts them too)" if self.own_start else ""
        if left := self.earlier:
            out.append(f"the latest start only: {left} row{'s' if left > 1 else ''} the work printed before the "
                       f"provider ran it again are not counted{back}")
        if self.by_place and any(len(had) > 1 for had in self.sources.values()):
            left = sum(s.stood.left for groups in self.parts.values() for ss in groups.values() for s in ss)
            what = "value" if len(names(self.la.get("y"))) > 1 else "row"
            out.append(f"each `{self.la['x']}` is of the latest start that printed it"
                       + (f": {left} {what}{'s' if left > 1 else ''} of earlier starts are not counted{back}"
                          if left else f" (starts {', '.join(map(str, starts))}); none is left out"))
        if len(self.sources) > 1 and not self.jobs_apart:
            out.append("rows of " + " and ".join(next(iter(starts.values())) for starts in self.sources.values())
                       + " are counted together")
        if not self.starts_apart and not self.by_place:
            for starts in self.sources.values():
                if len(starts) > 1:
                    out.append(f"starts {', '.join(map(str, sorted(starts)))} are counted together")
        return out


class _Graph:
    """One graph kept beside the rows it is drawn from. Asked again, it reads only the rows that came since, and with
    none it answers what it did before: every viewer of a running job asks every few seconds."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.of: Any = None
        self.out: dict[str, Any] | None = None
        self.size = 0  # about how many bytes it holds

    def _begin(self, view: dict[str, Any], jobs: list[tuple[str, str]], text: bool, own_start: bool) -> None:
        layers = layers_of(view)
        wheres = [la.get("where") or {} for la in layers]
        for la in layers:  # two layers of the same number on different rows: each is named by its rows
            if not la.get("label") and la.get("where") and any(w != la["where"] for w in wheres):
                la["label"] = ", ".join(f"{k} {'/'.join(say(x) for x in (v if isinstance(v, list) else [v]))}"
                                        for k, v in la["where"].items())
        self.layers = [_Layer(li, la, view, [j for j, _ in jobs if j == jobs[-1][0] or j in (la.get("jobs") or [])], text,
                              own_start) for li, la in enumerate(layers)]
        self.pools: dict[tuple[str, ...], _Pool] = {tuple(la.ids): _Pool(view) for la in self.layers}
        self.upto: dict[str, tuple[int, Any]] = {j: (0, None) for j, _ in jobs}
        self.text, self.out = text, None

    def draw(self, view: dict[str, Any], jobs: list[tuple[str, str]], rows: list[list[dict[str, Any]]],
             printed: list[str]) -> dict[str, Any]:
        """``jobs``: (id, name), the job itself last; ``rows``: theirs. Its facts come in two parts: what can be said
        about the job's files goes between them."""
        latest = {j: got[-1].get("start", 1) if got else 1 for (j, _), got in zip(jobs, rows)}
        own_start = "start" not in printed  # else `start` is a number of the script's own
        of = (jobs, latest, own_start, [(len(got), got[-1:]) for got in rows[:-1]])
        n, last = self.upto[jobs[-1][0]] if self.of == of else (0, None)
        again = self.of != of or len(rows[-1]) < n or (n and rows[-1][n - 1] != last)
        self.of = None  # until it has read them all
        if again:
            placed = any(la["kind"] in ("bars", "spread") for la in layers_of(view))
            self._begin(view, jobs, placed, own_start)
        if not self._read(jobs, rows, latest):  # a text among the numbers: x is no scale after all
            self._begin(view, jobs, True, own_start)
            self._read(jobs, rows, latest)
        self.of = of
        if self.out is None or self.printed != printed:
            self.out, self.printed = self._result(view, jobs, rows, printed), printed
            self.size = (sum(la.held() for la in self.layers)
                         + 100 * sum(map(len, self.out.get("rows") or self.out.get("cells") or [])))
        return self.out

    def _read(self, jobs: list[tuple[str, str]], rows: list[list[dict[str, Any]]], latest: dict[str, int]) -> bool:
        for ji, ((jid, name), got) in enumerate(zip(jobs, rows)):
            n = self.upto[jid][0]
            if n == len(got):
                continue
            self.out = None
            pools = [p for ids, p in self.pools.items() if jid in ids]
            layers = [la for la in self.layers if jid in la.ids]
            for i in range(n, len(got)):
                r = _flat(got[i], i + 1, name, jid)
                for p in pools:
                    p.add(r, jid == jobs[-1][0])
                for la in layers:
                    la.add(r, (ji, i), latest)
                    if la.places.texts and not self.text:
                        return False
            self.upto[jid] = (len(got), got[-1])
        return True

    def _result(self, view: dict[str, Any], jobs: list[tuple[str, str]], rows: list[list[dict[str, Any]]],
                printed: list[str]) -> dict[str, Any]:
        layers = self.layers
        everything = max(self.pools.values(), key=lambda p: p.n)
        about = everything.facts(printed)
        for la in layers:
            if everything.n and la.la.get("where") and not la.n and not la.earlier:
                about.append("no row matches where " + ", ".join(f"{k}={v}" for k, v in la.la["where"].items()))
        made_of = list(dict.fromkeys(m for la in layers for m in la.made_of()))
        facts = list(made_of)
        head: dict[str, Any] = {"about": about, "file": everything.file,
                                **({"made_of": "; ".join(made_of)} if made_of else {})}
        first = layers[0]
        if first.la["kind"] == "table":
            cols = names(view.get("columns")) or [k for k in first.keys if k in printed]
            if len(first.newest) < first.n:
                facts.append(f"the newest {TABLE_MAX} of {first.n} rows are shown")
            return {**head, "kind": "table", "columns": cols, "facts": facts, "panels": [], "n": first.n,
                    "cells": [r if isinstance(r, list) else [r.get(c) for c in cols] for r, _ in first.newest],
                    **({"files": [f for _, f in first.newest]} if view.get("open") else {})}
        cats = None if first.la["kind"] == "histogram" else _text_x(view, [la.places for la in layers], facts)
        places = {c: float(i) for i, c in enumerate(cats)} if cats is not None else None
        by = view.get("split_by")
        parts: list[str | None] = [None]
        if by:
            parts = list(dict.fromkeys(p for la in layers for p in la.parts if p is not None)) or [None]
            if len(parts) > PANELS_MAX:
                facts.append(f"{PANELS_MAX} of the {len(parts)} values of `{by}` have a panel")
                parts = parts[:PANELS_MAX]
        coloured: set[str] = set()  # the names in `colors` a series goes by
        made: list[tuple[str | None, list[dict[str, Any]], list[str]]] = []
        for part in parts:
            said: list[str] = []
            made.append((part, [s for la in layers for s in la.drawn(part, places, said, coloured)], said))
        values = [s["values"].values for _, series, _ in made for s in series if "values" in s]
        bins = None
        if values:
            lo, hi = min(map(min, values)), max(map(max, values))
            bins = ticks(lo, hi if hi > lo else lo + (abs(lo) or 1), 20)
        panels = []
        for part, series, said in made:
            title = f"start {part}" if part and by == "start" and first.starts_apart else part or ""
            panels.append({"title": title, "series": _finish(view, series, bins, said)})
            facts += [f"{title}: {f}" if part else f for f in said]
        if unused := [k for k in view.get("colors") or {} if k not in coloured]:
            facts.append(f"colors: no series is called {', '.join(unused)} (series: "
                         + ", ".join(list(dict.fromkeys(s["name"] for p in panels for s in p["series"]))[:8]) + ")")
        order = {k: i for i, k in enumerate(dict.fromkeys(s["group"] for p in panels for s in p["series"]))}
        refs: dict[tuple[int, int], int] = {}
        kept: list[dict[str, Any]] = []

        def ref(key: tuple[int, int]) -> int:
            if key not in refs:
                refs[key] = len(kept)
                jid, name = jobs[key[0]]
                row = _flat(rows[key[0]][key[1]], key[1] + 1, name, jid)
                kept.append({**{k: v[:160] if isinstance(v, str) else v for k, v in list(row.items())[:24]
                                if not k.startswith("_") and k != "at"},
                             **({"_file": f} if (f := _file(view, row)) else {})})
            return refs[key]

        grey = False
        for p in panels:
            for s in p["series"]:
                s["color"] = order[s.pop("group")]
                grey |= s["color"] >= COLOURS_MAX and not s["hue"]
                s["segs"] = [[[*q[:2], *([ref(q[2])] if len(q) > 2 else [])] for q in seg] for seg in s["segs"]] \
                    if "segs" in s else None
                s["raw"] = [[q[:2] for q in seg] for seg in s["raw"]] if "raw" in s else None
                if "bars" in s:
                    s["bars"] = [[*b[:3], *([ref(b[3])] if len(b) > 3 else [])] for b in s["bars"]]
                for box in s.get("boxes") or []:
                    box["pts"] = [[v, ref(k)] for v, k in box["pts"]]
            p["series"] = [{k: v for k, v in s.items() if v is not None} for s in p["series"]]
        if view.get("open") and any(p["series"] for p in panels) and not any("_file" in r for r in kept):
            facts.append("no mark here stands for one row with a file, so clicking opens nothing")
        if grey:
            facts.append(f"the series after the first {COLOURS_MAX} are all grey: colors or split_by tells them apart")
        drawn = [s for p in panels for s in p["series"]]
        points = [q for s in drawn for seg in s.get("segs") or [] for q in seg]
        x_log = bool(view.get("x_log")) and cats is None and not bins
        xs = [q[0] for q in points if q[0] > 0 or not x_log]
        if view.get("y_log") and any(v <= 0 for v in [*(q[1] for q in points),
                                                      *(b[1] for s in drawn for b in s.get("bars") or []),
                                                      *(b["lo"] for s in drawn for b in s.get("boxes") or [])]):
            facts.append("values at or below 0 have no place on a log scale and are left out")
        if x_log and len(xs) < len(points):
            facts.append(f"`{first.la['x']}` at or below 0 has no place on a log scale: {len(points) - len(xs)} points "
                         "are left out")
        span = [bins[0], bins[-1]] if bins else [min(xs), max(xs)] if xs else None
        fx, fy = names(first.la.get("x")), names(first.la.get("y"))
        left = list(dict.fromkeys(y for la in layers if la.la.get("axis") != "right" for y in names(la.la.get("y"))))
        right = list(dict.fromkeys(y for la in layers if la.la.get("axis") == "right" for y in names(la.la.get("y"))))
        x = {"label": view.get("x_label") or (", ".join(fy) if bins else fx[0] if fx else ""),
             "cats": cats, "range": view.get("x_range") or span, "log": x_log}
        y_ax = {"label": view.get("y_label") or ("rows" if bins or not left else ", ".join(left)),
                "range": _range(view, panels, "left"), "log": bool(view.get("y_log"))}
        y2 = {"label": view.get("y2_label") or ", ".join(right), "range": _range(view, panels, "right"), "log": False}
        marks = []
        for m in view.get("marks") or []:
            at = places.get(say(m["x"])) if places is not None and m.get("x") is not None else m.get("x")
            if isinstance(at, (int, float)) or m.get("y") is not None:
                marks.append({**m, "x": at} if m.get("x") is not None else m)
        return {**head, "kind": "graph", "panels": panels, "x": x, "y": y_ax, "y2": y2 if y2["range"] else None,
                "marks": marks, "rows": kept, "facts": facts, "n": everything.n}


class _Printed:
    """The names of the fields a job has printed, in the order they first came."""

    size = 0

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.upto: tuple[int, Any] = (0, None)  # how many rows it has read, and the last: the rows are ``rowlog``'s
        self.names: dict[str, None] = {}

    def of(self, rows: list[dict[str, Any]]) -> list[str]:
        with self.lock:
            n, last = self.upto
            if len(rows) < n or (n and rows[n - 1] != last):
                n, self.names = 0, {}
            for i in range(n, len(rows)):
                self.names.update(dict.fromkeys(rows[i]["f"]))
            self.upto = (len(rows), rows[-1] if rows else None)
            return list(self.names)


KEPT_MAX, HELD_MAX = 64, 300_000_000
"""Graphs kept beside their rows, and about how many bytes they may hold together: seven graphs of a job with 400,000
rows. The least lately seen is dropped first."""
_KEPT: OrderedDict[Any, Any] = OrderedDict()
_KEPT_LOCK = threading.Lock()


def _kept(key: Any, make: Any) -> Any:
    with _KEPT_LOCK:
        got = _KEPT.pop(key, None) or make()
        _KEPT[key] = got
    _drop()
    return got


def _drop() -> None:
    """Down to the bounds. The newest stays whatever its size: it is the one being looked at."""
    with _KEPT_LOCK:
        held = sum(k.size for k in _KEPT.values())
        while len(_KEPT) > 1 and (len(_KEPT) > KEPT_MAX or held > HELD_MAX):
            held -= _KEPT.popitem(last=False)[1].size


def draw(project: Any, job: dict[str, Any], view: dict[str, Any], printed: list[str]) -> dict[str, Any]:
    """One graph on the rows there are now: its panels, axes, the rows its marks stand for, and its facts."""
    head = {k: view[k] for k in ("title", "note", "wide", "open", "stack") if view.get(k) is not None}
    if view.get("kind") == "none":
        return {**head, "kind": "none", "panels": [], "facts": []}
    joined = _joined(project, job, [o for la in layers_of(view) for o in la.get("jobs") or []])
    folder = Path(project.state) / "jobs"
    graph = _kept((str(folder), job["id"], json.dumps(view, sort_keys=True, default=str)), _Graph)
    with graph.lock:  # the viewers of one job wait for one drawing
        rows = [rowlog.of_job(folder, j) for _, j in joined.values()]
        got = dict(graph.draw(view, [(jid, name) for jid, (name, _) in joined.items()], rows, printed))
    _drop()  # it may have grown
    facts, file = got.pop("about"), got.pop("file")
    if file is not None:
        from opentrain.kernel.job_files import trouble

        if why := trouble(project, job, file):
            facts = [*facts, f"`{view['open']}` cannot be opened from Live: {why}"]
    return {**head, **got, "facts": list(dict.fromkeys([*facts, *got["facts"]]))}


def resolve(project: Any, job: dict[str, Any], views: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Every graph of the job, drawn on its rows as they are now."""
    folder = Path(project.state) / "jobs"
    rows = rowlog.of_job(folder, job)
    printed = _kept((str(folder), job["id"]), _Printed).of(rows)
    out = []
    for v in views if views is not None else job.get("views") or []:
        try:
            out.append(draw(project, job, v, printed))
        except Exception as exc:  # noqa: BLE001 - one graph that cannot be worked out never takes the others along
            logging.getLogger("opentrain").warning("could not work out a graph of %s", job["id"], exc_info=True)
            said = f"this graph could not be worked out from its rows ({type(exc).__name__}: {str(exc)[:160]})"
            axis = {"label": "", "range": None, "log": False}
            out.append({"title": v.get("title"), "note": said[0].upper() + said[1:], "kind": "graph", "facts": [said],
                        "panels": [{"title": "", "series": []}], "x": {**axis, "cats": None}, "y": axis, "y2": None,
                        "marks": [], "rows": [], "n": len(rows)})
    return {"rows": len(rows), "start": rows[-1].get("start", 1) if rows else 1, "graphs": out}


def fields(project: Any, job: dict[str, Any]) -> dict[str, str]:
    """Each field the job printed, in a few words: how many rows have it, and its values or its range."""
    rows = [r["f"] for r in rowlog.of_job(Path(project.state) / "jobs", job)]
    out: dict[str, str] = {}
    for f in dict.fromkeys(k for r in rows for k in r):
        have = [r[f] for r in rows if r.get(f) is not None]
        if all(isinstance(v, (int, float)) for v in have):
            what = f"{min(have):g} to {max(have):g}, latest {have[-1]:g}"
        else:
            vals = list(dict.fromkeys(say(v)[:60] for v in have))
            what = ", ".join(vals[:6]) + (f" and {len(vals) - 6} more" if len(vals) > 6 else "")
        out[f] = f"{len(have)} rows: {what}"
    return out


# ------------------------------------------------------------------------------------------------ the agent's look

def picture(project: Any, job: dict[str, Any], seen: dict[str, Any]) -> Path | None:
    """The job's graphs as one PNG, from the same points Live draws."""
    from opentrain.kernel.view_png import png

    data = png(seen["graphs"])
    if data is None:
        return None
    p = Path(project.state) / "jobs" / f"{job['id']}.view.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def facts_text(seen: dict[str, Any]) -> str:
    """What each graph shows, one line a graph: how much is drawn, and the facts about it."""
    out = []
    for i, g in enumerate(seen["graphs"], 1):
        if g["kind"] == "none":
            continue
        n = sum(s["n"] for p in g["panels"] for s in p["series"]) if g["kind"] == "graph" else g["n"]
        k = len({s["name"] for p in g["panels"] for s in p["series"]})
        drawn = f"{n} values in {k} series" if g["kind"] == "graph" else f"{n} rows"
        out.append(f"- {i}. \"{g.get('title') or 'untitled'}\": {drawn}" + "".join(f"; {f}" for f in g["facts"]))
    return "\n".join(out)


def _files_missing(project: Any, job: dict[str, Any]) -> str:
    """What a click on the newest row's file would say, when that is no file; asked of the Modal volume too."""
    from opentrain.kernel.job_files import trouble

    rows = rowlog.of_job(Path(project.state) / "jobs", job)
    out = []
    for f in dict.fromkeys(v["open"] for v in job.get("views") or [] if v.get("open")):
        said = next((r["f"][f] for r in reversed(rows) if isinstance(r["f"].get(f), str)), None)
        if said and (why := trouble(project, job, said, ask=True)):
            out.append(f"\n- `{f}`: {why}")
    return "".join(out)


def look(project: Any, job: dict[str, Any], why: str) -> str | None:
    """The news that shows the agent its own graphs: where the picture is, the facts, and that it can redraw them."""
    if not any(v.get("kind") != "none" for v in job.get("views") or []):
        return None
    seen = resolve(project, job)
    path = picture(project, job, seen)
    head = f"{why} {seen['rows']} rows so far" + (f", in {seen['start']} starts" if seen["start"] > 1 else "") + "."
    return (head + (f" The graphs as the person sees them: {path} (open it with `read`)." if path else "") + "\n"
            + facts_text(seen) + _files_missing(project, job) + "\njobs charts redraws them from the rows already printed.")


FIRST_ROWS, FIRST_S, SLOW_S, SILENT_S = 5, 20.0, 120.0, 600.0
"""When a running job's graphs are first shown to the agent: 5 rows and 20 s after the first row, or 2 minutes after
it when rows are slow; and once if 10 minutes of work printed no row at all."""


class Looks:
    """Shows the agent its graphs once the first rows of each start are in, so a wrong one is fixed while the job
    runs. Never raises into the job."""

    def __init__(self, job: Any, log: rowlog.Log):
        self.job, self.log = job, log
        self.first: tuple[int, float] | None = None
        self.began = time.time()
        self.done: set[int] | None = None

    def tick(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        if self.log.count and (self.first is None or self.first[0] != self.log.start):
            self.first = (self.log.start, now)
        try:
            self._tick(now)
        except Exception:  # noqa: BLE001 - the agent sees its graph at the job's end either way
            logging.getLogger("opentrain").warning("could not show job %s's graphs", self.job.job_id, exc_info=True)

    def _tick(self, now: float) -> None:
        start = self.log.start if self.log.count else 0
        if self.done is not None and start in self.done:
            return
        if start:
            age = now - (self.first or (0, now))[1]
            due = (self.log.in_start >= FIRST_ROWS and age >= FIRST_S) or age >= SLOW_S
        else:
            due = now - self.began >= SILENT_S
        if not due:
            return
        rec = self.job.jobs.store.get("job", self.job.job_id) or {}
        if self.done is None:
            self.done = set(rec.get("view_looks") or [])
            if start in self.done:
                return
        if not start and rec.get("entry") and now - float(rec.get("work_began") or now) < SILENT_S:
            return  # on Modal the image build is not the work
        self.done.add(start)
        self.job.note(view_looks=sorted(self.done))
        why = ("No OPENTRAIN_METRIC line has come from this running job yet, so its graphs are empty." if not start
               else "First rows of this running job." if start == 1
               else f"First rows after the provider ran this job again (start {start}).")
        if text := look(self.job.jobs.project, rec, why):
            self.job.jobs.report(self.job.job_id, text)
