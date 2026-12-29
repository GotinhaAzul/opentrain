import { workKind } from "../kinds";
import { useState } from "react";
import type { Job } from "../api";
import { plural, type TrainingRun } from "../training";
import { ended } from "./liveOrder";
import { Chips } from "./kit";
import { Page, WorkRows } from "./RunRows";

const startedAt = (j: Job) => j.time?.started || j.time?.created || 0;
const dayOf = (t: number) => {
  const d = new Date(t * 1000), days = Math.round((new Date().setHours(0, 0, 0, 0) - new Date(d).setHours(0, 0, 0, 0)) / 864e5);
  return days === 0 ? "Today" : days === 1 ? "Yesterday" : d.toLocaleDateString(undefined, { weekday: "long", month: "short", day: "numeric" });
};
const MANY = 60;

/** Every piece of work the chat ran, newest first and by day; one opens to its log. A finished one whose GPU may still be
 *  billing is said first. */
export default function Logs({ jobs, runs }: { jobs: Job[]; runs: TrainingRun[] }) {
  const [state, setState] = useState("All");
  const [kind, setKind] = useState("Any kind");
  const [q, setQ] = useState("");
  const [all, setAll] = useState(false);
  const work = [...jobs].sort((a, b) => startedAt(b) - startedAt(a));
  const runOf = new Map(runs.flatMap((r) => r.jobs.map((j): [string, string] => [j.id, r.title])));
  const states: [string, (j: Job) => boolean][] = [["All", () => true], ["Running", (j) => !ended(j)], ["Failed", (j) => j.state === "failed"]];
  const kinds = [...new Set(work.map(workKind))], want = q.trim().toLowerCase();
  const inState = work.filter(states.find(([k]) => k === state)![1]);
  const found = inState.filter((j) => (kind === "Any kind" || workKind(j) === kind)
    && (!want || [j.title, j.id, j.error, runOf.get(j.id), workKind(j)].some((x) => x?.toLowerCase().includes(want))));
  const holding = work.filter((j) => ended(j) && ["failed", "pending"].includes((j as Job & { release?: { state: string } }).release?.state ?? ""));
  const days = new Map<string, Job[]>();
  for (const j of all ? found : found.slice(0, MANY)) days.set(dayOf(startedAt(j)), [...(days.get(dayOf(startedAt(j))) ?? []), j]);
  return (
    <Page title="Logs" sub={`${plural(work.length, "piece")} of work`}>
      {holding.length > 0 && <p className="cmp-limits" role="status">{holding.length === 1 ? `The GPU of “${holding[0].title}”` : `The GPUs of ${holding.length} pieces of work`} may
        still be on and billing: the provider has not confirmed the stop.</p>}
      {work.length > 3 && <div className="kt-find">
        <input type="search" className="kt-search" placeholder="Search by name, run or error" aria-label="Search the work" value={q} onChange={(e) => setQ(e.target.value)} />
        <Chips label="State" at={state} pick={setState} of={states.map(([k, test]) => [k, work.filter(test).length])} />
        {kinds.length > 1 && <select className="kt-select" aria-label="Kind of work" value={kind} onChange={(e) => setKind(e.target.value)}>
          {["Any kind", ...kinds].map((k) => <option key={k} value={k}>{k}{k === "Any kind" ? "" : ` (${inState.filter((j) => workKind(j) === k).length})`}</option>)}</select>}
      </div>}
      {[...days].map(([day, js]) => <section key={day}><h2>{day}</h2><WorkRows work={js} runOf={runOf} /></section>)}
      {!found.length && <p className="rv-muted">{work.length ? "Nothing matches." : "Nothing has run yet."}</p>}
      {!all && found.length > MANY && <button className="link-ish" onClick={() => setAll(true)}>Show {found.length - MANY} older</button>}
    </Page>
  );
}
