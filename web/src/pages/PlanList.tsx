import { useState } from "react";
import type { Job, Plan, PlanStep } from "../api";
import { chatHref } from "../place";
import { plural } from "../training";
import { ago, dur, money, pct } from "../ui";
import { whyFailed } from "../why";
import { fillComposer } from "./Composer";
import { ended } from "./liveOrder";
import { doneOf, PlanView, Station, stationOf, stepsOf } from "./Plan";

// The approved plan as a list that follows the work. A step says where it stands now, what it is waiting for, what runs for
// it this minute and, when its last try broke, why, in a sentence. It opens to every try. Where a step stands is the
// server's word (`standing`, `_to_redo` and `_waits_for` in kernel/plan.py): nothing is worked out again here.

const MARK: Record<Station["state"], string> = { done: "✓", unseen: "?", failed: "✕", stopped: "■", skipped: "–", running: "", todo: "" };
const TRY: Record<Job["state"], [Station["state"], string]> = { running: ["running", "running"], succeeded: ["done", ""], failed: ["failed", "failed"], cancelled: ["stopped", "stopped"] };

type Run = NonNullable<PlanStep["all_runs"]>[number];
const runsOf = (s: PlanStep): Run[] => s.all_runs ?? (s.job_id ? [{ job_id: s.job_id, state: s.state, title: s.label }] : []);

/** "6 runs, 1 stopped": nothing for a step that ran once. */
function tries(runs: Run[]) {
  const n = (state: string) => runs.filter((r) => r.state === state).length;
  return runs.length < 2 ? "" : [plural(runs.length, "run"), n("failed") && `${n("failed")} failed`, n("cancelled") && `${n("cancelled")} stopped`].filter(Boolean).join(", ");
}

function standsAt(s: PlanStep, state: Station["state"], number: (id: string) => number, job?: Job): string {
  if (state === "running") return job?.progress != null ? `running, ${pct(job.progress)}` : "running";
  if (state === "todo") return s.waits_for ? `waiting for step ${number(s.waits_for)}` : "next";
  return { done: "done", unseen: "ended, not checked", failed: "failed", stopped: "stopped", skipped: "dropped" }[state];
}

export function PlanList({ sid, plan, jobs, full, setFull }: { sid: string; plan: Plan; jobs: Job[]; full: boolean; setFull: (on: boolean) => void }) {
  const [open, setOpen] = useState<string | null>(null);
  const steps = stepsOf(plan), byId = new Map(jobs.map((j) => [j.id, j]));
  const number = (id: string) => steps.findIndex((s) => s.id === id) + 1;
  const running = steps.findIndex((s) => stationOf(s) === "running"), beyond = plan.beyond ?? [];
  return (
    <section className="plan-board" aria-label="Plan progress">
      <div className="work-caption">
        <span>{running >= 0 ? `Plan · step ${running + 1} of ${steps.length}` : `Plan · ${doneOf(plan)}`}</span>
        <button className="link-ish" aria-expanded={full} onClick={() => setFull(!full)}>{full ? "Hide details" : "Full plan"}</button>
      </div>
      <ol className="rv-card plan-list">
        {steps.map((s, i) => {
          const state = stationOf(s), runs = runsOf(s), job = s.job_id ? byId.get(s.job_id) : undefined;
          const beside = s.parallel_group ? steps.filter((x) => x.id !== s.id && x.parallel_group === s.parallel_group).map((x) => number(x.id)) : [];
          const why = state === "failed" || s.last_try === "failed" ? whyFailed({ error: s.error ?? job?.error, failure: job?.state === "failed" ? job.failure : null }) : null;
          const under = [state === "running" && job && job.title !== s.label && `now: ${job.title}`, tries(runs), s.last_try && `last try ${s.last_try === "failed" ? "failed" : "was stopped"}`, s.behind && `step ${number(s.behind)} has run again since`,
            beside.length > 0 && `side by side with step ${beside.join(" and ")}`].filter(Boolean).join(" · ");
          return <li key={s.id} className={`plan-row st-${state}`}>
            <button aria-expanded={open === s.id} onClick={() => setOpen(open === s.id ? null : s.id)}>
              <span className="plan-mark" aria-hidden="true">{MARK[state]}</span>
              <span className="plan-what"><strong title={s.label}>{i + 1}. {s.label}</strong>{under && <small>{under}</small>}
                {why && <small className={state === "failed" ? "err" : ""}>{why.text}{why.line && <code>{why.line}</code>}</small>}
                {state === "failed" && running < 0 && <small>Nothing has tried it again yet.</small>}</span>
              <span className="plan-at">{standsAt(s, state, number, job)}</span>
            </button>
            {open === s.id && <div className="plan-in">
              {s.note && <p>{s.note}</p>}
              {s.check && <p>{s.check}</p>}
              {runs.length > 0 ? <ul>{[...runs].reverse().map((r) => <Try key={r.job_id} sid={sid} run={r} job={byId.get(r.job_id)} />)}</ul> : !s.note && <p>Nothing ran for this step yet.</p>}
            </div>}
          </li>;
        })}
      </ol>
      {(plan.others?.length ?? 0) > 0 && <ul className="plan-others" aria-label="Also running">
        {plan.others!.map((o) => <li key={o.job_id}><i className="kt-pulse" aria-hidden="true" /><span><a href={chatHref(sid, "logs", o.job_id)}>{o.title}</a>
          <small>{o.fits.length > 0 ? <>also running, <span>not on a step yet</span>. <span>could be: {o.fits.map((f) => f.label).join(" or ")}</span></> : "also running"}</small></span></li>)}
      </ul>}
      {beyond.length > 0 && <p className="plan-beyond">{plural(beyond.length, "training or scoring run")} since this plan {beyond.length === 1 ? "is" : "are"} not on it, so it may be out of date.{" "}
        <button className="link-ish" onClick={() => fillComposer("The plan no longer says what you are doing. Put the runs that belong to a step on it, and if the work has changed direction, set the plan again.")}>Ask the agent to update it</button></p>}
      {full && <PlanView sid={sid} />}
    </section>
  );
}

/** One try of a step: what it was, how it ended and, when it broke, why. It opens its log. */
function Try({ sid, run: r, job: j }: { sid: string; run: Run; job?: Job }) {
  const [state, word] = TRY[(r.state as Job["state"]) ?? j?.state] ?? ["todo", ""], t = j?.time;
  const m = j?.result?.tasks != null && j.result.passed != null ? `${j.result.passed} of ${j.result.tasks - (j.result.ungraded || 0)} passed` : "";
  const why = j?.state === "failed" ? whyFailed(j) : null;
  return <li className={`st-${state}`}><a href={chatHref(sid, "logs", r.job_id)}>
    <span className="plan-mark" aria-hidden="true">{MARK[state]}</span>
    <span className="plan-what"><span>{j?.title || r.title}</span><small>{[word, m, j && ended(j) && t?.ended && ago(t.ended), t?.started && t.ended && dur(t.ended - t.started), j?.cost_usd && money(j.cost_usd)].filter(Boolean).join(" · ")}</small>
      {why && <small className="err">{why.text}{why.line && <code>{why.line}</code>}</small>}</span></a></li>;
}
