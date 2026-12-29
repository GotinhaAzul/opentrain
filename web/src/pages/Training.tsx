import { useState } from "react";
import type { Job } from "../api";
import { useApp } from "../App";
import { isLive, metricName, modelOf, ownWord, plural, RunJob, runHref, scoreText, TrainingRun, useTraining, verdictOf } from "../training";
import { ago, dur, Empty, money } from "../ui";
import { useResource } from "../useResource";
import { LiveRun } from "./LiveRun";
import { displayTitle } from "./names";
import { Answer, how, Notes, OtherRows, RunList, RunRow } from "./RunRows";
import { hasCharts, TrainCharts } from "./trainCharts";

// Every training run of the project (#/training), and one run in full (#/training/<id>): did it get better, what it
// made, from what, for how much, and each piece of work it took with why it belongs.

type Show = "all" | "better" | "live" | "unscored" | "failed";
const SHOWS: [Show, string, (r: TrainingRun) => boolean][] = [
  ["all", "All", () => true], ["live", "Running", isLive], ["better", "Better", (r) => r.score?.verdict === "better"],
  ["unscored", "No score", (r) => !isLive(r) && !r.score && r.state !== "failed"], ["failed", "Failed", (r) => r.state === "failed"],
];

export default function TrainingPage({ id }: { id?: string }) {
  const { data, error, reload } = useTraining();
  if (!data) return <div className="rv-page"><div className="rv-wrap">{error
    ? <p role="alert">Couldn’t load the training runs. <button className="rv-btn" onClick={reload}>Retry</button></p>
    : <p role="status" className="rv-muted">Loading training runs…</p>}</div></div>;
  if (!id) return <List runs={data.runs} other={data.other} />;
  const run = data.runs.find((r) => r.id === id);
  return run ? <RunPage key={id} run={run} all={data.runs} /> : <div className="rv-page"><div className="rv-wrap">
    <a className="rv-back" href="#/training">← Training</a><h1>No such training run</h1></div></div>;
}

/** What each goal is called: its chat's title. */
export function useGoals() {
  const { sessions } = useApp();
  return (chat: string) => { const s = sessions.find((x) => x.id === chat); return s ? displayTitle(s.title, "Untitled chat") : undefined; };
}

function List({ runs, other }: { runs: TrainingRun[]; other: Parameters<typeof OtherRows>[0]["work"] }) {
  const goalOf = useGoals();
  const [show, setShow] = useState<Show>("all");
  const [goal, setGoal] = useState("");
  const [rest, setRest] = useState(false);
  const goals = [...new Set(runs.map((r) => r.chat))];
  const inGoal = runs.filter((r) => !goal || r.chat === goal);
  const shown = inGoal.filter(SHOWS.find(([k]) => k === show)![2]);
  const work = other.filter((o) => !goal || o.chat === goal);
  return (
    <div className="rv-page"><div className="rv-wrap">
      <header className="rv-head tr-head"><h1>Training</h1>
        {runs.length > 1 && <a className="rv-btn" href="#/experiments">Compare settings</a>}</header>
      {!runs.length ? <div className="rv-card"><Empty title="No training runs yet">Tell the agent what your model should get better at. Each attempt shows here, with whether it helped and what it cost.</Empty></div> : <>
        <div className="rv-filters">
          {SHOWS.map(([k, label, test]) => { const n = inGoal.filter(test).length; return (k === "all" || n > 0 || k === show) &&
            <button key={k} className={`rv-chip ${show === k ? "on" : ""}`} aria-pressed={show === k} onClick={() => setShow(k)}>{label} {n}</button>; })}
          {goals.length > 1 && <select className="rv-chip tr-goal" value={goal} onChange={(e) => setGoal(e.target.value)} aria-label="Goal">
            <option value="">Every goal</option>{goals.map((g) => <option key={g} value={g}>{goalOf(g) || "A removed chat"}</option>)}</select>}
        </div>
        {shown.length ? <RunList runs={shown} goalOf={goal ? undefined : goalOf} /> : <p className="rv-muted">No training run matches.</p>}
      </>}
      {work.length > 0 && <section>
        <div className="tr-head"><h2>Other work</h2><button className="link-ish" aria-expanded={rest} onClick={() => setRest(!rest)}>{rest ? "Hide" : "Show"}</button></div>
        <p className="rv-muted rv-small">{plural(work.length, "piece")} of work in no training run: building data, scoring base models, checks. {money(work.reduce((n, o) => n + (o.cost_usd || 0), 0))}</p>
        {rest && <OtherRows work={work} />}
      </section>}
    </div></div>
  );
}

const SIDE: Record<string, string> = { better: "Better than the base", worse: "Worse than the base", unclear: "Too close to the base to call", no_base: "The base was not scored on this test" };

function RunPage({ run: r, all }: { run: TrainingRun; all: TrainingRun[] }) {
  const { artifacts } = useApp();
  const goalOf = useGoals();
  const job = useResource<Job>(r.main_job ? `/api/job/${encodeURIComponent(r.main_job)}` : null, {
    events: (e) => e.type === "job.updated" && e.data?.id === r.main_job && !!e.data?.state, poll: isLive(r) ? 5000 : false }).data;
  const v = verdictOf(r), model = modelOf(r), s = r.score;
  const parent = all.find((x) => x.id === r.parent), next = all.filter((x) => x.parent === r.id);
  const gpu = Array.isArray(r.gpu) ? r.gpu.join(" or ") : r.gpu;
  const took = r.started && r.ended ? dur(r.ended - r.started) : null;
  const compared = (artifacts || []).filter((a) => a.kind === "eval_comparison" && a.session_id === r.chat && r.models.some((m) => a.title.startsWith(`${m.name} vs `)));
  const settings: [string, string][] = [["Method", r.script ? "The agent's own script" : how(r)], ["Started from", r.base_model || ""],
    ["Ran on", [gpu, r.where].filter(Boolean).join(", ")], ...Object.entries(r.settings).map(([k, x]): [string, string] => [k.replace(/_/g, " "), String(x)])];
  return (
    <div className="rv-page"><div className="rv-wrap">
      <header className="rv-head">
        <a className="rv-back" href="#/training">← Training</a>
        <h1>{r.title}</h1>
        <p className="rv-small"><a href={`#/c/${encodeURIComponent(r.chat)}`}>{goalOf(r.chat) || "Its chat"}</a>
          {parent && <> · continues <a href={runHref(parent.id)}>{parent.title}</a></>}</p>
      </header>
      <section className="answers" aria-label="Where this run stands">
        <Answer q="State" a={{ training: "Training", scoring: "Scoring", scored: "Finished", trained: "Finished", failed: "Failed", stopped: "Stopped" }[r.state]}
          tone={isLive(r) ? "busy" : r.state === "failed" ? "bad" : ""} note={isLive(r) ? r.detail || undefined : [took, ago(r.ended)].filter(Boolean).join(" · ")} />
        <Answer q="Is it better?" a={s ? v.text : r.own_scores.length ? ownWord(r.own_scores[0]) : "Not known"} tone={s ? v.tone : ""}
          note={s ? `${scoreText(s.value, s.metric)} ${metricName(s.metric)}${s.base != null ? `, base ${scoreText(s.base, s.metric)}` : ""}` : r.own_scores.length ? "By its own script, not checked" : "No score recorded"} />
        <Answer q="Model" a={model || "None recorded"} note={r.models.find((m) => m.decision)?.decision || undefined} />
        <Answer q="Cost" a={money(r.cost_usd)} note={r.cost_estimated ? "part of it still an estimate" : "as billed"} />
      </section>
      {r.error && <pre className="err small tr-error">{r.error}</pre>}
      {job?.state === "running" ? <LiveRun job={job} /> : job && hasCharts(job) && <section><h2>How it trained</h2><TrainCharts job={job} /></section>}
      {(r.scores.length > 0 || r.own_scores.length > 0) && <section><h2>Scores</h2>
        <div className="rv-card tr-list">
          {r.scores.map((x, i) => { const body = <>
            <span className="tr-what"><strong>{x.on}{x.final ? " · final test" : ""}</strong><small>{SIDE[x.verdict]}{x.graded ? ` · ${x.graded} graded` : ""}</small></span>
            <Bars value={x.value} base={x.base} metric={x.metric} /></>;
            return x.eval ? <a key={x.eval} className="tr-row is-score" href={`#/evals/${encodeURIComponent(x.eval)}`}>{body}</a> : <div key={i} className="tr-row is-score">{body}</div>; })}
          {r.own_scores.map((x, i) => <div key={`own${i}`} className="tr-row is-score">
            <span className="tr-what"><strong>{metricName(x.metric)}</strong><small>Reported by its own script; OpenTrain did not check it{x.rows ? ` · ${x.rows} rows` : ""}</small></span>
            <Bars value={x.value} base={x.base ?? null} metric={x.metric} /></div>)}
        </div></section>}
      <Notes about={[{ kind: "run", id: r.id }, ...r.models.map((m) => ({ kind: "model" as const, id: m.name }))]} also={compared} />
      <div className="tr-cols">
        <section><h2>Made from</h2><div className="rv-card tr-facts"><dl>
          {r.data.length === 0 && <><dt>Data</dt><dd className="rv-muted">Not recorded</dd></>}
          {r.data.map((d) => <Fact key={d.name} k="Data">{d.kind === "dataset" ? <a href={`#/grid/${encodeURIComponent(d.name)}`}>{d.name}</a> : <span className="mono">{d.name}</span>}</Fact>)}
          {settings.filter(([, x]) => x).map(([k, x]) => <Fact key={k} k={k}>{x}</Fact>)}
        </dl></div></section>
        <section><h2>What it took</h2><div className="rv-card tr-list">{r.jobs.map((j) => <Work key={j.id} job={j} />)}</div></section>
      </div>
      {next.length > 0 && <section><h2>Continued by</h2><div className="rv-card tr-list">{next.map((x) => <RunRow key={x.id} run={x} />)}</div></section>}
    </div></div>
  );
}

const Fact = ({ k, children }: { k: string; children: React.ReactNode }) => <><dt>{k}</dt><dd>{children}</dd></>;

/** A score and its base on one scale. */
function Bars({ value, base, metric }: { value: number | null; base: number | null; metric?: string | null }) {
  const top = Math.max(1e-9, Math.abs(value ?? 0), Math.abs(base ?? 0), RATEISH(value, base) ? 1 : 0);
  const bar = (label: string, x: number | null, cls: string) => x != null && <span className={`tr-bar ${cls}`}><small>{label}</small>
    <i aria-hidden="true"><b style={{ width: `${Math.max(1, (100 * Math.abs(x)) / top)}%` }} /></i><em>{scoreText(x, metric)}</em></span>;
  return <span className="tr-bars">{bar("This run", value, "")}{bar("Base", base, "is-base")}</span>;
}
const RATEISH = (a: number | null, b: number | null) => [a, b].every((x) => x == null || (x >= 0 && x <= 1));

function Work({ job: j }: { job: RunJob }) {
  const state = { running: ["Running", "busy"], succeeded: ["Done", "none"], failed: ["Failed", "bad"], cancelled: ["Stopped", "none"] }[j.state] ?? [j.state, "none"];
  return <a className="tr-row is-work" href={`#/jobs/${encodeURIComponent(j.id)}`}>
    <span className="tr-what"><strong>{j.title}</strong><small>{[j.smoke && "small test first", j.why, j.time?.started && j.time.ended && dur(j.time.ended - j.time.started), j.shared && "shared with another run"].filter(Boolean).join(" · ")}</small></span>
    <span className={`tr-verdict is-${state[1]}`}>{state[0]}</span><span className="tr-cost">{money(j.cost_usd)}</span></a>;
}
