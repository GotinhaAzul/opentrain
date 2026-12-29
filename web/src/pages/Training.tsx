import { useState } from "react";
import type { Job } from "../api";
import { useApp } from "../App";
import { chatHref } from "../place";
import { isLive, metricName, RunJob, runHref, scoreText, type Training, TrainingRun, verdictOf } from "../training";
import { ago, dur, money } from "../ui";
import { useResource } from "../useResource";
import { fillComposer } from "./Composer";
import { LiveRun } from "./LiveRun";
import { how, Notes, Page, RunList, RunRow } from "./RunRows";
import { hasCharts, TrainCharts } from "./trainCharts";

// The chat's training runs, and one of them in full: did it get better, how it trained, what it was made from and each
// piece of work it took with why it belongs.

const SHOWS: [string, (r: TrainingRun) => boolean][] = [
  ["All", () => true], ["Running", isLive], ["Better", (r) => r.score?.verdict === "better"], ["Scored", (r) => !!r.score || r.own_scores.length > 0],
  ["Failed", (r) => r.state === "failed"]];

export default function TrainingPage({ sid, id, data }: { sid: string; id?: string; data?: Training }) {
  const [show, setShow] = useState("All");
  if (!data) return <Page title="Training"><p role="status" className="rv-muted">Loading…</p></Page>;
  const { runs } = data;
  if (id) {
    const run = runs.find((r) => r.id === id);
    return run ? <RunPage key={id} run={run} all={runs} />
      : <Page title="No such training run" back={{ label: "Training", href: chatHref(sid, "training") }}><p className="rv-muted">It may have been removed.</p></Page>;
  }
  const kinds = SHOWS.map(([k, test]) => ({ k, test, n: runs.filter(test).length })).filter((x) => x.k === "All" || x.n > 0 || x.k === show);
  const unscored = runs.filter((r) => r.state === "trained" && !r.own_scores.length).length;
  return (
    <Page title="Training">
      {!runs.length && <p className="rv-muted">No training run yet.</p>}
      {unscored > 0 && <p className="pf-tell">{unscored === runs.length ? "No run here has a recorded score" : `${unscored} finished without a recorded score`}, so nothing says whether {unscored === 1 ? "it" : "they"} helped.{" "}
        <button className="link-ish" onClick={() => fillComposer(
          "Record what each finished training run in this chat scored: write outputs.json beside its results, with the model, the metric, the base's score on the same test, and which way is better. Use only numbers already in its logs or results, and say which runs were never scored.")}>
          Ask the agent to record them</button></p>}
      {kinds.length > 1 && runs.length > 3 && <div className="rv-filters">{kinds.map(({ k, n }) =>
        <button key={k} className={`rv-chip ${show === k ? "on" : ""}`} aria-pressed={show === k} onClick={() => setShow(k)}>{k} {n}</button>)}</div>}
      {runs.length > 0 && <RunList runs={runs.filter(SHOWS.find(([k]) => k === show)![1])} />}
    </Page>
  );
}

const SIDE: Record<string, string> = { better: "Better than the base", worse: "Worse than the base", unclear: "Too close to the base to call", no_base: "The base was not scored on this test" };

function RunPage({ run: r, all }: { run: TrainingRun; all: TrainingRun[] }) {
  const { artifacts } = useApp();
  const job = useResource<Job>(r.main_job ? `/api/job/${encodeURIComponent(r.main_job)}` : null, {
    events: (e) => e.type === "job.updated" && e.data?.id === r.main_job && !!e.data?.state, poll: isLive(r) ? 5000 : false }).data;
  const v = verdictOf(r), parent = all.find((x) => x.id === r.parent), next = all.filter((x) => x.parent === r.id);
  const gpu = Array.isArray(r.gpu) ? r.gpu.join(" or ") : r.gpu;
  const took = r.started && r.ended ? dur(r.ended - r.started) : null;
  const state = { training: "Training", scoring: "Scoring", scored: "Finished", trained: "Finished", failed: "Failed", stopped: "Stopped" }[r.state];
  const compared = (artifacts || []).filter((a) => a.kind === "eval_comparison" && a.session_id === r.chat && r.models.some((m) => a.title.startsWith(`${m.name} vs `)));
  const settings: [string, string][] = [["Method", r.script ? "The agent's own script" : how(r)], ["Started from", r.base_model || ""],
    ["Made", r.models.map((m) => m.name).join(", ")], ["Ran on", [gpu, r.where].filter(Boolean).join(", ")],
    ...Object.entries(r.settings).map(([k, x]): [string, string] => [k.replace(/_/g, " "), String(x)])];
  return (
    <Page title={r.title} back={{ label: "Training", href: chatHref(r.chat, "training") }}>
      <p className="pf-facts">
        <b className={`tr-verdict is-${r.score || isLive(r) || r.state === "failed" ? v.tone : "none"}`}>{r.score ? v.text : state}</b>
        {isLive(r) ? r.detail && <span>{r.detail}</span> : <><span>{ago(r.ended)}</span>{took && <span>took {took}</span>}</>}
        <span>{money(r.cost_usd)}{r.cost_estimated ? ", part of it an estimate" : ""}</span>
        {parent && <span>continues <a href={runHref(parent)}>{parent.title}</a></span>}
      </p>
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
      {!r.scores.length && !r.own_scores.length && r.state === "trained" && <p className="rv-muted">No score was recorded for this run.</p>}
      {r.error && <pre className="err small tr-error">{r.error}</pre>}
      {job?.state === "running" ? <LiveRun job={job} /> : job && hasCharts(job) && <section><h2>How it trained</h2><TrainCharts job={job} /></section>}
      <Notes about={[{ kind: "run", id: r.id }, ...r.models.map((m) => ({ kind: "model" as const, id: m.name }))]} also={compared} />
        <section><h2>Made from</h2><div className="rv-card tr-facts"><dl>
          {r.data.length === 0 && <><dt>Data</dt><dd className="rv-muted">Not recorded</dd></>}
          {r.data.map((d) => <Fact key={d.name} k="Data">{d.kind === "dataset" ? <a href={chatHref(r.chat, "data", d.name)}>{d.name}</a> : <span className="mono">{d.name}</span>}</Fact>)}
          {settings.filter(([, x]) => x).map(([k, x]) => <Fact key={k} k={k}>{x}</Fact>)}
        </dl></div></section>
        <section><h2>What it took</h2><div className="rv-card tr-list">{r.jobs.map((j) => <Work key={j.id} job={j} />)}</div></section>
      {next.length > 0 && <section><h2>Continued by</h2><div className="rv-card tr-list">{next.map((x) => <RunRow key={x.id} run={x} />)}</div></section>}
    </Page>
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
