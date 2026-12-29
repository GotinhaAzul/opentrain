import type { ReactNode } from "react";
import type { Job } from "../api";
import type { Artifact } from "./Artifacts";
import { useApp } from "../App";
import { isLive, metricName, modelOf, runHref, scoreText, TrainingRun, verdictOf } from "../training";
import { ago, dur, money, pct, Progress } from "../ui";
import { METHOD } from "./Climb";
import { measured, Outcome } from "./Experiment";

// Rows of the platform beside a chat: training runs, pieces of work, and the pages the agent wrote.

export function VerdictTag({ run }: { run: TrainingRun }) {
  const v = verdictOf(run);
  if (run.state === "trained" && v.tone === "none") return <span className="tr-verdict" />;  // the page says once that nothing was scored
  return <span className={`tr-verdict is-${v.tone}`}>{v.text}</span>;
}

/** Its score beside the base's, on one line. A score a script gave itself says so. */
export function ScoreLine({ run }: { run: TrainingRun }) {
  const s = run.score, own = run.own_scores[0];
  if (s) return <span className="tr-score"><b>{scoreText(s.value, s.metric)}</b>
    <small>{metricName(s.metric)}{s.base != null && `, base ${scoreText(s.base, s.metric)}`}</small></span>;
  if (own) return <span className="tr-score"><b>{scoreText(own.value, own.metric)}</b>
    <small>{metricName(own.metric)}{own.base != null && `, base ${scoreText(own.base, own.metric)}`} · by its own script</small></span>;
  return <span className="tr-score is-none">{isLive(run) && run.progress != null ? pct(run.progress) : ""}</span>;
}

export const how = (r: TrainingRun) => (r.script ? "own script" : METHOD[r.method || ""] || r.method || "training");

export function RunRow({ run }: { run: TrainingRun }) {
  const model = modelOf(run);
  return (
    <a className="tr-row" href={runHref(run)}>
      <span className="tr-what">
        <strong>{run.title}</strong>
        <small>{[how(run), model && `made ${model}`, isLive(run) ? "running now" : ago(run.ended || run.started)].filter(Boolean).join(" · ")}</small>
        {isLive(run) && run.progress != null && <Progress value={run.progress} />}
      </span>
      <ScoreLine run={run} />
      <VerdictTag run={run} />
      <span className="tr-cost">{money(run.cost_usd)}</span>
    </a>
  );
}

export const RunList = ({ runs }: { runs: TrainingRun[] }) => <div className="rv-card tr-list">{runs.map((r) => <RunRow key={r.id} run={r} />)}</div>;

/** Pieces of work, one line each; a line opens its log. */
export function WorkRows({ work }: { work: Job[] }) {
  return <div className="rv-card tr-list">{work.map((j) => (
    <a key={j.id} className="tr-row is-other" href={`#/jobs/${encodeURIComponent(j.id)}`}>
      <span className="tr-what"><strong>{j.title}</strong><small>{[ago(j.time?.ended || j.time?.created),
        j.time?.started && j.time.ended ? dur(j.time.ended - j.time.started) : ""].filter(Boolean).join(" · ")}</small>
        {["eval", "sample"].includes(j.kind) && measured(j) && <small><Outcome job={j} /></small>}</span>
      <span className={`tr-verdict is-${j.state === "failed" ? "bad" : j.state === "running" ? "busy" : "none"}`}>
        {{ running: "Running", succeeded: "Done", failed: "Failed", cancelled: "Stopped" }[j.state] ?? j.state}</span>
      <span className="tr-cost">{money(j.cost_usd)}</span>
    </a>
  ))}</div>;
}

/** The pages the agent wrote about one thing: a training run, a version or a dataset. */
export function Notes({ about, also = [] }: { about: { kind: "run" | "model" | "dataset"; id: string }[]; also?: Artifact[] }) {
  const { artifacts } = useApp();
  const mine = (artifacts || []).filter((a) => about.some((x) => a.about?.kind === x.kind && a.about.id === x.id));
  const all = [...mine, ...also.filter((a) => !mine.some((m) => m.id === a.id))];
  if (!all.length) return null;
  return <section><h2>Notes</h2><NoteRows notes={all} /></section>;
}

export const NoteRows = ({ notes }: { notes: Artifact[] }) => <div className="rv-card tr-list">{notes.map((a) => (
  <a key={a.id} className="tr-row is-note" href={`#/a/${encodeURIComponent(a.id)}`}>
    <span className="tr-what"><strong>{a.title}</strong>{a.summary && <small>{a.summary}</small>}</span>
    <span className="tr-cost">{ago(a.created)}</span>
  </a>))}</div>;

/** One page of the platform: its name, and the way back when it is one thing out of a list. */
export function Page({ title, back, side, children }: { title?: string; back?: { label: string; href: string }; side?: ReactNode; children: ReactNode }) {
  return <div className="pf-page">
    {(title || back) && <header className="pf-head">
      {back && <a className="pf-back" href={back.href}>← {back.label}</a>}
      {title && <div className="tr-head"><h1>{title}</h1>{side}</div>}
    </header>}
    {children}
  </div>;
}
