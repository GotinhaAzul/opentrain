import type { ReactNode } from "react";
import type { Job } from "../api";
import type { Artifact } from "./Artifacts";
import { useApp } from "../App";
import { apart, isLive, metricName, modelOf, runHref, scoreText, TrainingRun, verdictOf } from "../training";
import { ago, dur, money, pct, Progress } from "../ui";
import { METHOD } from "./Climb";
import { measured, Outcome } from "./Experiment";
import { looksWrong } from "./JobLog";
import { Spark } from "./kit";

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

/** Method and framework, as a person says it: "SFT with TRL". */
export const how = (r: TrainingRun) => [METHOD[r.method || ""] || r.method || "Training", r.framework && `with ${r.framework.name}`].filter(Boolean).join(" ");

export function RunRow({ run, among = [] }: { run: TrainingRun; among?: TrainingRun[] }) {
  const model = modelOf(run), differs = apart(run, among), t = run.trend;
  return (
    <a className="tr-row is-run" href={runHref(run)}>
      <span className="tr-what">
        <strong title={run.title}>{run.title}</strong>
        <small>{[how(run), differs, model && `made ${model}`, isLive(run) ? "running now" : ago(run.ended || run.started)].filter(Boolean).join(" · ")}</small>
        {isLive(run) && run.progress != null && <Progress value={run.progress} />}
        <ScoreLine run={run} />
      </span>
      {t ? <Spark points={t.points} label={`${t.of} from ${+t.first.toPrecision(3)} to ${+t.last.toPrecision(3)}`} /> : <span className="kt-spark" />}
      <VerdictTag run={run} />
      <span className="tr-cost">{money(run.cost_usd)}</span>
    </a>
  );
}

export const RunList = ({ runs, among = runs }: { runs: TrainingRun[]; among?: TrainingRun[] }) => <div className="rv-card tr-list">{runs.map((r) => <RunRow key={r.id} run={r} among={among} />)}</div>;

/** Pieces of work, one line each; a line opens its log. `runOf`: the training run each was for, when it was for one. */
export function WorkRows({ work, runOf }: { work: Job[]; runOf?: Map<string, string> }) {
  return <div className="rv-card tr-list">{work.map((j) => (
    <a key={j.id} className="tr-row is-other" href={`#/jobs/${encodeURIComponent(j.id)}`}>
      <span className="tr-what"><strong title={j.title}>{j.title}</strong><small>{[workKind(j), runOf?.get(j.id) !== j.title && runOf?.get(j.id) && `for ${runOf.get(j.id)}`, ago(j.time?.ended || j.time?.created),
        j.time?.started && j.time.ended ? dur(j.time.ended - j.time.started) : ""].filter(Boolean).join(" · ")}</small>
        {["eval", "sample"].includes(j.kind) && measured(j) && <small><Outcome job={j} /></small>}
        {j.state === "failed" && j.error && <small className="err" title={j.error}>{errorLine(j.error)}</small>}</span>
      <span className={`tr-verdict is-${j.state === "failed" ? "bad" : j.state === "running" ? "busy" : "none"}`}>
        {{ running: "Running", succeeded: "", failed: "Failed", cancelled: "Stopped" }[j.state] ?? j.state}</span>
      <span className="tr-cost">{j.cost_usd ? money(j.cost_usd) : ""}</span>
    </a>
  ))}</div>;
}

/** The line of an error that says what went wrong: the last one that looks like an error, else the first. */
const errorLine = (e: string) => { const lines = e.trim().split("\n").map((x) => x.trim()).filter(Boolean); return [...lines].reverse().find(looksWrong) ?? lines[0]; };

const KINDS: Record<string, string> = { train: "Training", eval: "Scoring", sample: "Attempts", command: "Script", subagent: "Subagent", prove: "Task checks", generate: "Data generation", teach: "Teacher answers", mine: "Task mining", research: "Research" };
/** What sort of work it was, in a word. */
export const workKind = (j: Pick<Job, "kind">) => KINDS[j.kind] ?? j.kind[0].toUpperCase() + j.kind.slice(1).replace(/_/g, " ");

/** The pages the agent wrote about one thing: a training run, a version or a dataset. */
export function Notes({ about, also = [] }: { about: { kind: "run" | "model" | "dataset"; id: string }[]; also?: Artifact[] }) {
  const { artifacts } = useApp();
  const mine = (artifacts || []).filter((a) => about.some((x) => a.about?.kind === x.kind && a.about.id === x.id));
  const all = [...mine, ...also.filter((a) => !mine.some((m) => m.id === a.id))];
  if (!all.length) return null;
  return <section><h2>Notes</h2><NoteRows notes={all} /></section>;
}

export const NoteRows = ({ notes, kinds }: { notes: Artifact[]; kinds?: boolean }) => <div className="rv-card tr-list">{notes.map((a) => (
  <a key={a.id} className="tr-row is-note" href={`#/a/${encodeURIComponent(a.id)}`}>
    <span className="tr-what"><strong title={a.title}>{a.title}</strong>{a.summary && <small className="is-two">{a.summary}</small>}
      {a.decision && !a.decision.chosen && <small className="tr-asks">Needs your answer: {a.decision.question}</small>}</span>
    <span className="tr-cost">{kinds && <>{noteKind(a)}<br /></>}{ago(a.created)}</span>
  </a>))}</div>;

/** Which of a chat's pages a note is: what it is about, not which template it was written with. */
export const noteKind = (a: Artifact) => (a.kind === "recipe_design" ? "Recipe" : a.tab === "data" ? "Data" : a.tab === "metrics" ? "Scores" : a.tab === "runs" ? "Training" : "Findings");

/** One page of the platform: its name, where it stands (`pill`), a line under it (`sub`) or its facts and tabs (`under`), and
 *  the way back when it is one thing out of a list. */
export function Page({ title, sub, pill, under, back, side, children }: { title?: string; sub?: ReactNode; pill?: ReactNode; under?: ReactNode; back?: { label: string; href: string };
  side?: ReactNode; children: ReactNode }) {
  return <div className="pf-page">
    {(title || back) && <header className="pf-head">
      {back && <a className="pf-back" href={back.href}>← {back.label}</a>}
      {title && <div className="tr-head"><h1>{title}</h1>{pill}{side}</div>}
      {sub && <p className="pf-sub">{sub}</p>}
      {under}
    </header>}
    {children}
  </div>;
}
