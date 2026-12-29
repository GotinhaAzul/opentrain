import type { ReactNode } from "react";
import type { Artifact } from "./Artifacts";
import { useApp } from "../App";
import { bestRun, isLive, metricName, modelOf, OtherWork, ownWord, plural, runHref, scoreText, Training, TrainingRun, verdictOf } from "../training";
import { ago, dur, money, pct, Progress } from "../ui";
import { METHOD } from "./Climb";
import { fillComposer } from "./Composer";

// Training runs as rows, and the four answers above them. Home, the Training page and a chat's Live all draw these.

export function VerdictTag({ run }: { run: TrainingRun }) {
  const v = verdictOf(run);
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

export function RunRow({ run, goal }: { run: TrainingRun; goal?: string }) {
  const model = modelOf(run);
  return (
    <a className="tr-row" href={runHref(run.id)}>
      <span className="tr-what">
        <strong>{run.title}</strong>
        <small>{[goal, how(run), model && `made ${model}`, isLive(run) ? "running now" : ago(run.ended || run.started)].filter(Boolean).join(" · ")}</small>
        {isLive(run) && run.progress != null && <Progress value={run.progress} />}
      </span>
      <ScoreLine run={run} />
      <VerdictTag run={run} />
      <span className="tr-cost">{money(run.cost_usd)}</span>
    </a>
  );
}

export function RunList({ runs, goalOf, children }: { runs: TrainingRun[]; goalOf?: (chat: string) => string | undefined; children?: ReactNode }) {
  return <div className="rv-card tr-list">{runs.map((r) => <RunRow key={r.id} run={r} goal={goalOf?.(r.chat)} />)}{children}</div>;
}

/** Work that belongs to no training run: data building, scoring a base model, checks, imports. */
export function OtherRows({ work }: { work: OtherWork[] }) {
  return <div className="rv-card tr-list">{work.map((j) => (
    <a key={j.id} className="tr-row is-other" href={`#/jobs/${encodeURIComponent(j.id)}`}>
      <span className="tr-what"><strong>{j.title}</strong><small>{[ago(j.time?.ended || j.time?.created),
        j.time?.started && j.time.ended ? dur(j.time.ended - j.time.started) : ""].filter(Boolean).join(" · ")}</small></span>
      <span className={`tr-verdict is-${j.state === "failed" ? "bad" : j.state === "running" ? "busy" : "none"}`}>
        {{ running: "Running", succeeded: "Done", failed: "Failed", cancelled: "Stopped" }[j.state] ?? j.state}</span>
      <span className="tr-cost">{money(j.cost_usd)}</span>
    </a>
  ))}</div>;
}

export function Answer({ q, a, note, tone, href }: { q: string; a: ReactNode; note?: ReactNode; tone?: string; href?: string }) {
  const body = <><small>{q}</small><b className={tone ? `is-${tone}` : ""}>{a}</b>{note && <span>{note}</span>}</>;
  return href ? <a className="answer" href={href}>{body}</a> : <div className="answer">{body}</div>;
}

/** What a goal comes to, first thing in Live: what is happening, is it better, the best model, the cost. Each is worked
 *  out from the records, so it is right even when the agent wrote nothing. `spent`: the
 *  number the header shows. */
export function GoalAnswers({ data, now, waiting, spent }: { data: Training; now?: string; waiting: boolean; spent: number }) {
  const { runs } = data;
  const best = bestRun(runs);
  const latest = runs.find((r) => r.score) ?? null;
  const live = runs.find(isLive);
  const unscored = runs.filter((r) => r.state === "trained" && !r.own_scores.length).length;
  const v = latest && verdictOf(latest);
  const own = latest ? null : runs.find((r) => r.own_scores.length) ?? null;
  const about = best ?? latest ?? own;
  return (
    <section className="answers" aria-label="Where this goal stands">
      <Answer q="Now" tone={waiting ? "warn" : live || now ? "busy" : ""} a={waiting ? "Waiting for you" : live ? verdictOf(live).text : now || "Nothing running"}
        note={live ? `${live.title}${live.progress != null ? ` · ${pct(live.progress)}` : ""}` : runs.length ? plural(runs.length, "training run") : "No training yet"}
        href={live && runHref(live.id)} />
      <Answer q="Is it better?" tone={v?.tone} a={best ? "Yes" : v ? v.text : own ? ownWord(own.own_scores[0]) : "Not known"}
        note={about ? <ScoreWords run={about} /> : unscored ? `${unscored} trained, no score recorded` : "Nothing scored yet"}
        href={about ? runHref(about.id) : undefined} />
      <Answer q="Best model" a={best ? modelOf(best) || best.title : "None yet"} note={best ? best.title : latest ? "None beat the base" : own ? "No score OpenTrain checked" : undefined}
        href={best ? runHref(best.id) : undefined} />
      <Answer q="Cost so far" a={money(spent)} note={runs.length ? `${money(runs.reduce((n, r) => n + r.cost_usd, 0))} on training runs` : undefined} />
      {unscored > 0 && !latest && !live && <button className="answers-ask" onClick={() => fillComposer(
        "Record what each finished training run in this chat scored: write outputs.json beside its results, with the model, the metric, the base's score on the same test, and which way is better. Use only numbers already measured.")}>
        Ask the agent to record the scores</button>}
    </section>
  );
}

const ScoreWords = ({ run }: { run: TrainingRun }) => {
  const s = run.score ?? run.own_scores[0];
  return <>{scoreText(s.value, s.metric)} {metricName(s.metric)}{s.base != null && `, base ${scoreText(s.base, s.metric)}`}{!run.score && ", by its own script"}</>;
};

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
