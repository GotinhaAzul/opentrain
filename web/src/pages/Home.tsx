import { useApp } from "../App";
import { bestRun, costOf, isLive, modelOf, plural, useTraining, verdictOf } from "../training";
import { ago, money } from "../ui";
import { useModels } from "./Climb";
import { Dock } from "./Dock";
import ModelsHome, { Attention, useAttention } from "./ModelsHome";
import { displayTitle } from "./names";
import { Answer, NoteRows, RunList } from "./RunRows";
import { useGoals } from "./Training";

// Home: what needs you, what is running, what got better and what it all cost, then every goal with where it stands.
// A project where nothing has happened yet opens on the ways to start instead.

export default function Home() {
  const { sessions, jobs, artifacts } = useApp();
  const { data, error, reload } = useTraining();
  const models = useModels().data?.models;
  const waiting = useAttention();
  const goalOf = useGoals();
  const chats = sessions.filter((s) => !s.parent_id);
  if (error && !data) return <div className="rv-page"><div className="rv-wrap"><p role="alert">Couldn’t load this project. <button className="rv-btn" onClick={reload}>Retry</button></p></div></div>;
  if (!data) return <div className="rv-page"><div className="rv-wrap"><p role="status" className="rv-muted">Loading…</p></div></div>;
  if (!data.runs.length && !data.other.length) return <ModelsHome start />;

  const running = jobs.filter((j) => j.state === "running").length;
  const live = data.runs.filter(isLive), scored = data.runs.filter((r) => r.score);
  const better = data.runs.filter((r) => r.score?.verdict === "better");
  const needs = waiting.decisions.length + waiting.chats.length;
  const goals = chats.map((s) => {
    const runs = data.runs.filter((r) => r.chat === s.id), other = data.other.filter((o) => o.chat === s.id);
    return { s, runs, best: bestRun(runs), cost: costOf({ runs, other, at: 0 }), last: runs[0] };
  }).slice(0, 8);
  const notes = (artifacts || []).filter((a) => a.kind !== "canonical_plan").slice(0, 4);
  return (
    <div className="rv-page"><div className="rv-wrap">
      <header className="rv-head"><h1>Home</h1></header>
      <section className="answers" aria-label="This project at a glance">
        <Answer q="Running" a={running || "Nothing"} tone={running ? "busy" : ""} note={live.length ? plural(live.length, "training run") : running ? "no training run" : undefined} href={running ? "#/training" : undefined} />
        <Answer q="Got better" a={scored.length ? `${better.length} of ${scored.length}` : "Not known"} tone={better.length ? "good" : ""}
          note={scored.length ? "scored training runs" : `${plural(data.runs.length, "training run")}, none with a checked score`} href="#/training" />
        <Answer q="Needs you" a={needs || "Nothing"} tone={needs ? "warn" : ""} />
        <Answer q="Cost so far" a={money(costOf(data))} note={`${money(data.runs.reduce((n, r) => n + r.cost_usd, 0))} on training runs`} />
      </section>
      <Attention {...waiting} />
      <section><div className="tr-head"><h2>Latest training</h2>{data.runs.length > 5 && <a className="rv-small" href="#/training">All {data.runs.length}</a>}</div>
        {data.runs.length ? <RunList runs={[...live, ...data.runs.filter((r) => !isLive(r))].slice(0, 5)} goalOf={goalOf} /> : <p className="rv-muted">No training run yet.</p>}</section>
      {goals.length > 0 && <section><h2>Goals</h2><div className="rv-card tr-list">{goals.map(({ s, runs, best, cost, last }) => (
        <a key={s.id} className="tr-row is-goal" href={`#/c/${encodeURIComponent(s.id)}`}>
          <span className="tr-what"><strong>{displayTitle(s.title, "Untitled chat")}</strong>
            <small>{[runs.length ? plural(runs.length, "training run") : "no training yet", best && `best ${modelOf(best) || best.title}`, ago(s.time?.updated ?? s.time?.created)].filter(Boolean).join(" · ")}</small></span>
          {last ? <span className={`tr-verdict is-${best ? "good" : verdictOf(last).tone}`}>{best ? "Better" : verdictOf(last).text}</span> : <span className="tr-verdict is-none" />}
          <span className="tr-cost">{money(cost)}</span></a>))}</div></section>}
      {notes.length > 0 && <section><div className="tr-head"><h2>Notes</h2><a className="rv-small" href="#/a">All notes</a></div><NoteRows notes={notes} /></section>}
    </div><Dock models={models ?? []} about="" /></div>
  );
}
