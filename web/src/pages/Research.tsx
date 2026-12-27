import { api, Job, ResearchQuestion } from "../api";
import { dur, toastError, useNow } from "../ui";

// OpenTrain's research (`recipe design`) while it runs. Its tool call returns at once, so the chat used to show it as
// a finished step while the team read for half an hour. These views say plainly that it is still running, how far it
// is, and that plans and training wait for its recipe. Everything comes from the job's own record (`research`),
// never from what a model wrote.

export const isResearch = (j: Job) => !!j.recipe_design;

/** The chat's research job that is running, if one is. */
export function runningResearch(jobs: Job[], sid?: string | null): Job | undefined {
  return sid ? jobs.find((j) => isResearch(j) && j.state === "running" && (j.chat_id ?? j.session_id) === sid) : undefined;
}

function counts(job: Job) {
  const qs = job.research?.questions || [];
  return { qs, done: qs.filter((q) => q.state === "done" || q.state === "failed").length };
}

function useElapsed(job: Job) {
  const running = job.state === "running";
  const now = useNow(running);
  const start = job.time?.started || job.time?.created || now;
  return dur(Math.max(0, (job.time?.ended ?? now) - start)) || "0s";
}

const ENDED: Record<string, string> = { succeeded: "Research finished", failed: "Research failed", cancelled: "Research stopped" };

function stop(job: Job) {
  api.post(`/api/job/${job.id}/cancel`).catch(toastError);
}

function mark(q: ResearchQuestion) {
  return q.state === "done" ? "✓" : q.state === "failed" ? "✗" : "⋯";
}

/** In the conversation, where `recipe design` was called: the research as a running job, not a finished step. */
export function ResearchCard({ job }: { job: Job }) {
  const running = job.state === "running";
  const elapsed = useElapsed(job);
  const { qs, done } = counts(job);
  const said = job.research?.said;
  return (
    <section className={`research-card ${running ? "on" : job.state}`} aria-label={running ? "OpenTrain is researching" : ENDED[job.state] || "Research"}>
      <header>
        <span className={`live-dot ${running ? "on" : job.state === "failed" ? "warn" : ""}`} aria-hidden="true" />
        <b>{running ? "OpenTrain is researching" : ENDED[job.state] || "Research"}</b>
        <span className="research-time">{elapsed}</span>
        {running && <button type="button" className="btn sm ghost" disabled={job.detail === "cancelling"}
          onClick={() => stop(job)}>{job.detail === "cancelling" ? "Stopping…" : "Stop"}</button>}
      </header>
      {running && <p className="research-now">{said ? `${said[0].toUpperCase()}${said.slice(1)}` : "Starting"}
        {qs.length > 0 && <span> · {done} of {qs.length} questions answered</span>}</p>}
      {running && <p className="research-wait">Plans and training wait for its recipe. The agent picks up when it is filed.</p>}
      {!running && job.state !== "succeeded" && job.error && <p className="research-wait">{job.error.slice(0, 200)}</p>}
    </section>
  );
}

/** Above the message box while the agent waits: the chat is not idle, it is waiting for the research. */
export function ResearchWaiting({ job }: { job: Job }) {
  const elapsed = useElapsed(job);
  const { qs, done } = counts(job);
  return (
    <div className="working research-waiting" role="status" aria-live="polite">
      <span className="working-dot" aria-hidden="true" />
      <div className="working-main"><div><b>Waiting for OpenTrain's research</b><span className="faint"> · {elapsed}
        {qs.length > 0 ? ` · ${done} of ${qs.length} questions answered` : job.research?.said ? ` · ${job.research.said}` : ""}</span></div></div>
    </div>
  );
}

/** In Live: what the research is doing this minute, question by question. */
export function ResearchLive({ job }: { job: Job }) {
  const elapsed = useElapsed(job);
  const r = job.research || {};
  const { qs, done } = counts(job);
  return (
    <section className="live-recipe research-live" aria-label="OpenTrain is researching">
      <p className="live-status"><span className="live-dot on" aria-hidden="true" />
        <span className="live-status-what"><b>OpenTrain is researching</b> · {elapsed}</span>
        <span className="live-status-side">{qs.length ? `${done} of ${qs.length} answered` : ""}{r.reads ? ` · ${r.reads} reads` : ""}</span></p>
      <p className="research-now">{r.said ? `${r.said[0].toUpperCase()}${r.said.slice(1)}` : "Starting"}. Plans and training wait for its recipe.</p>
      {qs.length > 0 && <ul className="live-recipe-list research-questions">
        {qs.map((q) => (
          <li key={q.id} className={`live-recipe-${q.state === "done" ? "completed" : q.state === "failed" ? "error" : "running"}`} title={q.question}>
            <span className="live-recipe-mark" aria-hidden="true">{mark(q)}</span>
            <span className="research-q"><span>{q.question}</span>
              {q.state === "working" && q.last && <small>{q.last}</small>}</span>
          </li>
        ))}
      </ul>}
      {r.recipe?.last && <p className="research-now faint">Recipe agent: {r.recipe.last}</p>}
    </section>
  );
}
