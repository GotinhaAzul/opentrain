import { metricName, plural, runHref, scoreText, type Verdict } from "../training";
import { ago, Empty } from "../ui";
import { useResource } from "../useResource";

// Every test the project has run, each with the models scored on it side by side. Models share a table only when they
// ran the same rows with the same grader (the server decides), so the order in a table means something.

type Test = { id: string; dataset: string; split?: string; slice?: string | null; metric: string; higher_is_better: boolean | null; graded: number | null; at: number;
  models: { name: string; shown: string; eval: string; value: number | null; at: number; graded: number | null; untrained: boolean; run: string | null; verdict: Verdict | null }[] };

const WORD: Record<Verdict, string> = { better: "Better", worse: "Worse", unclear: "No clear change", no_base: "" };

export default function Evaluations() {
  const { data, error, reload } = useResource<Test[]>("/api/evaluations", { events: (e) => e.type === "job.updated" && !!e.data?.state && e.data.state !== "running", poll: 60000 });
  return (
    <div className="rv-page"><div className="rv-wrap">
      <header className="rv-head tr-head"><h1>Evaluations</h1><a className="rv-btn" href="#/tasks">Coding tasks</a></header>
      {error && !data && <p role="alert">Couldn’t load the evaluations. <button className="rv-btn" onClick={reload}>Retry</button></p>}
      {!data && !error && <p role="status" className="rv-muted">Loading evaluations…</p>}
      {data?.length === 0 && <div className="rv-card"><Empty title="Nothing scored yet">When a model is scored, it shows here beside every other model that took the same test.</Empty></div>}
      {data?.map((t) => <TestCard key={t.id} test={t} />)}
    </div></div>
  );
}

function TestCard({ test: t }: { test: Test }) {
  const up = t.higher_is_better !== false ? 1 : -1;
  const models = [...t.models].sort((a, b) => ((b.value ?? -Infinity * up) - (a.value ?? -Infinity * up)) * up);
  const top = Math.max(1e-9, ...models.map((m) => Math.abs(m.value ?? 0)), models.every((m) => (m.value ?? 0) >= 0 && (m.value ?? 0) <= 1) ? 1 : 0);
  const judged = models.some((m) => m.verdict || m.run);
  return (
    <section>
      <div className="tr-head"><h2>{t.dataset}{t.slice === "final" ? " · final test" : t.slice ? ` · ${t.slice}` : ""}</h2>
        <a className="rv-small" href={`#/grid/${encodeURIComponent(t.dataset)}`}>See the rows</a></div>
      <p className="rv-muted rv-small">{metricName(t.metric)}{t.higher_is_better === false ? ", lower is better" : ""} · {t.graded ?? "?"} graded · {plural(models.length, "model")}</p>
      <div className="rv-card tr-list">{models.map((m) => (
        <div key={m.eval} className={`tr-row is-eval${judged ? "" : " is-plain"}`}>
          <a className="tr-what" href={`#/evals/${encodeURIComponent(m.eval)}`}><strong title={m.name}>{m.shown}</strong>
            <small>{m.untrained ? "base model" : "scored"} {ago(m.at)}</small></a>
          <span className={`tr-bar${m.untrained ? " is-base" : ""}`}><i aria-hidden="true"><b style={{ width: `${m.value == null ? 0 : Math.max(1, (100 * Math.abs(m.value)) / top)}%` }} /></i><em>{scoreText(m.value, t.metric)}</em></span>
          {judged && <><span className={`tr-verdict is-${m.verdict === "better" ? "good" : m.verdict === "worse" ? "bad" : "none"}`}>{m.verdict ? WORD[m.verdict] : ""}</span>
          {m.run ? <a className="tr-cost" href={runHref(m.run)}>Its run →</a> : <span className="tr-cost" />}</>}
        </div>))}</div>
    </section>
  );
}
