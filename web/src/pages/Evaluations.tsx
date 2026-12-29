import type { Job } from "../api";
import { metricName, plural, scoreText, type Verdict } from "../training";
import { ago } from "../ui";
import { useResource } from "../useResource";
import type { Artifact } from "./Artifacts";
import { ChatMetrics } from "./ChatMetrics";
import { NoteRows, Page, WorkRows } from "./RunRows";

// What this chat scored. The agent's own reports first, then each test with its models side by side. Models share a
// table only when they ran the same rows with the same grader (the server decides), so its order means something.

type Test = { id: string; dataset: string; split?: string; slice?: string | null; metric: string; higher_is_better: boolean | null; graded: number | null; at: number;
  models: { name: string; shown: string; eval: string; value: number | null; at: number; graded: number | null; untrained: boolean; run: string | null; verdict: Verdict | null }[] };

const WORD: Record<Verdict, string> = { better: "Better", worse: "Worse", unclear: "No clear change", no_base: "" };

export function useTests(sid: string, on: boolean) {
  return useResource<Test[]>(on ? `/api/evaluations?session=${encodeURIComponent(sid)}` : null,
    { events: (e) => e.type === "job.updated" && !!e.data?.state && e.data.state !== "running", poll: 60000 }).data;
}

export default function Evaluations({ sid, tests, pages, work }: { sid: string; tests: Test[]; pages: Artifact[]; work: Job[] }) {
  return (
    <Page title="Evaluations">
      {pages.length > 0 && <section><h2>Reports</h2><NoteRows notes={pages} /></section>}
      <ChatMetrics sid={sid} />
      {tests.map((t) => <TestCard key={t.id} test={t} />)}
      {work.length > 0 && <section><h2>Scoring runs</h2><WorkRows work={work} /></section>}
      {!pages.length && !tests.length && !work.length && <p className="rv-muted">Nothing scored yet.</p>}
    </Page>
  );
}

function TestCard({ test: t }: { test: Test }) {
  const up = t.higher_is_better !== false ? 1 : -1;
  const models = [...t.models].sort((a, b) => ((b.value ?? -Infinity * up) - (a.value ?? -Infinity * up)) * up);
  const top = Math.max(1e-9, ...models.map((m) => Math.abs(m.value ?? 0)), models.every((m) => (m.value ?? 0) >= 0 && (m.value ?? 0) <= 1) ? 1 : 0);
  const judged = models.some((m) => m.verdict && WORD[m.verdict]);
  return (
    <section>
      <div className="tr-head"><h2>{t.dataset}{t.slice === "final" ? " · final test" : t.slice ? ` · ${t.slice}` : ""}</h2>
        <a className="rv-small" href={`#/grid/${encodeURIComponent(t.dataset)}`}>See the rows</a></div>
      <p className="rv-muted rv-small">{metricName(t.metric)}{t.higher_is_better === false ? ", lower is better" : ""} · {t.graded ?? "?"} graded · {plural(models.length, "model")}</p>
      <div className="rv-card tr-list">{models.map((m) => (
        <a key={m.eval} className={`tr-row is-eval${judged ? "" : " is-plain"}`} href={`#/evals/${encodeURIComponent(m.eval)}`}>
          <span className="tr-what"><strong title={m.name}>{m.shown}</strong><small>{m.untrained ? "base model" : "scored"} {ago(m.at)}</small></span>
          <span className={`tr-bar${m.untrained ? " is-base" : ""}`}><i aria-hidden="true"><b style={{ width: `${m.value == null ? 0 : Math.max(1, (100 * Math.abs(m.value)) / top)}%` }} /></i><em>{scoreText(m.value, t.metric)}</em></span>
          {judged && <span className={`tr-verdict is-${m.verdict === "better" ? "good" : m.verdict === "worse" ? "bad" : "none"}`}>{m.verdict ? WORD[m.verdict] : ""}</span>}
        </a>))}</div>
    </section>
  );
}
