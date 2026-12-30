import type { Job } from "../api";
import { metricName, plural, scoreText, type TrainingRun, type Verdict } from "../training";
import { ago, NotLoaded } from "../ui";
import { useResource } from "../useResource";
import type { Artifact } from "./Artifacts";
import { ChatMetrics } from "./ChatMetrics";
import { NoteRows, Page, WorkRows } from "./RunRows";

// What this chat scored. Each test with its models side by side, then the agent's reports. Models share a
// table only when they ran the same rows with the same grader (the server decides), so its order means something.

type Test = { id: string; dataset: string; split?: string; slice?: string | null; metric: string; higher_is_better: boolean | null; graded: number | null; at: number;
  models: { name: string; shown: string; eval: string; value: number | null; at: number; graded: number | null; untrained: boolean; run: string | null; verdict: Verdict | null;
    /** The base its verdict is about: two runs on one test can start from two models. */ base?: number | null; base_eval?: string | null }[] };

const WORD: Record<Verdict, string> = { better: "Better", worse: "Worse", unclear: "No clear change", no_base: "", practice: "" };

export function useTests(sid: string, on: boolean) {
  return useResource<Test[]>(on ? `/api/evaluations?session=${encodeURIComponent(sid)}` : null,
    { events: (e) => e.type === "job.updated" && !!e.data?.state && e.data.state !== "running", poll: 60000 });
}

export default function Evaluations({ sid, tests, error, pages, work, runs }: { sid: string; tests: Test[]; error?: Error | null; pages: Artifact[]; work: Job[]; runs: TrainingRun[] }) {
  return (
    <Page title="Evaluations" sub={[tests.length && plural(tests.length, "test"), work.length && plural(work.length, "scoring run")].filter(Boolean).join(" · ")}>
      {error && <NotLoaded what="the scores" error={error} />}
      {tests.map((t) => <TestCard key={t.id} test={t} runs={runs} />)}
      <ChatMetrics sid={sid} />
      {pages.length > 0 && <section><h2>Reports</h2><NoteRows notes={pages} /></section>}
      {work.length > 0 && <section><h2>Scoring runs</h2><WorkRows work={work} /></section>}
      {!error && !pages.length && !tests.length && !work.length && <p className="rv-muted">Nothing scored yet.</p>}
    </Page>
  );
}

/** One test and every model that took it, best first. The untrained model's score is a line through all the bars, so
 *  above it or below it is seen before any number is read. */
function TestCard({ test: t, runs }: { test: Test; runs: TrainingRun[] }) {
  const up = t.higher_is_better === false ? -1 : 1, scored = t.models.filter((m) => m.value != null);
  const models = [...scored.sort((a, b) => (b.value! - a.value!) * up), ...t.models.filter((m) => m.value == null)];
  // one unit for the whole card: percentages with points between them, or the plain number to the same length
  const percent = scored.some((m) => scoreText(m.value, t.metric).endsWith("%")), rate = scored.every((m) => m.value! >= 0 && m.value! <= 1);
  const top = Math.max(1e-9, ...scored.map((m) => Math.abs(m.value!)), rate ? 1 : 0), at = (v: number) => (100 * Math.abs(v)) / top;
  const bases = scored.filter((m) => m.untrained), base = bases.length === 1 ? bases[0] : undefined, judged = models.some((m) => m.verdict && WORD[m.verdict]);
  const against = (m: Test["models"][number]) => { const own = m.base ?? base?.value;
    if (own == null || m.untrained || m.value == null) return "";
    const of = bases.length > 1 && models.find((b) => b.eval === m.base_eval)?.shown;
    const d = m.value - own, size = percent ? `${(Math.abs(d) * 100).toFixed(1)} points` : rate ? Math.abs(d).toFixed(3) : String(+Math.abs(d).toPrecision(3));
    return `${d > 0 ? "+" : d < 0 ? "−" : "±"}${size} against ${of || "the base"}`; };
  return (
    <section aria-label={t.dataset}>
      <div className="tr-head"><h2>{t.dataset}{t.slice === "final" ? " · final test" : t.slice ? ` · ${t.slice}` : ""}</h2>
        <a className="rv-small" href={`#/grid/${encodeURIComponent(t.dataset)}`}>See the rows</a></div>
      <p className="rv-muted rv-small">{metricName(t.metric)}{t.higher_is_better == null ? "" : `, ${t.higher_is_better ? "higher" : "lower"} is better`}{t.graded ? ` · ${t.graded} graded` : ""}{base ? " · the line is the base model" : ""}</p>
      <div className="rv-card tr-list">{models.map((m, i) => { const run = runs.find((r) => r.id === m.run); return (
        <a key={m.eval} className={`tr-row is-eval${judged ? "" : " is-plain"}`} href={`#/evals/${encodeURIComponent(m.eval)}`}>
          <span className="tr-what"><strong title={m.name}>{m.shown}</strong>
            <small>{[m.untrained ? "base model, not trained" : against(m), run?.title, ago(m.at)].filter(Boolean).join(" · ")}</small></span>
          <span className={`tr-bar${m.untrained ? " is-base" : i === 0 && models.length > 1 && t.higher_is_better != null ? " is-best" : ""}`}><i aria-hidden="true"><b style={{ width: `${m.value == null ? 0 : Math.max(1, at(m.value))}%` }} />
            {base && <s style={{ left: `${at(base.value!)}%` }} />}</i><em>{rate && !percent && m.value != null ? m.value.toFixed(3) : scoreText(m.value, t.metric)}</em></span>
          {judged && <span className={`tr-verdict is-${m.verdict === "better" ? "good" : m.verdict === "worse" ? "bad" : "none"}`}>{m.verdict ? WORD[m.verdict] : ""}</span>}
        </a>); })}</div>
    </section>
  );
}
