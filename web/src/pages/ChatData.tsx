import { useApp } from "../App";
import { measured } from "./Experiment";
import { useState } from "react";
import { api } from "../api";
import { Empty, Markdown, Modal, tokens, useAsync } from "../ui";
import { chatHref } from "../place";
import { useResource } from "../useResource";
import { Histogram } from "./charts";
import type { Artifact } from "./Artifacts";
import { plural, type TrainingRun } from "../training";
import { NoteRows, Page } from "./RunRows";
import { RecipeCard, useRecipes } from "./Recipes";
import { Manifest } from "../evidence";
import { BeforeAfter, DataFlow, dataAnswer, Exclusions, FinalExamples, RecipeDetails } from "./DataFlow";

// A chat's Data page: what this chat trained on, and its training set example by example. The project's own data (its
// traces, tasks and datasets) has its pages in the search.

export type ChatDataRows = {
  training_set: null | { run_id: string | null; examples: number; from_traces: number; from_tasks: number;
    models: Record<string, number>; skipped: unknown[]; bytes: number; sizes: number[] };
  /** The built training set's manifest in full (`web.api.chat_manifest`). */
  manifest?: Manifest;
  datasets?: { name: string; description?: string; counts?: { train?: number; heldout?: number } }[];
};
type RowShape = { index: number; ask: string; turns: number; tool_calls: number; chars: number; approx_tokens: number; source: string };
type FullRow = RowShape & { messages: { role: string; content: unknown; tool_calls?: { function?: { name?: string; arguments?: string } }[]; name?: string }[]; tools: string[] };
type TaskDetail = {
  id: string; repo: string; repo_name: string; instruction: string; base_commit: string; reference_commit: string;
  test_command: string; test_files: string[]; created_at?: string; patch: string; files: number; lines: number;
  controls: { valid: boolean; reason: string; seconds?: number } | null;
  attempts: { model: string; passed: boolean | null; seconds: number; tool_calls: number; tokens_in: number; tokens_out: number;
    end_reason?: string | null; error?: string | null; patch: string }[];
};

const model = (m: string) => m.replace(/^teacher:/, "").replace(/^base:/, "base · ").replace(/^.*\//, (x) => (m.startsWith("base:") ? "" : x));

export function ChatData({ sid, pages, runs }: { sid: string; pages: Artifact[]; runs: TrainingRun[] }) {
  const { jobs } = useApp();
  const sampling = jobs.filter((j) => j.session_id === sid && j.kind === "sample" && j.experiment);
  const { data, error } = useResource<ChatDataRows>(`/api/session/${sid}/data`, {
    events: (e) => e.type === "job.updated" && e.data?.state && e.data.state !== "running", poll: 30000,
  });
  const recipes = useRecipes(sid);
  const [row, setRow] = useState<number | null>(null);
  // every dataset this chat trained on, the last used first, with the runs that used it
  const used = new Map<string, TrainingRun[]>();
  for (const r of runs) for (const d of r.data) if (d.kind === "dataset") used.set(d.name, [...(used.get(d.name) ?? []), r]);
  // what Live already knows shows at once; the set itself takes a moment to read
  const known = <>
      {used.size > 0 && <section><h2>Used in training</h2><div className="rv-card tr-list">{[...used].map(([name, by]) => {
        const d = data?.datasets?.find((x) => x.name === name), rows = d?.counts?.train;
        return <a key={name} className="tr-row is-note" href={chatHref(sid, "data", name)}>
          <span className="tr-what"><strong>{name}</strong>{d?.description && <small className="is-two">{d.description}</small>}
            <small>{by.length === 1 ? `Trained ${by[0].title}` : `Trained ${plural(by.length, "run")}, last ${by[0].title}`}</small></span>
          <span className="tr-cost">{rows ? `${rows.toLocaleString()} rows` : ""}</span></a>; })}</div></section>}
      {pages.length > 0 && <section><h2>Reports</h2><NoteRows notes={pages} /></section>}
  </>;
  if (error && !data) return <div className="pf-page"><Empty title="Could not load the data">{error.message}</Empty></div>;
  if (!data) return <Page title="Data">{known}<p className="faint"><span className="spinner" /> Reading the training set…</p></Page>;
  const ts = data.training_set;
  const m = data.manifest?.available && data.manifest.output ? data.manifest : null;
  const sampleCards = sampling.slice(0, 3).map((j) => <section className="now-card" key={j.id}><h2>{j.title}</h2>
    <p>{measured(j)?.passed ?? 0} verified passing attempts</p>
  </section>);
  return (
    <Page title="Data">
      {known}
      {(m || ts) && <p className="ev-answer">{m ? dataAnswer(m) : `${ts!.examples.toLocaleString()} training examples`}</p>}
      {!m && !ts && !pages.length && !used.size && !sampling.length && <p className="rv-muted">No data yet.</p>}
      {recipes?.data && Object.keys(recipes.data).length > 0 && <RecipeCard title="Data recipe" part={recipes.data} empty="" />}
      {sampleCards}
      {m && <>
        <DataFlow m={m} />
        <Exclusions m={m} />
        <BeforeAfter m={m} />
        <FinalExamples m={m} onOpen={m.output?.kind === "rl" ? undefined : setRow} />
      </>}
      {ts && (m ? <details className="df-sec df-details"><summary><h2>Examples · {ts.examples}</h2><span className="disclosure-caret" aria-hidden="true">▸</span></summary>
        <TrainingSet sid={sid} ts={ts} onOpen={setRow} bare /></details> : <TrainingSet sid={sid} ts={ts} onOpen={setRow} />)}
      {m && <RecipeDetails m={m} />}
      {row !== null && <RowModal sid={sid} index={row} onClose={() => setRow(null)} />}
    </Page>
  );
}

function TrainingSet({ sid, ts, onOpen, bare }: { sid: string; ts: NonNullable<ChatDataRows["training_set"]>; onOpen: (i: number) => void; bare?: boolean }) {
  const [offset, setOffset] = useState(0);
  const PAGE = 25;
  const { data } = useResource<{ total: number; rows: RowShape[] }>(`/api/session/${sid}/data/rows?offset=${offset}&limit=${PAGE}`);
  const total = ts.sizes.reduce((a, b) => a + b, 0);
  return (
    <section className="now-card">
      {!bare && <h2 className="label">Training set</h2>}
      <p className="small muted">
        {ts.examples} examples, about {tokens(total)} tokens
        {Object.keys(ts.models).length > 0 && <> (solved by {Object.entries(ts.models).map(([m, n]) => `${model(m)} ${n}`).join(", ")})</>}.
      </p>
      <Histogram values={ts.sizes} label="example size, tokens" format={tokens} />
      <table className="table fixed">
        <colgroup><col style={{ width: 44 }} /><col /><col style={{ width: 64 }} /><col style={{ width: 64 }} /><col style={{ width: 70 }} /></colgroup>
        <thead><tr><th>#</th><th>What was asked</th><th className="num">turns</th><th className="num">tools</th><th className="num">tokens</th></tr></thead>
        <tbody>
          {(data?.rows || []).map((r) => (
            <tr key={r.index} className="click" onClick={() => onOpen(r.index)}>
              <td className="faint mono small">{r.index + 1}</td>
              <td className="clip"><span className={`tag ${r.source}`}>{r.source}</span> {r.ask || <span className="faint">no request text</span>}</td>
              <td className="num">{r.turns}</td><td className="num">{r.tool_calls}</td><td className="num">{tokens(r.approx_tokens)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {data && data.total > PAGE && (
        <div className="row pager">
          <span className="small muted grow">{offset + 1}–{Math.min(offset + PAGE, data.total)} of {data.total}</span>
          <button className="btn sm" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>Previous</button>
          <button className="btn sm" disabled={offset + PAGE >= data.total} onClick={() => setOffset(offset + PAGE)}>Next</button>
        </div>
      )}
    </section>
  );
}

export function TaskModal({ id, onClose }: { id: string; onClose: () => void }) {
  const { data, error } = useAsync(() => api.get<TaskDetail>(`/api/task/${encodeURIComponent(id)}`), [id]);
  return (
    <Modal wide title={data ? <span className="mono small">{data.repo_name} · {data.id.slice(-12)}</span> : "Task"} onClose={onClose}>
      {error && <p className="err">{error}</p>}
      {!data && !error && <p className="faint"><span className="spinner" /> loading…</p>}
      {data && (
        <div className="task-detail">
          <h3 className="label">What it asks</h3>
          <Markdown text={data.instruction} />
          <dl className="kv">
            <dt>Check</dt><dd className="mono small">{data.test_command}</dd>
            <dt>Test files</dt><dd className="mono small">{data.test_files.join(", ") || "—"}</dd>
            <dt>Reference</dt><dd className="small">{data.files} files, {data.lines} lines changed</dd>
            <dt>Controls</dt><dd className="small">{data.controls ? <span className={data.controls.valid ? "ok" : "err"}>{data.controls.reason}</span> : "—"}</dd>
            <dt>When</dt><dd className="small">{data.created_at || "—"}</dd>
          </dl>
          <details><summary className="label">The reference answer</summary><Diff text={data.patch} /></details>
          <h3 className="label" style={{ marginTop: 18 }}>Attempts</h3>
          {data.attempts.length === 0 ? <p className="faint small">No attempts yet.</p> : data.attempts.map((a, i) => (
            <details key={i} className="attempt">
              <summary>
                <span className={a.passed == null ? "muted" : a.passed ? "ok" : "err"}>{a.passed == null ? "ungraded" : a.passed ? "passed" : "failed"}</span> {model(a.model)}
                <span className="faint small"> · {Math.round(a.seconds)}s · {a.tool_calls} tool calls · {tokens(a.tokens_out)} tokens out{a.end_reason ? ` · ${a.end_reason}` : ""}</span>
              </summary>
              {a.error && <pre className="err small">{a.error}</pre>}
              {a.patch ? <Diff text={a.patch} /> : <p className="faint small">No changes.</p>}
            </details>
          ))}
        </div>
      )}
    </Modal>
  );
}

function Diff({ text }: { text: string }) {
  return (
    <pre className="diff">
      {text.split("\n").map((l, i) => (
        <span key={i} className={l.startsWith("+++") || l.startsWith("---") || l.startsWith("diff ") ? "h" : l.startsWith("+") ? "a" : l.startsWith("-") ? "d" : l.startsWith("@@") ? "h" : ""}>{l}{"\n"}</span>
      ))}
    </pre>
  );
}

function RowModal({ sid, index, onClose }: { sid: string; index: number; onClose: () => void }) {
  const { data, error } = useAsync(() => api.get<FullRow>(`/api/session/${sid}/data/rows/${index}`), [sid, index]);
  const text = (c: unknown) => (typeof c === "string" ? c : Array.isArray(c) ? c.map((p) => (p as { text?: string })?.text || "").join(" ") : c == null ? "" : JSON.stringify(c));
  return (
    <Modal wide title={`Example ${index + 1}`} onClose={onClose}>
      {error && <p className="err">{error}</p>}
      {!data && !error && <p className="faint"><span className="spinner" /> loading…</p>}
      {data && (
        <>
          <p className="small muted">{data.turns} model turns, {data.tool_calls} tool calls, about {tokens(data.approx_tokens)} tokens.</p>
          <div className="turns">
            {data.messages.map((m, i) => (
              <div key={i} className={`turn ${m.role}`}>
                <span className="role label">{m.role}{m.name ? ` · ${m.name}` : ""}</span>
                <div className="content">
                  {text(m.content) && <div className="pre">{text(m.content)}</div>}
                  {(m.tool_calls || []).map((c, j) => (
                    <div key={j} className="call mono small"><b>{c.function?.name}</b> {String(c.function?.arguments || "").slice(0, 1200)}</div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </>
      )}
    </Modal>
  );
}
