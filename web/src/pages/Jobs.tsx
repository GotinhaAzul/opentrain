import { workKind } from "../kinds";
import { JobGraphs } from "./JobGraphs";
import { ExperimentCard, Outcome } from "./Experiment";
import { api, Job, ServerEvent } from "../api";
import { useResource } from "../useResource";
import { useApp } from "../App";
import { go } from "../place";
import { ago, dur, Empty, money, toastError } from "../ui";
import { Elsewhere, type Other } from "./Elsewhere";
import { whyFailed, whyInShort } from "../why";
import { JobCard } from "./Transcript";
import { JobLog } from "./JobLog";
import { Copy, Facts, Pairs, Pill, type State, Tell } from "./kit";
import { runHref, settingText, useTraining } from "../training";

export default function Jobs({ id }: { id?: string }) {
  const { jobs } = useApp();
  const job = id ? jobs.find((j) => j.id === id) : undefined;
  if (id) return <JobDetail key={id} id={id} job={job} />;
  const running = jobs.filter((j) => j.state === "running");
  const done = jobs.filter((j) => j.state !== "running");
  return (
    <div className="page"><div className="page-inner">
      <div className="page-head"><div><h1>All work</h1><p>Every import, eval, training step and script, one by one. They keep running when you close the tab.</p></div></div>
      {running.length > 0 && <div style={{ display: "grid", gap: 10, marginBottom: 24 }}>{running.map((j) => <JobCard key={j.id} job={j} />)}</div>}
      {jobs.length === 0 ? <div className="card"><Empty title="Nothing has run yet">Evals, labelling and training show up here while they run.</Empty></div> : done.length > 0 && (
        <div className="card">
          <div className="card-head"><h3>Finished</h3></div>
          <table className="table">
            <thead><tr><th>Kind</th><th>What</th><th>Result</th><th className="num">Took</th><th className="num">Cost</th><th>When</th></tr></thead>
            <tbody>
              {done.map((j) => (
                <tr key={j.id} className="click" onClick={() => go("jobs", j.id)}>
                  <td><span className="badge">{workKind(j)}</span></td>
                  <td>{j.title}</td>
                  <td className="small">{result(j)}</td>
                  <td className="num muted">{j.time?.started && j.time?.ended ? dur(j.time.ended - j.time.started) : ""}</td>
                  <td className="num">{money(j.cost_usd)}</td>
                  <td className="muted">{ago(j.time?.ended || j.time?.created)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div></div>
  );
}

function result(j: Job) {
  if (j.state === "failed") return <span className="err">{whyInShort(j)}</span>;
  if (j.state === "cancelled") return <span className="muted">cancelled</span>;
  if (["sample", "eval"].includes(j.kind)) return <Outcome job={j} />;
  const r = j.result || {};
  if (j.kind === "eval" && r.mean_score !== undefined) return <>score <b>{(r.mean_score * 100).toFixed(1)}%</b> · {r.passed}/{r.rows} passed</>;
  if (j.version) return <>→ <a href="#/models">{j.version}</a></>;
  if (r.labelled !== undefined) return <>{r.labelled} labelled</>;
  return <span className="ok">done</span>;
}

const ENDS: Record<Job["state"], [State, string]> = { running: ["busy", "Running"], succeeded: ["plain", "Done"], failed: ["bad", "Failed"], cancelled: ["plain", "Stopped"] };

/** One piece of work: how it ended, what it was for, what came out of it, and its log. */
export function JobDetail({ id, job }: { id: string; job?: Job }) {
  const { sid } = useApp();
  const fetched = useResource<Job & Other & { command?: string }>(`/api/job/${encodeURIComponent(id)}${sid ? `?session=${encodeURIComponent(sid)}` : ""}`, { events: (e) => ofJob(e, id) });
  const chat = job?.chat_id ?? fetched.data?.chat_id ?? fetched.data?.session_id;
  const run = useTraining(chat, !!chat).data?.runs.find((r) => r.jobs.some((x) => x.id === id));
  if (fetched.data?.elsewhere) return <Elsewhere what="work" of={fetched.data.elsewhere} page="logs" id={id} />;
  const j = fetched.data ?? job;
  if (!j && fetched.error) return <Empty title="Could not open this work">{fetched.error.message}</Empty>;
  if (!j) return <div className="page"><div className="page-inner row muted"><span className="spinner" /> Loading…</div></div>;
  const [state, word] = ENDS[j.state] ?? ["plain", j.state], measures = ["sample", "eval"].includes(j.kind);
  const why = run?.jobs.find((x) => x.id === id)?.why, command = fetched.data?.command;
  return (
    <div className="page"><div className="page-inner kt-job">
      <header className="pf-head">
        {!sid && <div className="small muted"><a href="#/jobs">All work</a> /</div>}
        <div className="tr-head"><h1>{j.title}</h1><Pill state={state}>{word}</Pill>
          {j.session_id && !sid && <button className="btn" onClick={() => go("chat", j.session_id!)}>open conversation</button>}
          {j.state === "running" && <button className="btn danger" onClick={() => api.post(`/api/job/${j.id}/cancel`).catch(toastError)}>Cancel</button>}</div>
        <Copy text={j.id}><code>{j.id}</code></Copy>
        <Facts facts={[
          { icon: "data", label: "Kind", value: workKind(j) },
          { icon: "run", label: "Training run", value: run && <a href={runHref(run)}>{run.title}</a>, title: why },
          { icon: "when", label: "Started", value: ago(j.time?.started || j.time?.created) },
          { icon: "time", label: "Took", value: j.time?.started && j.time.ended && dur(j.time.ended - j.time.started) },
          { icon: "cost", label: "Cost", value: !!j.cost_usd && money(j.cost_usd) }]} />
      </header>
      {measures ? <ExperimentCard job={j} /> : j.state === "running" && <JobCard job={j} />}
      {j.state === "failed" && <Tell><b>{whyFailed(j).text}</b>{whyFailed(j).line && <> <code>{whyFailed(j).line}</code></>}</Tell>}
      {j.state === "failed" && j.error && j.error.trim() !== whyFailed(j).text && <details className="kt-more"><summary>The full error</summary><pre className="kt-code">{j.error}</pre></details>}
      {!!j.views?.length && <JobGraphs job={j} />}
      {j.result && !measures && <Result of={j.result} />}
      {command && <section><div className="tr-head"><h2>Command</h2><Copy text={command} /></div><pre className="kt-code">{command}</pre></section>}
      <section><h2>Log</h2><JobLog job={j} /></section>
    </div></div>
  );
}

/** What it handed back: plain values as a list, the rest as it was written, folded. */
function Result({ of }: { of: unknown }) {
  if (typeof of !== "object" || of === null) return <Pairs title="Result" of={[["Value", String(of)]]} />;
  const all = Object.entries(of as Record<string, unknown>).filter(([k, v]) => v != null && v !== "" && !["cost_usd", "seconds"].includes(k));
  const plain = all.filter(([, v]) => typeof v !== "object"), deep = Object.fromEntries(all.filter(([, v]) => typeof v === "object"));
  const name = (k: string) => (k === "exit" ? "Exit code" : k[0].toUpperCase() + k.slice(1).replace(/_/g, " "));
  return <>
    <Pairs title="Result" of={plain.map(([k, v]) => [name(k), k === "eval" ? <a href={`#/evals/${encodeURIComponent(String(v))}`}>{String(v)}</a> : typeof v === "string" ? v : settingText(v)])} />
    {Object.keys(deep).length > 0 && <details className="kt-more"><summary>{plain.length ? "The rest of the result" : "Result"}</summary><pre className="kt-code">{JSON.stringify(deep, null, 2)}</pre></details>}
  </>;
}

const ofJob = (e: ServerEvent, id: string) => e.type.startsWith("job.") && e.data?.id === id;
