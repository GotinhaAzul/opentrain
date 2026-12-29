import { useEffect, useMemo, useRef, useState } from "react";
import type { Job } from "../api";
import { plural } from "../training";
import { useJobTail } from "./JobPhase";
import { Copy } from "./kit";

// A log to read, not only to scroll: search it, see only the lines that look wrong, follow it while the work runs.

const FIRST = 1000;
/** Lines a person looks for when something broke. A count of zero ("0 errors") is not one. */
const WRONG = /(error|exception)\b|\b(traceback|failed|fatal|killed|out of memory|oom)\b/i, NONE = /\b(0|no|without) (errors?|failed|exceptions?)\b|\berrors?['"]?\s*[:=]\s*0\b/i;
export const looksWrong = (line: string) => WRONG.test(line) && !NONE.test(line);

export function JobLog({ job }: { job: Pick<Job, "id" | "state"> }) {
  const [tail, setTail] = useState(FIRST);
  const { lines, loading, error } = useJobTail(job, true, { tail, every: 2000 });
  const [q, setQ] = useState("");
  const [wrong, setWrong] = useState(false);
  const [wrap, setWrap] = useState(true);
  const box = useRef<HTMLDivElement>(null);
  const atEnd = useRef(true);
  const want = q.trim().toLowerCase();
  const errors = useMemo(() => lines.filter(looksWrong).length, [lines]);
  const shown = useMemo(() => lines.map((text, i) => ({ text, i })).filter((l) => (!wrong || looksWrong(l.text)) && (!want || l.text.toLowerCase().includes(want))), [lines, wrong, want]);
  // new lines are followed only while the reader is at the end
  useEffect(() => { const el = box.current; if (el && atEnd.current) el.scrollTop = el.scrollHeight; }, [shown]);
  const cut = lines.length >= tail;
  return <section className="kt-log" aria-label="Log">
    <div className="kt-log-bar">
      <input type="search" className="kt-search" placeholder="Search the log" aria-label="Search the log" value={q} onChange={(e) => setQ(e.target.value)} />
      {(errors > 0 || wrong) && <button className={`rv-chip ${wrong ? "on" : ""}`} aria-pressed={wrong} onClick={() => setWrong(!wrong)}>Errors {errors}</button>}
      <button className={`rv-chip ${wrap ? "on" : ""}`} aria-pressed={wrap} onClick={() => setWrap(!wrap)}>Wrap</button>
      {lines.length > 0 && <Copy text={shown.map((l) => l.text).join("\n")} />}
      <small role="status">{want || wrong ? `${shown.length} of ${plural(lines.length, "line")}` : cut ? `last ${lines.length.toLocaleString()} lines` : lines.length ? plural(lines.length, "line") : ""}</small>
    </div>
    <div ref={box} className={`kt-lines${wrap ? "" : " no-wrap"}`} tabIndex={0} role="log" aria-live="off"
      onScroll={(e) => { const el = e.currentTarget; atEnd.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24; }}>
      {cut && !want && !wrong && <button className="link-ish" onClick={() => { atEnd.current = false; setTail(tail * 10); }}>Load earlier lines</button>}
      {shown.map((l) => <div key={l.i} className={looksWrong(l.text) ? "is-wrong" : undefined}>{want ? <Hit text={l.text} want={want} /> : l.text || " "}</div>)}
      {!shown.length && <p>{loading && !lines.length ? "Loading…" : lines.length ? "No line matches." : error ? `Could not read the log: ${error.message}` : job.state === "running" ? "Nothing in the log yet." : "This work wrote no log."}</p>}
    </div>
  </section>;
}

function Hit({ text, want }: { text: string; want: string }) {
  const at = text.toLowerCase().indexOf(want);
  return at < 0 ? <>{text}</> : <>{text.slice(0, at)}<mark>{text.slice(at, at + want.length)}</mark>{text.slice(at + want.length)}</>;
}
