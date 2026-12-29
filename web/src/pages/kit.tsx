import type { ReactNode } from "react";
import { toast } from "../ui";
import { PageIcon } from "./Sidebar";

// The small pieces every page beside a chat is made of: a state, a line of facts, big numbers, tabs, chips, a tiny curve.
// Each takes only what is known: a fact, a number or a tab with nothing in it is not drawn.

const ICON: Record<string, string> = {
  model: "M9 2 16 6v7l-7 4-7-4V6Z M2 6l7 4 7-4 M9 10v7", data: "M3 5a6 2.5 0 1 0 12 0 6 2.5 0 1 0-12 0v9c0 3.4 12 3.4 12 0V5 M3 9.5c0 3.4 12 3.4 12 0",
  framework: "M6 3 2 9l4 6 M12 3l4 6-4 6", gpu: "M4 5h10v9H4z M7 8h4v3H7z M6 5V2 M9 5V2 M12 5V2 M6 17v-3 M9 17v-3 M12 17v-3",
  when: "M3 4h12v12H3z M3 8h12 M6 2v4 M12 2v4", time: "M2.5 9.5a6.5 6.5 0 1 0 13 0a6.5 6.5 0 1 0-13 0 M9 6v4l2.5 1.5",
  cost: "M9 2v15 M13 5.5C12 4 6 3.5 6 6.5s7 2 7 5.5-6 3-7.5 1", run: "M2 10h3l2-6 4 11 2-5h3", from: "M5 3v7a3 3 0 0 0 3 3h6 M11 10l3 3-3 3",
};

export type State = "good" | "bad" | "warn" | "busy" | "plain";
const MARK: Record<State, string> = { good: "M2.5 6.5 5 9l4.5-5.5", bad: "M3 3l6 6 M9 3 3 9", warn: "M6 2.5v4.5 M6 9.3v.2", busy: "", plain: "M3 6h6" };

/** Where something stands: a mark and a word. A finished run is not a better one, so it is never green by itself. */
export const Pill = ({ state, children }: { state: State; children: ReactNode }) => <span className={`kt-pill is-${state}`}>
  {state === "busy" ? <i className="kt-pulse" aria-hidden="true" /> : <svg viewBox="0 0 12 12" aria-hidden="true"><path d={MARK[state]} /></svg>}{children}</span>;

export type FactOf = { icon: keyof typeof ICON | string; label: string; value: ReactNode; title?: string } | false | null | undefined | "";
/** What something is, in one wrapping line: "Model gemma-4-12B-it", "Framework TRL 1.19.0". */
export const Facts = ({ facts }: { facts: FactOf[] }) => {
  const known = facts.filter((f): f is Exclude<FactOf, false | null | undefined | ""> => !!f && !!f.value);
  return known.length ? <dl className="kt-facts">{known.map((f) => <div key={f.label} title={f.title}>
    <dt><PageIcon d={ICON[f.icon] ?? ICON.run} />{f.label}</dt><dd>{f.value}</dd></div>)}</dl> : null;
};

export type StatOf = { label: string; value: ReactNode; of?: ReactNode; bar?: number } | false | null | undefined | "";
/** The few numbers that sum it up. */
export const Stats = ({ stats }: { stats: StatOf[] }) => {
  const known = stats.filter((s): s is Exclude<StatOf, false | null | undefined | ""> => !!s && s.value != null && s.value !== "");
  return known.length ? <dl className="kt-stats">{known.map((s) => <div key={s.label}><dt>{s.label}</dt><dd><b>{s.value}</b>{s.of && <small>{s.of}</small>}</dd>
    {s.bar != null && <i className="kt-meter" aria-hidden="true"><b style={{ width: `${Math.max(1, Math.min(100, s.bar * 100))}%` }} /></i>}</div>)}</dl> : null;
};

/** Parts of one page, each with its own address. */
export const Tabs = ({ tabs, at, label }: { tabs: { id: string; label: string; href: string; n?: number }[]; at: string; label: string }) => tabs.length < 2 ? null
  : <nav className="kt-tabs" aria-label={label}>{tabs.map((t) => <a key={t.id} href={t.href} aria-current={t.id === at ? "page" : undefined}>{t.label}{t.n ? <small>{t.n}</small> : null}</a>)}</nav>;

/** One choice out of a few, each with how many it holds; one that holds none is left out. */
export const Chips = ({ of, at, pick, label }: { of: [name: string, n: number][]; at: string; pick: (name: string) => void; label: string }) => {
  const shown = of.filter(([k, n], i) => i === 0 || n > 0 || k === at);
  return shown.length < 2 ? null : <div className="rv-filters" role="group" aria-label={label}>{shown.map(([k, n]) =>
    <button key={k} className={`rv-chip ${at === k ? "on" : ""}`} aria-pressed={at === k} onClick={() => pick(k)}>{k} {n}</button>)}</div>;
};

/** How a number moved over a run, with no axes: only for telling runs apart in a list. */
export function Spark({ points, label }: { points: number[]; label: string }) {
  if (points.length < 2) return <span className="kt-spark" />;
  const lo = Math.min(...points), span = Math.max(...points) - lo || 1;
  const xy = points.map((y, i) => `${((i / (points.length - 1)) * 70 + 1).toFixed(1)},${(23 - ((y - lo) / span) * 20).toFixed(1)}`);
  return <svg className="kt-spark" viewBox="0 0 72 26" role="img" aria-label={label}><polyline points={xy.join(" ")} /></svg>;
}

/** A name, an id or a command that is copied more often than read. */
export function Copy({ text, children }: { text: string; children?: ReactNode }) {
  const copy = () => navigator.clipboard.writeText(text).then(() => toast("Copied."), () => toast("Could not copy.", true));
  return <button className="kt-copy" onClick={copy} title={`Copy ${text.length > 80 ? "it" : text}`}>{children ?? "Copy"}
    <svg viewBox="0 0 14 14" aria-hidden="true"><path d="M5 5h7v7H5z M9 5V2H2v7h3" /></svg></button>;
}

/** Something worth knowing before reading on: a framework that failed over, a run that stopped early. */
export const Tell = ({ bad, children }: { bad?: boolean; children: ReactNode }) => <p className={`kt-tell${bad ? " is-bad" : ""}`} role="note">{children}</p>;

/** Names and values, grouped under a heading. */
export const Pairs = ({ title, of }: { title: string; of: [string, ReactNode][] }) => {
  const known = of.filter(([, v]) => v != null && v !== "");
  return known.length ? <section><h2>{title}</h2><div className="rv-card tr-facts"><dl>{known.map(([k, v]) => <Pair key={k} k={k} v={v} />)}</dl></div></section> : null;
};
const Pair = ({ k, v }: { k: string; v: ReactNode }) => <><dt>{k}</dt><dd>{v}</dd></>;
