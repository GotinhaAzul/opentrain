import type { ReactNode } from "react";
import type { Plan } from "../api";
import { frameworkFact, isLive, plural, runHref, scoreText, metricName, settingName, settingText, type TrainingRun, bestRun } from "../training";
import { NotLoaded, shortDate } from "../ui";
import { METHOD } from "./Climb";
import { Facts, Pill } from "./kit";
import { type Recipes, useRecipes } from "./Recipes";
import { Page, RunList } from "./RunRows";

// What the chat trains with today, and how it got here. Today is the newest run itself, never the recipe as it was first
// filed: a chat moves on from that in a day. The way here is every change of model or method, with the reason the plan
// that made it gave, and the document the recipe began as is at the end.

const short = (m?: string | null) => m?.split("/").pop() ?? "";
const methodOf = (m?: string | null) => METHOD[m || ""] ?? m ?? "";
/** One model: the same full name, or a name said without its owner. Two owners' models of one name are two models. */
const sameModel = (a?: string | null, b?: string | null) => (a ?? "") === (b ?? "") || (!!a && !!b && a.includes("/") !== b.includes("/") && short(a) === short(b));
const same = (r: TrainingRun, base?: string | null, method?: string | null) => sameModel(r.base_model, base) && (r.method ?? "") === (method ?? "");
const MAIN = ["learning_rate", "epochs", "batch_size", "lora_rank"];

/** Two models by their short names, or in full when the short names are the same. */
const told = (a?: string | null, b?: string | null): [string, string] => (!sameModel(a, b) && short(a) === short(b) ? [a ?? "", b ?? ""] : [short(a), short(b)]);

type Stage = { runs: TrainingRun[]; base?: string | null; method?: string | null; why?: string; then?: string };
/** The runs in the order they ran, cut wherever the base model or the method changed. */
function stagesOf(runs: TrainingRun[], plan?: Plan | null): Stage[] {
  const out: Stage[] = [];
  for (const r of [...runs].reverse()) {
    const last = out[out.length - 1];
    // a run that did not record its model or method changed nothing we know of
    const base = r.base_model || last?.base, method = r.method || last?.method;
    if (last && (!last.base || sameModel(last.base, base)) && (!last.method || last.method === method)) {
      last.runs.push(r);
      Object.assign(last, { base: base?.includes("/") || !last.base ? base : last.base, method });
    } else out.push({ runs: [r], base, method });
  }
  // a plan that left the recipe said why when it was approved: the one in force when the first run of a stage started
  const said = (plan?.approvals ?? []).filter((a) => a.differs?.why);
  out.forEach((s, i) => {
    const began = s.runs[0].started ?? 0, since = i ? out[i - 1].runs[0].started ?? 0 : Infinity;
    const window = said.filter((a) => a.at <= began && a.at > since), was = out[i - 1];
    // its reason is this change's when the plan it is on names the very model or method changed to; else it is what the plan said then
    const names = (a: (typeof said)[number]) => (a.differs?.items ?? []).some((d) => (d.part === "base model" && !!was && !sameModel(was.base, s.base) && sameModel(d.plan, s.base))
      || (d.part === "method" && !!was && was.method !== s.method && d.plan === s.method));
    s.why = window.filter(names).pop()?.differs?.why;
    if (!s.why) s.then = window.pop()?.differs?.why;
  });
  return out.reverse();
}
/** The agent writes of "the person"; to that person it is you. */
const toYou = (s: string) => s.replace(/\b(The|the) person (?=\w+ed\b|chose\b)/g, (_, the: string) => (the === "The" ? "You " : "you "));

/** What a plan waiting for approval would train, where that is not what the newest run did. */
function nextOf(plan: Plan | null | undefined, now?: TrainingRun) {
  const step = plan && !plan.approved ? plan.steps.find((s) => !s.of && !s.unfiled && !s.skipped && s.kind === "train") : undefined;
  if (!step) return [];
  const base = step.models?.[0]?.id;
  return [["Model", ...told(now?.base_model, base)], ["Method", methodOf(now?.method), methodOf(step.method)], ["Data", now?.data.map((d) => d.name).join(", ") ?? "", step.data?.join(", ") ?? ""]]
    .filter(([, was, will]) => will && was !== will);
}

export function RecipePage({ sid, runs, error, plan, doc }: { sid: string; runs: TrainingRun[]; error?: Error | null; plan?: Plan | null; doc?: ReactNode }) {
  const recipes = useRecipes(sid), filed: Recipes["training"] | undefined = recipes?.training;
  const filedAt = Math.max(0, ...(recipes?.history ?? []).filter((h) => h.part === "training" && h.by === "agent").map((h) => h.time));
  // an attempt that made nothing (it failed, or was stopped before it saved a model) is not what the chat trains with
  const made = (r: TrainingRun) => !!r.stopped_early || !!r.score || (r.script && r.models.length > 0) || r.jobs.some((j) => j.trains && !j.smoke && j.state === "succeeded");
  const real = runs.filter((r) => isLive(r) || r.state === "trained" || r.state === "scored" || made(r));
  const now = real[0], tried = now ? runs.slice(0, runs.indexOf(now)) : [];
  if (!now && !doc && error) return <Page title="Recipe"><NotLoaded what="the recipe" error={error} /></Page>;
  if (!now && !doc) return <Page title="Recipe"><p className="rv-muted">No recipe yet.</p></Page>;
  const stages = stagesOf(real, plan), next = nextOf(plan, now);
  const ahead = !!now?.started && filedAt > now.started; // written after the newest run: what comes next, not where it began
  const current = !now || !filed?.base_model || ahead || same(now, filed?.base_model as string, filed?.method as string);
  const parent = runs.find((r) => r.id === now?.parent);
  const rest = now ? Object.entries(now.settings).filter(([k]) => !MAIN.includes(k)) : [];
  return <Page title="Recipe">
    {next.length > 0 && <section><div className="tr-head"><h2>Next</h2><Pill state="warn">Waiting for your OK</Pill></div>
      <div className="rv-card tr-facts"><dl>{next.map(([k, was, will]) => <div key={k} className="kt-change"><dt>{k}</dt><dd>{was && <><span className="rv-muted">{was}</span> → </>}{will}</dd></div>)}</dl></div></section>}
    {now && <section><div className="tr-head"><h2>Now</h2><span className="rv-muted rv-small">{now.state === "training" ? "Training" : now.state === "scoring" ? "Trained, being scored" : now.stopped_early || now.state === "stopped" || now.state === "failed" ? "Last trained, stopped early" : "Last trained"}: <a href={runHref(now)}>{now.title}</a></span></div>
      {tried.length > 0 && <p className="rv-muted rv-small">Tried since, with no model from it: {tried.slice(0, 3).map((r, i) => <span key={r.id}>{i > 0 && ", "}<a href={runHref(r)}>{r.title}</a> ({r.state})</span>)}{tried.length > 3 && ` and ${tried.length - 3} more`}</p>}
      <div className="rv-card kt-now"><Facts facts={[
        { icon: "model", label: "Model", value: short(now.base_model), title: now.base_model ?? "" },
        { icon: "run", label: "Method", value: methodOf(now.method) },
        { icon: "data", label: "Data", value: now.data.map((d) => d.name.split("/").pop()).join(", ") },
        { icon: "framework", label: "Framework", value: frameworkFact(now.framework) },
        { icon: "from", label: "Continues", value: parent && <a href={runHref(parent)}>{parent.title}</a> },
        ...MAIN.map((k) => ({ icon: "", label: cap(settingName(k)), value: now.settings[k] != null && settingText(now.settings[k]) })),
      ]} />
        {now.script && !Object.keys(now.settings).length && <p className="rv-muted rv-small">The agent's own script trained it and left no settings behind.</p>}
        {rest.length > 0 && <details className="kt-more"><summary>All settings</summary><dl className="kv">{rest.map(([k, v]) => <div key={k} className="kt-change"><dt>{cap(settingName(k))}</dt><dd>{settingText(v)}</dd></div>)}</dl></details>}</div></section>}
    {stages.length > 1 && <section><h2>How it got here</h2><ol className="rv-card kt-stages">{stages.map((s, i) => {
      const first = s.runs[0], best = bestRun([...s.runs].reverse()), before = stages[i + 1];
      const what = [!before || !sameModel(before.base, s.base) ? told(before?.base, s.base)[1] : "", !before || before.method !== s.method ? methodOf(s.method) : ""].filter(Boolean).join(", ");
      return <li key={first.id}><details><summary><strong>{before ? `Changed to ${what}` : `Started with ${what}`}</strong>
        <small>{[first.started && shortDate(first.started * 1000), plural(s.runs.length, "run"), best?.score && `best ${metricName(best.score.metric)} ${scoreText(best.score.value, best.score.metric)}`].filter(Boolean).join(" · ")}</small>
        {s.why ? <span>{toYou(s.why)}</span> : s.then && <span>The plan then said: {toYou(s.then)}</span>}</summary><RunList runs={[...s.runs].reverse()} among={runs} /></details></li>; })}</ol></section>}
    {doc && (current ? <section className="kt-doc">{ahead && <p className="rv-muted rv-small">Written after the last run, and not trained yet.</p>}{doc}</section>
      : <details className="kt-more kt-doc"><summary>The recipe this chat started from</summary>{doc}</details>)}
  </Page>;
}
const cap = (s: string) => s[0].toUpperCase() + s.slice(1);
