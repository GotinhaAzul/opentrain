import type { ReactNode } from "react";
import type { Plan } from "../api";
import { frameworkText, isLive, plural, runHref, scoreText, metricName, settingName, settingText, type TrainingRun, bestRun } from "../training";
import { shortDate } from "../ui";
import { METHOD } from "./Climb";
import { Facts, Pill } from "./kit";
import { type Recipes, useRecipes } from "./Recipes";
import { Page, RunList } from "./RunRows";

// What the chat trains with today, and how it got here. Today is the newest run itself, never the recipe as it was first
// filed: a chat moves on from that in a day. The way here is every change of model or method, with the reason the plan
// that made it gave, and the document the recipe began as is at the end.

const short = (m?: string | null) => m?.split("/").pop() ?? "";
const methodOf = (m?: string | null) => METHOD[m || ""] ?? m ?? "";
const same = (r: TrainingRun, base?: string | null, method?: string | null) => short(r.base_model) === short(base) && (r.method ?? "") === (method ?? "");
const MAIN = ["learning_rate", "epochs", "batch_size", "lora_rank"];

type Stage = { runs: TrainingRun[]; why?: string };
/** The runs in the order they ran, cut wherever the base model or the method changed. */
function stagesOf(runs: TrainingRun[], plan?: Plan | null): Stage[] {
  const out: Stage[] = [];
  for (const r of [...runs].reverse()) {
    const last = out[out.length - 1];
    if (last && same(last.runs[0], r.base_model, r.method)) last.runs.push(r);
    else out.push({ runs: [r] });
  }
  // a plan that left the recipe said why when it was approved: the one in force when the first run of a stage started
  const said = (plan?.approvals ?? []).filter((a) => a.differs?.why);
  out.forEach((s, i) => {
    const began = s.runs[0].started ?? 0, since = i ? out[i - 1].runs[0].started ?? 0 : Infinity;
    s.why = said.filter((a) => a.at <= began && a.at > since).pop()?.differs?.why;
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
  return [["Model", short(now?.base_model), short(base)], ["Method", methodOf(now?.method), methodOf(step.method)], ["Data", now?.data.map((d) => d.name).join(", ") ?? "", step.data?.join(", ") ?? ""]]
    .filter(([, was, will]) => will && was !== will);
}

export function RecipePage({ sid, runs, plan, doc }: { sid: string; runs: TrainingRun[]; plan?: Plan | null; doc?: ReactNode }) {
  const recipes = useRecipes(sid), filed: Recipes["training"] | undefined = recipes?.training;
  const filedAt = Math.max(0, ...(recipes?.history ?? []).filter((h) => h.part === "training" && h.by === "agent").map((h) => h.time));
  const real = runs.filter((r) => r.state !== "failed"), now = real[0];
  if (!now && !doc) return <Page title="Recipe"><p className="rv-muted">No recipe yet.</p></Page>;
  const stages = stagesOf(real, plan), next = nextOf(plan, now);
  const ahead = !!now?.started && filedAt > now.started; // written after the newest run: what comes next, not where it began
  const current = !now || !filed?.base_model || ahead || same(now, filed?.base_model as string, filed?.method as string);
  const parent = runs.find((r) => r.id === now?.parent);
  const rest = now ? Object.entries(now.settings).filter(([k]) => !MAIN.includes(k)) : [];
  return <Page title="Recipe">
    {next.length > 0 && <section><div className="tr-head"><h2>Next</h2><Pill state="warn">Waiting for your OK</Pill></div>
      <div className="rv-card tr-facts"><dl>{next.map(([k, was, will]) => <div key={k} className="kt-change"><dt>{k}</dt><dd>{was && <><span className="rv-muted">{was}</span> → </>}{will}</dd></div>)}</dl></div></section>}
    {now && <section><div className="tr-head"><h2>Now</h2><span className="rv-muted rv-small">{isLive(now) ? "Training" : "Last trained"}: <a href={runHref(now)}>{now.title}</a></span></div>
      <div className="rv-card kt-now"><Facts facts={[
        { icon: "model", label: "Model", value: short(now.base_model), title: now.base_model ?? "" },
        { icon: "run", label: "Method", value: methodOf(now.method) },
        { icon: "data", label: "Data", value: now.data.map((d) => d.name.split("/").pop()).join(", ") },
        { icon: "framework", label: "Framework", value: frameworkText(now.framework) },
        { icon: "from", label: "Continues", value: parent && <a href={runHref(parent)}>{parent.title}</a> },
        ...MAIN.map((k) => ({ icon: "", label: cap(settingName(k)), value: now.settings[k] != null && settingText(now.settings[k]) })),
      ]} />
        {now.script && !Object.keys(now.settings).length && <p className="rv-muted rv-small">The agent's own script trained it and left no settings behind.</p>}
        {rest.length > 0 && <details className="kt-more"><summary>All settings</summary><dl className="kv">{rest.map(([k, v]) => <div key={k} className="kt-change"><dt>{cap(settingName(k))}</dt><dd>{settingText(v)}</dd></div>)}</dl></details>}</div></section>}
    {stages.length > 1 && <section><h2>How it got here</h2><ol className="rv-card kt-stages">{stages.map((s, i) => {
      const first = s.runs[0], best = bestRun([...s.runs].reverse()), before = stages[i + 1]?.runs[0];
      const what = [!before || short(before.base_model) !== short(first.base_model) ? short(first.base_model) : "", !before || before.method !== first.method ? methodOf(first.method) : ""].filter(Boolean).join(", ");
      return <li key={first.id}><details><summary><strong>{before ? `Changed to ${what}` : `Started with ${what}`}</strong>
        <small>{[first.started && shortDate(first.started * 1000), plural(s.runs.length, "run"), best?.score && `best ${metricName(best.score.metric)} ${scoreText(best.score.value, best.score.metric)}`].filter(Boolean).join(" · ")}</small>
        {s.why && <span>{toYou(s.why)}</span>}</summary><RunList runs={[...s.runs].reverse()} among={runs} /></details></li>; })}</ol></section>}
    {doc && (current ? <section className="kt-doc">{ahead && <p className="rv-muted rv-small">Written after the last run, and not trained yet.</p>}{doc}</section>
      : <details className="kt-more kt-doc"><summary>The recipe this chat started from</summary>{doc}</details>)}
  </Page>;
}
const cap = (s: string) => s[0].toUpperCase() + s.slice(1);
