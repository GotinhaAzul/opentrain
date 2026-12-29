import { Fragment } from "react";
import { frameworkText, runHref, settingName, settingText, type TrainingRun } from "../training";
import { useResource } from "../useResource";
import { METHOD } from "./Climb";

// A run's two recipes, as the agent means them and as the tools actually used them: the data recipe on the
// Data tab, the training recipe on the Runs tab, both at the top of Live as "this run".

type Part = Record<string, unknown> & { name?: string; why?: string; used?: Record<string, unknown> };
export type Recipes = { data: Part; training: Part; history: { part: string; by: string; time: number }[] };

export function useRecipes(sid: string) {
  return useResource<Recipes>(`/api/session/${sid}/recipes`, {
    events: (e) => e.type === "session.updated" && (e.data?.id === sid || e.data?.parent_id === sid),
    poll: 30000,
  }).data;
}

const LABEL: Record<string, string> = {
  examples: "examples", from_solved_tasks: "from solved tasks", from_traces: "from your traces", from_public: "public",
  traces: "traces", tasks_chosen: "tasks", held_back: "held back", skipped: "skipped", dataset: "dataset",
  method: "method", base_model: "base model", trainer: "trains on", epochs: "epochs", lora_rank: "LoRA rank",
  learning_rate: "learning rate", batch_size: "batch", settings: "settings", estimate_usd: "estimate",
  sources: "sources", leave_out: "leaves out", aim: "aims for",
};

function show(v: unknown): string {
  if (v === null || v === undefined || v === "") return "";
  if (typeof v === "number") return v < 0.01 && v > 0 ? v.toExponential(1) : String(Number.isInteger(v) ? v : +v.toFixed(4));
  if (Array.isArray(v)) return v.map(show).join(", ");
  if (typeof v === "object") return Object.entries(v as Record<string, unknown>).map(([k, x]) => `${k} ${show(x)}`).join(" · ");
  return String(v);
}

function Fields({ obj, skip }: { obj: Record<string, unknown>; skip: string[] }) {
  const rows = Object.entries(obj).filter(([k, v]) => !skip.includes(k) && show(v));
  if (!rows.length) return null;
  return <dl className="kv recipe-kv">{rows.map(([k, v]) => <Fragment key={k}><dt>{LABEL[k] || k.replace(/_/g, " ")}</dt><dd>{show(v)}</dd></Fragment>)}</dl>;
}

/** One recipe: its name and why (the agent's), its choices, and what was actually used. */
export function RecipeCard({ title, part, empty }: { title: string; part?: Part; empty: string }) {
  const has = part && Object.keys(part).length > 0;
  return (
    <section className="now-card recipe">
      <h2>{title}</h2>
      {part?.name ? <div className="recipe-name">{String(part.name)}</div> : null}
      {!has ? <p className="faint small">{empty}</p> : (
        <>
          {part!.why && <p className="recipe-why">{String(part!.why)}</p>}
          <Fields obj={part!} skip={["name", "why", "used"]} />
          {part!.used && (
            <>
              <div className="recipe-used small faint">What was actually used</div>
              <Fields obj={part!.used} skip={["at", "job_id", "sha256"]} />
            </>
          )}
        </>
      )}
    </section>
  );
}

/** The run at a glance, for the top of Live: both recipes side by side. */
export function ThisRun({ sid }: { sid: string }) {
  const r = useRecipes(sid);
  if (!r || (!Object.keys(r.data).length && !Object.keys(r.training).length)) return null;
  return (
    <div className="this-run">
      <RecipeCard title="Data recipe" part={r.data} empty="Not chosen yet." />
      <RecipeCard title="Training recipe" part={r.training} empty="Not chosen yet." />
    </div>
  );
}

const SAME: Record<string, string> = { lr: "learning_rate", num_epochs: "epochs", rank: "lora_rank", lora_r: "lora_rank", lr_schedule: "lr_scheduler", warmup_ratio: "warmup" };
const flat = (part: Record<string, unknown>): Record<string, unknown> => {
  const all = { ...part, ...((part.settings as Record<string, unknown>) ?? {}) };
  return Object.fromEntries(Object.entries(all).map(([k, v]) => [SAME[k] ?? k, v]));
};
const FIRST = ["base_model", "method", "learning_rate", "epochs", "batch_size", "lora_rank", "lora_alpha", "lora_target", "lr_scheduler", "warmup", "packing", "max_tokens", "precision", "thinking"];

/** The recipe in one table: what it says beside what the last run really did, each difference marked. */
export function RecipeTable({ sid, runs }: { sid: string; runs: TrainingRun[] }) {
  const r = useRecipes(sid);
  if (!r?.training || !Object.keys(r.training).length) return null;
  const said = flat(r.training), used = r.training.used;
  // the run the record is of, which also knows what the trainer itself reported
  const run = runs.find((x) => x.jobs.some((j) => j.id === used?.job_id));
  const did = used ? { ...flat(used), ...run?.settings } : {};
  const keys = FIRST.filter((k) => show(said[k]) || show(did[k]));
  if (!keys.length) return null;
  const text = (k: string, v: unknown) => (k === "method" ? METHOD[String(v)] || show(v) : k === "base_model" ? String(v ?? "").split("/").pop()! : ["number", "boolean", "string"].includes(typeof v) ? settingText(v) : show(v));
  const off = keys.filter((k) => show(said[k]) && show(did[k]) && text(k, said[k]) !== text(k, did[k])).length;
  return <section><div className="tr-head"><h2>Settings</h2>{used && <span className="rv-muted rv-small">{off ? `The last run changed ${off} of them` : "The last run followed it"}</span>}</div>
    <div className="rv-card kt-table"><table><thead><tr><th>Setting</th><th>Recipe</th>{used && <th>{run ? <a href={runHref(run)}>Last run</a> : "Last run"}</th>}</tr></thead>
      <tbody>{keys.map((k) => { const a = text(k, said[k]), b = text(k, did[k]), moved = !!a && !!b && a !== b; const n = k === "base_model" ? "base model" : settingName(k);
        return <tr key={k}><th scope="row">{n[0].toUpperCase() + n.slice(1)}</th><td>{a || <span className="faint">not set</span>}</td>{used && <td className={moved ? "is-moved" : ""}>{b || <span className="faint">not recorded</span>}</td>}</tr>; })}
        {run?.framework && <tr><th scope="row">Framework</th><td>{show(said.framework) || <span className="faint">not set</span>}</td><td>{frameworkText(run.framework)}</td></tr>}</tbody></table></div></section>;
}
