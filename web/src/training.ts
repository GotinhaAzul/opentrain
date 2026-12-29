import type { Job } from "./api";
import { pct } from "./ui";
import { useResource } from "./useResource";

// The project's training runs as the server groups them (kernel/training_runs.py). One run is one attempt at a model:
// its smoke run, tries, resumes, merge and scoring together. Nothing here works a fact out again; it only words them.

export type Verdict = "better" | "worse" | "unclear" | "no_base";
export type Score = {
  eval: string | null; model: string; test: string; on: string; metric: string | null; value: number | null; base: number | null; base_eval?: string;
  final: boolean; at: number | null; graded: number | null; higher_is_better: boolean | null; verdict: Verdict;
};
export type OwnScore = { metric: string; value: number; base?: number | null; higher_is_better?: boolean | null; rows?: number | null; model?: string; job: string };
export type RunModel = { name: string; kind: "version" | "script"; decision?: string | null; partial?: unknown; weights?: string; said?: boolean };
export type RunJob = { id: string; title: string; kind: string; state: Job["state"]; trains: boolean; smoke: boolean; why: string;
  time?: Job["time"]; cost_usd?: number | null; shared: boolean };
export type TrainingRun = {
  id: string; chat: string; title: string; parent: string | null;
  state: "training" | "scoring" | "scored" | "trained" | "failed" | "stopped";
  method?: string | null; base_model?: string | null; script: boolean; where?: string | null; gpu?: string | string[] | null;
  progress?: number | null; detail?: string | null; error?: string | null; started: number | null; ended: number | null;
  cost_usd: number; cost_estimated: boolean; models: RunModel[]; data: { name: string; kind: "dataset" | "script" | "file"; bytes?: number }[];
  score: Score | null; scores: Score[]; own_scores: OwnScore[]; main_job?: string; settings: Record<string, string | number | boolean>;
  jobs: RunJob[];
};
export type OtherWork = { id: string; title: string; kind: string; state: Job["state"]; chat: string; time?: Job["time"]; cost_usd?: number | null };
export type Training = { runs: TrainingRun[]; other: OtherWork[]; at: number };

/** Every training run of the project, or of one chat. */
export function useTraining(sid?: string, on = true) {
  return useResource<Training>(on ? `/api/training${sid ? `?session=${encodeURIComponent(sid)}` : ""}` : null, {
    events: (e) => e.type === "job.created" || e.type === "job.deleted" || (e.type === "job.updated" && !!e.data?.state),
    poll: 20000,
  });
}

export const isLive = (r: TrainingRun) => r.state === "training" || r.state === "scoring";

const RATE = /rate|accuracy|recall|precision|f1|solved|passed/;
/** A score the way a person reads it: a rate as a percentage, anything else as its number. */
export function scoreText(value: number | null | undefined, metric?: string | null) {
  if (value == null) return "–";
  return value >= 0 && value <= 1 && RATE.test(metric || "") ? pct(value) : String(+value.toPrecision(3));
}
export const metricName = (m?: string | null) => (m || "score").replace(/_/g, " ");

export type Tone = "good" | "bad" | "busy" | "plain" | "none";
/** Did it get better, in two or three words. */
export function verdictOf(r: TrainingRun): { text: string; tone: Tone } {
  if (r.state === "training") return { text: "Training", tone: "busy" };
  if (r.state === "scoring") return { text: "Scoring", tone: "busy" };
  if (r.score) {
    return { better: { text: "Better", tone: "good" as const }, worse: { text: "Worse", tone: "bad" as const },
      unclear: { text: "No clear change", tone: "plain" as const }, no_base: { text: "No base to compare", tone: "plain" as const } }[r.score.verdict];
  }
  if (r.state === "failed") return { text: "Failed", tone: "bad" };
  if (r.own_scores.length) return { text: ownWord(r.own_scores[0]), tone: "plain" };
  return r.state === "stopped" ? { text: "Stopped", tone: "none" } : { text: "No score", tone: "none" };
}

/** What a script's own score says beside the base it gave: never more than "looks", since OpenTrain did not check it. */
export function ownWord(s: OwnScore) {
  if (s.base == null || s.higher_is_better == null || s.value === s.base) return "Not checked";
  return (s.value > s.base) === s.higher_is_better ? "Looks better" : "Looks worse";
}

/** The best run so far: among those clearly better than the base, on the test the newest of them ran, since scores
 *  from two different tests cannot be ranked. */
export function bestRun(runs: TrainingRun[]): TrainingRun | null {
  const better = runs.filter((r) => r.score?.verdict === "better" && r.score.value != null)
    .sort((a, b) => (b.score!.at || 0) - (a.score!.at || 0));
  if (!better.length) return null;
  const s = better[0].score!;
  const up = s.higher_is_better !== false ? 1 : -1;
  return better.filter((r) => r.score!.test === s.test && r.score!.metric === s.metric)
    .reduce((a, b) => ((b.score!.value! - a.score!.value!) * up > 0 ? b : a));
}

/** The run's model: the one its score is of, else the last it made. */
export const modelOf = (r: TrainingRun) => (r.score?.model || r.models[r.models.length - 1]?.name)?.replace(/\/+$/, "").split("/").pop() || null;
export const costOf = (t: Training | undefined) =>
  t ? t.runs.reduce((n, r) => n + r.cost_usd, 0) + t.other.reduce((n, o) => n + (o.cost_usd || 0), 0) : 0;
export const runHref = (id: string) => `#/training/${encodeURIComponent(id)}`;
export const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
