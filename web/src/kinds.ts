import type { Job } from "./api";

// What a piece of work is called to the person: by what it does, never "job".
const KINDS: Record<string, string> = { train: "Training", eval: "Scoring", sample: "Attempts", command: "Script", subagent: "Subagent", prove: "Task checks", generate: "Data generation", teach: "Teacher answers", mine: "Task mining", research: "Research",
  score: "Scoring", ladder: "Model comparison", check: "Data check", lint: "Task checks", rewrite: "Task rewriting", label: "Reference answers", import: "Data import" };
/** What sort of work it was, in a word. */
export const workKind = (j: Pick<Job, "kind">) => KINDS[j.kind] ?? j.kind[0].toUpperCase() + j.kind.slice(1).replace(/_/g, " ");
