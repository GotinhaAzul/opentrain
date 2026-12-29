import type { Job } from "./api";

// Why a piece of work failed, in one sentence a person can read, and the one line of its output that says so. The kind and
// the line are the server's (kernel/failures.py reads the log once, when the job ends); this only words them.

const SAID: Record<string, string> = {
  oom: "It ran out of memory.", killed: "It was killed before it finished.", auth: "A key or a permission was refused.",
  import: "A package it needs is missing or the wrong version.", data: "It could not read its data.", own_code: "The agent's script had a mistake in it.",
  timeout: "It ran out of time.", predict_timeout: "It ran out of time.", cold_start: "The model did not start in time.",
  server_crash: "The model server crashed while starting.", flashinfer: "The model server crashed.", deep_gemm: "The model server crashed.", hub_kernels: "The model could not be loaded.",
  connection: "The connection dropped.", infrastructure: "The GPU provider had a problem.", provider_stopped: "The GPU provider stopped it.",
  restart_lost: "OpenTrain restarted while it ran, and it stopped.", ungraded: "Nothing could be graded, so there is no score.", refused: "OpenTrain refused to run it.",
  predict_exit: "The script that asks the model stopped without answers.", sealed_changed: "The test changed after it was fixed, so a score would not count.",
  grader_changed: "The grading changed after the first score, so a new score would not compare.",
};
/** Kinds the server also gives to ordinary mistakes in a script (a wrong name, a missing key): the sentence is said only when
 *  the line really is about that. */
const NEEDS: Record<string, RegExp> = {
  import: /ModuleNotFoundError|ImportError|cannot import name|No matching distribution|version (conflict|mismatch)|requires [\w.-]+\s*[<>=]=/i,
  data: /JSONDecodeError|no training|empty (dataset|training)|could not render|missing (field|messages)/i,
  auth: /\b40[13]\b|unauthori[sz]ed|forbidden|denied|invalid (api )?key|gated|restricted|AuthenticationError:/i,
};
/** An exception that is a mistake in the code, whatever words are in it. */
const MISTAKE = /^(Attribute|Type|Name|UnboundLocal|Key|Index|Syntax|Indentation|ZeroDivision|Assertion|Recursion)Error\b/;
/** What OpenTrain itself adds under a job's output (what it billed, saved and wrote): never why it failed. */
const REPORT = /^(\[opentrain\]|Wrote \(|Kernels: |Saved weights: |Read from its output: |Training read from its output: |a Modal app named |the (?:job|run) ended, but |Modal app .* was started by this (?:job|run)|OPENTRAIN_METRIC )/;
/** Lines a person looks for when something broke. A count of zero ("0 errors") is not one. */
const WRONG = /(error|exception)\b|\b(traceback|failed|fatal|killed|out of memory|oom)\b/i, NONE = /\b(0|no|without) (errors?|failed|exceptions?)\b|\berrors?['"]?\s*[:=]\s*0\b/i;
export const looksWrong = (line: string) => WRONG.test(line) && !NONE.test(line);
/** The line a program ends on when it breaks: "ImportError: ...", "Error: ...". */
const THROWN = /^(?:[\w.]+\.)?\w*(?:Error|Exception|Timeout)\b:?\s*\S/;

export function whyFailed(j: Pick<Job, "error"> & { failure?: { kind?: string; evidence?: string } | null }): { text: string; line: string } {
  const kind = j.failure?.kind ?? "", lines = (j.error ?? "").split("\n").map((x) => x.trim()).filter((x) => x && !REPORT.test(x) && !/^exit code|Last log lines:$/.test(x) && !/^\w+: exit code -?\d+\./.test(x));
  const read = j.failure?.evidence?.trim() ?? "";
  const line = (read && !REPORT.test(read) ? read : [...lines].reverse().find((x) => THROWN.test(x)) ?? "").replace(/^(?:\w+\.)+(?=\w+(?:Error|Exception))/, "");
  if (SAID[kind] && (!NEEDS[kind] || (NEEDS[kind].test(line) && !MISTAKE.test(line)))) return { text: SAID[kind], line: line.slice(0, 220) };
  // a message written for people is the sentence itself; a program's own words go under one
  if (!line && lines.length === 1 && !/^File /.test(lines[0])) return { text: lines[0][0].toUpperCase() + lines[0].slice(1, 220), line: "" };
  if (THROWN.test(line)) return { text: "Its code stopped with an error.", line: line.slice(0, 220) };
  const last = [...lines].reverse().find((x) => !/^(File |[\^~\s]+$)/.test(x));
  return last ? { text: "It stopped with an error. The last thing it said:", line: last.slice(0, 220) } : { text: "It stopped with an error and did not say why.", line: "" };
}
/** The same on one line, for a row that has room for no more. */
export const whyInShort = (j: Parameters<typeof whyFailed>[0]) => { const w = whyFailed(j); return w.text.endsWith(":") ? `${w.text} ${w.line}` : w.text; };
