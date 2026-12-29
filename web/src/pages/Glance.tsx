import { useEffect, useRef, useState } from "react";
import { apiAt, type Plan, type Question } from "../api";
import type { SideChat } from "../chatStanding";
import { currentDirectory } from "../place";
import { isLive, plural, type Training, verdictOf } from "../training";
import { money, pct, Progress, toastError } from "../ui";
import { QuestionAsk } from "./Asks";
import { send } from "./Composer";
import { Spark } from "./kit";
import { displayTitle } from "./names";
import { doneOf, planPending, stationOf, stepsOf } from "./Plan";
import { ScoreLine } from "./RunRows";

// A look into a chat without going there: what it asks, what it is on, how its newest training run goes, what its agent said
// last, and a line to answer it. Everything here is the chat's own record; a part with nothing to show is not drawn.

type Seen = { id: string; plan: Plan | null; training: Training | null; said: string; asks?: Question };

/** An answer's first lines as plain words. */
const plain = (s: string) => s.replace(/```[\s\S]*?(```|$)/g, "").replace(/^\s*\|.*$/gm, "").replace(/^#+\s*/gm, "").replace(/\[([^\]]*)\]\([^)]*\)/g, "$1")
  .replace(/[*_`]{1,3}(\S[^*_`]*)[*_`]{1,3}/g, "$1").replace(/^[-*] /gm, "• ").replace(/\n{3,}/g, "\n\n").trim();

export function Glance({ chat, root, onOpen, onBack }: { chat: SideChat; root: string; onOpen: () => void; onBack: () => void }) {
  const [seen, setSeen] = useState<Seen | null>(null);
  const [text, setText] = useState(""), [sent, setSent] = useState<string | null>(null), [busy, setBusy] = useState(false);
  const again = useRef<() => void>(() => {});
  const id = chat.id;

  useEffect(() => {
    setText(""); setSent(null);
    let on = true;
    const at = apiAt(root), s = encodeURIComponent(id);
    const look = async () => {
      const [plan, training, last, asks] = await Promise.all([
        at.get<Plan | null>(`/api/session/${s}/plan`).catch(() => null),
        at.get<Training>(`/api/training?session=${s}`).catch(() => null),
        at.get<{ text: string }>(`/api/session/${s}/last`).catch(() => null),
        root === currentDirectory() ? at.get<Question[]>("/api/question").catch(() => []) : []]);
      if (on) setSeen({ id, plan, training, said: plain(last?.text ?? ""), asks: asks.find((x) => x.session_id === id) });
    };
    again.current = () => void look();
    const soon = setTimeout(look, 90), every = setInterval(look, 5000);  // moving through the list asks for none of what is passed
    return () => { on = false; clearTimeout(soon); clearInterval(every); };
  }, [id, root]);

  const reply = async () => {
    const t = text.trim();
    if (!t || busy) return;
    setBusy(true);
    try { await send(id, t, [], [], false, apiAt(root)); setSent(t); setText(""); } catch (e) { toastError(e); } finally { setBusy(false); }
  };

  const got = seen?.id === id ? seen : null, plan = got?.plan;
  const steps = plan ? stepsOf(plan) : [], step = steps.find((s) => stationOf(s) === "running") ?? steps.find((s) => stationOf(s) === "todo");
  const run = got?.training?.runs[0], verdict = run && verdictOf(run);
  const question = got?.asks;

  return (
    <section className="glance" aria-label={`A look at ${displayTitle(chat.title, "this chat")}`}>
      <button type="button" className="glance-t" tabIndex={-1} onClick={onOpen}><strong>{displayTitle(chat.title, "New chat")}</strong><span>Open ↵</span></button>
      <div className="glance-in" aria-busy={!got}>
        {question && <QuestionAsk q={question} onDone={() => again.current()} />}
        {plan && (planPending(plan)
          ? <div className="glance-row is-need"><b>A plan to approve</b><span>{plural(steps.length, "step")}{plan.estimate_usd ? `, about ${money(plan.estimate_usd)}` : ""}</span></div>
          : steps.length > 0 && <div className="glance-row"><b>{step ? step.label : "Plan finished"}</b><span>{stationOf(step ?? steps[0]) === "running" ? "running" : step ? "next" : ""} · {doneOf(plan)}</span></div>)}
        {run && <div className="glance-run">
          <div><b>{run.title}</b><small className={`is-${verdict!.tone}`}>{isLive(run) && run.progress != null ? pct(run.progress) : verdict!.text}</small>
            {isLive(run) && run.progress != null && <Progress value={run.progress} />}<ScoreLine run={run} /></div>
          {run.trend && <Spark points={run.trend.points} label={run.trend.of} />}
        </div>}
        {got?.said && <p className="glance-said">{got.said}</p>}
        {got && !plan && !run && !got.said && !question && <p className="glance-said is-none">Nothing said yet.</p>}
      </div>
      {sent ? <p className="glance-sent" role="status">Sent: {sent}</p> : null}
      <form className="glance-reply" onSubmit={(e) => { e.preventDefault(); void reply(); }}>
        <input data-glance-reply value={text} onChange={(e) => setText(e.target.value)} placeholder="Reply without leaving" aria-label="Reply to this chat"
          onKeyDown={(e) => { e.stopPropagation(); if (e.key === "Escape" || (e.key === "Tab" && e.shiftKey)) { e.preventDefault(); onBack(); } }} />
        {text.trim() ? <button className="btn sm" disabled={busy}>Send</button> : <kbd>Tab</kbd>}
      </form>
    </section>
  );
}
