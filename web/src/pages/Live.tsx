import { measured } from "./Experiment";
import { ReactNode, RefObject, useEffect, useRef, useState } from "react";
import { api, events, Job, Message, Permission, Plan, Proposal, Question, ServerEvent } from "../api";
import { useApp } from "../App";
import { ago, dur, toastError, useNow } from "../ui";
import { useResource } from "../useResource";
import { LiveLog } from "./LiveLog";
import { JobGraphs } from "./JobGraphs";
import { LiveRun } from "./LiveRun";
import Artifacts, { Artifact, LiveDocument, livePages } from "./Artifacts";
import { ChatData } from "./ChatData";
import type { Metrics } from "./ChatMetrics";
import { EvalDetail } from "./Evals";
import Evaluations, { useTests } from "./Evaluations";
import { DatasetView } from "./Data";
import GridPage from "./Grid";
import { NoteRows, Page, RunRow, WorkRows } from "./RunRows";
import TrainingPage from "./Training";
import { bestRun, isLive, useTraining } from "../training";
import { chatHref } from "../place";
import { createPortal } from "react-dom";
import { fillMenu, useMenuSlot } from "../menuSlot";
import { PageIcon } from "./Sidebar";
import { JobDetail } from "./Jobs";
import { ended, isWork, openFailures, Spot, spotOf, written } from "./liveOrder";
import { doneOf, planPending, PlanView, Station, stationOf, stepsOf, usePlan } from "./Plan";
import { ThisRun } from "./Recipes";
import { RecipeDesignLive } from "./RecipeLive";
import { isResearch, ResearchLive, runningResearch } from "./Research";

// Live views, so nobody has to ask the agent "how is it going". Everything here updates from server events.
//   ChatLive       one chat's platform: an overview of what it is doing this minute, and a page each for its training
//                  runs, evaluations, data, recipe, notes and logs. Only this chat's work is ever on it.

export type Step = { id: string; name: string; title: string; label?: string; error?: string; state: string; at: number; output?: string };

const ACTION: Record<string, string> = {
  traces_scan: "Find sessions", traces_import: "Import sessions", tasks_mine: "Mine tasks",
  tasks_from_history: "Build tasks from commits", eval_request: "Start evaluation", dataset_train: "Start training",
  job_wait: "Wait for job", data_card: "Summarize data", artifact_make: "Update findings", propose: "Propose a step",
  question: "Ask for input", read: "Read file", bash: "Run command", grep: "Search files", status: "Check project",
  backends: "Check compute options", students: "Check model fit", train_estimate: "Estimate training cost",
  tasks_list: "List tasks", themes_set: "Group failures", themes_choose: "Choose a focus",
  moments: "Inspect failures", traces: "Review sessions", skill: "Read instructions", students_list: "List models",
};

/** The chat's recent steps, live: loaded per chat (and again on reconnect), then kept up by part events. With
 *  them, how the chat's latest agent turn ended (the message's `finish`, e.g. "interrupted"), so a turn cut off
 *  mid-step is known from the record, not guessed from an error's wording. */
export function useSteps(sid: string, keep = 10): { steps: Step[]; finish?: string; loaded: boolean } {
  const history = useResource<Message[]>(`/api/session/${sid}/message`);
  const [steps, setSteps] = useState<{ sid: string; list: Step[] }>({ sid, list: [] });
  const [finish, setFinish] = useState<{ sid: string; v?: string }>({ sid });
  useEffect(() => {
    if (!history.data) return;
    const lastUser = history.data.map((m) => m.role).lastIndexOf("user");
    const list = history.data.slice(lastUser + 1).flatMap((m) => m.parts.filter((p) => p.tool).map((p) => ({ ...toStep(p.id, p.tool!, p.tool?.time?.start || m.time?.created),
      output: typeof p.tool?.metadata?.output === "string" ? (p.tool.metadata.output as string) : undefined }))).slice(-keep);
    setSteps({ sid, list });
    setFinish({ sid, v: [...history.data].reverse().find((m) => m.role === "assistant")?.finish });
  }, [sid, history.data, keep]);
  useEffect(() => events.on((e) => {
    const d = e.data || {};
    if (d.session_id === sid && e.type === "message.created") {
      if (d.role === "user") setSteps({ sid, list: [] });
      if (d.role === "assistant" || d.role === "user") setFinish({ sid });
    }
    if (d.session_id === sid && e.type === "message.updated" && typeof d.finish === "string") setFinish({ sid, v: d.finish });
  }), [sid]);
  useEffect(() => events.on((e) => {
    const d = e.data || {};
    if ((e.type !== "part.created" && e.type !== "part.updated") || !d.tool) return;
    // an update carries only what changed: merge it into the step it belongs to
    setSteps((cur) => {
      if (cur.sid !== sid) return cur;
      const ss = cur.list;
      const i = ss.findIndex((x) => x.id === d.id);
      if (i >= 0) {
        const n = [...ss];
        const t = d.tool.name || d.tool.title ? toStep(d.id, { ...d.tool, name: d.tool.name || ss[i].name }) : null;
        n[i] = { ...ss[i], state: d.tool.error ? "error" : d.tool.state || ss[i].state, error: d.tool.error || ss[i].error,
          title: t ? t.title : ss[i].title, label: t ? t.label : ss[i].label,
          output: typeof d.tool.metadata?.output === "string" ? d.tool.metadata.output : ss[i].output };
        return { sid, list: n };
      }
      if (d.session_id !== sid || !d.tool.name) return cur;
      return { sid, list: [...ss, toStep(d.id, d.tool, e.time)].slice(-keep) };
    });
  }), [sid, keep]);
  return { steps: steps.sid === sid ? steps.list : [], finish: finish.sid === sid ? finish.v : undefined, loaded: !!history.data };
}

type ChatAsks = { q: Question[]; p: Proposal[]; perms: Permission[] };

/** The version of Live's main document on screen. A newer version is applied at once while the reader is at the
 *  top of the panel; further down it waits (the page never moves under them) and `pending` says one is ready.
 *  Scrolling back to the top, or `apply`, shows it. Equal or older versions are ignored. */
function useHeldDoc(latest: Artifact | null, root: RefObject<HTMLElement | null>) {
  const [shown, setShown] = useState<Artifact | null>(latest);
  const want = useRef(latest);
  want.current = latest;
  const scroller = () => root.current?.closest(".panel-body") as HTMLElement | null;
  const atTop = () => (scroller()?.scrollTop ?? 0) <= 48 && !window.getSelection()?.toString();
  useEffect(() => {
    if (!latest) { setShown(null); return; }
    setShown((cur) => (!cur || cur.id !== latest.id && atTop() || cur.id === latest.id && latest.version > cur.version && atTop()
      ? latest : cur.id === latest.id && latest.version === cur.version ? latest : cur));
  }, [latest]); // eslint-disable-line react-hooks/exhaustive-deps
  const pending = !!latest && !!shown && (latest.id !== shown.id || latest.version > shown.version);
  useEffect(() => {
    const el = scroller();
    if (!pending || !el) return;
    const onScroll = () => { if (atTop()) setShown(want.current); };
    el.addEventListener("scroll", onScroll, { passive: true });
    return () => el.removeEventListener("scroll", onScroll);
  }, [pending]); // eslint-disable-line react-hooks/exhaustive-deps
  return { shown, pending, apply: () => setShown(want.current) };
}

type Release = { state: string; at?: number; evidence?: string };
const releaseOf = (j: Job) => (j as Job & { release?: Release }).release;

const NEWS: Partial<Record<Spot, string>> = { plan: "A plan needs your approval", decision: "A decision is waiting",
  scores: "Scores are in", data: "Your data is explained", failed: "Something failed", result: "New result", notes: "New findings", recipe: "The recipe is ready" };

/** What the overview has at its foot. It follows `spot` on its own, but not while the person is reading further down:
 *  then the change waits behind one button (`news`). */
function useSpot(spot: Spot | null, root: RefObject<HTMLElement | null>) {
  const [shown, setShown] = useState(spot);
  useEffect(() => {
    if (spot === shown) return;
    const el = root.current?.closest(".panel-body");
    if (!el || el.scrollTop <= 48 || !shown) { setShown(spot); return; }
    const onScroll = () => { if (el.scrollTop <= 48) setShown(spot); };
    el.addEventListener("scroll", onScroll, { passive: true });
    return () => el.removeEventListener("scroll", onScroll);
  }, [spot, shown, root]);
  return { shown, news: spot !== shown && spot ? NEWS[spot] : undefined, apply: () => setShown(spot) };
}

type NavItem = { page: string; label: string; icon: string; n?: number; on: boolean; mark?: "busy" | "warn" };
const ICON = {
  overview: "M2.5 2.5h5v6h-5z M10.5 2.5h5v3h-5z M10.5 8.5h5v7h-5z M2.5 11.5h5v4h-5z",
  training: "M1 10h3.5l2.5-7 4 13 2.5-6H17", evaluations: "M2 5l1.5 1.5L6 3 M9 5h7 M2 13l1.5 1.5L6 11 M9 13h7",
  data: "M3 5a6 2.5 0 1 0 12 0 6 2.5 0 1 0-12 0v9c0 3.4 12 3.4 12 0V5 M3 9.5c0 3.4 12 3.4 12 0",
  recipe: "M4 2h10v14H4z M2 5h4 M2 9h4 M2 13h4 M9 6h2", notes: "M4 1.5h7l3.5 3.5v11.5H4z M11 1.5V5h3.5 M6.5 9h5 M6.5 12.5h5",
  logs: "M2 3h14v12H2z M5 7l2.5 2L5 11 M9.5 11.5h3.5",
};

/** The chat's own menu: a page is on it once the chat has something for it. */
function Nav({ sid, items, at, onPick }: { sid: string; items: NavItem[]; at: string; onPick?: () => void }) {
  return <nav className="pf-nav" aria-label="This chat">{items.filter((x) => x.on || x.page === at).map((x) => (
    <a key={x.page} href={chatHref(sid, x.page)} onClick={onPick} aria-current={x.page === at ? "page" : undefined}>
      <PageIcon d={x.icon} /><span>{x.label}</span>
      {x.mark ? <i className={`pf-mark is-${x.mark}`} title={x.mark === "warn" ? "Waiting for you" : "Running"} /> : x.n ? <small>{x.n}</small> : null}
    </a>))}</nav>;
}

/** One chat's platform, beside its conversation. `page` and `arg` are in the address, so a link, a reload and the back
 *  button all work. The overview is what matters this minute, top to bottom: what waits on you, the plan drawn as a board,
 *  what is broken, what runs, the last result and the newest page about it. Every fact in it comes from the app's own
 *  records (`liveOrder`), so it is right even when the agent writes nothing. `pages`: pages the agent put nowhere in
 *  particular. `onContent` hears whether there is anything to show; the panel stays away until there is. `onShow`: its menu,
 *  which can be in the sidebar while Live is hidden, was used. */
export function ChatLive({ sid, page = "", arg, pages = [], onContent, onShow }: { sid: string; page?: string; arg?: string; pages?: Artifact[]; onContent?: (any: boolean) => void; onShow?: () => void }) {
  const { jobs, busy, open, asks: all, artifacts, sessions } = useApp();
  const { steps, finish, loaded } = useSteps(sid);
  const asks: ChatAsks = {
    q: all.questions.filter((q) => q.session_id === sid),
    p: all.proposals.filter((p) => p.session_id === sid),
    perms: all.permissions.filter((p) => p.session_id === sid),
  };
  const decisions = open.filter((a) => a.session_id === sid);
  const mine = jobs.filter((j) => (j.chat_id ?? j.session_id) === sid); // its subagents' jobs too
  const running = mine.filter((j) => !ended(j));
  const { plan } = usePlan(sid);
  const agent = busy[sid] ?? sessions.find((s) => s.id === sid)?.status;
  const working = !!agent && agent !== "idle" && agent !== "waiting";
  const asked = asks.q.length + asks.p.length + asks.perms.length;
  // A plan waiting for the person's click, first time or after a revision: Live shows it with its Approve
  // button whenever it waits, since nothing past the approved steps runs until it is approved.
  const pendingPlan = planPending(plan);
  const cut = !working && agent !== "waiting" && finish === "interrupted";
  // the recipe agent works in its own chat: while it designs, its real steps are this chat's status
  const designing = sessions.filter((s) => s.parent_id === sid && s.agent === "recipe")
    .find((s) => { const st = busy[s.id] ?? s.status; return !!st && st !== "idle"; });
  // OpenTrain's research for this chat, while it runs: plans and training wait for its recipe
  const researching = runningResearch(mine, sid);

  const inTab = (tab: string) => (artifacts || []).filter((a) => a.session_id === sid && a.tab === tab);
  const dataPages = inTab("data").sort((a, b) => written(b) - written(a)), scorePages = inTab("metrics").sort((a, b) => written(b) - written(a)), runPages = inTab("runs");
  const { main, recipe: filed, earlier } = livePages(artifacts, sid);
  const recipe = filed ?? (main?.kind === "recipe_design" ? main : null);
  const failures = openFailures(mine, plan);
  const spot = spotOf({ planPending: pendingPlan, decisions, jobs: mine, plan, data: dataPages, scores: scorePages,
    notes: main === recipe ? null : main, recipe });

  const root = useRef<HTMLDivElement>(null);
  const at = useSpot(spot, root);
  // The newest page, in full under the work, unless something runs or waits: then that is the thing to look at and the
  // page is a line. The recipe has a page of its own, so here it is only ever a line that leads there.
  const notes = main === recipe ? null : main;
  const newest = [notes, dataPages[0], scorePages[0]].filter((a): a is Artifact => !!a).sort((a, b) => written(b) - written(a))[0] ?? null;
  const lead = at.shown && ["plan", "decision", "running"].includes(at.shown) ? null : newest;
  const doc = useHeldDoc(lead, root);
  const head = useRef<HTMLHeadingElement>(null);
  const [fullPlan, setFullPlan] = useState(false);
  const training = useTraining(sid, mine.length > 0).data;
  const news = at.news ?? (doc.pending ? "New findings" : undefined);
  const showNew = () => {
    doc.apply();
    at.apply();
    requestAnimationFrame(() => root.current?.closest(".panel-body")?.scrollTo({ top: 0 }));
  };

  // the other pages' records, read only once there can be something in them
  const started = mine.some(isWork) || !!plan || dataPages.length > 0;
  const scored = mine.filter((j) => j.kind === "eval" || j.kind === "sample").sort((a, b) => startedAt(b) - startedAt(a));
  const metrics = useResource<Metrics>(started ? `/api/session/${sid}/metrics` : null, { events: jobEnded, poll: 30_000 }).data;
  const tests = useTests(sid, started) ?? [];
  const used = new Map<string, number>();
  for (const d of (training?.runs ?? []).flatMap((x) => x.data)) if (d.kind === "dataset") used.set(d.name, (used.get(d.name) ?? 0) + 1);
  const hasData = started || used.size > 0;
  const hasScores = scorePages.length > 0 || scored.length > 0 || tests.length > 0 || !!metrics?.attempts.length;
  const latest = mine.filter((j) => ended(j) && isWork(j)).sort((a, b) => (b.time?.ended || 0) - (a.time?.ended || 0))[0];
  const noted = [...(notes ? [notes] : []), ...runPages, ...pages, ...earlier].filter((a) => a.kind !== "experiment").sort((a, b) => written(b) - written(a));
  const best = bestRun(training?.runs ?? []);

  // a page the chat points at opens here
  const show = useRef<(id?: string) => void>(() => {});
  useEffect(() => {
    show.current = (id) => {
      const a = (artifacts || []).find((x) => x.id === id);
      if (a?.kind === "canonical_plan") setFullPlan(true);
      location.hash = !id || a?.kind === "canonical_plan" ? chatHref(sid) : chatHref(sid, "notes", id);
    };
  });
  useEffect(() => {
    const f = (e: Event) => show.current((e as CustomEvent<string | undefined>).detail);
    window.addEventListener("opentrain:open-live", f);
    return () => window.removeEventListener("opentrain:open-live", f);
  }, []);
  const { slot } = useMenuSlot();
  const body = useRef<HTMLDivElement>(null);
  useEffect(() => { body.current?.scrollTo({ top: 0 }); }, [page, arg]);

  const any = !!plan || mine.length > 0 || decisions.length > 0 || !!main || !!page || earlier.length > 0 || hasData || hasScores || runPages.length > 0 || pages.length > 0 || cut || !!designing || !!researching;
  useEffect(() => { onContent?.(any); }, [any, onContent]);
  const known = any || loaded;
  useEffect(() => { if (known) fillMenu(any); }, [any, known]);

  // What the agent is doing, above what runs. A turn cut off says so, with a way to carry on.
  let status: ReactNode = null;
  if (researching) status = <>{<ResearchLive job={researching} />}{designing && <RecipeDesignLive sid={designing.id} />}</>;
  else if (designing) status = <RecipeDesignLive sid={designing.id} />;
  else if (cut || (working && !running.length && !asked && !pendingPlan)) status = <DoingNow sid={sid} steps={steps} working={working} cut={cut} />;

  const waiting = asked > 0 || pendingPlan || decisions.length > 0;
  const overview = <>
    {news && <div className="live-new-wrap"><button className="live-new" onClick={showNew}>{news} ↑</button></div>}
    {(asked > 0 || spot === "decision") && <Waiting page={asked ? undefined : decisions[0]} />}
    {plan && plan.steps.length > 0 && <PlanBoard sid={sid} plan={plan} jobs={mine} full={fullPlan} setFull={setFullPlan} />}
    {pendingPlan && <PlanView sid={sid} />}
    {status}
    {running.some((j) => !isResearch(j)) && <section className="live-evidence" aria-label="Current work">
      {running.filter((j) => !isResearch(j)).map((j) => <LiveRun key={j.id} job={j} />)}
    </section>}
    {failures.length > 0 && <section className="live-results" aria-label="Not fixed yet">
      <h3 className="live-k">{failures.length === 1 ? "Failed, not fixed yet" : `${failures.length} failed, not fixed yet`}</h3>
      {failures.map((j) => <ResultRow key={j.id} job={j} />)}
    </section>}
    {running.length > 0 && <LiveLog jobs={mine}><ThisRun sid={sid} /></LiveLog>}
    {!running.length && latest && !failures.includes(latest) && <section className="live-results" aria-label="Latest result">
      <h3 className="live-k">Latest result</h3>
      <ResultRow job={latest} />
    </section>}
    {best && <section aria-label="Best so far"><h3 className="live-k">Best so far</h3><div className="rv-card tr-list"><RunRow run={best} /></div></section>}
    {doc.shown && <LiveDocument shown={doc.shown} headRef={head} behind={endedAfter(mine, written(doc.shown))} />}
    {at.shown === "recipe" && recipe && <section aria-label="Recipe"><h3 className="live-k">Recipe</h3><NoteRows notes={[recipe]} /></section>}
    {!doc.shown && newest && <section aria-label="Newest page"><h3 className="live-k">Newest page</h3><NoteRows notes={[newest]} /></section>}
    {!any && <p className="live-empty">No activity yet.</p>}
  </>;

  const items: NavItem[] = [
    { page: "", label: "Overview", icon: ICON.overview, on: true, mark: waiting ? "warn" : undefined },
    { page: "training", label: "Training", icon: ICON.training, on: !!training?.runs.length, n: training?.runs.length, mark: training?.runs.some(isLive) ? "busy" : undefined },
    { page: "evaluations", label: "Evaluations", icon: ICON.evaluations, on: hasScores },
    { page: "data", label: "Data", icon: ICON.data, on: hasData },
    { page: "recipe", label: "Recipe", icon: ICON.recipe, on: !!recipe },
    { page: "notes", label: "Notes", icon: ICON.notes, on: noted.length > 0, n: noted.length },
    { page: "logs", label: "Logs", icon: ICON.logs, on: mine.length > 0, n: mine.length, mark: running.length ? "busy" : undefined },
  ];
  // one page is reached from the list it is in, so that is what the menu marks and where Back goes
  const opened = page === "notes" && arg ? (artifacts || []).find((a) => a.id === arg.split("?")[0]) : undefined;
  const marked = opened?.tab === "data" ? "data" : opened?.tab === "metrics" ? "evaluations" : opened && opened.id === recipe?.id ? "recipe" : page;
  const here = items.find((x) => x.page === marked) ?? items[0];
  const back = { label: here.label, href: chatHref(sid, here.page) };
  const one = (what: ReactNode) => <Page back={back}>{what}</Page>;
  const shown = here.page === "" ? overview
    : opened || (page === "notes" && arg) ? here.page === "recipe" ? <Page title="Recipe"><Artifacts id={arg} /></Page> : one(<Artifacts id={arg} />)
    : here.page === "training" ? <TrainingPage sid={sid} id={arg} data={training} />
    : here.page === "evaluations" ? arg?.startsWith("rows/") ? one(<GridPage dataset={arg.slice(5)} />) : arg ? one(<EvalDetail id={arg} />) : <Evaluations sid={sid} tests={tests} pages={scorePages} work={scored} />
    : here.page === "data" ? arg ? one(<DatasetView name={arg} />) : <ChatData sid={sid} pages={dataPages} used={[...used].map(([name, runs]) => ({ name, runs }))} />
    : here.page === "recipe" ? <Page title="Recipe">{recipe ? <Artifacts id={recipe.id} /> : <p className="rv-muted">No recipe yet.</p>}</Page>
    : here.page === "notes" ? <Page title="Notes">{noted.length ? <NoteRows notes={noted} /> : <p className="rv-muted">No notes yet.</p>}</Page>
    : arg ? one(<JobDetail id={arg} />) : <Logs jobs={mine} />;

  const nav = <Nav sid={sid} items={items} at={here.page} onPick={onShow} />;
  return (
    <div className="pf">
      {slot ? createPortal(nav, slot) : nav}
      <div className="panel-body" ref={body}><div className={`now live-view live-panel${here.page ? " is-page" : ""}`} ref={root}>{shown}</div></div>
    </div>
  );
}

const startedAt = (j: Job) => j.time?.started || j.time?.created || 0;

/** Every piece of work the chat ran, newest first; one opens to its log. A finished one whose GPU may still be billing
 *  is said first. */
function Logs({ jobs }: { jobs: Job[] }) {
  const [show, setShow] = useState("All");
  const work = [...jobs].sort((a, b) => startedAt(b) - startedAt(a));
  const kinds = [["All", work], ["Running", work.filter((j) => !ended(j))], ["Failed", work.filter((j) => j.state === "failed")]] as const;
  const holding = work.filter((j) => ended(j) && ["failed", "pending"].includes(releaseOf(j)?.state ?? ""));
  return (
    <Page title="Logs">
      {holding.length > 0 && <p className="cmp-limits" role="status">{holding.length === 1 ? `The GPU of “${holding[0].title}”` : `The GPUs of ${holding.length} pieces of work`} may
        still be on and billing: the provider has not confirmed the stop.</p>}
      {work.length > 3 && <div className="rv-filters">{kinds.map(([k, js]) => (k === "All" || js.length > 0 || k === show) &&
        <button key={k} className={`rv-chip ${show === k ? "on" : ""}`} aria-pressed={show === k} onClick={() => setShow(k)}>{k} {js.length}</button>)}</div>}
      <WorkRows work={kinds.find(([k]) => k === show)![1]} />
    </Page>
  );
}

const jobEnded = (e: ServerEvent) => e.type === "job.updated" && !!e.data?.state && e.data.state !== "running";

/** The plan drawn as on a whiteboard: a box per step, arrows in the order they run, steps that run side by side stacked
 *  in one place. It is there from the moment there is a plan, and follows the work: done, running, to come. A box
 *  opens to what the step came to; the whole plan (brief, prices, approvals) is a click away once approved. */
function PlanBoard({ sid, plan, jobs, full, setFull }: { sid: string; plan: Plan; jobs: Job[]; full: boolean; setFull: (on: boolean) => void }) {
  const [pick, setPick] = useState<string | null>(null);
  // what each step has come to is the server's word, the same the agent reads; nothing is worked out again here
  const steps = stepsOf(plan).map((step) => ({ step, state: stationOf(step),
    jobs: jobs.filter((j) => step.all_runs?.some((r) => r.job_id === j.id) ?? step.job_id === j.id) }));
  const columns: (typeof steps)[] = [];
  for (const s of steps) {
    const last = columns[columns.length - 1];
    if (s.step.parallel_group && last?.[0].step.parallel_group === s.step.parallel_group) last.push(s);
    else columns.push([s]);
  }
  const running = steps.findIndex((s) => s.state === "running");
  const chosen = steps.find((s) => s.step.id === pick);
  return (
    <section className="plan-board" aria-label="Plan progress">
      <div className="work-caption">
        <span>{!plan.approved ? `The plan · ${steps.length} ${steps.length === 1 ? "step" : "steps"}`
          : running >= 0 ? `Plan · step ${running + 1} of ${steps.length}` : `Plan · ${doneOf(plan)}`}</span>
        {plan.approved && <button className="link-ish" aria-expanded={full} onClick={() => setFull(!full)}>{full ? "Hide details" : "Full plan"}</button>}
      </div>
      <ol className="board">
        {columns.map((column) => (
          <li key={column[0].step.id}>
            {column.map(({ step, state }) => (
              <button key={step.id} className={`board-box st-${state}`} aria-expanded={pick === step.id} title={step.label}
                onClick={() => setPick(pick === step.id ? null : step.id)}>
                <small>{steps.findIndex((s) => s.step.id === step.id) + 1} · {state === "done" ? "✓ " : state === "failed" ? "✕ " : ""}{STATION_WORD[state]}</small>
                <strong>{step.label}</strong>
              </button>
            ))}
            {column.length > 1 && <small className="branch-label">In parallel</small>}
          </li>
        ))}
      </ol>
      {(plan.others?.length ?? 0) > 0 && <ul className="board-others" aria-label="Also running">
        {plan.others!.map((o) => <li key={o.job_id} className="board-box st-running">
          <small>also running{o.fits.length > 0 ? " · not on a step yet" : ""}</small>
          <strong>{o.title}</strong>
          {o.fits.length > 0 && <small className="muted">could be: {o.fits.map((f) => f.label).join(" or ")}</small>}
        </li>)}
      </ul>}
      {chosen && <div className="board-step">
        {chosen.step.note && <p className="small">{chosen.step.note}</p>}
        {chosen.step.check && <p className="small">{chosen.step.check}</p>}
        {chosen.jobs.filter(ended).map((j) => <ResultRow key={j.id} job={j} />)}
        {!chosen.step.note && !chosen.jobs.some(ended) && <p className="small muted">{chosen.state === "running" ? "Running now, below." : "Nothing ran for this step yet."}</p>}
      </div>}
      {plan.approved && full && <PlanView sid={sid} />}
    </section>
  );
}

const STATION_WORD: Record<Station["state"], string> = { done: "done", unseen: "ended, not checked", failed: "failed", stopped: "stopped", running: "running", todo: "planned", skipped: "dropped" };

/** How many runs ended after a page was written (a subagent's job is not news the page has to carry). */
function endedAfter(jobs: Job[], at: number): number {
  return at ? jobs.filter((j) => j.kind !== "subagent" && j.state !== "running" && (j.time?.ended || 0) > at).length : 0;
}

/** What a finished job came to. One that stopped partway says so before what it had measured by then. */
function outcomeOf(j: Job, m: ReturnType<typeof measured>): string {
  const cut = j.state === "failed" ? "failed" : j.state === "cancelled" ? "stopped" : null;
  if (m && m.graded) return `${cut ? `${cut} partway · ` : ""}${m.passed} of ${m.graded} passed`;
  if (cut) return cut === "failed" && (j.kind === "eval" || j.kind === "sample") ? "failed before measuring anything" : cut;
  return j.kind === "train" ? "training finished" : "finished";
}

/** One finished job: a mark for how it ended, what it measured; it opens to the job itself, log and all. */
function ResultRow({ job: j }: { job: Job }) {
  const [open, setOpen] = useState(false);
  const m = measured(j);
  const mark = j.state === "failed" ? "failed" : j.state === "cancelled" ? "skipped" : "done";
  const pct = m && m.graded ? m.passed / m.graded : null;
  const r = releaseOf(j);
  const rel = !r || r.state === "not_needed" || r.state === "unknown" ? null : r.state === "released" ? { text: "machine released", warn: false }
    : r.state === "failed" ? { text: "machine may still be running", warn: true } : { text: "release unconfirmed", warn: true };
  return (
    <div className="live-result-item">
      <button className="live-result" aria-expanded={open} onClick={() => setOpen(!open)}>
        <span className={`res-dot st-${mark}`} aria-hidden="true">{mark === "failed" ? "✕" : mark === "skipped" ? "–" : "✓"}</span>
        <div><b>{j.title}</b>
          <span>{outcomeOf(j, m)}
            {j.time?.ended ? ` · ${ago(j.time.ended)}` : ""}{rel && <span className={rel.warn ? "live-rel warn" : "live-rel"}> · {rel.text}</span>}</span>
          {j.state === "failed" && j.error && <span className="live-err">{j.error.slice(0, 200)}</span>}</div>
        {pct !== null && <span className="live-meter" aria-hidden="true"><i style={{ width: `${Math.max(pct * 100, 3)}%` }} /></span>}
        <span aria-hidden="true" className="faint">{open ? "−" : "+"}</span>
      </button>
      {open ? <div className="live-section-body"><JobDetail id={j.id} /></div> : !!j.views?.length && <JobGraphs job={j} />}
    </div>
  );
}

/** One line saying the chat waits on you, and a jump to where you answer: the question in the chat, or the page
 *  that asks a decision. Nothing of the question itself is repeated here. */
function Waiting({ page }: { page?: Artifact }) {
  const go = () => {
    window.dispatchEvent(new CustomEvent("opentrain:show-chat"));
    setTimeout(() => {
      const ask = document.querySelector(".chat-col .ask, .chat-col .decision-pin");
      ask?.scrollIntoView({ behavior: "smooth", block: "center" });
      (ask?.querySelector("button, input, textarea") as HTMLElement | null)?.focus({ preventScroll: true });
    }, 60);
  };
  return page
    ? <button className="waiting-row" onClick={go}>
      <span className="waiting-what"><b>{page.decision?.question || page.title}</b></span><span>Decide →</span></button>
    : <button className="waiting-row" onClick={go}><b>Reply needed</b><span>Reply →</span></button>;
}

function toStep(id: string, tool: { name?: string; state?: string; title?: string; error?: string }, at?: number): Step {
  const name = tool.name || "step";
  const action = ACTION[name] || name.replace(/_/g, " ");
  const label = (tool.title && tool.title !== tool.name ? tool.title : action).slice(0, 140);
  return { id, name, title: action, label: label[0].toUpperCase() + label.slice(1), error: tool.error,
    state: tool.error ? "error" : tool.state || "pending", at: at || Date.now() / 1000 };
}

/** What the agent is doing this minute, on top of Live, plan or no plan: the step running now and for how long
 *  (its latest output a click away), "Thinking" between steps, or, when the turn was cut off (its message
 *  finished as "interrupted"), that it stopped and a way to carry on. A still dot, no spinner: the time moving
 *  says it is alive. */
function DoingNow({ sid, steps, working, cut }: { sid: string; steps: Step[]; working: boolean; cut: boolean }) {
  const step = [...steps].reverse().find((s) => s.state === "running");
  const last = steps[steps.length - 1];
  const now = useNow(working);
  const [sending, setSending] = useState(false);
  if (cut) {
    const carryOn = async () => {
      setSending(true);
      try { await api.post(`/api/session/${sid}/prompt`, { text: "Carry on from where you stopped.", said: "" }); } catch (e) { toastError(e); }
      finally { setSending(false); }
    };
    return (
      <div className="doing doing-cut live-status">
        <span className="live-dot warn" aria-hidden="true" />
        <span className="doing-what">{last?.state === "error"
          ? <><b>Stopped mid-step</b> · {last.label}</> : <b>The agent stopped before finishing its reply</b>}</span>
        <button className="btn sm" disabled={sending} aria-busy={sending} onClick={carryOn}>{sending ? "Sending…" : "Carry on"}</button>
      </div>
    );
  }
  if (!working) return null;
  const secs = step ? Math.max(0, Math.round(now - step.at)) : 0;
  // Show actual work in this turn. Parallel calls have no implied order.
  const active = steps.filter((s) => s.state === "running" || s.state === "pending");
  if (!steps.length) return <p className="live-status"><span className="live-dot on" />Working…</p>;
  return <Activity steps={active.length ? active : steps.slice(-3)} elapsed={step ? dur(secs) || "just now" : undefined} />;
}

function Activity({ steps, elapsed }: { steps: Step[]; elapsed?: string }) {
  const count = steps.filter((s) => s.state === "running").length;
  const label = count > 1 ? `${count} tools running in parallel` : count ? "Working now" :
    steps.some((s) => s.state === "pending") ? "Queued" : "Recent steps";
  return (
    <section className="work-map" aria-label="Agent activity">
      <div className="work-caption"><span>{label}</span>{elapsed && count === 1 && <span>{elapsed}</span>}</div>
      <div className="activity-steps">
        {steps.map((s) => (
          <details key={s.id}>
            <summary>
              <span className={`activity-mark is-${s.state}`} aria-hidden="true">
                {s.state === "completed" ? "✓" : s.state === "error" ? "×" : "•"}
              </span>
              <span>{s.label}</span><small>{s.state}</small>
            </summary>
            <pre>{s.error || s.output?.trimEnd().split("\n").slice(-8).join("\n") || (s.label !== s.title ? s.title : "No output recorded.")}</pre>
          </details>
        ))}
      </div>
    </section>
  );
}
