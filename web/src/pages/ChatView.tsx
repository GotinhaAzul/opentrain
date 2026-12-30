import { CSSProperties, KeyboardEvent, MouseEvent, PointerEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { store, stored, useApp } from "../App";
import { chatHref, inChat, parse } from "../place";
import { useMedia } from "../ui";
import { AgentPanel } from "./Agent";
import { UsageStrip } from "./LoopLive";
import { ChatLive } from "./Live";

// One chat, at its own link (#/c/<id>/<page>/<what>): the conversation on the left and, beside it, Live: the platform
// for this chat's work alone (`Live.tsx`). Live stays away until there is something to show, and a link to a run, a score,
// a page or a log, in the conversation or in Live, opens there. On a narrow screen the two share the space and nothing ever switches
// you away from the chat. The app mounts one per chat (keyed by its id), so nothing carries over from another chat.

/** Pages that are the chat's own records, not pages the agent made for you to read. */
const RECORD_KINDS = new Set(["canonical_plan", "experiment"]);

/** Pages of the app that a chat's own platform has too, and what they are called there. */
const INSIDE: Record<string, (id: string) => [page: string, arg: string]> = {
  jobs: (id) => ["logs", id], evals: (id) => ["evaluations", id], a: (id) => ["notes", id], data: (name) => ["data", name], grid: (dataset) => ["evaluations", `rows/${dataset}`] };

export default function ChatView({ sid, page, arg }: { sid: string; page: string; arg?: string }) {
  const { artifacts, needsYou } = useApp();
  const [fromChat, setFromChat] = useState<string[]>([]);
  const [collapsed, setCollapsed] = useState(false);
  const [any, setAny] = useState(false); // whether Live has anything to show
  const [pane, setPane] = useState<"chat" | "panel">("chat");
  const [fresh, setFresh] = useState(false); // a page was made while Live was out of sight
  const narrow = useMedia(NARROW);

  // pages put nowhere in particular: a section of their own in Live
  const pages = useMemo(() => {
    const ids = [...fromChat, ...(artifacts || []).filter((a) => a.session_id === sid).map((a) => a.id)];
    return Array.from(new Set(ids)).map((id) => (artifacts || []).find((a) => a.id === id))
      .filter((a): a is NonNullable<typeof a> => !!a && !a.tab && !RECORD_KINDS.has(a.kind));
  }, [fromChat, artifacts, sid]);
  const onPages = useCallback((ids: string[]) => {
    setFromChat((cur) => (cur.join(" ") === ids.join(" ") ? cur : ids));
  }, []);
  const showLive = useCallback(() => { setPane("panel"); setCollapsed(false); }, []); // picking from its menu
  const hidden = narrow ? pane === "chat" : collapsed;
  const hiddenNow = useRef(hidden);
  useEffect(() => {
    hiddenNow.current = hidden;
    if (!hidden) setFresh(false);
  }, [hidden]);
  const onOpen = useCallback(() => { if (hiddenNow.current) setFresh(true); }, []);

  useEffect(() => {
    const chat = () => setPane("chat"); // Live's "waiting on you" jumps to the question in the chat
    const live = () => { setPane("panel"); setCollapsed(false); }; // a page's card in the chat shows it in Live
    window.addEventListener("opentrain:show-chat", chat);
    window.addEventListener("opentrain:open-live", live);
    return () => { window.removeEventListener("opentrain:show-chat", chat); window.removeEventListener("opentrain:open-live", live); };
  }, []);

  useEffect(() => { if (page) { setPane("panel"); setCollapsed(false); } }, [page, arg]); // asked for by its link
  /** A plain click on a link to one of those pages stays in the chat. */
  const keepHere = (e: MouseEvent) => {
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    const a = (e.target as Element).closest?.<HTMLAnchorElement>('a[href^="#/"]:not([target])');
    if (!a) return;
    const to = parse(a.getAttribute("href")!.replace("?", "%3F")); // a page's version is part of what is asked for
    // the address may be the one it already has: a click on a page of this chat brings Live back all the same
    const mine = inChat(to);
    if (mine?.sid === sid && mine.page) showLive();
    if (!INSIDE[to.page] || !to.arg) return;
    e.preventDefault();
    showLive();
    window.location.hash = chatHref(sid, ...INSIDE[to.page](to.arg));
  };

  const split = useSplit();
  const waiting = needsYou.has(sid);
  const paneKeys = rovingKeys(["chat", "panel"], pane, (p) => setPane(p as "chat" | "panel"), (p) => `pane-${p}`);
  const shownPane = any ? pane : "chat";

  return (
    <div ref={split.ref} className={`chat-split show-${shownPane} ${collapsed || !any ? "chat-only" : ""} ${split.width ? "sized" : ""}`} style={split.style} onClick={keepHere}>
      {any && <nav className="chat-panes" aria-label="Show" role="tablist" onKeyDown={paneKeys}>
        <button id="pane-chat" role="tab" aria-selected={pane === "chat"} aria-controls="pane-chat-body" tabIndex={pane === "chat" ? 0 : -1}
          className={pane === "chat" ? "on" : ""} onClick={() => setPane("chat")}>Chat</button>
        <button id="pane-panel" role="tab" aria-selected={pane === "panel"} aria-controls="pane-panel-body" tabIndex={pane === "panel" ? 0 : -1}
          className={pane === "panel" ? "on" : ""} onClick={() => { setPane("panel"); setCollapsed(false); }}
          title={[waiting && "A decision is waiting on you", fresh && "Something new"].filter(Boolean).join(" · ") || undefined}>
          Live{waiting && <> <span className="dot waiting" /></>}{fresh && <span className="tab-new" aria-hidden="true">new</span>}
        </button>
      </nav>}
      <section id="pane-chat-body" className="chat-col" {...(narrow && any ? { role: "tabpanel", "aria-labelledby": "pane-chat" } : {})}>
        <AgentPanel panel={any} fresh={fresh} collapsed={collapsed} togglePanel={() => setCollapsed(!collapsed)} onPages={onPages} onOpen={onOpen} />
      </section>
      <div className={`split-handle ${split.dragging ? "drag" : ""}`} role="separator" aria-orientation="vertical"
        aria-label="Resize the chat and Live" aria-valuenow={split.width ?? undefined} tabIndex={0}
        title="Drag to resize; double-click to reset" {...split.handle} />
      <section id="pane-panel-body" className="panel-col" {...(narrow ? { role: "tabpanel", "aria-labelledby": "pane-panel" } : { "aria-label": "Live" })}>
        <div className="live-top"><h2>Live</h2><UsageStrip sid={sid} /></div>
        <ChatLive sid={sid} page={page} arg={arg} pages={pages} onContent={setAny} onShow={showLive} />
      </section>
    </div>
  );
}

/** Same breakpoint as the stylesheet's two-pane switch. */
const NARROW = "(max-width: 1100px)";

/** Arrow keys (and Home/End) move between a tablist's tabs, selecting and focusing the next one. */
function rovingKeys(ids: string[], current: string, select: (id: string) => void, domId: (id: string) => string) {
  return (e: KeyboardEvent<HTMLElement>) => {
    const from = ids.findIndex((id) => domId(id) === (e.target as HTMLElement).id); // the focused tab
    const i = from >= 0 ? from : ids.indexOf(current);
    let j: number;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") j = (i + 1) % ids.length;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") j = (i - 1 + ids.length) % ids.length;
    else if (e.key === "Home") j = 0;
    else if (e.key === "End") j = ids.length - 1;
    else return;
    if ((e.target as HTMLElement).getAttribute("role") !== "tab") return;
    e.preventDefault();
    select(ids[j]);
    document.getElementById(domId(ids[j]))?.focus();
  };
}

const MIN = 320; // neither side narrower than this
const HANDLE = 6;
const KEY = "ot.chatWidth";

/** The chat column's width, set by dragging the divider (or arrow keys on it) and remembered; null: the default
 *  split. The grid keeps both sides at least MIN wide whatever the window does. */
function useSplit() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState<number | null>(() => {
    const v = Number(stored(KEY));
    return Number.isFinite(v) && v >= MIN ? v : null;
  });
  const [dragging, setDragging] = useState(false);
  const clamp = (w: number) => {
    const total = ref.current?.clientWidth ?? 0;
    return Math.round(Math.max(MIN, Math.min(w, total - MIN - HANDLE)));
  };
  const save = (w: number | null) => store(KEY, w ? String(w) : null);
  const widthAt = (x: number) => { const b = ref.current!.getBoundingClientRect(); return clamp(b.right - x); };
  const current = () => width ?? (ref.current?.querySelector<HTMLElement>(".chat-col")?.offsetWidth || MIN);

  const handle = {
    onPointerDown: (e: PointerEvent<HTMLDivElement>) => {
      if (e.button !== 0) return;
      e.preventDefault();
      e.currentTarget.setPointerCapture(e.pointerId);
      document.body.classList.add("resizing");
      setDragging(true);
    },
    onPointerMove: (e: PointerEvent<HTMLDivElement>) => {
      if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
      setWidth(widthAt(e.clientX));
    },
    onPointerUp: (e: PointerEvent<HTMLDivElement>) => {
      if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
      e.currentTarget.releasePointerCapture(e.pointerId);
      const w = widthAt(e.clientX);
      setWidth(w);
      save(w);
    },
    onLostPointerCapture: () => {
      document.body.classList.remove("resizing");
      setDragging(false);
    },
    onDoubleClick: () => { setWidth(null); save(null); },
    onKeyDown: (e: KeyboardEvent<HTMLDivElement>) => {
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      e.preventDefault();
      const w = clamp(current() + (e.key === "ArrowLeft" ? 32 : -32));
      setWidth(w);
      save(w);
    },
  };
  const style = width ? ({ "--chat-w": `${width}px` } as CSSProperties) : undefined;
  return { ref, width, dragging, handle, style };
}
