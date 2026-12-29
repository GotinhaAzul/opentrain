import { type KeyboardEvent, useEffect, useRef, useState } from "react";
import { api } from "../api";
import { type SideChat, standing, standingWord } from "../chatStanding";
import type { SidebarData } from "../sidebarData";
import { ago } from "../ui";
import { PageIcon, PAGES, visit } from "./Sidebar";
import { Glance } from "./Glance";
import { ProjectMark, StandingMark } from "./Mark";
import { displayTitle } from "./names";

// Search, over whatever page is open (Cmd/Ctrl+K): every project's chats, by title and by what was said in them, the
// projects and this project's pages. With nothing typed it is how you switch: chats by how much each asks of you, a look into
// the one picked beside them, and the chat you were in before picked first, so Cmd+K, Enter goes back and forth.

type Found = SideChat & { root: string; project: string; said?: string };
type Row = { key: string; group: string; title: string; note?: string; side?: string; root?: string; icon?: string; chat?: Found; run: () => void };

const GROUPS = ["Needs you", "Working", "Recent"];

export default function Search({ side, onClose }: { side: SidebarData; onClose: () => void }) {
  const [text, setText] = useState("");
  const [found, setFound] = useState<{ q: string; chats: Found[] } | null>(null);
  const [failed, setFailed] = useState(false);
  const [at, setAt] = useState<number | null>(null);  // none yet: the chat you were in before
  const list = useRef<HTMLDivElement>(null);
  const q = text.trim();

  useEffect(() => {
    if (!q) return;
    const ctrl = new AbortController();
    const t = setTimeout(() => {
      api.get<{ chats: Found[] }>(`/api/chats?q=${encodeURIComponent(q)}`, { signal: ctrl.signal })
        .then((r) => { setFound({ q, chats: r.chats }); setFailed(false); }, () => { if (!ctrl.signal.aborted) setFailed(true); });
    }, 120);
    return () => { clearTimeout(t); ctrl.abort(); };
  }, [q]);
  useEffect(() => setAt(null), [q]);
  useEffect(() => { list.current?.querySelector("[aria-selected=true]")?.scrollIntoView({ block: "nearest" }); }, [at, q]);

  const projects = side.projects ?? [];
  const has = (s: string) => s.toLowerCase().includes(q.toLowerCase());
  const listed = projects.filter((p) => !p.hidden || p === side.here);  // hidden, but you are in it: its chats are the ones you switch between
  const chats: Found[] = q ? (found?.q === q ? found.chats : []) : listed
    .flatMap((p) => p.recent.map((c) => ({ ...c, root: p.root, project: p.name })))
    .filter((c) => c.id !== side.open).sort((a, b) => (b.updated || 0) - (a.updated || 0));
  const stands = (c: Found) => standing(c, side.seen);
  const group = (c: Found) => { const s = stands(c); return s === "need" || s === "fail" ? "Needs you" : s === "work" || s === "job" ? "Working" : "Recent"; };
  if (!q) chats.sort((a, b) => GROUPS.indexOf(group(a)) - GROUPS.indexOf(group(b))).splice(14);
  const many = listed.length > 1;
  const rows: Row[] = [
    ...chats.map((c) => ({ key: c.id, group: q ? "Chats" : group(c), chat: c, title: displayTitle(c.title, "New chat"), root: c.root,
      note: c.said, side: [many && c.project, standingWord(stands(c), c.job) || ago(c.updated, { short: true })].filter(Boolean).join(" · "), run: () => visit(side, c.root, `#/c/${encodeURIComponent(c.id)}`) })),
    ...(q ? projects.filter((p) => has(p.name) || has(p.where || "")).map((p) => ({ key: p.root, group: "Projects", title: p.name,
      root: p.root, side: p.where, run: () => visit(side, p.root, "#/") })) : []),
    ...(q ? [...PAGES, { page: "settings", label: "Settings", icon: "M2 9.5h14" }].filter((p) => has(p.label)).map((p) => ({
      key: p.label, group: "Pages", title: p.label, icon: p.icon, side: side.here?.name, run: () => { window.location.hash = "#/" + p.page; } })) : []),
  ];
  const before = q ? 0 : Math.max(0, chats.reduce((best, c, i) => ((side.seen.chats[c.id] ?? 0) > (side.seen.chats[chats[best]?.id] ?? 0) ? i : best), 0));
  const now = at ?? before, shown = rows[now]?.chat;
  const input = useRef<HTMLInputElement>(null);
  const pickRow = (r: Row) => { onClose(); r.run(); };
  const onKey = (e: KeyboardEvent) => {
    if (e.key === "Escape") onClose();
    else if (e.key === "ArrowDown") setAt(Math.max(0, Math.min(now + 1, rows.length - 1)));
    else if (e.key === "ArrowUp") setAt(Math.max(now - 1, 0));
    else if (e.key === "Enter" && !e.nativeEvent.isComposing) { if (rows[now]) pickRow(rows[now]); }
    else if (e.key === "Tab") document.querySelector<HTMLElement>("[data-glance-reply]")?.focus();
    else return;
    e.preventDefault();  // the arrows move while the cursor stays in the box; Tab goes to the reply
  };
  const waiting = !!q && found?.q !== q && !failed;

  return (
    <div className="modal-back search-back" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className={`modal search ${shown ? "has-glance" : ""}`} role="dialog" aria-modal="true" aria-label="Search" onKeyDown={(e) => { if (e.target === input.current || e.key === "Escape") onKey(e); }}>
        <div className="search-pane"><input ref={input} autoFocus value={text} onChange={(e) => setText(e.target.value)} placeholder="Search chats, projects and pages"
          role="combobox" aria-expanded="true" aria-controls="search-rows" aria-activedescendant={rows[now] ? `search-${now}` : undefined}
          aria-label="Search chats, projects and pages" spellCheck={false} />
        <div className="search-rows" id="search-rows" role="listbox" aria-label="Results" ref={list}>
          {rows.map((r, i) => (
            <div key={`${r.group}/${r.root || ""}/${r.key}`}>
              {r.group !== rows[i - 1]?.group && <div className="search-k">{r.group}</div>}
              <button id={`search-${i}`} role="option" aria-selected={i === now} tabIndex={-1} className="search-row"
                onMouseMove={() => setAt(i)} onClick={() => pickRow(r)}>
                {r.icon ? <PageIcon d={r.icon} /> : r.chat && !many ? <StandingMark standing={stands(r.chat)} progress={r.chat.job?.progress} /> : <ProjectMark root={r.root || ""} />}
                <span className="search-t"><span>{r.title}</span>{r.note && <small><Hit text={r.note} q={q} /></small>}</span>
                {r.side && <span className="search-s">{r.side}</span>}
              </button>
            </div>
          ))}
          {!rows.length && <p className="search-none" role="status">{failed ? "Search did not answer. Type again to retry."
            : waiting ? "Searching…" : q ? `Nothing says “${q}”` : "No other chats yet"}</p>}
        </div></div>
        {shown && <Glance chat={shown} root={shown.root} onOpen={() => pickRow(rows[now])} onBack={() => input.current?.focus()} />}
      </div>
    </div>
  );
}

/** The words around a match, with the match marked. */
function Hit({ text, q }: { text: string; q: string }) {
  const i = text.toLowerCase().indexOf(q.toLowerCase());
  return i < 0 ? <>{text}</> : <>{text.slice(0, i)}<mark>{text.slice(i, i + q.length)}</mark>{text.slice(i + q.length)}</>;
}
