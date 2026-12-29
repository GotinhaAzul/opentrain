import { useState } from "react";
import type { Artifact } from "./Artifacts";
import { plural } from "../training";
import { Chips } from "./kit";
import { noteKind, NoteRows, Page } from "./RunRows";

/** Every page the agent wrote in this chat, newest first, by what it is about. */
export default function NotesPage({ notes }: { notes: Artifact[] }) {
  const [show, setShow] = useState("All");
  const kinds = ["Findings", "Scores", "Data", "Recipe", "Training"].map((k): [string, number] => [k, notes.filter((a) => noteKind(a) === k).length]);
  return <Page title="Notes" sub={notes.length ? `${plural(notes.length, "page")} the agent wrote in this chat` : undefined}>
    {notes.length > 3 && <Chips label="Which notes" at={show} pick={setShow} of={[["All", notes.length], ...kinds]} />}
    {notes.length ? <NoteRows notes={notes.filter((a) => show === "All" || noteKind(a) === show)} kinds={show === "All"} /> : <p className="rv-muted">No notes yet.</p>}
  </Page>;
}
