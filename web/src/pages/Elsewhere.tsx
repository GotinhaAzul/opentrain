import { chatHref } from "../place";
import { Empty } from "../ui";

/** What the server answers when a chat asks for another chat's record: whose it is, and nothing of it (`elsewhere`, server/app.py). */
export type Other = { elsewhere?: { chat: string; title: string | null } };

/** A link to another chat's work never opens inside this one: it says whose it is and leads there. */
export function Elsewhere({ what, of, page, id }: { what: string; of: NonNullable<Other["elsewhere"]>; page: string; id: string }) {
  return <Empty title={`This ${what} is another chat's`}>{of.title == null ? "That chat was deleted."
    : <>It belongs to “{of.title || "Untitled"}”. <a href={chatHref(of.chat, page, id)}>Open it there</a></>}</Empty>;
}
