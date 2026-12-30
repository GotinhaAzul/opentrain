import { useSyncExternalStore } from "react";

// In a chat the app's sidebar has that chat's menu on top of the list of chats: Live draws it into the slot the sidebar
// offers, once the chat has something in Live. With no sidebar on screen (closed, or a narrow window) there is no slot, and the menu is a strip on
// top of Live.
let now: { slot: HTMLElement | null; filled: boolean } = { slot: null, filled: false };
const heard = new Set<() => void>();
const subscribe = (f: () => void) => { heard.add(f); return () => void heard.delete(f); };
const set = (x: Partial<typeof now>) => { now = { ...now, ...x }; heard.forEach((f) => f()); };
export const useMenuSlot = () => useSyncExternalStore(subscribe, () => now);
export const offerMenuSlot = (slot: HTMLElement | null) => set({ slot });
/** Whether the open chat has anything in Live; until it does, the sidebar has no menu. */
export const fillMenu = (filled: boolean) => { if (filled !== now.filled) set({ filled }); };
