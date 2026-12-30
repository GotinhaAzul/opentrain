// The progress bars programs draw in their own output (tqdm's shape, which vLLM, datasets and most scripts use).

export type Bar = { label: string; pct: number; done: string; of: string; left: string };

const BAR = /^\s*(?:(.*?)[:\s]\s*)?(\d{1,3})%\s?\|[^|]*\|\s*([\d.,]+[kKMGB]*)\/([\d.,]+[kKMGB]*)\s*(?:\[[^<\]]*<\s*([\d:]+))?/;

export function barOf(line: string | undefined): Bar | null {
  const m = line?.replace(/^\d{2}:\d{2}:\d{2}\s+/, "").match(BAR);
  return m ? { label: (m[1] || "").trim(), pct: Math.min(100, Number(m[2])), done: m[3], of: m[4], left: m[5] || "" } : null;
}

/** A bar is drawn again and again as it moves: only its latest line is kept, where the one before it was the same bar. */
export function settleBars<T>(lines: T[], text: (line: T) => string): T[] {
  const out: T[] = [];
  let last: Bar | null = null;
  for (const line of lines) {
    const bar = barOf(text(line));
    if (bar && last && bar.label === last.label && bar.of === last.of) out[out.length - 1] = line;
    else out.push(line);
    last = bar;
  }
  return out;
}
