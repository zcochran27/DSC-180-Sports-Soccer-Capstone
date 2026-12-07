import type { StatSpec } from "../data";
import { pctColor, statValue } from "../lib/format";

// Percentile number with a bar under it; the title shows the per-90 value.
export default function PercentileBar({ pct, value, spec, wide = false, note }: { pct: number | null; value: number | null; spec: StatSpec; wide?: boolean; note?: string }) {
  const title = `${spec.label}: ${statValue(value, spec)}${pct === null ? "" : ` · ${pct}th percentile`}${spec.tip ? `\n${spec.tip}` : ""}`;
  if (wide) {
    return (
      <div className="pbar-wide" title={title}>
        <span className="pbar-label">{spec.label}{note && <small className="weight"> {note}</small>}</span>
        <span className="num">{statValue(value, spec)}</span>
        <div className="track"><div style={{ width: `${pct ?? 0}%`, background: pctColor(pct, spec) }} /></div>
        <b className="num">{pct ?? "—"}</b>
      </div>
    );
  }
  return (
    <div className="pbar" title={title}>
      <b className="num">{pct ?? "—"}</b>
      <div className="track"><div style={{ width: `${pct ?? 0}%`, background: pctColor(pct, spec) }} /></div>
    </div>
  );
}
