import { type Category, type Meta, type Player, weightText } from "../data";
import { pctColor, statValue } from "../lib/format";

// A category score (weighted mean percentile of the stats in the index); the title lists each stat's weight,
// value and percentile.
export function categoryTitle(meta: Meta, p: Player, c: Category): string {
  const lines = c.scored.map((s) => `${weightText(c.weights[s])}  ${meta.stats[s].label}: ${statValue(p.v[s], meta.stats[s])} · ${p.pct[s] ?? "—"}th pct`);
  return `${c.name}: ${p.score[c.name] ?? "—"} (weighted mean percentile; weight, stat)\n${lines.join("\n")}`;
}

export default function CategoryBar({ meta, p, c }: { meta: Meta; p: Player; c: Category }) {
  const score = p.score[c.name] ?? null;
  return (
    <div className="pbar" title={categoryTitle(meta, p, c)}>
      <b className="num">{score ?? "—"}</b>
      <div className="track"><div style={{ width: `${score ?? 0}%`, background: pctColor(score) }} /></div>
    </div>
  );
}
