import { categoriesFor, type Meta, type Player } from "../data";
import { categoryTitle } from "./CategoryBar";
import { BLUE, ORANGE, statValue } from "../lib/format";

export interface Axis { key: string; label: string; value: (p: Player) => number | null; title: (p: Player) => string }

// Outfield players: the 5 category scores. Keepers: the stats of their two categories (Buildup, Goalkeeping).
export function radarAxes(meta: Meta, group: string): Axis[] {
  const cats = categoriesFor(meta, group);
  if (group !== "GK") {
    return cats.map((c) => ({ key: c.name, label: c.name, value: (p) => p.score[c.name] ?? null,
      title: (p) => categoryTitle(meta, p, c) }));
  }
  return cats.flatMap((c) => c.scored).map((s) => ({ key: s, label: meta.stats[s].label, value: (p) => p.pct[s] ?? null,
    title: (p) => `${meta.stats[s].label}: ${statValue(p.v[s], meta.stats[s])} · ${p.pct[s] ?? "—"}th pct` }));
}

// Radar of percentile axes (centre 0, edge 100), with the 50 ring and an optional second player.
export default function Radar({ axes, player, compare }: { axes: Axis[]; player: Player; compare?: Player | null }) {
  const n = axes.length;
  const cx = 200, cy = 190, scale = 1.25;
  const pt = (i: number, v: number): [number, number] => {
    const a = -Math.PI / 2 + (i * 2 * Math.PI) / n;
    return [cx + Math.cos(a) * scale * v, cy + Math.sin(a) * scale * v];
  };
  const poly = (vals: number[]) => vals.map((v, i) => pt(i, v).map((x) => x.toFixed(1)).join(",")).join(" ");
  const val = (p: Player, a: Axis) => a.value(p) ?? 0;
  return (
    <figure className="radar">
      <svg viewBox="-70 0 540 380" role="img" aria-label={`Radar of ${n} percentile axes`}>
        {[25, 50, 75, 100].map((r) => <polygon key={r} points={poly(axes.map(() => r))} fill="none" stroke="#E3E6EB" />)}
        {axes.map((a, i) => {
          const [x, y] = pt(i, 100);
          const [lx, ly] = pt(i, 118);
          const anchor = Math.abs(lx - cx) < 10 ? "middle" : lx > cx ? "start" : "end";
          return (
            <g key={a.key}>
              <line x1={cx} y1={cy} x2={x} y2={y} stroke="#E3E6EB" />
              <text x={lx} y={ly} textAnchor={anchor} dominantBaseline="middle" fontSize="12" fill="#374151">{a.label}</text>
            </g>
          );
        })}
        <polygon points={poly(axes.map(() => 50))} fill="none" stroke="#6B7280" strokeWidth="1.5" strokeDasharray="4 4" />
        {compare && <polygon points={poly(axes.map((a) => val(compare, a)))} fill={ORANGE} fillOpacity="0.12" stroke={ORANGE} strokeWidth="2" />}
        <polygon points={poly(axes.map((a) => val(player, a)))} fill={BLUE} fillOpacity="0.18" stroke={BLUE} strokeWidth="2" />
        {axes.map((a, i) => {
          const [x, y] = pt(i, val(player, a));
          return (
            <circle key={a.key} cx={x} cy={y} r="5" fill={BLUE} stroke="#fff" strokeWidth="2">
              <title>{a.title(player)}</title>
            </circle>
          );
        })}
      </svg>
      <figcaption className="legend">
        <span><i style={{ background: BLUE }} />{player.name}</span>
        {compare && <span><i style={{ background: ORANGE }} />{compare.name}</span>}
        <span><i className="dashed" />50th percentile</span>
      </figcaption>
    </figure>
  );
}
