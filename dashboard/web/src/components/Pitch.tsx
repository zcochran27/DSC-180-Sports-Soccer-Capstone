import { diffColor } from "../lib/format";

// One pitch per event type, drawn like player_archetypes/viewer.py: a dot per cluster at its mean location,
// size = share of that event type, colour = difference from the comparison (blue more, orange less);
// passes are arrows from the mean start to the mean end. Wyscout 0-100 coordinates, attacking left to right,
// strong side (the player's own flank) on top. Hover a mark for its words.
export interface PitchMark { col: string; word: string; share: number; avg: number | null; place: [number, number, number | null, number | null] | null }

export default function Pitch({ marks, pass, title, note }: { marks: PitchMark[]; pass: boolean; title: string; note?: string }) {
  const W = 315, H = 204;
  const sx = (x: number) => (x * W) / 100;
  const sy = (y: number) => (y * H) / 100;
  const sorted = marks.filter((m) => m.place).map((m) => ({ ...m, diff: m.avg === null ? 0 : m.share - m.avg }))
    .sort((a, b) => Math.abs(a.diff) - Math.abs(b.diff));
  const id = `ah-${title.replace(/\W/g, "")}`;
  return (
    <figure className="pitch">
      <figcaption>{title}{note && <span className="muted"> · {note}</span>}</figcaption>
      <svg viewBox={`-4 -4 ${W + 8} ${H + 8}`} role="img" aria-label={`${title} on the pitch`}>
        <defs>
          <marker id={id} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="context-stroke" />
          </marker>
        </defs>
        <rect x="0" y="0" width={W} height={H} fill="#F3F7F1" />
        <g fill="none" stroke="#B8C7B4" strokeWidth="1.2">
          <rect x="0" y="0" width={W} height={H} />
          <line x1={W / 2} y1="0" x2={W / 2} y2={H} />
          <circle cx={W / 2} cy={H / 2} r={sy(13.4)} />
          <rect x="0" y={sy(19)} width={sx(16)} height={sy(62)} />
          <rect x={W - sx(16)} y={sy(19)} width={sx(16)} height={sy(62)} />
          <rect x="0" y={sy(37)} width={sx(6)} height={sy(26)} />
          <rect x={W - sx(6)} y={sy(37)} width={sx(6)} height={sy(26)} />
        </g>
        <text x="4" y="11" fontSize="9" fill="#5F6B5C">strong side</text>
        <text x="4" y={H - 4} fontSize="9" fill="#5F6B5C">weak side</text>
        <text x={W - 4} y={H / 2 + 3} fontSize="9" fill="#5F6B5C" textAnchor="end">attack →</text>
        {sorted.map((m) => {
          const [x, y, ex, ey] = m.place!;
          const share = m.share * 100;
          const col = diffColor(m.diff * 100);
          const r = 3 + Math.sqrt(share) * 2.6;
          const tip = `${m.word}\n${share.toFixed(1)}% of these events${m.avg === null ? "" : ` (comparison ${(m.avg * 100).toFixed(1)}%, ${m.diff >= 0 ? "+" : ""}${(m.diff * 100).toFixed(1)} pp)`}`;
          if (pass && ex !== null && ey !== null) {
            return (
              <g key={m.col}>
                <title>{tip}</title>
                <line x1={sx(x)} y1={sy(y)} x2={sx(ex)} y2={sy(ey)} stroke={col} strokeWidth={1 + share / 6} markerEnd={`url(#${id})`} opacity="0.95" />
                <circle cx={sx(x)} cy={sy(y)} r={Math.max(2.5, r / 2)} fill={col} stroke="#fff" />
              </g>
            );
          }
          return <circle key={m.col} cx={sx(x)} cy={sy(y)} r={r} fill={col} stroke="#fff"><title>{tip}</title></circle>;
        })}
      </svg>
    </figure>
  );
}
