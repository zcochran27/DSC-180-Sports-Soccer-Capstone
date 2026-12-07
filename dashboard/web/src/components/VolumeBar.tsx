// Per-90 value with a tick at the comparison value (the viewer's "per 90 vs group" bar).
export default function VolumeBar({ label, value, avg }: { label: string; value: number; avg: number | null }) {
  const max = Math.max(value, avg ?? 0) * 1.25 || 1;
  const diff = avg ? (value / avg - 1) * 100 : 0;
  return (
    <div className="vol">
      <span>{label}</span>
      <div className="vtrack">
        <span style={{ width: `${(value / max) * 100}%` }} />
        {avg !== null && <i style={{ left: `${(avg / max) * 100}%` }} title={`comparison ${avg.toFixed(2)}`} />}
      </div>
      <span className="num">{value.toFixed(1)}/90 {avg !== null && <b className={diff >= 0 ? "pos" : "neg"}>{diff >= 0 ? "+" : ""}{diff.toFixed(0)}%</b>}</span>
    </div>
  );
}
