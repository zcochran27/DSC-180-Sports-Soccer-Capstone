import { useMemo, useState } from "react";
import type { Player } from "../data";
import { singular } from "../lib/format";

// Type-ahead over the loaded player-seasons (name or team).
export default function PlayerSearch({ players, onPick, placeholder = "Search a player or team", filter }: {
  players: Player[]; onPick: (p: Player) => void; placeholder?: string; filter?: (p: Player) => boolean;
}) {
  const [q, setQ] = useState("");
  const hits = useMemo(() => {
    const t = q.trim().toLowerCase();
    if (t.length < 2) return [];
    return players.filter((p) => (!filter || filter(p)) && (p.name.toLowerCase().includes(t) || (p.team ?? "").toLowerCase().includes(t)))
      .sort((a, b) => b.year - a.year || b.minutes - a.minutes).slice(0, 12);
  }, [q, players, filter]);
  return (
    <div className="search">
      <input type="search" value={q} placeholder={placeholder} aria-label={placeholder} onChange={(e) => setQ(e.target.value)} />
      {hits.length > 0 && (
        <ul className="search-hits">
          {hits.map((p) => (
            <li key={p.key}>
              <button type="button" onClick={() => { onPick(p); setQ(""); }}>
                <b>{p.name}</b> <span>{p.team ?? "—"} · {singular(p.group)} · {p.year} · {Math.round(p.minutes)} min</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
