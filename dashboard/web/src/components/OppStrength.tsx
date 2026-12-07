import type { Player } from "../data";

/** "72nd" */
export function ordinal(n: number): string {
  const s = n % 100 >= 11 && n % 100 <= 13 ? "th" : ({ 1: "st", 2: "nd", 3: "rd" } as Record<number, string>)[n % 10] ?? "th";
  return `${n}${s}`;
}

export function oppTitle(p: Pick<Player, "opp_pct" | "opp_elo" | "opp_games">): string {
  if (p.opp_pct === null) return "Opponent strength: no rated games";
  return `Opponent strength: ${ordinal(p.opp_pct)} percentile. On average the teams this player faced were as strong as a team `
    + `rated above ${p.opp_pct}% of D1 that season (average opponent Elo ${p.opp_elo?.toLocaleString() ?? "—"}, `
    + `${p.opp_games ?? 0} games, weighted by minutes played).`;
}

// The average strength of the teams a player faced, as a 0-100 percentile of that season's D1 teams. Grey, like the
// style stats: it describes the schedule, not how well the player played.
export default function OppStrength({ p }: { p: Pick<Player, "opp_pct" | "opp_elo" | "opp_games"> }) {
  return (
    <div className="pbar" title={oppTitle(p)}>
      <b className="num">{p.opp_pct ?? "—"}</b>
      <div className="track"><div style={{ width: `${p.opp_pct ?? 0}%`, background: "#9CA3AF" }} /></div>
    </div>
  );
}
