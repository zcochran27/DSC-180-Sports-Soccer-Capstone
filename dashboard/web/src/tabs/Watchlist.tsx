// Watchlist: the starred players (the team's shared list, or this browser's when there is no backend), grouped by position, and a side-by-side comparison of two
// of them: overlaid radar plus each category's stats as paired bars. Players from different position groups can be
// compared, but only on the stats they share, and each is still ranked against their own position.
import { useState } from "react";
import type { Ctx } from "../App";
import { categoriesFor, type Category, type Meta, type Player, weightText } from "../data";
import Avatar from "../components/Avatar";
import CategoryBar from "../components/CategoryBar";
import { TransferBadge, transferLabel } from "../components/Transfers";
import Radar, { type Axis, radarAxes } from "../components/Radar";
import type { WatchEntry } from "../lib/watchlist";
import { BLUE, downloadCSV, genderLabel, minutesText, ORANGE, singular, statValue } from "../lib/format";

export default function Watchlist({ ctx }: { ctx: Ctx }) {
  const { meta, data, gender } = ctx;
  const [picked, setPicked] = useState<string[]>([]);
  const players = ctx.shortlist.map((k) => data.byKey.get(k)).filter((p): p is Player => !!p);
  const hidden = ctx.shortlist.length - players.length;
  const groups = meta.groups.filter((g) => players.some((p) => p.group === g));
  // ticking a third player drops the one ticked first
  const pick = (k: string) => setPicked((s) => (s.includes(k) ? s.filter((x) => x !== k) : [...s, k].slice(-2)));
  const pair = picked.map((k) => data.byKey.get(k)).filter((p): p is Player => !!p && ctx.shortlist.includes(p.key));

  const exportCSV = () => {
    const cats = meta.categories;
    downloadCSV(`watchlist_${gender}.csv`, ["name", "team", "conference", "transfer", "group", "year", "minutes", ...cats.map((c) => `${c} score`), "added_by", "added_at"],
      players.map((p) => [p.name, p.team, p.conference, transferLabel(p.transfer_status, data.transfers.get(p.player_id)) ?? "", p.group, p.year, Math.round(p.minutes), ...cats.map((c) => p.score[c] ?? null),
        ctx.watchInfo.get(p.key)?.added_by ?? null, ctx.watchInfo.get(p.key)?.added_at ?? null]));
  };

  return (
    <div className="stack">
      <div className="head-row">
        <div>
          <h1>Watchlist</h1>
          <p className="muted">{players.length} {genderLabel(gender).toLowerCase()} player-season{players.length === 1 ? "" : "s"} · {ctx.sharedWatchlist ? "shared with everyone signed in" : "saved in this browser"}
            {hidden > 0 && ` · ${hidden} more on the ${gender === "female" ? "men's" : "women's"} list`}</p>
        </div>
        {players.length > 0 && <button type="button" className="btn" onClick={exportCSV}>Export CSV</button>}
      </div>

      {players.length === 0 ? (
        <div className="panel empty">No players yet. Use ☆ in the Player finder or “Add to watchlist” on a profile.</div>
      ) : (
        <div className="info">Tick two players to compare them below. Click a name to open the profile.</div>
      )}

      {groups.map((g) => {
        const cats = categoriesFor(meta, g);
        const rows = players.filter((p) => p.group === g);
        return (
          <section key={g} className="stack-sm">
            <h2>{g} <span className="muted small">· {rows.length}</span></h2>
            <div className="table-box">
              <table className="table">
                <thead>
                  <tr>
                    <th>Compare</th><th>Player</th><th>Transfer</th><th>Season</th><th>Min</th>
                    {cats.map((c) => <th key={c.name}>{c.name}</th>)}
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {rows.map((p) => {
                    const at = picked.indexOf(p.key);
                    return (
                      <tr key={p.key}>
                        <td><label className="check compare-pick">
                          <input type="checkbox" checked={at >= 0} onChange={() => pick(p.key)} aria-label={`Compare ${p.name}`} />
                          {at >= 0 && <i style={{ background: at === 0 ? BLUE : ORANGE }} />}
                        </label></td>
                        <td>
                          <div className="who">
                            <Avatar name={p.name} photo={p.photo} />
                            <div>
                              <button type="button" className="link strong" onClick={() => ctx.openProfile(p)}>{p.name}</button>
                              {p.was_reconstructed && <span className="badge est" title="150–750 minutes: low-minute ridge estimate">est.</span>}
                              <div className="muted small">{p.team ?? "—"} · {p.conference ?? "—"}</div>
                              <AddedBy entry={ctx.watchInfo.get(p.key)} />
                            </div>
                          </div>
                        </td>
                        <td>{p.transfer_status ? <TransferBadge status={p.transfer_status} events={data.transfers.get(p.player_id)} /> : <span className="muted small">—</span>}</td>
                        <td>Fall {p.year}</td>
                        <td className="num">{minutesText(p.minutes)}</td>
                        {cats.map((c) => <td key={c.name}><CategoryBar meta={meta} p={p} c={c} /></td>)}
                        <td><div className="row-actions">
                          <button type="button" className="btn small" onClick={() => ctx.openSimilar(p)}>Similar</button>
                          <button type="button" className="btn small" onClick={() => { ctx.toggleShortlist(p); setPicked((s) => s.filter((x) => x !== p.key)); }}>Remove</button>
                        </div></td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        );
      })}

      {pair.length === 2 && <Compare ctx={ctx} a={pair[0]} b={pair[1]} />}
      {pair.length === 1 && <p className="muted">Tick one more player to compare with {pair[0].name}.</p>}
    </div>
  );
}

// "Added by Sam · Dec 7" on the shared list (the name is the part of the email before the @).
function AddedBy({ entry }: { entry?: WatchEntry }) {
  if (!entry?.added_by) return null;
  const who = entry.added_by.split("@")[0];
  const when = entry.added_at ? new Date(entry.added_at).toLocaleDateString(undefined, { month: "short", day: "numeric" }) : "";
  return <div className="muted small added-by" title={`${entry.added_by}${entry.added_at ? ` · ${new Date(entry.added_at).toLocaleString()}` : ""}`}>★ {who}{when && ` · ${when}`}</div>;
}

// A category for the comparison: same group → the group's category; different groups → only the stats both have.
interface Shared { name: string; stats: string[]; scored: string[]; wa: Record<string, number>; wb: Record<string, number> }

function sharedCategories(meta: Meta, a: Player, b: Player): Shared[] {
  const cb = new Map(categoriesFor(meta, b.group).map((c) => [c.name, c]));
  return categoriesFor(meta, a.group).flatMap((ca: Category) => {
    const other = cb.get(ca.name);
    if (!other) return [];
    const stats = ca.stats.filter((s) => other.stats.includes(s));
    return [{ name: ca.name, stats, scored: stats.filter((s) => ca.scored.includes(s) || other.scored.includes(s)), wa: ca.weights, wb: other.weights }];
  });
}

function compareAxes(meta: Meta, a: Player, b: Player, cats: Shared[]): Axis[] {
  if (a.group === b.group || (a.group !== "GK" && b.group !== "GK")) return radarAxes(meta, a.group);
  // a keeper against an outfield player: the shared Buildup stats
  return cats.flatMap((c) => c.scored).map((s) => ({ key: s, label: meta.stats[s].label, value: (p) => p.pct[s] ?? null,
    title: (p) => `${meta.stats[s].label}: ${statValue(p.v[s], meta.stats[s])} · ${p.pct[s] ?? "—"}th pct` }));
}

function Compare({ ctx, a, b }: { ctx: Ctx; a: Player; b: Player }) {
  const { meta } = ctx;
  const same = a.group === b.group;
  const cats = sharedCategories(meta, a, b);
  const axes = compareAxes(meta, a, b, cats);
  return (
    <section className="panel stack">
      <div className="head-row">
        <h2>Comparison</h2>
        <div className="legend">
          <span><i style={{ background: BLUE }} />{a.name} · {singular(a.group)} · {a.year}</span>
          <span><i style={{ background: ORANGE }} />{b.name} · {singular(b.group)} · {b.year}</span>
        </div>
      </div>
      {!same && (
        <div className="notice">Different positions: each player is ranked against their own position ({a.group} vs {b.group}), so the
          numbers are not like-for-like. Only the stats both positions share are shown, and each score uses its own position's weights.</div>
      )}
      <div className="compare-grid">
        <div><Radar axes={axes} player={a} compare={b} /></div>
        <div className="stack-sm">
          {cats.map((c) => (
            <div key={c.name} className="compare-cat">
              <PairRow label={c.name} strong a={a.score[c.name] ?? null} b={b.score[c.name] ?? null} title="Index score (weighted mean percentile)" />
              {c.scored.map((s) => (
                <PairRow key={s} label={meta.stats[s].label} a={a.pct[s] ?? null} b={b.pct[s] ?? null}
                  av={statValue(a.v[s], meta.stats[s])} bv={statValue(b.v[s], meta.stats[s])}
                  note={same ? weightText(c.wa[s]) : `${weightText(c.wa[s]) || "—"} / ${weightText(c.wb[s]) || "—"}`}
                  title={meta.stats[s].tip} />
              ))}
              {c.stats.filter((s) => !c.scored.includes(s)).map((s) => (
                <PairRow key={s} style label={meta.stats[s].label} a={a.pct[s] ?? null} b={b.pct[s] ?? null}
                  av={statValue(a.v[s], meta.stats[s])} bv={statValue(b.v[s], meta.stats[s])} title={`${meta.stats[s].tip}\nStyle stat: not in the score, no better or worse.`} />
              ))}
            </div>
          ))}
          <p className="muted small">Bars are percentiles within each player's position; the number beside each is the per-90 or % value.
            The higher percentile is in bold. Grey rows are style stats (not scored). The % after a stat is its weight in the index.</p>
        </div>
      </div>
    </section>
  );
}

function PairRow({ label, a, b, av, bv, note, title, strong = false, style = false }:
  { label: string; a: number | null; b: number | null; av?: string; bv?: string; note?: string; title?: string; strong?: boolean; style?: boolean }) {
  const lead = style || a === null || b === null || a === b ? 0 : a > b ? 1 : 2;
  const side = (pct: number | null, val: string | undefined, color: string, wins: boolean) => (
    <div className={`pair-side${wins ? " lead" : ""}`}>
      <span className="num muted small">{val ?? ""}</span>
      <div className="track"><div style={{ width: `${pct ?? 0}%`, background: style ? "#9CA3AF" : color }} /></div>
      <b className="num">{pct ?? "—"}</b>
    </div>
  );
  return (
    <div className={`pair-row${strong ? " head" : ""}${style ? " style" : ""}`} title={title}>
      <span className="pbar-label">{label}{note && <small className="weight"> {note}</small>}</span>
      {side(a, av, BLUE, lead === 1)}
      {side(b, bv, ORANGE, lead === 2)}
    </div>
  );
}
