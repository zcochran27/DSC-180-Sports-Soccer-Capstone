// Event types of one player-season, drawn like the archetype viewer (player_archetypes/viewer.py):
// per-90 volume vs the comparison, one pitch per event type (dots / pass arrows sized by share, coloured by the
// difference from the comparison), the clusters most above / below, and pass style.
import { useMemo, useState } from "react";
import type { Ctx } from "../App";
import { type Averages, type Dim, type EventsFile, useJSON } from "../data";
import Avatar from "../components/Avatar";
import Pitch from "../components/Pitch";
import PlayerSearch from "../components/PlayerSearch";
import Segmented from "../components/Segmented";
import VolumeBar from "../components/VolumeBar";
import { minutesText, singular } from "../lib/format";

const ORDER = ["defensive_duel", "offensive_duel", "pass", "shot", "aerial_duel"];
const TYPE_DIM: Record<string, Dim> = { offensive_duel: "offense", shot: "offense", defensive_duel: "defense", aerial_duel: "defense", pass: "passing" };
const VOLUME_COL: Record<string, string> = { shot: "volume:shot", pass: "volume:pass", aerial_duel: "volume:aerial", defensive_duel: "volume:def_duel", offensive_duel: "volume:off_duel" };
const MIN_EVENTS = 5;

export default function EventTypes({ ctx }: { ctx: Ctx }) {
  const { meta, data, gender } = ctx;
  const fallback = useMemo(() => data.rows.filter((p) => p.year === meta.focus_year && p.group === "Central Midfielders")
    .sort((a, b) => (b.pct.vaep_p90 ?? 0) - (a.pct.vaep_p90 ?? 0))[0], [data, meta]);
  const p = ctx.selected && ctx.selected.group !== "GK" ? ctx.selected : fallback;
  const [against, setAgainst] = useState<"group" | "archetype">("group");
  const { data: ev, error } = useJSON<EventsFile>(`events_${gender}_${meta.group_slugs[p.group]}.json`);
  const i = ev ? ev.keys.indexOf(p.key) : -1;

  const view = useMemo(() => {
    if (!ev || i < 0) return null;
    const comparison = (t: string): Averages => {
      if (against === "archetype") {
        const d = TYPE_DIM[t];
        const id = p.archetype[d].id;
        const a = id === null ? undefined : ev.arch_avg[d]?.[String(id)];
        if (a) return a;
      }
      return ev.group_avg;
    };
    const blocks = ORDER.map((t) => {
      const k = ev.types.indexOf(t);
      const idx = ev.clusters.map((c, j) => (c.type === t ? j : -1)).filter((j) => j >= 0);
      const cmp = comparison(t);
      const n = ev.n[i][k];
      const marks = idx.map((j) => {
        const c = ev.clusters[j];
        return { col: c.col, word: c.word, share: ev.share[i][j], avg: cmp.share[c.col] ?? null, place: c.place, tags: c.tags };
      });
      const vcol = VOLUME_COL[t];
      return { t, title: ev.titles[t], n, marks, volume: ev.volume[i][ev.volume_cols.indexOf(vcol)], volumeAvg: cmp.volume[vcol] ?? null };
    });
    const ranked = blocks.filter((b) => b.n >= MIN_EVENTS).flatMap((b) => b.marks.filter((m) => m.avg !== null)
      .map((m) => ({ ...m, diff: (m.share - m.avg!) * 100, block: b.title })));
    const more = ranked.filter((m) => m.diff > 0).sort((a, b) => b.diff - a.diff).slice(0, 5);
    const less = ranked.filter((m) => m.diff < 0).sort((a, b) => a.diff - b.diff).slice(0, 4);
    const passes = blocks.find((b) => b.t === "pass")!;
    const styleNames = [...new Set(passes.marks.flatMap((m) => m.tags))];
    const style = styleNames.map((s) => {
      const has = passes.marks.filter((m) => m.tags.includes(s));
      return { s, own: has.reduce((x, m) => x + m.share, 0) * 100, avg: has.reduce((x, m) => x + (m.avg ?? 0), 0) * 100 };
    });
    return { blocks, more, less, style, passN: passes.n };
  }, [ev, i, against, p]);

  return (
    <div className="stack">
      <PlayerSearch players={data.rows} filter={(x) => x.group !== "GK"} onPick={(x) => ctx.openEvents(x)} placeholder="Show another player's event types" />
      <section className="head-row">
        <div className="who big">
          <Avatar name={p.name} photo={p.photo} size={56} square />
          <div>
            <button type="button" className="link small" onClick={() => ctx.openProfile(p)}>← Profile</button>
            <h1>{p.name} · event types</h1>
            <p className="muted">{p.team ?? "—"} · {singular(p.group)} · Fall {p.year} · {minutesText(p.minutes)} min</p>
          </div>
        </div>
        <div className="field inline">Compare with
          <Segmented label="Compare with" value={against} onChange={setAgainst}
            options={[{ value: "group", label: `${p.group} average` }, { value: "archetype", label: "Their archetypes' average" }]} />
        </div>
      </section>
      <div className="info">
        Each pitch shows one event type in this player's position group: a dot per event cluster at its average location (passes: an arrow from the average start to
        the average end). Size = this player's share of those events; <b className="pos">blue</b> = more than the comparison, <b className="neg">orange</b> = less.
        Attacking left to right, the player's own flank on top. Comparison averages use 2021–2025 seasons with 270+ minutes in the group.
      </div>
      {error && <div className="notice">{error}</div>}
      {ev && i < 0 && <div className="notice">No clustered events for this player-season in {p.group}.</div>}
      {view && (
        <div className="split wide-side">
          <section className="content stack">
            <div className="pitch-grid">
              {view.blocks.map((b) => (
                <Pitch key={b.t} title={b.title} pass={b.t === "pass"} marks={b.marks}
                  note={`${b.n} events${b.n < MIN_EVENTS ? " — too few to read much into" : ""}`} />
              ))}
            </div>
          </section>
          <aside className="side-col">
            <div className="panel">
              <h2>Per 90 vs comparison</h2>
              {view.blocks.map((b) => <VolumeBar key={b.t} label={b.title} value={b.volume} avg={b.volumeAvg} />)}
            </div>
            <div className="panel">
              <h3>Most above the comparison</h3>
              <ul className="top">{view.more.length ? view.more.map((m) => <li key={m.col}><b className="pos">+{m.diff.toFixed(1)} pp</b> {m.word} <span className="muted">({m.block.toLowerCase()})</span></li>) : <li>nothing stands out</li>}</ul>
              <h3>Most below the comparison</h3>
              <ul className="top">{view.less.map((m) => <li key={m.col}><b className="neg">{m.diff.toFixed(1)} pp</b> {m.word} <span className="muted">({m.block.toLowerCase()})</span></li>)}</ul>
            </div>
            {view.style.length > 0 && view.passN >= MIN_EVENTS && (
              <div className="panel">
                <h3>Pass style</h3>
                <table className="mini">
                  <thead><tr><th>Style</th><th className="num">Player</th><th className="num">Comparison</th><th className="num">pp</th></tr></thead>
                  <tbody>{view.style.map((s) => {
                    const d = s.own - s.avg;
                    return <tr key={s.s}><td>{s.s}</td><td className="num">{s.own.toFixed(1)}%</td><td className="num">{s.avg.toFixed(1)}%</td><td className={`num ${d >= 0 ? "pos" : "neg"}`}>{d >= 0 ? "+" : ""}{d.toFixed(1)}</td></tr>;
                  })}</tbody>
                </table>
                <p className="muted small">Share of passes in clusters with each style tag (a pass cluster can carry several tags).</p>
              </div>
            )}
          </aside>
        </div>
      )}
    </div>
  );
}
