// Archetype explorer (design B): the archetypes of one gender x group x dimension, drawn as in
// player_archetypes/viewer.py, plus the current players in the chosen archetype.
import { useEffect, useMemo, useState } from "react";
import type { Ctx } from "../App";
import { type ArchetypesFile, DIMS, type Dim, type PanelArchetype, useJSON } from "../data";
import Avatar from "../components/Avatar";
import Pitch from "../components/Pitch";
import Segmented from "../components/Segmented";
import VolumeBar from "../components/VolumeBar";
import { genderLabel, minutesText } from "../lib/format";

export default function Archetypes({ ctx }: { ctx: Ctx }) {
  const { meta, data, gender } = ctx;
  const outfield = meta.groups.filter((g) => g !== "GK");
  const target = ctx.archetypeTarget;
  const [group, setGroup] = useState(target?.group ?? "Central Midfielders");
  const [dim, setDim] = useState<Dim>(target?.dim ?? "defense");
  const [pick, setPick] = useState(target?.id ?? 0);
  useEffect(() => { if (target) { setGroup(target.group); setDim(target.dim); setPick(target.id); } }, [target]);

  const { data: file, error } = useJSON<ArchetypesFile>(`archetypes_${gender}_${meta.group_slugs[group]}.json`);
  const panel = file?.[dim];
  const sel = panel?.archetypes.find((a) => a.id === pick) ?? panel?.archetypes[0];

  const players = useMemo(() => sel ? data.rows
    .filter((p) => p.year === meta.focus_year && p.group === group && p.archetype[dim].id === sel.id)
    .sort((a, b) => (b.pct.vaep_p90 ?? -1) - (a.pct.vaep_p90 ?? -1)) : [], [data, meta, group, dim, sel]);

  return (
    <div className="stack">
      <div className="toolbar panel">
        <label className="field inline">Position group
          <select value={group} onChange={(e) => { setGroup(e.target.value); setPick(0); }}>
            {outfield.map((g) => <option key={g} value={g}>{g}</option>)}
          </select>
        </label>
        <Segmented label="Dimension" value={dim} onChange={(d) => { setDim(d); setPick(0); }}
          options={DIMS.map((d) => ({ value: d, label: d[0].toUpperCase() + d.slice(1) }))} />
      </div>
      <div>
        <h1>{dim[0].toUpperCase() + dim.slice(1)} archetypes · {genderLabel(gender)}'s {group}</h1>
        {panel && <p className="muted">{panel.archetypes.length} archetypes fit on {panel.rows.toLocaleString()} player-seasons (2021–2025, 270+ minutes in the group). Fall {meta.focus_year} players get the nearest archetype. Bars: per 90 vs the group (line = group average).</p>}
      </div>
      {error && <div className="notice">{error}</div>}
      {panel && (
        <div className="card-grid">
          {panel.archetypes.map((a) => (
            <button key={a.id} type="button" className="panel arch-card" aria-pressed={a.id === sel?.id} onClick={() => setPick(a.id)}>
              <div className="arch-card-head"><span className="arch-name">{a.name || `Archetype ${a.id}`}</span><span className="arch-share">{Math.round(a.share * 100)}%</span></div>
              <div className="track"><div style={{ width: `${a.share * 100}%`, background: "#1F5FBF" }} /></div>
              {a.volume.map((v) => <VolumeBar key={v.label} label={v.label} value={v.value} avg={v.avg} />)}
              <p className="muted small left">{topWords(a)}</p>
            </button>
          ))}
        </div>
      )}
      {panel && sel && (
        <div className="split wide-side">
          <section className="content stack">
            <div className="panel">
              <h2>{sel.name} · where the events are</h2>
              <p className="muted small">Dot size = the archetype's share of that event type; blue = more than the group, orange = less. Passes are arrows from the mean start to the mean end. Hover a mark for its words.</p>
              <div className="pitch-grid">
                {sel.blocks.map((b) => (
                  <Pitch key={b.title} title={b.title} pass={b.pass}
                    marks={b.clusters.map((c) => ({ col: c.col, word: c.word, share: c.share / 100, avg: c.avg / 100, place: c.place }))} />
                ))}
              </div>
              <TopLists a={sel} />
              {panel.style && sel.style && (
                <table className="mini">
                  <thead><tr><th>Pass style</th><th className="num">Archetype</th><th className="num">Group</th><th className="num">pp</th></tr></thead>
                  <tbody>{panel.style.names.map((n, i) => {
                    const d = sel.style![i] - panel.style!.avg[i];
                    return <tr key={n}><td>{n}</td><td className="num">{sel.style![i].toFixed(1)}%</td><td className="num">{panel.style!.avg[i].toFixed(1)}%</td><td className={`num ${d >= 0 ? "pos" : "neg"}`}>{d >= 0 ? "+" : ""}{d.toFixed(1)}</td></tr>;
                  })}</tbody>
                </table>
              )}
              <details><summary className="small">Description</summary><p className="small">{sel.description}</p></details>
            </div>
          </section>
          <aside className="side-col">
            <div className="panel">
              <div className="eyebrow">Fall {meta.focus_year} players in this archetype</div>
              <h2>{sel.name}</h2>
              <p className="muted small">{players.length} players · ranked by VAEP/90 percentile</p>
              <ul className="plist">
                {players.slice(0, 30).map((p) => (
                  <li key={p.key}>
                    <Avatar name={p.name} photo={p.photo} size={30} />
                    <button type="button" className="link strong" onClick={() => ctx.openProfile(p)}>{p.name}</button>
                    <span className="muted small grow">{p.team ?? "—"} · {minutesText(p.minutes)} min</span>
                    <b className="num">{p.pct.vaep_p90 ?? "—"}</b>
                  </li>
                ))}
              </ul>
            </div>
            <div className="panel">
              <div className="eyebrow">Most typical (fit seasons)</div>
              <table className="mini"><tbody>
                {sel.examples.map((e) => <tr key={`${e.name}${e.year}`}><td>{e.name}</td><td>{e.year}</td><td className="num">{e.minutes} min</td><td className="num">{e.confidence}</td></tr>)}
              </tbody></table>
            </div>
          </aside>
        </div>
      )}
    </div>
  );
}

function topWords(a: PanelArchetype): string {
  const all = a.blocks.flatMap((b) => b.clusters).filter((c) => c.diff > 0).sort((x, y) => y.diff - x.diff).slice(0, 2);
  return all.length ? `More of: ${all.map((c) => c.word).join("; ")}` : "";
}

function TopLists({ a }: { a: PanelArchetype }) {
  const all = a.blocks.flatMap((b) => b.clusters.map((c) => ({ ...c, block: b.title })));
  const more = all.filter((c) => c.diff > 0).sort((x, y) => y.diff - x.diff).slice(0, 4);
  const less = all.filter((c) => c.diff < 0).sort((x, y) => x.diff - y.diff).slice(0, 3);
  const li = (c: (typeof all)[number]) => (
    <li key={c.col}><b className={c.diff > 0 ? "pos" : "neg"}>{c.diff > 0 ? "+" : ""}{c.diff} pp</b> {c.word} <span className="muted">({c.block.toLowerCase()})</span></li>
  );
  return (
    <div className="two-col">
      <div><h3>Most above the group</h3><ul className="top">{more.length ? more.map(li) : <li>nothing stands out</li>}</ul></div>
      <div><h3>Most below the group</h3><ul className="top">{less.map(li)}</ul></div>
    </div>
  );
}
