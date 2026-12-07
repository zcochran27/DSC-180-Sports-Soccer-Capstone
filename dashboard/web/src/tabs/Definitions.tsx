// Definitions: what the five indexes are and how they are weighted, the archetypes (the archetype explorer) and a
// glossary of every stat.
import { useEffect, useMemo, useState } from "react";
import type { Ctx } from "../App";
import { categoriesFor, type Meta, weightText } from "../data";
import Segmented from "../components/Segmented";
import { singular } from "../lib/format";
import Archetypes from "./Archetypes";

type Section = "indexes" | "adjusted" | "vaep" | "archetypes" | "glossary";
const TIER = ["Not scored", "Minor", "Supporting", "Core"];
const UNIT: Record<string, string> = { p90: "per 90", pct: "%", rate: "rate" };
const SHORT: Record<string, string> = {
  "GK": "GK", "Center Backs": "CB", "Outside Backs": "OB", "Central Midfielders": "CM",
  "Attacking Midfielders": "AM", "Wingers": "W", "Center Forwards": "CF",
};

export default function Definitions({ ctx }: { ctx: Ctx }) {
  const [section, setSection] = useState<Section>(ctx.archetypeTarget ? "archetypes" : "indexes");
  useEffect(() => { if (ctx.archetypeTarget) setSection("archetypes"); }, [ctx.archetypeTarget]);
  return (
    <div className="stack">
      <div className="head-row">
        <div>
          <h1>Definitions</h1>
          <p className="muted">What the index scores mean and how they are built, the playing-style archetypes, and every stat.</p>
        </div>
        <Segmented label="Section" value={section} onChange={setSection}
          options={[{ value: "indexes", label: "Indexes" }, { value: "adjusted", label: "Adjusted stats" }, { value: "vaep", label: "VAEP" }, { value: "archetypes", label: "Archetypes" }, { value: "glossary", label: "Stat glossary" }]} />
      </div>
      {section === "indexes" && <Indexes meta={ctx.meta} />}
      {section === "adjusted" && <Adjusted />}
      {section === "vaep" && <Vaep />}
      {section === "archetypes" && <Archetypes ctx={ctx} />}
      {section === "glossary" && <Glossary meta={ctx.meta} />}
    </div>
  );
}

function Indexes({ meta }: { meta: Meta }) {
  const [group, setGroup] = useState("Central Midfielders");
  const cats = categoriesFor(meta, group);
  return (
    <>
      <section className="panel prose">
        <h2>What an index score is</h2>
        <p>Each index scores one part of the game from 0 to 100, comparing a player with others in the same position.
          Outfield players have five indexes; keepers have Buildup and Goalkeeping.</p>
        <ul>
          <li><b>Compared with peers.</b> Each stat is ranked against players of the same position and gender
            ({meta.pool.years.join("–")}, {meta.pool.min_minutes}+ minutes), so 50 is typical and 90 beats 90% of them.</li>
          <li><b>Weighted by importance.</b> Stats the staff rated as core count most. Stats that change a lot from
            season to season, or repeat another stat, count less.</li>
          <li><b>Missing stats are skipped.</b> If a player has too few actions for a stat, the others share its weight.</li>
        </ul>
        <p><b>How to read it:</b> 70+ means the player is clearly strong across that whole part of the game, not just one stat.</p>
      </section>

      <div className="toolbar panel">
        <span className="strong">Weights for</span>
        <div className="chips">
          {meta.groups.map((g) => <button key={g} type="button" className="chip" aria-pressed={g === group} onClick={() => setGroup(g)}>{g}</button>)}
        </div>
      </div>

      {cats.map((c) => {
        const iw = meta.index_weights[group]?.[c.name] ?? {};
        const other = c.stats.filter((s) => !c.scored.includes(s));
        return (
          <section className="panel" key={c.name}>
            <h2>{c.name} <span className="muted small">· {singular(group).toLowerCase()}</span></h2>
            {meta.category_text[c.name] && (
              <div className="prose">
                <p>{meta.category_text[c.name].intro}</p>
                <ul>{meta.category_text[c.name].points.map((x) => <li key={x}>{x}</li>)}</ul>
                <p><b>How to read it:</b> {meta.category_text[c.name].read}</p>
              </div>
            )}
            <div className="table-box flat">
              <table className="table defs">
                <thead><tr><th>Stat</th><th>Tier</th><th className="num">Stability</th><th>Weight</th></tr></thead>
                <tbody>
                  {c.scored.map((s) => (
                    <tr key={s}>
                      <td><b>{meta.stats[s].label}</b>{meta.stats[s].direction === "lower" && <span className="muted small"> (lower is better)</span>}
                        <div className="muted small">{meta.stats[s].tip}</div>
                        {iw[s].twins.length > 0 && <div className="muted small">Shares weight with: {iw[s].twins.map((t) => meta.stats[t].label).join(", ")}</div>}</td>
                      <td>{TIER[iw[s].tier]}</td>
                      <td className="num">{iw[s].stability === null ? "—" : iw[s].stability.toFixed(2)}</td>
                      <td><div className="pbar"><b className="num">{weightText(c.weights[s])}</b>
                        <div className="track"><div style={{ width: `${c.weights[s] * 100}%`, background: "#1F5FBF" }} /></div></div></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {other.length > 0 && (
              <p className="small"><span className="strong">Shown on the profile, not scored: </span>
                {other.map((s) => `${meta.stats[s].label}${meta.stats[s].direction === "style" ? " (style)" : " (tier 0)"}`).join(" · ")}</p>
            )}
          </section>
        );
      })}
    </>
  );
}

function Adjusted() {
  return (
    <>
      <section className="panel prose">
        <h2>Adjusted stats: comparing players on a level field</h2>
        <p>A player's raw numbers depend on who they played and how their team plays. Adjusted stats estimate what the player
          would produce in an even game, so players from different teams and conferences can be compared fairly.</p>
        <ul>
          <li><b>Opponent strength.</b> Numbers put up against strong teams count for more, and numbers against weak teams count
            for less. Each opponent's strength is its team rating (Elo) going into that game.</li>
          <li><b>Possession.</b> A player whose team has the ball most of the game gets more chances to pass and shoot and fewer
            to defend. The adjustment takes that out, so a defender on a team that rarely has the ball isn't over-rated
            and a playmaker on a dominant team isn't either.</li>
          <li><b>Home and away.</b> Teams do a little more at home; that edge is removed.</li>
          <li><b>Short seasons.</b> Seasons of 150–750 minutes (marked <i>est.</i>) are pulled toward what players with similar
            numbers go on to produce over a full season, so a few hot games don't look like a great season. Seasons under
            150 minutes have no stats.</li>
          <li><b>What stays as recorded.</b> Pass and duel success against expected already allow for difficulty, so they are not
            adjusted again; nor are fouls, cards or goalkeeper stats.</li>
        </ul>
        <p><b>How to read it:</b> compare players on the adjusted numbers. Switch to <i>Raw</i> in the top bar to see what was
          recorded; a big gap between the two usually means the schedule or the team's style made the raw numbers look better
          (or worse) than the player is.</p>
      </section>
      <section className="panel prose">
        <h2>Opponent strength</h2>
        <p>How strong the teams a player faced were, on average, in the season shown.</p>
        <ul>
          <li><b>Average opponent.</b> The rating (Elo) of each team the player played against, going into that game, averaged
            over their games and weighted by the minutes they played in each.</li>
          <li><b>Shown as a percentile.</b> That average is placed among the season's D1 teams: 80 means their opponents were,
            on average, as strong as a team rated above 80% of D1.</li>
          <li><b>Context, not a score.</b> It is not part of any index. The adjusted stats already account for opponent strength;
            this shows how tested the player was.</li>
        </ul>
        <p><b>How to read it:</b> a strong player with a high opponent strength has done it against good teams. A strong player
          with a low one is worth a closer look on video before trusting the numbers.</p>
      </section>
    </>
  );
}

function Vaep() {
  return (
    <section className="panel prose">
      <h2>VAEP: the value of each action</h2>
      <p>VAEP (Valuing Actions by Estimating Probabilities) gives every pass, dribble, duel and shot a value: how much it changed
        the team's chances of scoring or conceding.</p>
      <ul>
        <li><b>Before and after.</b> A model trained on past college games estimates the team's chance of scoring, and of
          conceding, in the next few actions. The action's value is how much it moved those chances.</li>
        <li><b>Attack and defence.</b> Raising the chance to score adds offensive value; lowering the chance to concede adds
          defensive value. Losing the ball or a bad pass counts against the player.</li>
        <li><b>Per 90 and by phase.</b> Values are added up per 90 minutes and split by phase of play: build-up, transition and
          the final third in possession; opponent build-up, defending transition and low block without it.</li>
      </ul>
      <p><b>How to read it:</b> a higher VAEP per 90 means the player's actions do more to help the team score and stop goals
        than other players in their position.</p>
    </section>
  );
}

function Glossary({ meta }: { meta: Meta }) {
  const [query, setQuery] = useState("");
  // where each stat is used: "Buildup (all)", "Finishing (AM, W, CF)", "Dribbling, style"
  const usage = useMemo(() => {
    const out: Record<string, Record<string, string[]>> = {};
    for (const [group, cats] of Object.entries(meta.category_stats)) {
      for (const [cat, stats] of Object.entries(cats)) {
        for (const s of stats) ((out[s] ??= {})[cat] ??= []).push(SHORT[group] ?? group);
      }
    }
    return out;
  }, [meta]);
  const q = query.trim().toLowerCase();
  const rows = Object.entries(meta.stats).filter(([, v]) => !q || v.label.toLowerCase().includes(q) || v.tip.toLowerCase().includes(q));
  const nGroups = Object.keys(meta.category_stats).length;
  return (
    <section className="panel">
      <div className="head-row">
        <h2>Stat glossary</h2>
        <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search stats" aria-label="Search stats" />
      </div>
      <p className="muted small">Per-90 values are adjusted for opponent strength, possession and venue, with a low-minute estimate for
        150–750 minute seasons (see Adjusted stats); switch to Raw in the top bar for the values as recorded. VAEP = the value an action adds to the team's chance of
        scoring minus its chance of conceding.</p>
      <div className="table-box flat">
        <table className="table defs">
          <thead><tr><th>Stat</th><th>What it measures</th><th>Unit</th><th>Better</th><th>Used in</th></tr></thead>
          <tbody>
            {rows.map(([s, v]) => (
              <tr key={s}>
                <td><b>{v.label}</b></td>
                <td>{v.tip || "—"}</td>
                <td className="nowrap">{UNIT[v.unit]}</td>
                <td>{v.direction === "higher" ? "Higher" : v.direction === "lower" ? "Lower" : "Style"}</td>
                <td className="small">{Object.entries(usage[s] ?? {}).map(([cat, gs]) =>
                  `${cat} (${gs.length === nGroups || (gs.length === nGroups - 1 && !gs.includes("GK")) ? "all" : gs.join(", ")})`).join("; ") || "Season trend"}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {rows.length === 0 && <p className="empty">No stat matches.</p>}
      </div>
    </section>
  );
}
