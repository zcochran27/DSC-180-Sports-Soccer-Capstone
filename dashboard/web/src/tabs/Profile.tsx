// Player profile (design C): bio header, archetypes, category radar, category cards, season trend, compare.
import { useMemo, useState } from "react";
import type { Ctx } from "../App";
import { categoriesFor, DIMS, type Meta, type Player, type TransferEvent, weightText } from "../data";
import Avatar from "../components/Avatar";
import { oppTitle, ordinal } from "../components/OppStrength";
import PercentileBar from "../components/PercentileBar";
import PlayerSearch from "../components/PlayerSearch";
import Radar, { radarAxes } from "../components/Radar";
import { ageText, BLUE, genderLabel, heightText, minutesText, pctColor, singular } from "../lib/format";

export default function Profile({ ctx }: { ctx: Ctx }) {
  const { meta, data } = ctx;
  const fallback = useMemo(() => data.rows.filter((p) => p.year === meta.focus_year && p.group === "Central Midfielders")
    .sort((a, b) => (b.pct.vaep_p90 ?? 0) - (a.pct.vaep_p90 ?? 0))[0], [data, meta]);
  const p = ctx.selected ?? fallback;
  const [compareKey, setCompareKey] = useState<string | null>(null);
  const compare = compareKey ? data.byKey.get(compareKey) ?? null : null;
  const compareOk = compare && compare.group === p.group ? compare : null;
  const categories = categoriesFor(meta, p.group);
  const axes = useMemo(() => radarAxes(meta, p.group), [meta, p.group]);
  const trend = data.trend.get(p.player_id) ?? [];
  const transfers = data.transfers.get(p.player_id) ?? [];
  const shortlist = data.rows.filter((r) => ctx.shortlist.includes(r.key) && r.group === p.group && r.key !== p.key);

  const facts: [string, string, boolean][] = [
    ["Height", heightText(p.height), !!p.height],
    ["Weight", p.weight ? `${Math.round(p.weight)} kg` : "—", !!p.weight],
    ["Foot", p.foot ?? "—", !!p.foot],
    ["Age", ageText(p.birth_date), !!p.birth_date],
    ["Minutes", minutesText(p.minutes), true],
    ["Matches", String(p.matches), true],
    ["Starts", p.matches_in_start === null ? "—" : String(Math.round(p.matches_in_start)), p.matches_in_start !== null],
    ["Seasons in data", String(trend.length), true],
  ];
  const oppFact = p.opp_pct === null ? "—" : `${ordinal(p.opp_pct)} pct`;

  return (
    <div className="stack">
      <PlayerSearch players={data.rows} onPick={(x) => ctx.openProfile(x)} placeholder="Open another player's profile" />
      <section className="panel profile-head">
        <Avatar name={p.name} photo={p.photo} size={128} square />
        <div className="grow">
          <div className="chips">
            <span className="tag solid">{singular(p.group)}</span>
            <span className="tag">Fall {p.year}</span>
            <span className="tag">{genderLabel(p.gender)}</span>
            {ctx.version === "raw" && <span className="tag raw-flag" title="Raw per-90 values, percentiles and scores: no context adjustment or low-minute estimate">raw stats</span>}
            {p.was_reconstructed && <span className="badge est" title="150–750 minutes: low-minute ridge estimate">estimated season</span>}
            {p.transfer_status === "confirmed" && <span className="tag transfer confirmed" title="Listed on a TopDrawerSoccer transfer tracker">Confirmed transfer</span>}
            {p.transfer_status === "committed" && <span className="tag transfer committed" title="FieldLevel shows the player has committed to a new school">Committed</span>}
            {p.transfer_status === "portal" && <span className="tag transfer portal" title="FieldLevel transfer portal announcement still up; not committed">In transfer portal</span>}
          </div>
          <h1 className="player-name">{p.name}</h1>
          <div className="team-line">
            {p.team_logo && <img src={p.team_logo} alt="" className="crest" />}
            <b>{p.team ?? "—"}</b><span className="muted">· {p.conference ?? "—"}</span>
          </div>
          <div className="facts">
            {facts.map(([k, v, known]) => (
              <div key={k} className="fact"><span>{k}</span><b className={known ? "" : "muted"}>{v}</b></div>
            ))}
            <div className="fact" title={oppTitle(p)}><span>Opp. strength</span><b className={p.opp_pct === null ? "muted" : ""}>{oppFact}</b></div>
          </div>
        </div>
        <div className="side">
          <div className="eyebrow">Archetypes{p.archetype_source === String(p.year) ? " (nearest fitted)" : ""}</div>
          {p.group === "GK" ? <p className="muted small">Goalkeepers have no archetypes.</p> : DIMS.map((d) => (
            <button key={d} type="button" className="arch-chip" onClick={() => p.archetype[d].id !== null && ctx.openArchetype(p.group, d, p.archetype[d].id!)}>
              <span><span className="eyebrow">{d}</span><b>{p.archetype[d].name ?? "—"}</b></span>
              <span className="muted small">{p.archetype[d].confidence === null ? "" : `${p.archetype[d].confidence!.toFixed(2)} conf.`}</span>
            </button>
          ))}
          {p.archetype_low_minutes && <p className="muted small">Low minutes in the group: labels are less certain.</p>}
          <div className="row-actions">
            <button type="button" className="btn primary" onClick={() => ctx.toggleShortlist(p)}>{ctx.shortlist.includes(p.key) ? "★ On watchlist" : "☆ Add to watchlist"}</button>
            <button type="button" className="btn" onClick={() => ctx.openSimilar(p)}>Similar players</button>
            {p.group !== "GK" && <button type="button" className="btn" onClick={() => ctx.openEvents(p)}>Event types</button>}
          </div>
        </div>
      </section>

      {transfers.length > 0 && <TransferPanel events={transfers} />}

      <div className="split wide-side">
        <section className="content cards">
          {categories.map((c) => (
            <div className="panel" key={c.name}>
              <div className="cat-head">
                <h2>{c.name}</h2>
                <span className="cat-score" style={{ background: pctColor(p.score[c.name]), color: (p.score[c.name] ?? 0) >= 50 ? "#fff" : "#1F2937" }} title="Weighted mean percentile of the stats below (weights shown next to each)">{p.score[c.name] ?? "—"}</span>
              </div>
              {c.scored.map((s) => <PercentileBar key={s} wide pct={p.pct[s]} value={p.v[s]} spec={meta.stats[s]} note={`· ${weightText(c.weights[s])} of score`} />)}
              <StyleBlock meta={meta} p={p} stats={c.stats.filter((s) => !c.scored.includes(s))} />
            </div>
          ))}
        </section>

        <aside className="side-col">
          <div className="panel">
            <h2>{p.group === "GK" ? "Keeper radar" : "Category radar"}</h2>
            <Radar axes={axes} player={p} compare={compareOk} />
            <div className="field">Compare with
              {shortlist.length > 0 && (
                <select value={compareOk?.key ?? ""} onChange={(e) => setCompareKey(e.target.value || null)}>
                  <option value="">— watchlist —</option>
                  {shortlist.map((r) => <option key={r.key} value={r.key}>{r.name} ({r.year})</option>)}
                </select>
              )}
              <PlayerSearch players={data.rows} filter={(r) => r.group === p.group && r.key !== p.key} onPick={(r) => setCompareKey(r.key)} placeholder={`Search a ${singular(p.group).toLowerCase()}`} />
              {compareOk && <button type="button" className="link small" onClick={() => setCompareKey(null)}>Clear comparison</button>}
            </div>
            <p className="muted small">{p.group === "GK"
              ? "Axes are percentiles (centre 0, edge 100) of the Buildup and Goalkeeping stats; “lower is better” stats are flipped so outward is always better."
              : "Axes are the category scores: the mean percentile of each category's stats (centre 0, edge 100). Hover a point for the stats."}</p>
          </div>
          <div className="panel">
            <h2>{p.group === "GK" ? "Keeper VAEP" : "VAEP"}/90 percentile by season</h2>
            <div className="trend">
              {trend.map((t) => (
                <div key={t.year} className="trend-col" title={`${t.year}: ${t.team ?? ""}, ${t.group}, ${Math.round(t.minutes)} min${t.est ? " (estimated)" : ""}${t.oppPct === null ? "" : `, opponent strength ${ordinal(t.oppPct)} pct`}`}>
                  <b>{t.pct ?? "—"}</b>
                  <div style={{ height: `${(t.pct ?? 0) * 1.2}px`, background: t.est ? "#B8C4D6" : BLUE }} />
                  <span>{t.year}</span>
                </div>
              ))}
            </div>
            <p className="muted small">Lighter bar = estimated season (under 750 minutes). Percentile within that season's position group.</p>
          </div>
        </aside>
      </div>
    </div>
  );
}

const SOURCE_NAME = { tds: "TopDrawerSoccer", fieldlevel: "FieldLevel" } as const;
const EVENT_LABEL = { confirmed: "Confirmed transfer", committed: "Committed", portal: "In portal", withdrawn: "Announcement taken down" } as const;
const MATCH_NOTE: Record<string, string> = {
  "team+fuzzy": "Matched on school and a similar name spelling",
  name_unique: "Matched on name only (school not in our data)",
  override: "Matched by hand",
};

function dateText(d: string | null): string {
  return d ? new Date(`${d}T00:00:00`).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" }) : "";
}

// Transfer news for the player: confirmed moves (TopDrawerSoccer trackers) and portal announcements (FieldLevel).
function TransferPanel({ events }: { events: TransferEvent[] }) {
  return (
    <section className="panel transfers-panel">
      <h2>Transfer news</h2>
      {events.map((e, i) => (
        <div key={`${e.source}-${i}`} className="transfer-event">
          <div className="transfer-head">
            <span className={`badge transfer ${e.status}`}>{EVENT_LABEL[e.status]}</span>
            <span className="muted small">{SOURCE_NAME[e.source]}{e.event_date ? ` · ${dateText(e.event_date)}` : ""}{e.position ? ` · ${e.position}` : ""}</span>
            {e.url && <a className="small" href={e.url} target="_blank" rel="noreferrer">{e.source === "tds" ? (e.title ?? "Tracker") : "Announcement"} ↗</a>}
          </div>
          <div className="transfer-move">
            {e.from_logo && <img src={e.from_logo} alt="" className="crest" />}
            <b>{e.from_school ?? "—"}</b>
            {e.level && <span className="muted small">({e.level})</span>}
            <span className="muted">→</span>
            {e.to_logo && <img src={e.to_logo} alt="" className="crest" />}
            <b>{e.to_school ?? (e.status === "portal" ? "open" : "—")}</b>
            {e.eligibility && <span className="muted small">· {e.eligibility}</span>}
          </div>
          {e.statement && (
            <details className="statement">
              <summary>Player's statement</summary>
              <p>{e.statement}</p>
            </details>
          )}
          {MATCH_NOTE[e.match_method] && <p className="muted small">{MATCH_NOTE[e.match_method]}: check the source before relying on it.</p>}
        </div>
      ))}
    </section>
  );
}

// Style stats of a category (not in its score): phase shares as one stacked bar, the rest (pass risk, risky-pass
// share) as grey percentile bars, so a coach sees where and how the player plays, not how well.
const SHARE_COLORS = ["#1F5FBF", "#6E95D3", "#D9772B"];

function StyleBlock({ meta, p, stats }: { meta: Meta; p: Player; stats: string[] }) {
  if (stats.length === 0) return null;
  const shares = stats.filter((s) => s.includes("_share_"));
  const others = stats.filter((s) => !shares.includes(s));
  const known = shares.every((s) => p.v[s] !== null);
  return (
    <div className="style-block">
      <div className="eyebrow">Not in the score</div>
      {others.map((s) => <PercentileBar key={s} wide pct={p.pct[s]} value={p.v[s]} spec={meta.stats[s]} />)}
      {shares.length > 0 && (
        <div className="share">
          <div className="share-bar">
            {known ? shares.map((s, i) => (
              <div key={s} style={{ width: `${p.v[s]}%`, background: SHARE_COLORS[i % 3] }}
                title={`${meta.stats[s].label}: ${p.v[s]!.toFixed(0)}% (${p.pct[s] ?? "—"}th pct)`} />
            )) : <span className="muted small">Too few actions to split by phase.</span>}
          </div>
          {known && (
            <div className="share-legend small">
              {shares.map((s, i) => <span key={s}><i style={{ background: SHARE_COLORS[i % 3] }} />{meta.stats[s].label} {p.v[s]!.toFixed(0)}%</span>)}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
