// Similar players (design A3): pick a reference (search or the watchlist), then rank players of the same position
// group in one of two modes:
//   Playing style: archetype-space similarity, with offense / defense / passing weights (lib/similarity similarTo).
//   Quality: closeness of the index scores, with a weight per index (lib/similarity qualityMatch).
import { useEffect, useMemo, useState } from "react";
import type { Ctx } from "../App";
import { categoriesFor, DIMS, type Dim, type Player, type SimilarityFile, useJSON } from "../data";
import Avatar from "../components/Avatar";
import CategoryBar from "../components/CategoryBar";
import PlayerSearch from "../components/PlayerSearch";
import { TransferBadge } from "../components/Transfers";
import Segmented from "../components/Segmented";
import { heightText, minutesText, singular } from "../lib/format";
import { qualityMatch, similarTo } from "../lib/similarity";

type Mode = "style" | "quality";
const WEIGHTS = [{ value: 0, label: "Ignore" }, { value: 1, label: "Low" }, { value: 2, label: "Med" }, { value: 3, label: "High" }];
const SHOW = 25;
const PORTAL_KEY = "similar-portal-only";
const simColor = (v: number) => (v >= 80 ? "#1F5FBF" : v >= 60 ? "#6E95D3" : "#B8C4D6");

interface Result { p: Player; overall: number; dims?: Record<Dim, number>; gaps?: Record<string, number | null> }

export default function Similar({ ctx }: { ctx: Ctx }) {
  const { meta, data, gender } = ctx;
  const fallback = useMemo(() => data.rows.filter((p) => p.year === meta.focus_year && p.group === "Central Midfielders")
    .sort((a, b) => (b.pct.vaep_p90 ?? 0) - (a.pct.vaep_p90 ?? 0))[0] ?? null, [data, meta]);
  const [picked, setPicked] = useState<Player | null>(null);
  useEffect(() => setPicked(null), [ctx.reference?.key]);       // a new reference from another tab wins
  const [modeChoice, setMode] = useState<Mode>("style");
  const ref = picked ?? ctx.reference ?? ctx.selected ?? fallback;
  const mode: Mode = ref?.group === "GK" ? "quality" : modeChoice;   // keepers have no archetypes
  const [weights, setWeights] = useState<Record<Dim, number>>({ offense: 1, defense: 2, passing: 2 });
  const [catWeights, setCatWeights] = useState<Record<string, number>>({});
  const [atLeast, setAtLeast] = useState(false);
  const [focusOnly, setFocusOnly] = useState(true);
  const [minMinutes, setMinMinutes] = useState(375);
  // results only from players in the transfer portal (on by default); the reference can be anyone
  const hasTransfers = !!meta.transfers;
  const [portalSetting, setPortalSetting] = useState(() => localStorage.getItem(PORTAL_KEY) !== "0");
  const portalOnly = hasTransfers && portalSetting;
  const setPortalOnly = (v: boolean) => { localStorage.setItem(PORTAL_KEY, v ? "1" : "0"); setPortalSetting(v); };
  const cats = ref ? categoriesFor(meta, ref.group).map((c) => c.name) : [];
  const catW = (c: string) => catWeights[c] ?? 2;
  const file = ref && mode === "style" ? `similarity_${gender}_${meta.group_slugs[ref.group]}.json` : null;
  const { data: sim, error } = useJSON<SimilarityFile>(file);
  const watch = ctx.shortlist.map((k) => data.byKey.get(k)).filter((p): p is Player => !!p);

  const keep = (p: Player) => !!ref && p.player_id !== ref.player_id && p.minutes >= minMinutes && (!focusOnly || p.year === meta.focus_year) &&
    (!portalOnly || p.transfer_status === "portal");

  const results = useMemo(() => {
    const out: Result[] = [];
    if (!ref) return out;
    if (mode === "style") {
      if (!sim) return out;
      for (const m of similarTo(sim, ref.key, weights)) {
        const p = data.byKey.get(m.key);
        if (p && keep(p)) out.push({ p, overall: m.overall, dims: m.dims });
      }
    } else {
      const w = Object.fromEntries(cats.map((c) => [c, catW(c)]));
      for (const p of data.rows) {
        if (p.group !== ref.group || !keep(p)) continue;
        if (atLeast && cats.some((c) => w[c] > 0 && (p.score[c] ?? -1) < (ref.score[c] ?? 0))) continue;
        const m = qualityMatch(ref.score, p.score, cats, w);
        if (m) out.push({ p, overall: m.overall, gaps: m.gaps });
      }
    }
    return out.sort((a, b) => b.overall - a.overall).slice(0, SHOW);
  }, [sim, ref, mode, weights, catWeights, atLeast, focusOnly, portalOnly, minMinutes, data, meta]);  // eslint-disable-line react-hooks/exhaustive-deps

  const missing = mode === "style" && sim && ref && !sim.keys.includes(ref.key);
  const loading = mode === "style" && !sim && !error;
  const refCats = ref ? categoriesFor(meta, ref.group) : [];

  return (
    <div className="stack">
      <div className="head-row">
        <div>
          <h1>Find players like…</h1>
          <p className="muted">{mode === "style"
            ? "Playing style: players who do the same things in the same places (the archetype features)."
            : "Quality: players at the same level in each index for this position."}</p>
        </div>
        <Segmented label="Similarity mode" value={mode} onChange={setMode}
          options={[{ value: "style", label: "Playing style (archetypes)" }, { value: "quality", label: "Quality (index scores)" }]} />
      </div>
      <div className="two-col">
        <section className="panel ref-card">
          <div className="eyebrow">Reference player</div>
          <div className="ref-pick">
            <PlayerSearch players={data.rows} onPick={setPicked} filter={mode === "style" ? (p) => p.group !== "GK" : undefined} placeholder="Search a reference player" />
            <select value="" onChange={(e) => { const p = data.byKey.get(e.target.value); if (p) setPicked(p); }} aria-label="Reference from the watchlist" disabled={watch.length === 0}>
              <option value="">{watch.length === 0 ? "Watchlist is empty" : `★ From watchlist (${watch.length})`}</option>
              {watch.map((p) => <option key={p.key} value={p.key} disabled={mode === "style" && p.group === "GK"}>{p.name} · {singular(p.group)} · {p.year}</option>)}
            </select>
          </div>
          {ref && (
            <div className="who big">
              <Avatar name={ref.name} photo={ref.photo} size={64} square />
              <div>
                <button type="button" className="link strong big" onClick={() => ctx.openProfile(ref)}>{ref.name}</button>
                {ctx.shortlist.includes(ref.key) && <span className="tag watch-tag">★ watchlist</span>}
                <TransferBadge status={ref.transfer_status} events={data.transfers.get(ref.player_id)} />
                <div className="muted">{ref.team ?? "—"} · {singular(ref.group)} · Fall {ref.year} · {minutesText(ref.minutes)} min</div>
                <div className="chips">
                  {mode === "style"
                    ? DIMS.map((d) => <span key={d} className="tag"><b>{d}:</b> {ref.archetype[d].name ?? "—"}</span>)
                    : cats.map((c) => <span key={c} className="tag"><b>{c}:</b> {ref.score[c] ?? "—"}</span>)}
                </div>
              </div>
            </div>
          )}
          {ref?.group === "GK" && <p className="muted small">Goalkeepers have no archetypes, so keepers are compared on quality only.</p>}
        </section>
        <section className="panel">
          <div className="eyebrow">What should match?</div>
          {mode === "style" ? DIMS.map((d) => (
            <div className="weight-row" key={d}>
              <span className="strong">{d[0].toUpperCase() + d.slice(1)}</span>
              <Segmented label={`${d} weight`} value={weights[d]} onChange={(v) => setWeights((w) => ({ ...w, [d]: v }))} options={WEIGHTS} />
            </div>
          )) : cats.map((c) => (
            <div className="weight-row" key={c}>
              <span className="strong">{c}</span>
              <Segmented label={`${c} weight`} value={catW(c)} onChange={(v) => setCatWeights((w) => ({ ...w, [c]: v }))} options={WEIGHTS} />
            </div>
          ))}
          <div className="weight-row">
            <span className="strong">Minimum minutes</span>
            <Segmented label="Minimum minutes" value={minMinutes} onChange={setMinMinutes} options={[150, 375, 750].map((m) => ({ value: m, label: `${m}+` }))} />
          </div>
          <label className="check"><input type="checkbox" checked={focusOnly} onChange={(e) => setFocusOnly(e.target.checked)} /> Fall {meta.focus_year} players only</label>
          {hasTransfers && (
            <label className="check" title="The reference player can be anyone; only the results are limited to players in the portal">
              <input type="checkbox" checked={portalSetting} onChange={(e) => setPortalOnly(e.target.checked)} /> Only players in the transfer portal
            </label>
          )}
          {mode === "quality" && (
            <label className="check"><input type="checkbox" checked={atLeast} onChange={(e) => setAtLeast(e.target.checked)} /> Only players scoring at least as high in every index that counts</label>
          )}
        </section>
      </div>
      <div className="info">{mode === "style"
        ? <>Similarity uses the features the archetypes are built from: per-90 volumes and the share of events in each event cluster,
          scaled as in the archetype fit. 100 = identical, 0 = as far apart as the most different 1% of pairs. Players are compared
          within the same position group, because each group has its own event clusters. ✓ = same archetype as the reference.</>
        : <>Match = 100 minus the average gap between the two players' index scores (weighted as above), so 90 means the scores are
          about 10 points apart on average. Index scores are percentiles within the position, so only the same position group is compared.
          The small number under each score is the gap to the reference ({ctx.version === "raw" ? "raw" : "adjusted"} stats).</>}
      </div>
      {error && <div className="notice">{error}</div>}
      {missing && <div className="notice">This player has no clustered events in {ref!.group}, so there is nothing to compare.</div>}
      <div className="table-box">
        <table className="table">
          <thead>
            <tr>
              <th>#</th><th>Player</th><th>Ht</th><th>{mode === "style" ? "Overall" : "Match"}</th>
              {mode === "style" ? DIMS.map((d) => <th key={d}>{d[0].toUpperCase() + d.slice(1)}</th>) : cats.map((c) => <th key={c}>{c}</th>)}
              {ref?.group !== "GK" && <th>Archetypes</th>}<th />
            </tr>
          </thead>
          <tbody>
            {results.map((m, i) => (
              <tr key={m.p.key}>
                <td className="muted">{i + 1}</td>
                <td>
                  <div className="who">
                    <Avatar name={m.p.name} photo={m.p.photo} />
                    <div>
                      <button type="button" className="link strong" onClick={() => ctx.openProfile(m.p)}>{m.p.name}</button>
                      {m.p.was_reconstructed && <span className="badge est">est.</span>}
                      <TransferBadge status={m.p.transfer_status} events={data.transfers.get(m.p.player_id)} />
                      <div className="muted small">{m.p.team ?? "—"} · {m.p.year} · {minutesText(m.p.minutes)} min</div>
                    </div>
                  </div>
                </td>
                <td className="num">{heightText(m.p.height)}</td>
                <td><span className="score">{Math.round(m.overall)}</span></td>
                {mode === "style" ? DIMS.map((d) => {
                  const same = ref && m.p.archetype[d].id !== null && m.p.archetype[d].id === ref.archetype[d].id;
                  return (
                    <td key={d}>
                      <div className="pbar"><b className="num">{Math.round(m.dims![d])}{same ? " ✓" : ""}</b>
                        <div className="track"><div style={{ width: `${m.dims![d]}%`, background: simColor(m.dims![d]) }} /></div></div>
                    </td>
                  );
                }) : refCats.map((c) => {
                  const gap = m.gaps![c.name];
                  return (
                    <td key={c.name}>
                      <CategoryBar meta={meta} p={m.p} c={c} />
                      <div className={`small gap ${gap === null ? "muted" : gap > 0 ? "up" : gap < 0 ? "down" : "muted"}`}
                        style={catW(c.name) === 0 ? { opacity: 0.5 } : undefined}>
                        {gap === null ? "—" : gap === 0 ? "±0" : gap > 0 ? `+${gap}` : `${gap}`}
                      </div>
                    </td>
                  );
                })}
                {ref?.group !== "GK" && <td className="arch-cell small">{DIMS.map((d) => <div key={d}>{m.p.archetype[d].name ?? "—"}</div>)}</td>}
                <td>
                  <div className="row-actions">
                    <button type="button" className="btn small" onClick={() => setPicked(m.p)}>Use as reference</button>
                    <button type="button" className="btn small" aria-pressed={ctx.shortlist.includes(m.p.key)} onClick={() => ctx.toggleShortlist(m.p)}
                      title={ctx.shortlist.includes(m.p.key) ? "Remove from watchlist" : "Add to watchlist"}>{ctx.shortlist.includes(m.p.key) ? "★" : "☆"}</button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {!loading && results.length === 0 && !missing && !error && <p className="empty">No players match{portalOnly ? " among players in the transfer portal (untick \"Only players in the transfer portal\" to see everyone)" : ""}.</p>}
        {loading && <p className="empty">Loading…</p>}
      </div>
    </div>
  );
}
