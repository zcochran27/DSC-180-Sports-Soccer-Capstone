// Player finder (design A1): filters on the left; columns = the category scores, or one category's stats.
import { Fragment, type ReactNode, useMemo, useState } from "react";
import type { Ctx } from "../App";
import { archetypesFor, categoriesFor, type Category, DIMS, type Dim, type Meta, type NoDataPlayer, type Player, type TransferEvent, type TransferStatus, latestPortal } from "../data";
import Avatar from "../components/Avatar";
import CategoryBar from "../components/CategoryBar";
import OppStrength from "../components/OppStrength";
import PercentileBar from "../components/PercentileBar";
import Segmented from "../components/Segmented";
import { TRANSFER_TAGS, TransferBadge, TransferEventView, transferLabel } from "../components/Transfers";
import { downloadCSV, genderLabel, heightText, minutesText } from "../lib/format";

const MINUTES = [150, 375, 750, 900];
const HEIGHTS: { label: string; cm: number }[] = [
  { label: "Any", cm: 0 }, { label: "5′6″", cm: 167.6 }, { label: "5′9″", cm: 175.3 }, { label: "6′0″", cm: 182.9 }, { label: "6′2″", cm: 188 },
];
const PAGE = 100;
const SCORES = "Scores";
const FILTERS_KEY = "finder-filters";
const STATUS_KEY = "finder-transfer-status-v2";       // v2: the default became "In portal"
const DEFAULT_STATUSES: TransferStatus[] = ["portal"];
const CONTACT_KEY = "finder-hide-no-contact";
const STATES_KEY = "finder-home-states";
const CA_KEY = "finder-california";
type CaMode = "any" | "in" | "out";                  // the California toggle: in state / out of state (incl. abroad)
const ABROAD = "abroad";                               // the home-state filter's "outside the US" choice
const STATE_NAMES: Record<string, string> = {
  AL: "Alabama", AK: "Alaska", AZ: "Arizona", AR: "Arkansas", CA: "California", CO: "Colorado", CT: "Connecticut",
  DE: "Delaware", DC: "District of Columbia", FL: "Florida", GA: "Georgia", HI: "Hawaii", ID: "Idaho", IL: "Illinois",
  IN: "Indiana", IA: "Iowa", KS: "Kansas", KY: "Kentucky", LA: "Louisiana", ME: "Maine", MD: "Maryland",
  MA: "Massachusetts", MI: "Michigan", MN: "Minnesota", MS: "Mississippi", MO: "Missouri", MT: "Montana",
  NE: "Nebraska", NV: "Nevada", NH: "New Hampshire", NJ: "New Jersey", NM: "New Mexico", NY: "New York",
  NC: "North Carolina", ND: "North Dakota", OH: "Ohio", OK: "Oklahoma", OR: "Oregon", PA: "Pennsylvania",
  RI: "Rhode Island", SC: "South Carolina", SD: "South Dakota", TN: "Tennessee", TX: "Texas", UT: "Utah",
  VT: "Vermont", VA: "Virginia", WA: "Washington", WV: "West Virginia", WI: "Wisconsin", WY: "Wyoming",
  PR: "Puerto Rico", GU: "Guam", VI: "U.S. Virgin Islands",
};
const placeName = (code: string) => code === ABROAD ? "Outside the US" : STATE_NAMES[code] ?? code;

// A portal player's hometown (from their school's roster page; the same on every entry of one NCAA ID).
function homeOf(events: TransferEvent[] | undefined): TransferEvent | undefined {
  return events?.find((e) => e.source === "portal" && e.hometown);
}
// The home-state filter's key for a player: a US state code, ABROAD, or null (no hometown found).
function homeKey(events: TransferEvent[] | undefined): string | null {
  const h = homeOf(events);
  if (!h) return null;
  if (h.home_state) return h.home_state;
  return h.home_country && h.home_country !== "United States" ? ABROAD : null;
}


// The transfer-status filter (none ticked = every player; "In portal" until changed), kept in localStorage.
function useStatusFilter(): [TransferStatus[], (v: TransferStatus[]) => void] {
  const [value, setValue] = useState<TransferStatus[]>(() => {
    try {
      const saved = localStorage.getItem(STATUS_KEY);
      return saved === null ? DEFAULT_STATUSES : JSON.parse(saved);
    } catch { return DEFAULT_STATUSES; }
  });
  return [value, (v) => { localStorage.setItem(STATUS_KEY, JSON.stringify(v)); setValue(v); }];
}

// Position groups a player with no data could belong to: from the Wyscout role, else the transfer listing's position.
const ROLE_GROUPS: Record<string, string[]> = {
  Goalkeeper: ["GK"], Defender: ["Center Backs", "Outside Backs"],
  Midfielder: ["Central Midfielders", "Attacking Midfielders"], Forward: ["Wingers", "Center Forwards"],
};
const POSITION_ROLES: Record<string, string> = { GK: "Goalkeeper", D: "Defender", M: "Midfielder", F: "Forward" };

function noDataGroups(p: NoDataPlayer, events: TransferEvent[] | undefined): string[] | null {
  if (p.role && ROLE_GROUPS[p.role]) return ROLE_GROUPS[p.role];
  const codes = (events ?? []).flatMap((e) => (e.position ?? "").split(/[\/,\s]+/)).filter((c) => POSITION_ROLES[c]);
  return codes.length ? codes.flatMap((c) => ROLE_GROUPS[POSITION_ROLES[c]]) : null;     // null: could be any group
}


// Last column in every view: how strong the player's opponents were (sortable, like the stat columns).
const OPP_COLUMN: Column = {
  key: "opp_strength", head: "Opp. strength", sub: "avg opponent",
  tip: "Average strength of the teams the player faced, weighted by minutes: the percentile of that season's D1 teams. Context, not a score.",
  sortValue: (p) => p.opp_pct, cell: (p) => <OppStrength p={p} />,
};

// A table column: a category score, or one stat of a category (its percentile).
interface Column { key: string; head: string; sub: string; tip: string; sortValue: (p: Player) => number | null; cell: (p: Player) => ReactNode }

function makeColumns(meta: Meta, cats: Category[], view: string): Column[] {
  if (view === SCORES) {
    return cats.map((c) => ({
      key: c.name, head: c.name, sub: `${c.scored.length} stats`, tip: c.scored.map((s) => `${Math.round(c.weights[s] * 100)}% ${meta.stats[s].label}`).join("\n"),
      sortValue: (p) => p.score[c.name] ?? null, cell: (p) => <CategoryBar meta={meta} p={p} c={c} />,
    }));
  }
  const cat = cats.find((c) => c.name === view) ?? cats[0];
  return cat.scored.map((s) => ({
    key: s, head: meta.stats[s].label, sub: `${cat.name} · ${Math.round(cat.weights[s] * 100)}% weight`, tip: meta.stats[s].tip,
    sortValue: (p) => p.pct[s] ?? null, cell: (p) => <PercentileBar pct={p.pct[s]} value={p.v[s]} spec={meta.stats[s]} />,
  }));
}

export default function Finder({ ctx }: { ctx: Ctx }) {
  const { meta, data, gender } = ctx;
  const [year, setYear] = useState(meta.focus_year);
  const [group, setGroup] = useState("Central Midfielders");
  const [arch, setArch] = useState<Record<Dim, number[]>>({ offense: [], defense: [], passing: [] });
  const [minMinutes, setMinMinutes] = useState(375);
  const [minHeight, setMinHeight] = useState(0);
  const [hideEst, setHideEst] = useState(false);
  const [conference, setConference] = useState("");
  const [team, setTeam] = useState("");
  const [query, setQuery] = useState("");
  const hasTransfers = !!meta.transfers;
  // hide players whose newest NCAA Transfer Portal entry says they are not OK to contact
  const [hideNoContact, setHideNoContactState] = useState(() => localStorage.getItem(CONTACT_KEY) === "1");
  const setHideNoContact = (v: boolean) => { localStorage.setItem(CONTACT_KEY, v ? "1" : "0"); setHideNoContactState(v); setShown(PAGE); };
  const contactOk = (id: number) => !hideNoContact || latestPortal(data.transfers.get(id))?.ok_to_contact !== false;
  // home states picked (none = no filter): only portal players whose school roster gives a hometown pass
  const [homeStates, setHomeStatesState] = useState<string[]>(() => {
    try { return JSON.parse(localStorage.getItem(STATES_KEY) ?? "[]"); } catch { return []; }
  });
  const setHomeStates = (v: string[]) => { localStorage.setItem(STATES_KEY, JSON.stringify(v)); setHomeStatesState(v); setShown(PAGE); };
  const [caMode, setCaModeState] = useState<CaMode>(() => (localStorage.getItem(CA_KEY) as CaMode) ?? "any");
  const setCaMode = (v: CaMode) => { localStorage.setItem(CA_KEY, v); setCaModeState(v); setShown(PAGE); };
  const homeOk = (id: number) => {
    if (homeStates.length === 0 && caMode === "any") return true;
    const k = homeKey(data.transfers.get(id));
    if (k === null) return false;                    // no hometown found: only shown with no home filter
    if (caMode === "in" && k !== "CA") return false;
    if (caMode === "out" && k === "CA") return false;
    return homeStates.length === 0 || homeStates.includes(k);
  };
  // states with portal players of this gender, with counts, for the picker
  const homeOptions = useMemo(() => {
    const n = new Map<string, number>();
    for (const events of data.transfers.values()) {
      const k = homeKey(events);
      if (k) n.set(k, (n.get(k) ?? 0) + 1);
    }
    return [...n.entries()].sort((a, b) => (a[0] === ABROAD ? 1 : b[0] === ABROAD ? -1 : placeName(a[0]).localeCompare(placeName(b[0]))));
  }, [data]);
  const [statusSetting, setStatuses] = useStatusFilter();
  const statuses = hasTransfers ? statusSetting : [];
  const toggleStatus = (st: TransferStatus) => { setStatuses(statuses.includes(st) ? statuses.filter((x) => x !== st) : [...statuses, st]); setShown(PAGE); };
  const [sort, setSort] = useState<{ stat: string; desc: boolean }>({ stat: "", desc: true });
  const [shown, setShown] = useState(PAGE);
  const [view, setView] = useState(SCORES);
  const [filtersOpen, setFiltersOpen] = useState(() => localStorage.getItem(FILTERS_KEY) !== "closed");
  const toggleFilters = () => setFiltersOpen((o) => { localStorage.setItem(FILTERS_KEY, o ? "closed" : "open"); return !o; });

  const cats = categoriesFor(meta, group);
  const viewName = view === SCORES || cats.some((c) => c.name === view) ? view : SCORES;
  const columns = useMemo(() => [...makeColumns(meta, cats, viewName), OPP_COLUMN], [meta, group, viewName]);  // eslint-disable-line react-hooks/exhaustive-deps
  const sortCol = columns.find((c) => c.key === sort.stat) ?? columns[0];
  const sortStat = sortCol.key;
  const conferences = useMemo(
    () => [...new Set(data.rows.filter((p) => p.year === year).map((p) => p.conference).filter(Boolean) as string[])].sort(),
    [data, year]);
  // the team search's suggestions: this season's teams, only the chosen conference's when one is picked
  const teams = useMemo(
    () => [...new Set(data.rows.filter((p) => p.year === year && (!conference || p.conference === conference))
      .map((p) => p.team).filter(Boolean) as string[])].sort(),
    [data, year, conference]);
  const teamQuery = team.trim().toLowerCase();
  const matchesTeam = (name: string | null) => !teamQuery || (name ?? "").toLowerCase().includes(teamQuery);
  const pickConference = (c: string) => {
    setConference(c);
    // keep the team search only if it still matches a team in the new conference
    const q = team.trim().toLowerCase();
    if (q && c && !data.rows.some((p) => p.year === year && p.conference === c && (p.team ?? "").toLowerCase().includes(q))) setTeam("");
    setShown(PAGE);
  };

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    const out = data.rows.filter((p) =>
      p.year === year && p.group === group && p.minutes >= minMinutes &&
      (!minHeight || p.height === null || p.height >= minHeight) &&
      !(hideEst && p.was_reconstructed) &&
      (!conference || p.conference === conference) &&
      matchesTeam(p.team) &&
      (statuses.length === 0 || (p.transfer_status !== null && statuses.includes(p.transfer_status))) &&
      contactOk(p.player_id) && homeOk(p.player_id) &&
      (!q || p.name.toLowerCase().includes(q) || (p.team ?? "").toLowerCase().includes(q)) &&
      DIMS.every((d) => arch[d].length === 0 || (p.archetype[d].id !== null && arch[d].includes(p.archetype[d].id!))));
    const sign = sort.desc ? -1 : 1;
    return out.sort((a, b) => sign * ((sortCol.sortValue(a) ?? -1) - (sortCol.sortValue(b) ?? -1)));
  }, [data, year, group, minMinutes, minHeight, hideEst, conference, teamQuery, statuses, hideNoContact, homeStates, caMode, query, arch, sortCol, sort.desc]);  // eslint-disable-line react-hooks/exhaustive-deps

  // players per transfer tag in this season and group (before the other filters), for the chip counts
  const tagCounts = useMemo(() => {
    const n: Record<string, number> = {};
    for (const p of data.rows) if (p.year === year && p.group === group && p.transfer_status) n[p.transfer_status] = (n[p.transfer_status] ?? 0) + 1;
    return n;
  }, [data, year, group]);

  // transfer players in Wyscout without stats in this export: listed under the table when a transfer tag is picked
  const noData = useMemo(() => {
    if (statuses.length === 0 || year !== meta.focus_year || conference) return [];
    const q = query.trim().toLowerCase();
    return data.noData.filter((p) => statuses.includes(p.transfer_status) && contactOk(p.player_id) && homeOk(p.player_id) &&
      (noDataGroups(p, data.transfers.get(p.player_id))?.includes(group) ?? true) &&
      matchesTeam(p.team) &&
      (!q || p.name.toLowerCase().includes(q) || (p.team ?? "").toLowerCase().includes(q)))
      .sort((a, b) => a.name.localeCompare(b.name));
  }, [data, statuses, hideNoContact, homeStates, caMode, year, meta.focus_year, conference, teamQuery, group, query]);  // eslint-disable-line react-hooks/exhaustive-deps

  const setGroupAndReset = (g: string) => { setGroup(g); setArch({ offense: [], defense: [], passing: [] }); setShown(PAGE); };
  const toggleArch = (d: Dim, id: number) =>
    setArch((a) => ({ ...a, [d]: a[d].includes(id) ? a[d].filter((x) => x !== id) : [...a[d], id] }));
  const sortBy = (stat: string) => setSort((s) => ({ stat, desc: s.stat === stat ? !s.desc : true }));

  const exportCSV = () => {
    const header = ["name", "team", "conference", "transfer", "portal_year", "ok_to_contact", "hometown", "home_state", "group", "year", "minutes", "estimated", "height_cm",
      "opp_strength_pct", "avg_opponent_elo",
      "offense_archetype", "defense_archetype", "passing_archetype",
      ...cats.map((c) => `${c.name} score`),
      ...cats.flatMap((c) => c.stats.flatMap((s) => [meta.stats[s].label, `${meta.stats[s].label} pct`]))];
    downloadCSV(`players_${gender}_${group.replace(/\s/g, "_")}_${year}.csv`, header, rows.map((p) => {
      const events = data.transfers.get(p.player_id);
      const portal = p.transfer_status ? latestPortal(events) : undefined;
      return [
        p.name, p.team, p.conference, transferLabel(p.transfer_status, events) ?? "",
        portal?.portal_year ?? "", portal?.ok_to_contact == null ? "" : portal.ok_to_contact ? "yes" : "no",
        homeOf(events)?.hometown ?? "", homeOf(events)?.home_state ?? "",
        p.group, p.year, Math.round(p.minutes), p.was_reconstructed ? "yes" : "no", p.height,
        p.opp_pct, p.opp_elo,
        p.archetype.offense.name, p.archetype.defense.name, p.archetype.passing.name,
        ...cats.map((c) => p.score[c.name]),
        ...cats.flatMap((c) => c.stats.flatMap((s) => [p.v[s], p.pct[s]])),
      ];
    }));
  };

  return (
    <div className="split">
      {filtersOpen && <aside className="panel filters">
        <div className="filters-head">
          <span className="strong">Filters</span>
          <button type="button" className="btn small" onClick={toggleFilters} title="Hide the filters to widen the table">« Hide</button>
        </div>
        {hasTransfers ? (
          <div className="field transfer-filter">Transfer status
            <div className="chips">
              {TRANSFER_TAGS.map((t) => (
                <button key={t.status} type="button" className={`chip tag-chip ${t.status}`} title={t.tip} aria-pressed={statuses.includes(t.status)} onClick={() => toggleStatus(t.status)}>
                  {t.label} <span className="chip-count">{tagCounts[t.status] ?? 0}</span>
                </button>
              ))}
            </div>
            <label className="check small" title="Hide players whose newest NCAA Transfer Portal entry is marked not OK to contact">
              <input type="checkbox" checked={hideNoContact} onChange={(e) => setHideNoContact(e.target.checked)} /> Hide "not OK to contact"
            </label>
            <div className="home-filter">Home state
              <Segmented label="California" value={caMode} onChange={setCaMode}
                options={[{ value: "any", label: "Any" }, { value: "in", label: "In California" }, { value: "out", label: "Out of state" }]} />
              <select value="" aria-label="Add a home state" onChange={(e) => { if (e.target.value) setHomeStates([...homeStates, e.target.value]); }}>
                <option value="">{homeStates.length ? "Add another…" : "Any (pick a state)"}</option>
                {homeOptions.filter(([k]) => !homeStates.includes(k)).map(([k, n]) => <option key={k} value={k}>{placeName(k)} ({n})</option>)}
              </select>
              {homeStates.length > 0 && <div className="chips">
                {homeStates.map((k) => (
                  <button key={k} type="button" className="chip" aria-pressed title="Remove" onClick={() => setHomeStates(homeStates.filter((x) => x !== k))}>{placeName(k)} ×</button>
                ))}
              </div>}
              <span className="muted small">Hometowns come from the schools' roster pages, for portal players only.</span>
            </div>
            <p className="muted small hint">None picked: every player. NCAA Transfer Portal export{meta.transfers?.portal_snapshot ? ` of ${meta.transfers.portal_snapshot}` : ""}: in portal = not placed yet, committed = signed, confirmed = enrolled at a new school.</p>
          </div>
        ) : <p className="muted small">No transfer data in this export (run python -m transfers.run, then the export).</p>}
        <label className="field">Season
          <select value={year} onChange={(e) => { setYear(Number(e.target.value)); setShown(PAGE); }}>
            {[...meta.years].reverse().map((y) => <option key={y} value={y}>Fall {y}</option>)}
          </select>
        </label>
        <div className="field">Position group
          <div className="chips">
            {meta.groups.map((g) => (
              <button key={g} type="button" className="chip" aria-pressed={g === group} onClick={() => setGroupAndReset(g)}>{g}</button>
            ))}
          </div>
        </div>
        {group === "GK" ? <p className="muted small">Goalkeepers have no archetypes.</p> : DIMS.map((d) => (
          <div className="field" key={d}>{d[0].toUpperCase() + d.slice(1)} archetype
            <div className="chips">
              {archetypesFor(meta, gender, group, d).map((a) => (
                <button key={a.id} type="button" className="chip" title={a.description} aria-pressed={arch[d].includes(a.id)} onClick={() => toggleArch(d, a.id)}>{a.name}</button>
              ))}
            </div>
          </div>
        ))}
        <div className="field">Minimum minutes
          <Segmented label="Minimum minutes" value={minMinutes} onChange={(v) => { setMinMinutes(v); setShown(PAGE); }}
            options={MINUTES.map((m) => ({ value: m, label: `${m}+` }))} />
        </div>
        <div className="field">Minimum height
          <Segmented label="Minimum height" value={minHeight} onChange={setMinHeight} options={HEIGHTS.map((h) => ({ value: h.cm, label: h.label }))} />
          <span className="muted small">Players with no height on file (about 40%) stay in the list.</span>
        </div>
        <label className="check"><input type="checkbox" checked={hideEst} onChange={(e) => setHideEst(e.target.checked)} /> Hide estimated seasons (under 750 min)</label>
        <label className="field">Conference
          <select value={conference} onChange={(e) => pickConference(e.target.value)}>
            <option value="">All conferences</option>
            {conferences.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
        </label>
        <label className="field">Team
          <input type="search" list="finder-teams" value={team} onChange={(e) => { setTeam(e.target.value); setShown(PAGE); }}
            placeholder={conference ? `Search ${teams.length} ${conference} teams` : `Search ${teams.length} teams`} />
          <datalist id="finder-teams">
            {teams.map((tm) => <option key={tm} value={tm} />)}
          </datalist>
        </label>
        <label className="field">Name or team
          <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search" />
        </label>
      </aside>}

      <section className="content">
        <div className="head-row">
          <div>
            <h1>Player finder</h1>
            <p className="muted">{group} · {genderLabel(gender)} · Fall {year} · {rows.length.toLocaleString()} player-seasons{statuses.length ? ` (${statuses.map((st) => TRANSFER_TAGS.find((t) => t.status === st)!.label.toLowerCase()).join(", ")})` : ""} · {ctx.version === "raw" ? <b className="raw-flag">raw stats</b> : "adjusted stats"}</p>
          </div>
          <div className="row-actions">
            {!filtersOpen && <button type="button" className="btn" onClick={toggleFilters}>Show filters »</button>}
            <button type="button" className="btn" onClick={exportCSV}>Export CSV</button>
          </div>
        </div>
        <div className="view-row">
          <Segmented label="Columns" value={viewName} onChange={(v) => { setView(v); setShown(PAGE); }}
            options={[{ value: SCORES, label: "Category scores" }, ...cats.map((c) => ({ value: c.name, label: c.name }))]} />
        </div>
        <div className="info">{viewName === SCORES
          ? <>Category scores for <b>{group}</b>: each is the weighted mean percentile of the category's stats for this position. Hover a header or a cell to see the stats.</>
          : <><b>{viewName}</b> stats for {group}, as percentiles (hover for the per-90 value). Style stats (pass risk, phase shares) are on the profile.</>}
          {" "}Click a column to sort.</div>
        <div className="table-box">
          <table className="table">
            <thead>
              <tr>
                <th>Player</th>
                {group !== "GK" && <th>Offense · Defense · Passing</th>}
                <th>Ht</th>
                <th>Min</th>
                {columns.map((c) => (
                  <th key={c.key} className="sortable" aria-sort={c.key === sortStat ? (sort.desc ? "descending" : "ascending") : "none"}>
                    <button type="button" onClick={() => sortBy(c.key)} title={c.tip}>
                      <span className="col-group">{c.sub}</span>
                      <span>{c.head}{c.key === sortStat ? (sort.desc ? " ↓" : " ↑") : ""}</span>
                    </button>
                  </th>
                ))}
                <th />
              </tr>
            </thead>
            <tbody>
              {rows.slice(0, shown).map((p) => <Row key={p.key} p={p} ctx={ctx} columns={columns} />)}
            </tbody>
          </table>
          {rows.length === 0 && noData.length === 0 && <p className="empty">{statuses.length
            ? <>No players with this transfer status match the filters. <button type="button" className="link" onClick={() => setStatuses([])}>Clear the transfer filter</button>.</>
            : "No player-seasons match these filters."}</p>}
        </div>
        {rows.length > shown && <button type="button" className="btn more" onClick={() => setShown((s) => s + PAGE)}>Show {Math.min(PAGE, rows.length - shown)} more</button>}
        {noData.length > 0 && <NoDataList players={noData} ctx={ctx} />}
      </section>
    </div>
  );
}

function Row({ p, ctx, columns }: { p: Player; ctx: Ctx; columns: Column[] }) {
  const { meta } = ctx;
  const listed = ctx.shortlist.includes(p.key);
  return (
    <tr>
      <td>
        <div className="who">
          <Avatar name={p.name} photo={p.photo} />
          <div>
            <button type="button" className="link strong" onClick={() => ctx.openProfile(p)}>{p.name}</button>
            {p.was_reconstructed && <span className="badge est" title="150–750 minutes: low-minute ridge estimate">est.</span>}
            <TransferBadge status={p.transfer_status} events={ctx.data.transfers.get(p.player_id)} />
            <div className="muted small">{p.team ?? "—"} · {p.conference ?? "—"}{homeOf(ctx.data.transfers.get(p.player_id)) ? ` · from ${homeOf(ctx.data.transfers.get(p.player_id))!.hometown}` : ""}</div>
          </div>
        </div>
      </td>
      {p.group !== "GK" && (
        <td className="arch-cell small">
          <div>{p.archetype.offense.name ?? "—"}</div><div>{p.archetype.defense.name ?? "—"}</div><div>{p.archetype.passing.name ?? "—"}</div>
        </td>
      )}
      <td className={p.height ? "num" : "num muted"}>{heightText(p.height)}</td>
      <td className="num">{minutesText(p.minutes)}</td>
      {columns.map((c) => <td key={c.key}>{c.cell(p)}</td>)}
      <td>
        <div className="row-actions">
          <button type="button" className="btn small" onClick={() => ctx.openSimilar(p)}>Similar</button>
          <button type="button" className="btn small" aria-pressed={listed} onClick={() => ctx.toggleShortlist(p)} title={listed ? "Remove from watchlist" : "Add to watchlist"}>{listed ? "★" : "☆"}</button>
        </div>
      </td>
    </tr>
  );
}



// Transfer players without stats in this export, under the table: on a Wyscout roster with too few minutes, or (men's)
// in the NCAA Transfer Portal but not in Wyscout at all. A row opens to the player's transfer news.
function NoDataList({ players, ctx }: { players: NoDataPlayer[]; ctx: Ctx }) {
  const [open, setOpen] = useState<number | null>(null);
  const missing = players.filter((p) => p.in_wyscout === false).length;
  return (
    <section className="no-data">
      <h2>Transfer players with no data available <span className="muted">({players.length})</span></h2>
      <p className="muted small">No stats in the table above: {players.length - missing} on a Wyscout roster without enough minutes
        {missing > 0 && `, ${missing} in the NCAA Transfer Portal but not in Wyscout (position unknown, so listed under every position)`}. Click a row for the transfer details.</p>
      <div className="table-box">
        <table className="table">
          <tbody>
            {players.map((p) => {
              const events = ctx.data.transfers.get(p.player_id);
              const e = events?.[0];
              const isOpen = open === p.player_id;
              return (
                <Fragment key={p.player_id}>
                  <tr className="clickable" onClick={() => setOpen(isOpen ? null : p.player_id)} aria-expanded={isOpen}>
                    <td>
                      <div className="who">
                        <Avatar name={p.name} photo={p.photo} />
                        <div>
                          <span className="strong">{p.name}</span>
                          <span className="badge no-data-badge">{p.in_wyscout === false ? "Not in Wyscout" : "No data available"}</span>
                          <TransferBadge status={p.transfer_status} events={events} />
                          {e?.ok_to_contact === false && <span className="badge no-contact">Not OK to contact</span>}
                          <div className="muted small">{p.team ?? "—"}{p.last_year ? ` · roster ${p.last_year}` : ""}{p.role ? ` · ${p.role}` : ""}{e?.eligibility ? ` · eligibility ${e.eligibility}` : ""}{homeOf(events) ? ` · from ${homeOf(events)!.hometown}` : ""}</div>
                        </div>
                      </div>
                    </td>
                    <td className="small">{e ? <>{e.from_school ?? "—"} → {e.to_school ?? (e.status === "portal" ? "open" : "—")}</> : "—"}</td>
                    <td className="small">{e?.source === "portal" ? (e.title ?? "NCAA Transfer Portal") : e?.url && <a href={e.url} target="_blank" rel="noreferrer" onClick={(ev) => ev.stopPropagation()}>{e.source === "tds" ? "TopDrawerSoccer" : "FieldLevel"} ↗</a>}</td>
                    <td className="small muted">{isOpen ? "▾" : "▸"}</td>
                  </tr>
                  {isOpen && events && (
                    <tr className="no-data-detail"><td colSpan={4}>
                      {events.map((ev, i) => <TransferEventView key={`${ev.source}-${i}`} e={ev} full={i === 0} />)}
                    </td></tr>
                  )}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
