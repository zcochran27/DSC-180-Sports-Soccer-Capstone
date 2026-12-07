// Player finder (design A1): filters on the left; columns = the category scores, or one category's stats.
import { type ReactNode, useMemo, useState } from "react";
import type { Ctx } from "../App";
import { archetypesFor, categoriesFor, type Category, DIMS, type Dim, type Meta, type Player } from "../data";
import Avatar from "../components/Avatar";
import CategoryBar from "../components/CategoryBar";
import PercentileBar from "../components/PercentileBar";
import Segmented from "../components/Segmented";
import { downloadCSV, genderLabel, heightText, minutesText } from "../lib/format";

const MINUTES = [150, 375, 750, 900];
const HEIGHTS: { label: string; cm: number }[] = [
  { label: "Any", cm: 0 }, { label: "5′6″", cm: 167.6 }, { label: "5′9″", cm: 175.3 }, { label: "6′0″", cm: 182.9 }, { label: "6′2″", cm: 188 },
];
const PAGE = 100;
const SCORES = "Scores";
const FILTERS_KEY = "finder-filters";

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
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState<{ stat: string; desc: boolean }>({ stat: "", desc: true });
  const [shown, setShown] = useState(PAGE);
  const [view, setView] = useState(SCORES);
  const [filtersOpen, setFiltersOpen] = useState(() => localStorage.getItem(FILTERS_KEY) !== "closed");
  const toggleFilters = () => setFiltersOpen((o) => { localStorage.setItem(FILTERS_KEY, o ? "closed" : "open"); return !o; });

  const cats = categoriesFor(meta, group);
  const viewName = view === SCORES || cats.some((c) => c.name === view) ? view : SCORES;
  const columns = useMemo(() => makeColumns(meta, cats, viewName), [meta, group, viewName]);  // eslint-disable-line react-hooks/exhaustive-deps
  const sortCol = columns.find((c) => c.key === sort.stat) ?? columns[0];
  const sortStat = sortCol.key;
  const conferences = useMemo(
    () => [...new Set(data.rows.filter((p) => p.year === year).map((p) => p.conference).filter(Boolean) as string[])].sort(),
    [data, year]);

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    const out = data.rows.filter((p) =>
      p.year === year && p.group === group && p.minutes >= minMinutes &&
      (!minHeight || p.height === null || p.height >= minHeight) &&
      !(hideEst && p.was_reconstructed) &&
      (!conference || p.conference === conference) &&
      (!q || p.name.toLowerCase().includes(q) || (p.team ?? "").toLowerCase().includes(q)) &&
      DIMS.every((d) => arch[d].length === 0 || (p.archetype[d].id !== null && arch[d].includes(p.archetype[d].id!))));
    const sign = sort.desc ? -1 : 1;
    return out.sort((a, b) => sign * ((sortCol.sortValue(a) ?? -1) - (sortCol.sortValue(b) ?? -1)));
  }, [data, year, group, minMinutes, minHeight, hideEst, conference, query, arch, sortCol, sort.desc]);

  const setGroupAndReset = (g: string) => { setGroup(g); setArch({ offense: [], defense: [], passing: [] }); setShown(PAGE); };
  const toggleArch = (d: Dim, id: number) =>
    setArch((a) => ({ ...a, [d]: a[d].includes(id) ? a[d].filter((x) => x !== id) : [...a[d], id] }));
  const sortBy = (stat: string) => setSort((s) => ({ stat, desc: s.stat === stat ? !s.desc : true }));

  const exportCSV = () => {
    const header = ["name", "team", "conference", "group", "year", "minutes", "estimated", "height_cm",
      "offense_archetype", "defense_archetype", "passing_archetype",
      ...cats.map((c) => `${c.name} score`),
      ...cats.flatMap((c) => c.stats.flatMap((s) => [meta.stats[s].label, `${meta.stats[s].label} pct`]))];
    downloadCSV(`players_${gender}_${group.replace(/\s/g, "_")}_${year}.csv`, header, rows.map((p) => [
      p.name, p.team, p.conference, p.group, p.year, Math.round(p.minutes), p.was_reconstructed ? "yes" : "no", p.height,
      p.archetype.offense.name, p.archetype.defense.name, p.archetype.passing.name,
      ...cats.map((c) => p.score[c.name]),
      ...cats.flatMap((c) => c.stats.flatMap((s) => [p.v[s], p.pct[s]])),
    ]));
  };

  return (
    <div className="split">
      {filtersOpen && <aside className="panel filters">
        <div className="filters-head">
          <span className="strong">Filters</span>
          <button type="button" className="btn small" onClick={toggleFilters} title="Hide the filters to widen the table">« Hide</button>
        </div>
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
          <select value={conference} onChange={(e) => setConference(e.target.value)}>
            <option value="">All conferences</option>
            {conferences.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
        </label>
        <label className="field">Name or team
          <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search" />
        </label>
      </aside>}

      <section className="content">
        <div className="head-row">
          <div>
            <h1>Player finder</h1>
            <p className="muted">{group} · {genderLabel(gender)} · Fall {year} · {rows.length.toLocaleString()} player-seasons · {ctx.version === "raw" ? <b className="raw-flag">raw stats</b> : "adjusted stats"}</p>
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
          {rows.length === 0 && <p className="empty">No player-seasons match these filters.</p>}
        </div>
        {rows.length > shown && <button type="button" className="btn more" onClick={() => setShown((s) => s + PAGE)}>Show {Math.min(PAGE, rows.length - shown)} more</button>}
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
            <div className="muted small">{p.team ?? "—"} · {p.conference ?? "—"}</div>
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

