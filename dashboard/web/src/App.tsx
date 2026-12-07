import { useEffect, useMemo, useState } from "react";
import { type Dim, type Gender, type Meta, type Player, type PlayerData, useJSON, usePlayers, type Version, withVersion } from "./data";
import Segmented from "./components/Segmented";
import Finder from "./tabs/Finder";
import Similar from "./tabs/Similar";
import Profile from "./tabs/Profile";
import Definitions from "./tabs/Definitions";
import EventTypes from "./tabs/EventTypes";
import Watchlist from "./tabs/Watchlist";
import { useWatchlist, type WatchEntry } from "./lib/watchlist";

export type Tab = "finder" | "similar" | "profile" | "watchlist" | "events" | "definitions";
const TABS: { id: Tab; label: string }[] = [
  { id: "watchlist", label: "★ Watchlist" },
  { id: "finder", label: "Player finder" },
  { id: "similar", label: "Similar players" },
  { id: "profile", label: "Profile" },
  { id: "events", label: "Event types" },
  { id: "definitions", label: "Definitions" },
];

// Everything a tab needs: the data, the shared selection and ways to jump between tabs.
export interface Ctx {
  meta: Meta;
  data: PlayerData;
  gender: Gender;
  version: Version;                        // adjusted or raw values, percentiles and scores
  selected: Player | null;                 // the player of the profile and event-types tabs
  reference: Player | null;                // the reference of the similar-players tab
  shortlist: string[];
  watchInfo: Map<string, WatchEntry>;     // who starred each player and when (shared list only)
  sharedWatchlist: boolean;                // true: the team's list on the server; false: this browser's
  openProfile: (p: Player) => void;
  openSimilar: (p: Player) => void;
  openEvents: (p: Player) => void;
  openArchetype: (group: string, dim: Dim, id: number) => void;
  toggleShortlist: (p: Player) => void;
  archetypeTarget: { group: string; dim: Dim; id: number } | null;
}

export default function App() {
  const { data: meta, error } = useJSON<Meta>("meta.json");
  const [gender, setGender] = useState<Gender>("female");
  const loaded = usePlayers(gender, meta);
  const [version, setVersion] = useState<Version>("final");
  const data = useMemo(() => (loaded ? withVersion(loaded, version) : undefined), [loaded, version]);
  const [tab, setTab] = useState<Tab>("finder");
  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const [referenceKey, setReferenceKey] = useState<string | null>(null);
  const [archetypeTarget, setArchetypeTarget] = useState<Ctx["archetypeTarget"]>(null);
  const watch = useWatchlist();
  const shortlist = watch.keys;
  useEffect(() => { setSelectedKey(null); setReferenceKey(null); setArchetypeTarget(null); }, [gender]);

  if (error) return <main className="page"><div className="notice">Could not load the data: {error}</div></main>;
  if (!meta || !data) return <main className="page"><p className="muted">Loading players…</p></main>;

  const ctx: Ctx = {
    meta, data, gender, version,
    selected: selectedKey ? data.byKey.get(selectedKey) ?? null : null,
    reference: referenceKey ? data.byKey.get(referenceKey) ?? null : null,
    shortlist, archetypeTarget, watchInfo: watch.info, sharedWatchlist: watch.shared,
    openProfile: (p) => { setSelectedKey(p.key); setTab("profile"); scrollTo(0, 0); },
    openSimilar: (p) => { setReferenceKey(p.key); setTab("similar"); scrollTo(0, 0); },
    openEvents: (p) => { setSelectedKey(p.key); setTab("events"); scrollTo(0, 0); },
    openArchetype: (group, dim, id) => { setArchetypeTarget({ group, dim, id }); setTab("definitions"); scrollTo(0, 0); },
    toggleShortlist: (p) => watch.toggle(p.key),
  };

  return (
    <>
      <nav className="topbar">
        <div className="brand">Recruiting dashboard</div>
        <div className="tabs" role="tablist">
          {TABS.map((t) => (
            <button key={t.id} role="tab" className={t.id === "watchlist" ? "tab-watch" : undefined} aria-selected={tab === t.id} onClick={() => setTab(t.id)}>{t.label}</button>
          ))}
        </div>
        <div className="topbar-right">
          <Segmented label="Stat version" value={version} onChange={setVersion}
            options={[{ value: "final", label: "Adjusted" }, { value: "raw", label: "Raw" }]} />
          <Segmented label="Gender" value={gender} onChange={setGender}
            options={[{ value: "female", label: "Women" }, { value: "male", label: "Men" }]} />
          <button type="button" className="shortlist-count" title={watch.shared ? "Open the team watchlist (shared with everyone signed in)" : "Open the watchlist (kept in this browser)"} onClick={() => setTab("watchlist")}>★ {shortlist.length}</button>
        </div>
      </nav>
      <main className="page">
        {watch.error && <div className="notice watch-error">{watch.error} <button type="button" className="link" onClick={watch.dismissError}>Dismiss</button></div>}
        {tab === "finder" && <Finder ctx={ctx} />}
        {tab === "similar" && <Similar ctx={ctx} />}
        {tab === "profile" && <Profile ctx={ctx} />}
        {tab === "watchlist" && <Watchlist ctx={ctx} />}
        {tab === "events" && <EventTypes ctx={ctx} />}
        {tab === "definitions" && <Definitions ctx={ctx} />}
      </main>
      <footer className="footer muted">
        Data built {meta.built.replace("T", " ")} · {version === "final"
          ? "per-90 values are context-adjusted, 150–750 minute seasons are ridge estimates (“est.”)"
          : "RAW per-90 values as recorded, with no context adjustment or low-minute estimate"} · percentiles vs {meta.pool.min_minutes}+ minute seasons {meta.pool.years.join("–")} of the same
        gender and position group.
      </footer>
    </>
  );
}
