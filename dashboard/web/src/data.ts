// Types and loading of the JSON written by `python -m dashboard.export` (public/data/).
import { useEffect, useState } from "react";

export type Dim = "offense" | "defense" | "passing";
export const DIMS: Dim[] = ["offense", "defense", "passing"];
export type Gender = "female" | "male";
export type Version = "final" | "raw";      // adjusted (gold final_) or raw (as recorded)

export interface StatSpec { label: string; unit: "p90" | "pct" | "rate"; direction: "higher" | "lower" | "style"; tip: string }
export interface ArchetypeDef { gender: string; group: string; dimension: Dim; id: number; name: string; description: string; share: number }

export interface Meta {
  built: string;
  focus_year: number;
  years: number[];
  pool: { years: number[]; min_minutes: number };
  stats: Record<string, StatSpec>;
  versions: Record<Version, string>;
  categories: string[];
  category_text: Record<string, { intro: string; points: string[]; read: string }>;
  weighting: { stability_steps: [number, number][]; twin_r: number; twin_split: number };
  category_stats: Record<string, Record<string, string[]>>;   // position group -> category -> stats
  // position group -> category -> the stats in the index with their weight (sums to 1), tier and stability
  index_weights: Record<string, Record<string, Record<string, { weight: number; tier: number; stability: number | null; twins: string[] }>>>;
  trend_stat: string;
  trend_stat_gk: string;
  groups: string[];
  group_slugs: Record<string, string>;
  archetypes: ArchetypeDef[];
  pool_medians: Record<string, Record<string, number | null>>;
  transfers?: { updated: string | null; portal_snapshot?: string | null; portal_days: number } | null;   // null: transfer data not exported
}

// From the NCAA Transfer Portal exports (men's and women's). portal: entered the portal and not placed (Incomplete);
// committed: Signed; confirmed: Matriculated at a new school; withdrawn: withdrew from the portal. (The "tds" and
// "fieldlevel" sources are the public sites used before the portal; they are no longer exported.)
export type TransferStatus = "portal" | "committed" | "confirmed";
export interface TransferEvent {
  source: "portal" | "tds" | "fieldlevel"; status: TransferStatus | "withdrawn"; event_date: string | null; title: string | null; url: string | null;
  position: string | null; from_school: string | null; to_school: string | null; from_logo: string | null; to_logo: string | null;
  level: string | null; eligibility: string | null; statement: string | null; committed: boolean | null; match_method: string;
  // NCAA Transfer Portal entries only (source "portal")
  portal_year?: string | null; portal_status?: string | null; ncaa_id?: number | null; conference?: string | null;
  last_updated?: string | null; notification_date?: string | null; ok_to_contact?: boolean | null;
  contact_restrictions?: boolean | null; grad_transfer?: boolean | null; expected_graduation?: string | null;
  postgraduate?: boolean | null; eligibility_model?: string | null; eligibility_start?: string | null;
  eligibility_end?: string | null; receiving_aid?: boolean | null; aid_cancelled_code?: string | null;
  recruited?: boolean | null; previously_attended_4yr?: boolean | null; transferred_in_4yr?: boolean | null;
  prior_exception?: boolean | null; exception_type?: string | null; exception_date?: string | null;
  app_postseason_ban?: boolean | null; multiple_transfers?: boolean | null; to_org_id?: number | null;
  matriculated_date?: string | null; matriculated_year?: string | null; mat_enrolled_full_time?: boolean | null;
  mat_receiving_aid?: boolean | null;
  // from the outgoing school's roster page (transfers/hometowns.py), per NCAA ID; home_state is a US state code
  hometown?: string | null; home_state?: string | null; home_country?: string | null; high_school?: string | null;
}

// The player's newest NCAA Transfer Portal entry (events come newest first), or undefined.
export function latestPortal(events: TransferEvent[] | undefined): TransferEvent | undefined {
  return events?.find((e) => e.source === "portal");
}

export interface Player {
  key: string;                 // "<player_id>_<year>"
  player_id: number;
  year: number;
  gender: Gender;
  group: string;
  name: string;
  team: string | null;
  team_logo: string | null;
  conference: string | null;
  photo: string | null;
  height: number | null;
  weight: number | null;
  foot: string | null;
  birth_date: string | null;
  minutes: number;
  matches: number;
  matches_in_start: number | null;
  was_reconstructed: boolean;
  transfer_status: TransferStatus | null;
  opp_elo: number | null;      // minutes-weighted average pre-match Elo of the teams faced
  opp_pct: number | null;      // that average as a percentile (0-100) of the season's D1 teams
  opp_games: number | null;
  archetype: Record<Dim, { name: string | null; id: number | null; confidence: number | null }>;
  archetype_low_minutes: boolean | null;
  archetype_source: string | null;
  v: Record<string, number | null>;      // per-90 / rate values
  pct: Record<string, number | null>;    // percentiles (high = good)
  score: Record<string, number | null>;  // category -> mean percentile of its stats
  // both versions; v / pct / score above are the one being shown (see withVersion)
  versions: Record<Version, { v: Record<string, number | null>; pct: Record<string, number | null>; score: Record<string, number | null> }>;
}

export interface TrendPoint { year: number; group: string; team: string | null; minutes: number; est: boolean; pct: number | null; pctBy: Record<Version, number | null>; oppPct: number | null }

// A transfer player with no rows in the exported seasons, shown as "no data available": in Wyscout with too few
// minutes, or (in_wyscout false) an NCAA Transfer Portal player not in Wyscout, with player_id = -NCAA ID and team =
// the outgoing school.
export interface NoDataPlayer {
  player_id: number; name: string; photo: string | null; team: string | null; team_logo: string | null;
  role: string | null; last_year: number | null; transfer_status: TransferStatus; in_wyscout?: boolean;
}

export interface PlayerData {
  rows: Player[]; byKey: Map<string, Player>; trend: Map<number, TrendPoint[]>;
  transfers: Map<number, TransferEvent[]>; noData: NoDataPlayer[];
}

type PlayersFile = Columnar & { trend: Columnar; transfers?: Record<string, TransferEvent[]>; no_data?: Columnar };

interface Columnar { cols: string[]; rows: unknown[][] }

export interface SimilarityFile { keys: string[]; d99: Record<Dim, number>; offense: number[][]; defense: number[][]; passing: number[][] }

export interface Cluster { col: string; type: string; word: string; place: [number, number, number | null, number | null] | null; tags: string[] }
export interface Averages { volume: Record<string, number>; share: Record<string, number> }
export interface EventsFile {
  gender: string; group: string; types: string[]; titles: Record<string, string>; clusters: Cluster[];
  volume_cols: string[]; group_avg: Averages; arch_avg: Partial<Record<Dim, Record<string, Averages>>>;
  keys: string[]; minutes: number[]; n: number[][]; volume: number[][]; share: number[][];
}

// The archetype viewer's panel (player_archetypes/viewer.py::_panel)
export interface PanelCluster { col: string; word: string; share: number; avg: number; diff: number; place: [number, number, number | null, number | null] | null }
export interface PanelBlock { title: string; pass: boolean; clusters: PanelCluster[] }
export interface PanelArchetype {
  id: number; share: number; n: number; name: string; draft: string; description: string;
  volume: { label: string; value: number; avg: number }[];
  blocks: PanelBlock[]; style?: number[];
  examples: { name: string; year: number; minutes: number; confidence: number }[];
}
export interface Panel { gender: string; group: string; dimension: Dim; rows: number; style: { names: string[]; avg: number[] } | null; archetypes: PanelArchetype[] }
export type ArchetypesFile = Partial<Record<Dim, Panel>>;

const cache = new Map<string, Promise<unknown>>();

export function loadJSON<T>(name: string): Promise<T> {
  if (!cache.has(name)) {
    cache.set(name, fetch(`${import.meta.env.BASE_URL}data/${name}`).then((r) => {
      if (!r.ok) throw new Error(`${name}: ${r.status} (run python -m dashboard.export)`);
      return r.json();
    }));
  }
  return cache.get(name) as Promise<T>;
}

export function useJSON<T>(name: string | null): { data: T | undefined; error: string | undefined } {
  const [state, setState] = useState<{ name: string | null; data?: T; error?: string }>({ name: null });
  useEffect(() => {
    if (!name) return;
    let live = true;
    loadJSON<T>(name).then((data) => live && setState({ name, data }), (e: Error) => live && setState({ name, error: e.message }));
    return () => { live = false; };
  }, [name]);
  return state.name === name ? { data: state.data, error: state.error } : { data: undefined, error: undefined };
}

export function parsePlayers(file: PlayersFile, meta: Meta): PlayerData {
  const idx = Object.fromEntries(file.cols.map((c, i) => [c, i]));
  const stats = Object.keys(meta.stats);
  const rows: Player[] = file.rows.map((r) => {
    const get = (c: string) => r[idx[c]] as never;
    const version = (pre: string) => {
      const v: Record<string, number | null> = {};
      const pct: Record<string, number | null> = {};
      const score: Record<string, number | null> = {};
      for (const s of stats) { v[s] = get(`${pre}${s}`) ?? null; pct[s] = get(`${pre}pct_${s}`) ?? null; }
      for (const c of meta.categories) score[c] = get(`${pre}score_${c}`) ?? null;
      return { v, pct, score };
    };
    const versions = { final: version(""), raw: version("raw_") };
    const arch = (d: Dim) => ({ name: get(`${d}_archetype`), id: get(`${d}_archetype_id`), confidence: get(`${d}_archetype_confidence`) });
    return {
      key: `${get("player_id")}_${get("year")}`,
      player_id: get("player_id"), year: get("year"), gender: get("gender"), group: get("group"), name: get("name"),
      team: get("team"), team_logo: get("team_logo"), conference: get("conference"), photo: get("photo"),
      height: get("height"), weight: get("weight"), foot: get("foot"), birth_date: get("birth_date"),
      minutes: get("minutes"), matches: get("matches"), matches_in_start: get("matches_in_start"),
      was_reconstructed: get("was_reconstructed"), transfer_status: get("transfer_status") ?? null,
      opp_elo: get("opp_elo") ?? null, opp_pct: get("opp_pct") ?? null, opp_games: get("opp_games") ?? null,
      archetype: { offense: arch("offense"), defense: arch("defense"), passing: arch("passing") },
      archetype_low_minutes: get("archetype_low_minutes"), archetype_source: get("archetype_source"), ...versions.final, versions,
    };
  });
  const tIdx = Object.fromEntries(file.trend.cols.map((c, i) => [c, i]));
  const trend = new Map<number, TrendPoint[]>();
  for (const r of file.trend.rows) {
    const id = r[tIdx.player_id] as number;
    const point: TrendPoint = {
      year: r[tIdx.year] as number, group: r[tIdx.group] as string, team: r[tIdx.team] as string | null,
      minutes: r[tIdx.minutes] as number, est: r[tIdx.was_reconstructed] as boolean, pct: r[tIdx.trend_pct] as number | null,
      pctBy: { final: r[tIdx.trend_pct] as number | null, raw: (r[tIdx.raw_trend_pct] ?? null) as number | null },
      oppPct: (r[tIdx.opp_pct] ?? null) as number | null,
    };
    if (!trend.has(id)) trend.set(id, []);
    trend.get(id)!.push(point);
  }
  trend.forEach((pts) => pts.sort((a, b) => a.year - b.year));
  const transfers = new Map(Object.entries(file.transfers ?? {}).map(([id, events]) => [Number(id), events]));
  const noData = file.no_data
    ? file.no_data.rows.map((r) => Object.fromEntries(file.no_data!.cols.map((c, i) => [c, r[i]])) as unknown as NoDataPlayer)
    : [];
  return { rows, byKey: new Map(rows.map((p) => [p.key, p])), trend, transfers, noData };
}

export function usePlayers(gender: Gender, meta: Meta | undefined): PlayerData | undefined {
  const { data } = useJSON<PlayersFile>(meta ? `players_${gender}.json` : null);
  const [parsed, setParsed] = useState<{ gender: Gender; data: PlayerData } | null>(null);
  useEffect(() => {
    if (data && meta) setParsed({ gender, data: parsePlayers(data, meta) });
  }, [data, meta, gender]);
  return parsed && parsed.gender === gender ? parsed.data : undefined;
}

export function archetypesFor(meta: Meta, gender: string, group: string, dim: Dim): ArchetypeDef[] {
  return meta.archetypes.filter((a) => a.gender === gender && a.group === group && a.dimension === dim).sort((a, b) => a.id - b.id);
}

export interface Category { name: string; stats: string[]; scored: string[]; weights: Record<string, number> }

/** The categories of a position group in display order: all their stats, the ones in the index (scored, in
 *  weight order) and their weights. Style stats and tier-0 stats are shown but not scored. */
export function categoriesFor(meta: Meta, group: string): Category[] {
  const cats = meta.category_stats[group] ?? {};
  return meta.categories.filter((c) => cats[c]).map((c) => {
    const iw = meta.index_weights?.[group]?.[c] ?? {};
    const weights = Object.fromEntries(Object.entries(iw).map(([s, v]) => [s, v.weight]));
    const scored = cats[c].filter((s) => s in weights).sort((a, b) => weights[b] - weights[a]);
    return { name: c, stats: cats[c], scored, weights };
  });
}

export const weightText = (w: number | undefined) => (w === undefined ? "" : `${Math.round(w * 100)}%`);

/** The same players with v / pct / score (and the trend) switched to one version: every tab reads those fields. */
export function withVersion(data: PlayerData, version: Version): PlayerData {
  const rows = data.rows.map((p) => ({ ...p, ...p.versions[version] }));
  const trend = new Map([...data.trend].map(([id, pts]) => [id, pts.map((t) => ({ ...t, pct: t.pctBy[version] }))]));
  return { rows, byKey: new Map(rows.map((p) => [p.key, p])), trend, transfers: data.transfers, noData: data.noData };
}
