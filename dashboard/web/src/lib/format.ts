// Formatting helpers shared by the tabs.
import type { Player, StatSpec } from "../data";

export const BLUE = "#1F5FBF";
export const ORANGE = "#D9772B";

export function heightText(cm: number | null): string {
  if (!cm) return "—";
  const inches = Math.round(cm / 2.54);
  return `${Math.floor(inches / 12)}′${inches % 12}″`;
}

export function ageText(birth: string | null): string {
  if (!birth) return "—";
  const b = new Date(birth);
  const now = new Date();
  let age = now.getFullYear() - b.getFullYear();
  if (now.getMonth() < b.getMonth() || (now.getMonth() === b.getMonth() && now.getDate() < b.getDate())) age -= 1;
  return String(age);
}

export function statValue(v: number | null | undefined, spec: StatSpec): string {
  if (v === null || v === undefined) return "—";
  if (spec.unit === "pct") return `${v > 0 && /vs|above/i.test(spec.label) ? "+" : ""}${v.toFixed(1)}%`;
  if (spec.unit === "rate") return v.toFixed(Math.abs(v) < 1 ? 3 : 2);
  return v.toFixed(Math.abs(v) < 1 ? 2 : 1);
}

export function pctColor(p: number | null | undefined, spec?: StatSpec): string {
  if (p === null || p === undefined) return "#E5E7EB";
  if (spec?.direction === "style") return "#9CA3AF";
  return p >= 80 ? BLUE : p >= 50 ? "#6E95D3" : "#B8C4D6";
}

export function initials(name: string): string {
  const parts = name.split(/\s+/).filter(Boolean);
  return ((parts[0]?.[0] ?? "") + (parts.length > 1 ? parts[parts.length - 1][0] : "")).toUpperCase();
}

export function minutesText(m: number): string {
  return Math.round(m).toLocaleString("en-US");
}

export function genderLabel(g: string): string {
  return g === "female" ? "Women" : "Men";
}

export function singular(group: string): string {
  return group === "GK" ? "Goalkeeper" : group.replace(/s$/, "").replace("Backs", "Back");
}

export function teamLine(p: Player): string {
  return [p.team ?? "—", p.conference ?? "—"].join(" · ");
}

// Diverging colour for "share vs comparison" (percentage points), as in player_archetypes/viewer.py
// but in the dashboard's blue (more) / orange (less).
export function diffColor(diff: number): string {
  const t = Math.max(-1, Math.min(1, diff / 12));
  const base = [226, 229, 233];
  const to = t >= 0 ? [31, 95, 191] : [217, 119, 43];
  const a = Math.abs(t);
  return `rgb(${base.map((b, i) => Math.round(b + (to[i] - b) * a)).join(",")})`;
}

export function downloadCSV(filename: string, header: string[], rows: (string | number | null)[][]): void {
  const cell = (v: string | number | null) => {
    const s = v === null ? "" : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const text = [header, ...rows].map((r) => r.map(cell).join(",")).join("\n") + "\n";
  const url = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
