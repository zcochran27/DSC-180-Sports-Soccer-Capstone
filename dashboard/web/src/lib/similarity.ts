// Similar players in archetype space (dashboard/similarity.py has the same maths in Python).
// Per dimension: Euclidean distance between the weighted z-scored archetype features,
// similarity = 100 * max(0, 1 - d / d99); overall = weighted mean with the coach's weights.
import { DIMS, type Dim, type SimilarityFile } from "../data";

export interface Match { key: string; overall: number; dims: Record<Dim, number> }

export function distance(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d; }
  return Math.sqrt(s);
}

export function similarTo(file: SimilarityFile, refKey: string, weights: Record<Dim, number>): Match[] {
  const i = file.keys.indexOf(refKey);
  if (i < 0) return [];
  const total = DIMS.reduce((s, d) => s + weights[d], 0) || 1;
  return file.keys.map((key, j) => {
    const dims = {} as Record<Dim, number>;
    let overall = 0;
    for (const d of DIMS) {
      const sim = 100 * Math.max(0, 1 - distance(file[d][i], file[d][j]) / file.d99[d]);
      dims[d] = sim;
      overall += sim * weights[d];
    }
    return { key, overall: overall / total, dims };
  });
}

// Quality mode: closeness of the index scores (0-100 percentiles) within the same position group.
// Per category: similarity = 100 - |score gap|; overall = weighted mean over the categories both players have.
export interface QualityMatch { overall: number; gaps: Record<string, number | null> }

export function qualityMatch(ref: Record<string, number | null>, other: Record<string, number | null>,
  cats: string[], weights: Record<string, number>): QualityMatch | null {
  const gaps: Record<string, number | null> = {};
  let sum = 0, total = 0;
  for (const c of cats) {
    const a = ref[c], b = other[c];
    gaps[c] = a === null || a === undefined || b === null || b === undefined ? null : b - a;
    const w = weights[c] ?? 0;
    if (gaps[c] !== null && w > 0) { sum += (100 - Math.abs(gaps[c]!)) * w; total += w; }
  }
  return total > 0 ? { overall: sum / total, gaps } : null;
}
