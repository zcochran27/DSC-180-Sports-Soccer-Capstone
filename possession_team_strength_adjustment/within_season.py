"""Within-season design (notebook 01): is a player's adjusted stat consistent inside ONE season,
and does the adjustment remove the possession and opponent of each game?

Cohort: every player-season (2021-2025, fresh v2 table, rows >= 15 minutes) with at least 7
distinct games. Seasons do not have to be consecutive and nothing is compared across seasons.

Split: whole player-seasons are held out, grouped by the player's main team-season so teammates
stay in the same fold (60% fit / 20% validation / 20% test). The same MATCH can still appear in
two folds through the two different teams; their players and outcomes are different.

Adjustment: possession, opponent Elo and venue only. Own-team Elo is dropped because it barely
moves inside a player-season, so a within-season design cannot learn it.

Model: the Poisson rate model (poisson_rate_model.py), fitted per base stat on the fit fold with settings
picked on the validation fold, and compared with raw counts (see evaluation.py). Combined stats
(np_goals, failed_passes, ...) are never fitted: they are rebuilt from the adjusted parts.
Results go to results/v3_within_season/<gender>/<stat>/, and every adjusted value to
results/v3_within_season/<gender>/adjusted_player_match.parquet.
"""
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from possession_team_strength_adjustment import evaluation, poisson_rate_model as prm
from possession_team_strength_adjustment.data import RESULTS_DIR
from possession_team_strength_adjustment.stats import COMBINED, PART_OF, SIGNED, STATS, combine, valid_observations

OUTPUT_ROOT = RESULTS_DIR / "v3_within_season"
MIN_GAMES = 7
YEARS = (2021, 2025)
FOLD_SHARES = {"fit": 0.6, "validation": 0.2, "test": 0.2}
SEED = 180
MIN_GAIN = 0.01          # the model is kept only if it beats raw by >= 1% on validation
MODEL = "poisson_rate"


# --- cohort and split ---

def build_cohort(table, min_games=MIN_GAMES, years=YEARS):
    """Rows of every player-season with >= min_games distinct games (table rows are already >= 15 min)."""
    rows = table[table.year.between(*years)]
    games = rows.groupby(["player_id", "year"]).match_id.transform("nunique")
    cohort = rows[games >= min_games].copy()
    cohort["player_season"] = cohort.player_id.astype(str) + "_" + cohort.year.astype(str)
    for name, terms in COMBINED.items():          # raw combined stats, rebuilt from their parts
        if all(stat in cohort for _, stat in terms):
            cohort[name] = combine(cohort, name)
    # Main team and main position of the season = the most minutes (ties broken by id/name).
    for column, name in [("team_id", "main_team"), ("group", "main_group")]:
        minutes = cohort.groupby(["player_season", column]).minutes.sum().reset_index()
        main = (minutes.sort_values(["minutes", column]).drop_duplicates("player_season", keep="last")
                .set_index("player_season")[column])
        cohort[name] = cohort.player_season.map(main)
    cohort["team_season"] = cohort.main_team.astype(str) + "_" + cohort.year.astype(str)
    cohort.attrs = dict(table.attrs)
    return cohort


def cohort_summary(cohort):
    seasons = cohort.groupby("player_season").match_id.nunique()
    return {"player_seasons": len(seasons), "players": int(cohort.player_id.nunique()),
            "rows": len(cohort), "matches": int(cohort.match_id.nunique()),
            "team_seasons": int(cohort.team_season.nunique()),
            "median_games_per_player_season": float(seasons.median()),
            "player_seasons_per_year": cohort.groupby("year").player_season.nunique().to_dict()}


def split_player_seasons(cohort, seed=SEED, shares=FOLD_SHARES):
    """Return {fold name: rows}. Whole team-seasons are shuffled and cut by their row counts."""
    sizes = cohort.groupby("team_season").size()
    order = sizes.index.to_numpy()[np.random.default_rng(seed).permutation(len(sizes))]
    cumulative = sizes.loc[order].cumsum() / sizes.sum()
    edges = np.cumsum(list(shares.values()))
    labels = np.array(list(shares))[np.searchsorted(edges, cumulative.to_numpy() - 1e-12)]
    fold_of = pd.Series(labels, index=order)
    fold = cohort.team_season.map(fold_of)
    return {name: cohort[fold.eq(name)].copy() for name in shares}


def check_split(parts, min_games=MIN_GAMES):
    team_sets = [set(part.team_season) for part in parts.values()]
    season_sets = [set(part.player_season) for part in parts.values()]
    overlap = any(a & b for i, a in enumerate(team_sets) for b in team_sets[i + 1:])
    overlap |= any(a & b for i, a in enumerate(season_sets) for b in season_sets[i + 1:])
    short = {name: int((part.groupby("player_season").match_id.nunique() < min_games).sum())
             for name, part in parts.items()}
    shared_matches = len(set(parts["fit"].match_id) & set(parts["test"].match_id))
    return {"team_or_player_season_overlap": bool(overlap), "short_player_seasons": short,
            "matches_shared_fit_and_test": shared_matches,
            "rows": {name: len(part) for name, part in parts.items()},
            "player_seasons": {name: int(part.player_season.nunique()) for name, part in parts.items()}}


# --- training and evaluation of one stat ---

def adjusted_counts(rows, stat, model):
    """{"raw": counts, "poisson_rate": adjusted counts}. A row the model cannot adjust keeps its raw count."""
    raw = rows[stat].where(valid_observations(rows, stat))
    adjusted = prm.adjust(rows, stat, model).where(raw.notna()).fillna(raw)
    return {"raw": raw, MODEL: adjusted}


def select_method(scores):
    """Validation choice: the model only if its held-out deviance beats raw by >= MIN_GAIN."""
    table = scores.set_index("method").poisson_deviance
    gain = (table["raw"] - table[MODEL]) / table["raw"]
    return MODEL if gain >= MIN_GAIN else "raw"


def _base_report(stat, gender, kind):
    return {"stat": stat, "gender": gender, "kind": kind, "design": "within_season_player_season_holdout",
            "min_games": MIN_GAMES, "years": list(YEARS), "seed": SEED,
            "features": "possession + opponent Elo + venue (own Elo not used)"}


def _evaluate(parts, stat, counts_for, output, report, n_boot):
    """Held-out games on validation (-> validation choice) and test, then test consistency checks.
    counts_for(rows) returns {"raw": ..., "poisson_rate": ...} for those rows."""
    fit = parts["fit"]
    context = evaluation.fit_shared_context(fit.assign(player_id=fit.player_season), stat)
    for split in ("validation", "test"):
        rows = parts[split]
        counts = counts_for(rows)
        predictions = evaluation.heldout_predictions(rows, stat, counts, context)
        scores = evaluation.score_table(rows, stat, predictions)
        scores.insert(0, "stat", stat)
        scores.to_csv(output / f"{split}_heldout_scores.csv", index=False)
        if split == "validation":
            report["validation_selected"] = select_method(scores)
            continue
        # Test fold only, scored once.
        report["test_model_vs_raw"] = evaluation.block_bootstrap_difference(
            rows, stat, predictions["raw"], predictions[MODEL], "team_season", n_boot=n_boot, seed=SEED)
        evaluation.consistency_metrics(rows, counts, stat, MIN_GAMES).to_csv(output / "test_consistency.csv", index=False)
        report["test_rows"] = len(rows)
        report["test_player_seasons"] = int(rows.player_season.nunique())
    return report


def _write_report(output, report):
    (output / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"Done {report['gender']} {report['stat']}: {report.get('validation_selected', report.get('status'))}",
          flush=True)


def run_stat(parts, stat, gender, output_root=OUTPUT_ROOT, n_boot=1000):
    """Fit the Poisson rate model for one base stat and evaluate it against raw."""
    output = Path(output_root) / gender / stat
    output.mkdir(parents=True, exist_ok=True)
    fit, validation = parts["fit"], parts["validation"]
    report = _base_report(stat, gender, "base")
    if fit[stat].sum() <= 0:                  # e.g. a stat the provider never records
        report["status"] = "not adjusted: no recorded events"
        _write_report(output, report)
        return output
    print(f"  {stat}: fitting the Poisson rate model on {len(fit):,} rows", flush=True)
    model = prm.fit(fit, stat, validation_df=validation)
    prm.save_fit(model, output / "poisson_rate_model.json")
    report["chosen_config"] = asdict(model.config)
    report["groups_adjusted"] = sorted(g for g, info in model.groups.items() if info)
    report["groups_not_adjusted"] = {g: info.reason for g, info in model.groups.items() if not info}
    report["status"] = "adjusted" if report["groups_adjusted"] else "not adjusted: too few events in every group"
    _evaluate(parts, stat, lambda rows: adjusted_counts(rows, stat, model), output, report, n_boot)
    _write_report(output, report)
    return output


# --- the adjusted player-match table and the combined stats ---

def apply_part_caps(columns):
    """Cap each adjusted part at its adjusted whole (weight * part <= whole), in stats.PART_OF order,
    only in games where the raw values respect the rule. Returns {part: share of games capped}."""
    capped = {}
    for part, whole, weight in PART_OF:
        if part not in columns or whole not in columns:
            continue
        raw_ok = weight * columns[part] <= columns[whole] + 1e-9
        limit = columns[f"{whole}_adj"] / weight
        over = raw_ok & (columns[f"{part}_adj"] > limit)
        columns[f"{part}_adj"] = columns[f"{part}_adj"].where(~over, limit)
        capped[part] = max(capped.get(part, 0.0), float(over.mean()))
    return capped


def build_adjusted_table(table, gender, stats, output_root=OUTPUT_ROOT):
    """Every player-match 2021-2025 (not only the cohort) with raw (<stat>) and adjusted (<stat>_adj)
    values of every stat and combined stat. Adjusted = raw where a stat has no model or the game cannot
    be adjusted. Parts are capped at their whole (stats.PART_OF), then combined stats are rebuilt.
    Saved as results/v3_within_season/<gender>/adjusted_player_match.parquet; index = table index.
    Returns (table, {part: share of games capped})."""
    root = Path(output_root) / gender
    rows = table[table.year.between(*YEARS)]
    cohort_index = build_cohort(table).index
    keys = ["player_id", "match_id", "team_id", "opp_id", "year", "date_utc", "group", "minutes",
            "q_own", "opp_elo", "venue_c"]
    out = rows[keys].copy()
    out["in_cohort"] = out.index.isin(cohort_index)
    columns = {}
    for stat in stats:
        path = root / stat / "poisson_rate_model.json"
        raw = rows[stat].astype(float)
        adjusted = (prm.adjust(rows, stat, prm.load_fit(path)).where(raw.notna()).fillna(raw)
                    if path.exists() else raw)
        columns[stat], columns[f"{stat}_adj"] = raw, adjusted
    capped = apply_part_caps(columns)
    for name in COMBINED:
        if all(stat in stats for _, stat in COMBINED[name]):
            columns[name] = combine(columns, name)
            adjusted = sum(c * columns[f"{s}_adj"] for c, s in COMBINED[name])
            # after the caps a difference is >= 0 up to rounding
            columns[f"{name}_adj"] = adjusted if name in SIGNED else adjusted.clip(lower=0)
    out = pd.concat([out, pd.DataFrame(columns, index=rows.index)], axis=1)
    out.to_parquet(root / "adjusted_player_match.parquet")
    (root / "part_caps.json").write_text(json.dumps(capped, indent=2), encoding="utf-8")
    print(f"{gender}: adjusted table {len(out):,} rows x {len(columns) // 2} stats", flush=True)
    return out, capped


def run_table_stat(parts, name, adjusted_table, gender, report, output_root=OUTPUT_ROOT, n_boot=1000):
    """Evaluate a stat whose adjusted values come from the adjusted table: a combined stat rebuilt from
    adjusted parts, or a base stat after its part cap."""
    output = Path(output_root) / gender / name
    output.mkdir(parents=True, exist_ok=True)

    def counts_for(rows):
        raw = rows[name].astype(float)
        adjusted = adjusted_table.loc[rows.index, f"{name}_adj"].astype(float)
        if name not in SIGNED:
            raw = raw.where(valid_observations(rows, name))
            adjusted = adjusted.where(raw.notna())
        return {"raw": raw, MODEL: adjusted}

    if name in SIGNED:
        # Can be negative: no Poisson scoring or per-90 reliability; only the within-season context link.
        test = parts["test"]
        frame = test.assign(player_id=test.player_season)
        rows = [{"stat": name, "method": method, "mean_per_game": float(values.mean()),
                 **evaluation.within_player_context(frame.assign(value=values))}
                for method, values in counts_for(test).items()]
        pd.DataFrame(rows).to_csv(output / "test_consistency.csv", index=False)
    else:
        _evaluate(parts, name, counts_for, output, report, n_boot)
    _write_report(output, report)
    return output


def run_all(table, gender, stats=STATS, output_root=OUTPUT_ROOT, n_boot=1000, combined=True):
    """Cohort + split once, then every base stat, the adjusted table (with part caps), the capped base
    stats re-scored on their capped values, and the combined stats. Finished steps are skipped
    (the adjusted table is always rebuilt)."""
    cohort = build_cohort(table)
    parts = split_player_seasons(cohort)
    root = Path(output_root) / gender
    root.mkdir(parents=True, exist_ok=True)
    info = {"cohort": cohort_summary(cohort), "split": check_split(parts)}
    (root / "cohort.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    for stat in stats:
        if (root / stat / "report.json").exists():
            print(f"Skip {gender} {stat}: already done", flush=True)
            continue
        run_stat(parts, stat, gender, output_root, n_boot)
    if not combined:
        return info
    adjusted, capped = build_adjusted_table(table, gender, stats, output_root)
    for part, share in capped.items():
        path = root / part / "report.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        if share == 0 or "part_cap" in report or not (root / part / "poisson_rate_model.json").exists():
            continue
        report["part_cap"] = {"wholes": [w for p, w, _ in PART_OF if p == part], "share_of_games_capped": share,
                              "note": "evaluation below uses the capped adjusted values"}
        run_table_stat(parts, part, adjusted, gender, report, output_root, n_boot)
    for name, terms in COMBINED.items():
        if all(stat in stats for _, stat in terms) and not (root / name / "report.json").exists():
            report = _base_report(name, gender, "combined")
            report["formula"] = " ".join(f"{c:+g}*{s}" for c, s in terms)
            report["status"] = "rebuilt from adjusted (capped) parts"
            run_table_stat(parts, name, adjusted, gender, report, output_root, n_boot)
    return info


# --- reading the saved results back ---

def summarize(gender, output_root=OUTPUT_ROOT):
    """Three tables for one gender:
    heldout     - per stat: test Poisson deviance (raw vs Poisson rate model), change with its
                  team-season bootstrap interval, % gain, validation choice, kind (base / combined);
    consistency - per stat and method: consistency and context-removal metrics on the test fold;
    status      - per stat: adjusted or not and why (e.g. too few events)."""
    root = Path(output_root) / gender
    if not root.exists():
        return None, None, None
    heldout, consistency, status = [], [], []
    for folder in sorted(p for p in root.iterdir() if (p / "report.json").exists()):
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        status.append({"stat": report["stat"], "kind": report.get("kind", "base"),
                       "status": report.get("status", "adjusted"),
                       "groups_not_adjusted": len(report.get("groups_not_adjusted", {})),
                       "share_of_games_capped": report.get("part_cap", {}).get("share_of_games_capped", 0.0)})
        if (folder / "test_consistency.csv").exists():
            consistency.append(pd.read_csv(folder / "test_consistency.csv"))
        if "test_model_vs_raw" not in report:
            continue
        scores = pd.read_csv(folder / "test_heldout_scores.csv").set_index("method").poisson_deviance
        diff = report["test_model_vs_raw"]
        heldout.append({"stat": report["stat"], "kind": report.get("kind", "base"),
                        "raw_deviance": scores["raw"], "model_deviance": scores[MODEL],
                        "delta_deviance": diff["difference"], "ci_lower": diff["ci_lower"],
                        "ci_upper": diff["ci_upper"], "gain_pct": -100 * diff["difference"] / scores["raw"],
                        "validation_choice": report["validation_selected"]})
    if not status:
        return None, None, None
    return (pd.DataFrame(heldout).set_index("stat") if heldout else None,
            pd.concat(consistency, ignore_index=True) if consistency else None,
            pd.DataFrame(status).set_index("stat"))
