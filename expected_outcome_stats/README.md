# Expected-outcome stats on the stat tables

Turns the event-level probabilities from [`pass_completion_prediction/`](../pass_completion_prediction/README.md)
(`wyscout.pass_completion_probs`) and [`duel_outcome_prediction/`](../duel_outcome_prediction/README.md)
(`wyscout.duel_outcome_probs`) into stat columns (expected vs actual completions and duel outcomes), following the
same pattern as the chance stats (`chance_origins/`).

## Setup

Follow the setup in the [root README](../README.md). The two probability tables must already be written, and the
stat tables loaded and rolled up (`wyscout/`).

## How to run

    from expected_outcome_stats import store, rollup
    store.run_matches(con)            # player_match_stats / team_match_stats; resumable (ingest_log entity 'expected_outcomes')
    rollup.update_term_tables(con)    # player_term_stats / team_term_stats

`wyscout.rollup` also calls `rollup.add_expected_outcome_stats`, so later rollups keep the columns.
Tests: `python -m pytest expected_outcome_stats/tests`.

## What goes into MotherDuck

Columns added to existing tables (`ADD COLUMN IF NOT EXISTS`, then `UPDATE` of these columns only): 204 on
`wyscout.player_match_stats` and `player_term_stats`, 252 on `team_match_stats` and `team_term_stats`.

## Columns
Each stem gets `total_<stem>` (a count, or a sum of probabilities = an expected count) and `average_<stem>`
(per 90, on the same exposure basis as every other `average_` column). Rates are `percent_*` (0-100). They are
recomputed from the totals at every level, never averaged across matches, and are NULL when the denominator is 0.

**Passes** (open-play passes scored by the pass model; "risky" = pass risk >= 0.5)
- `xpass_passes`, `xpass_completed`, `xpass_expected_completed`, `xpass_completed_above_expected`
- `xpass_risky_passes`, `xpass_risky_completed`, `xpass_risky_expected_completed`, `xpass_risky_completed_above_expected`
- `percent_xpass_completion`, `percent_xpass_expected_completion` (= average completion probability),
  `percent_xpass_completion_above_expected`, `percent_xpass_mean_risk`, `percent_xpass_risky_share`,
  `percent_xpass_risky_completion`, `percent_xpass_risky_expected_completion`,
  `percent_xpass_risky_completion_above_expected`

**Defender duels** (the player's `defensive_duel` rows; won = recovered or stopped)
- `xduel_def_duels`; for x in won / recovered / stopped / beaten: `xduel_def_<x>`, `xduel_def_expected_<x>`,
  `xduel_def_<x>_above_expected`
- `percent_xduel_def_<x>`, `percent_xduel_def_expected_<x>` (= average probability),
  `percent_xduel_def_<x>_above_expected`

**Attacker duels** (the player's `offensive_duel` / `dribble` rows; the outcome is the defender's label)
- `xduel_att_duels`; for x in beat / dispossessed / stopped: `xduel_att_<x>`, `xduel_att_expected_<x>`,
  `xduel_att_<x>_above_expected`
- dribbles only: `xduel_dribbles`, `xduel_dribble_beat`, `xduel_dribble_expected_beat`,
  `xduel_dribble_beat_above_expected`
- percents as for defenders

**Team rows** carry the same stems summed over the team's events, plus `xpass_*_against`: the opponent's passes
against this team (e.g. a pressing team holds opponents below expected completion). The duel stems need no
`_against`, because the opponent's defending is this team's attacking side.

## Results and notes
- Every event with a probability counts: out-of-fold values for the 2021-2025 cohort and fold-average values
  elsewhere. Use the event tables' `source` column if you need the cohort only.
- Every stat row of a processed match gets a value: totals are 0 when the player had no scored pass or duel.
  Events by players with no `player_match_stats` row (about 175 per 200 matches) have nowhere to go.
- Attacker duels: Wyscout gives `player_id = 0` (unknown) to 12.9% of offensive-duel and 8.1% of dribble attacker
  rows. They count on the team row but on no player row, so team `xduel_att_*` is larger than the sum of its
  players. Defender rows and passes have almost no unknown players (team = sum of players there).
- Team term rows that stay NULL (826 of 5,379) are teams with no scored match in that term, mostly opponents with
  no event data at all.
- Scored open-play passes are about 95% of Wyscout's `total_passes`. Scored defensive duels are 99.9% of
  `total_defensive_duels`.
- **Reload gotcha:** `wyscout.load --stages match-data` rewrites stat rows. Run `store.stale_matches(con)`, then
  `store.run_matches(con, match_ids=..., force=True)`, then `rollup.update_term_tables(con)`.
