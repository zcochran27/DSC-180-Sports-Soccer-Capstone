# VAEP action valuation

VAEP values an action by the change in its team's probability of scoring plus the reduction in its probability of conceding. The models use a custom Wyscout v3 action representation. See [conversion conventions](SEMANTICS_REVIEW.md) for treatment of linked duels, event ordering, and missing data.

## Repository layout

- `extract_multiseason.py` reads existing MotherDuck data into local Parquet. The selection SQL and Fall 2025 pilot queries are documented in [sql/](sql/README.md).
- `convert.py`, `features.py`, and `window_features.py` convert events, build action histories and labels, and retain source event IDs. The build and validation modules produce and check the modeling datasets.
- `run_multiseason.py` trains and evaluates the historical-window models. `train.py` and `evaluate.py` reproduce the earlier pilot.
- `value_actions.py` computes the offensive and defensive components on the original action sequence. `review_multiseason_actions.py` and `plot_actions.py` produce diagnostics.
- `notebooks/` contains the pilot and multiseason study notebooks. Generate experiment artifacts locally before running the notebooks.

## Reproduce the multiseason study

From the repository root, use Python 3.12 in a virtual environment and set `MOTHERDUCK_TOKEN` in the root `.env` or the environment. The default extraction source is `wyscout_dev.wyscout`; a read-only share is sufficient for extraction.

```sh
python -m pip install -r vaep/requirements-multiseason.txt
python -m vaep.extract_multiseason
python -m vaep.build_multiseason --workers 3
python -m vaep.validate_multiseason
python -m vaep.run_multiseason --validation-only
# After freezing the validation choices:
python -m vaep.run_multiseason
python -m vaep.summarize_multiseason
python -m vaep.review_multiseason_actions
```

Open `notebooks/02_multiseason_windows.ipynb` after those steps. For the earlier 40-match Fall 2025 pilot, prepare the saved inputs using the [pilot SQL and export format](sql/README.md) and follow `notebooks/01_vaep_baseline.ipynb`.

```sh
python -m unittest discover -s vaep/tests -v
```

The historical run retained 7,436 matches and 9,404,650 common-cohort actions from men's Fall 2019–2024 and Spring 2021. Models trained through 2022, used 2023 for validation, and used 2024 for the held-out assessment. Early-season coverage is sparse. The full-data 3-context/10-horizon model reduced 2024 Brier loss by 2.28% for scoring and 4.54% for conceding versus the 24-match training control.

## Event-level integration

Join the primary `(game_id, source_event_id)` of a converted action to `wyscout.events(match_id, event_id)`. A consolidated duel receives a single value on the primary source event. Preserve missing values as SQL `NULL`. The valuation code swaps the predecessor probabilities when possession perspective changes and applies explicit goal, gap, and restart rules.

The Fall 2024 backfill has been validated locally. Publishing the derived scores table and enriched events view requires write access to the original MotherDuck database. The checked-in pipeline reads from MotherDuck and writes experiment data locally under the ignored `data/raw/` and `outputs/` directories.
