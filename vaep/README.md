# VAEP action valuation

VAEP values an action by the change in its team's probability of scoring plus the reduction in its probability of conceding. The models use a custom Wyscout v3 action representation. See [conversion conventions](SEMANTICS_REVIEW.md) for treatment of linked duels, event ordering, and missing data.

## Repository layout

- `extract_multiseason.py` reads existing MotherDuck data into local Parquet. The selection SQL and Fall 2025 pilot queries are documented in [sql/](sql/README.md).
- `convert.py`, `features.py`, and `window_features.py` convert events, build action histories and labels, and retain source event IDs. The build and validation modules produce and check the modeling datasets.
- `run_multiseason.py` trains and evaluates the historical-window models. `train.py` and `evaluate.py` reproduce the earlier pilot.
- `value_actions.py` computes the offensive and defensive components on the original action sequence. `review_multiseason_actions.py` and `plot_actions.py` produce diagnostics.
- `final_310.py` downloads a verified snapshot and runs the final men's and women's models, evaluation, and event export.
- `notebooks/` contains the pilot, multiseason study, final evaluation, and event review.

## Final 3/10 models

We fit separate men's and women's CatBoost pipelines. Each group has a scoring and a conceding model. Each input uses the current action and two preceding actions. Each label covers the current action plus the next nine in the same period and conversion segment. Training uses eligible matches through 2023. Fall 2024 provides validation diagnostics and Fall 2025 is the single test season. The 40 earlier men's pilot matches are excluded from test metrics and still receive scores where eligible. Fall 2026 is scoring-only.

| Group | Target | Fall 2025 matches | Action states | Model Brier loss | Baseline Brier loss | Brier skill |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Men | Scoring | 1,757 | 2,338,908 | 0.010783 | 0.012752 | 15.44% |
| Men | Conceding | 1,757 | 2,338,908 | 0.004397 | 0.004611 | 4.65% |
| Women | Scoring | 3,046 | 3,865,239 | 0.009873 | 0.011709 | 15.68% |
| Women | Conceding | 3,046 | 3,865,239 | 0.004678 | 0.004855 | 3.65% |

Brier skill is the relative loss reduction versus the corresponding training-prevalence baseline. These metrics include states where the current action itself is a goal. They evaluate probability forecasts. Player-level validity and recruitment usefulness remain open questions.

### Run or review

Use Python 3.12 from the repository root. Install the VAEP dependencies in a virtual environment. Put `MOTHERDUCK_TOKEN` in the root `.env` or environment to download. A read-only connection to the source database is sufficient. Skip the download when a verified snapshot is already available.

```sh
python -m pip install -r vaep/requirements-multiseason.txt
python -m vaep.final_310 download
python -m vaep.final_310 run --gender male --workers 2
python -m vaep.final_310 run --gender female --workers 2
```

The men's run needs the original 40 pilot matches to reproduce the evaluation split. Put the original per-match event exports under `vaep/data/raw/men2025_pilot/`, or pass `--pilot` with the original pilot `matches.json` file or export directory. Use `--raw` for an existing snapshot and `--output` for the desired results directory. Repeating an interrupted run with the same inputs and output path reuses completed partitions and model fits.

Use the [evaluation notebook](notebooks/03_final_310_evaluation.ipynb) for results and [event-review notebook](notebooks/04_final_310_event_review.ipynb) for source-event coverage and examples. The notebooks read existing artifacts without training. They default to the package's `outputs/final_310` and `data/raw/final_310` directories. Set `VAEP_FINAL_OUTPUT` and `VAEP_FINAL_RAW` to absolute paths when using an existing run and snapshot stored elsewhere. To execute copies for review without overwriting the checked-in notebooks:

```sh
python -m vaep.make_final_310_notebooks --execute --output vaep/outputs/final_310/notebooks
```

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

The final exports had **38,177,893 priced events** across **51,637,532 source rows**, including **5,443,450 scored Fall 2026 events**. Each run writes `event_vaep_male.parquet` or `event_vaep_female.parquet` under `vaep/outputs/final_310/{male,female}/`. Both files contain `event_id`, `vaep_offensive`, `vaep_defensive`, and `vaep_value`. The runner verifies unique event IDs in each output. For a snapshot where event IDs are globally unique, combine the two files and left-join on `event_id`. Rows without a usable value carry `NULL`.

The checked-in pipeline writes locally. Publishing the values in MotherDuck requires write access to the source database. Raw exports and generated artifacts belong under the ignored `data/raw/` and `outputs/` paths.
