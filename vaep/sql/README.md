# Pilot match selection

`train.py` leaves 40 men's Fall 2025 matches out of the test metrics. They were looked at by hand while the
converter was built (see `../SEMANTICS_REVIEW.md`), so they are not a fair test.

- `pilot_manifest.sql` selects them: men's D1 Fall 2025 played regular-duration matches with both halves and at
  least 800 stored events, up to three hash-selected matches per week. It returns 40 matches and 69,765 events.
- `pilot_match_ids.json` holds the 40 match ids it returns; `train.py` reads this file.
- `pilot_events.sql` is the column list used to read one match's events.

Both queries are read-only.
