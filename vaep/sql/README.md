# Read-only extraction

## November 19 multiseason expansion

`../extract_multiseason.py` contains the exact coverage and selection SQL. It
exports existing MotherDuck events to local seasonal Parquet, with a frozen match
manifest, expected row counts, SHA-256 checks and resume markers. It does not
create/change database tables or run Wyscout ingestion. The existing project token
is loaded only into process memory and is never printed or included in exports.

Approved scope: men's D1 Fall 2019–2024 plus Spring 2021; played regular-duration
matches with at least 800 stored events and both regulation halves. All 7,553
eligible matches were exported, totaling 13,405,615 source events. This threshold
does not certify complete source feeds; conversion separately reconciles goals.
Spring 2024 entries and other spring terms are outside the approved main study.
Missing historical event coverage is retained in the audit rather than filled.

**Update, December 3:** 2019, 2020 and every Spring season were deleted from
`wyscout_dev` (pre-cleanup copy: `wyscout_dev_backup_20261203`). The SQL in
`../extract_multiseason.py` now selects men's D1 Fall 2021–2024 and writes to
`data/raw/men2021_2024`. The November 19 export above lives in
`data/raw/men2019_2024`, and its manifest still records the original SQL.

## November 13 modelling pilot

`pilot_manifest.sql` selects men's NCAA D1 Fall2025 played regular-duration matches,
up to three hash-selected matches per week, with both regulation periods and at
least 800 stored events. The saved manifest contains 40 matches and 69,765 events.
The manifest was frozen before conversion or model evaluation. Every match was
retrieved in 100-row pages ordered by event_id, using the 32 explicit fields in
`pilot_events.sql`. Each connector response was checked for errors/truncation;
concatenated rows were checked against expected_rows and unique event IDs.

Place the 40 per-match exports under `vaep/data/raw/men2025_pilot/` locally. The manifest records
dates, competition/season IDs, teams, scores for reconciliation, and expected counts.
Each event JSON records its source, extraction date, expected count, columns, and
rows. There were no database changes, API ingestion, or credential exports.

The SQL is for source reproduction; it does not guarantee a future database
snapshot will be identical. Input SHA-256 fingerprints in the output summary
identify the exact saved data used by this build. Do not use event_id export order
as chronology; the converter explicitly handles time and linked paired views.

## Original November 12 one-match extraction

Database: `wyscout_dev`; schema: `wyscout`. No ingestion or database writes.

`sample_events.sql` selects explicit source attributes for match 5726587. Run the
count first. Then fetch the event query with `LIMIT 150 OFFSET 0`, followed by
offsets 150, 300, ..., 1650. Preserve the ORDER BY clause. Inspect each connector
response for errors/truncation and concatenate rows only when schemas agree.
The recorded count is 1,733; twelve pages returned exactly 1,733 rows.

```sql
SELECT count(*) AS expected_rows
FROM wyscout_dev.wyscout.events
WHERE match_id = 5726587;
```

The JSON envelope records source, query date, expected_rows, columns, and rows.
IDs returned as strings are intentionally preserved. The database schema was
inspected via information_schema.columns before selecting dynamic event fields.
The result is a bounded sample, not a random sample of NCAA matches.

`sample_matches.sql` retrieves final scores only for reconciliation. Do not join
these final scores into an action-time model feature table.
