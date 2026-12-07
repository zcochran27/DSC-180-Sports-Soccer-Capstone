# Transfer news

Which Wyscout players are changing schools. Two sources are scraped into MotherDuck (schema `transfers`, same
database as `wyscout`) and linked to Wyscout `player_id`s. The coach dashboard shows them in the finder and on the
profile.

| Source | What it says | How it is read |
|---|---|---|
| [TopDrawerSoccer](https://www.topdrawersoccer.com/search/articles) men's and women's **DI Transfer Tracker** articles | **Confirmed** transfers: name, position, outgoing and incoming school | Static HTML (`requests` + BeautifulSoup). Trackers are found on the article index; every tracker seen once is read again on later runs, because the index only lists recent articles. |
| [FieldLevel transfer portal announcements](https://www.fieldlevel.com/app/portal-announcements?sportEnum=soccermen) (men's and women's soccer) | **Unconfirmed**: the player says they are open to transfer, with their school, level, eligibility left and a statement | Public pages drawn by JavaScript, rendered with Playwright (headless Chromium). Every run reads the whole soccer listing (about 25 pages per gender): it gives the ids (shared with other sports), each player's "Committed" flag and which announcements are still up (`last_listed`). Each new announcement is opened once for the full text. |

Both scrapers wait between requests (1 s and 1.5 s) and only fetch what is new, apart from the tracker articles.

## Run

```
pip install -r requirements-transfers.txt
python -m playwright install chromium
python -m transfers.run --full          # also reopen every listed announcement (refresh the text, ~20 minutes)
python -m transfers.run                 # daily: trackers + listing + new announcements + matching (~5 minutes)
python -m transfers.run --skip-fieldlevel
python -m transfers.run --match-only    # after adding an override
python -m dashboard.export              # put the result in the dashboard
```

`.github/workflows/transfers.yml` runs `python -m transfers.run` every day at 14:00 UTC, and can be started by hand
(Actions → transfers → Run workflow, tick "full" for a backfill). It needs the repository secret
**`MOTHERDUCK_TOKEN`** (Settings → Secrets and variables → Actions); the repository variable `MOTHERDUCK_DB` is
optional (default `wyscout_dev`). The job only updates MotherDuck: run the export to refresh the dashboard.

## Tables (`transfers.`)

| Table | Key | Contents |
|---|---|---|
| `tds_trackers` | `article_id` | Tracker articles read, with title, gender, date, rows |
| `tds_transfers` | `source_id` | One row per tracker entry; rows a tracker no longer lists are deleted |
| `fieldlevel_announcements` | `announcement_id` | One row per soccer announcement |
| `player_transfer_overrides` | `source, source_id` | Hand fixes: the right `player_id` for an entry (NULL = not in Wyscout) |
| `player_transfer_links` | `source, source_id` | Rebuilt every run: each entry's matched `player_id`, school team ids, method and score |
| `player_transfer_events` (view) | | Matched entries with source, dates, schools, crests, link and statement |
| `player_transfer_status` (view) | `player_id` | Strongest news first: `confirmed` (on a tracker), `committed` (FieldLevel shows a commitment), `portal` (announcement still up, not committed). FieldLevel news older than 365 days or taken down gives no status |

## Matching

`match.py` links an entry to a player in this order: an override; a player of the same gender who played for the
outgoing **or** incoming school in the last three seasons with the same name (accents, punctuation, Jr. ignored);
the same school with a similar name (similarity ≥ 0.85, or same last name and first initial, and clearly the best);
when the outgoing school is a D1 program (a conference member in `wyscout.team_seasons`), a player on its Wyscout
roster who has no recruiting-table rows (`roster+exact` / `roster+fuzzy`; the dashboard lists them as "no data
available"); when the school is not a Wyscout team but the source says it is D1, the only recent player with that name. Anything
else stays `unmatched` (`player_id` NULL). Most unmatched entries come from non-D1 schools, whose players are not
in Wyscout.

School names go through `schools.py`, which ratings/ also uses (`normalize`, `match_teams`). It compares against
the Wyscout team name and official name; add to `ALIASES` or `FULL_NAMES` when a school does not match.

To fix a wrong or missing match:

```sql
INSERT OR REPLACE INTO transfers.player_transfer_overrides VALUES ('tds', '<source_id>', <player_id>, 'why');
-- then: python -m transfers.run --match-only
```

Review the weaker matches with
`SELECT * FROM transfers.player_transfer_links WHERE match_method NOT IN ('team+exact') ORDER BY match_method`.

Tests: `python -m pytest transfers/tests` (parsing and matching on small fixtures; no network or database).
