# Transfer news

Which Wyscout players are changing schools, from the **NCAA Transfer Portal** exports for D1 men's soccer (MSO) and
women's soccer (WSO). They are loaded into MotherDuck (schema `transfers`, same database as `wyscout`) and linked to
Wyscout `player_id`s. The coach dashboard shows them in the finder, on the profile, in similar players and on the
watchlist.

Each export has every portal entry since 2018-19: status (Incomplete / Signed / Matriculated / Withdrawn /
Reactivated), dates, OK to contact, grad transfer, eligibility window, athletic aid and the destination school
(`To Org ID`).

The public sites used before the portal (TopDrawerSoccer trackers, `tds.py`, and FieldLevel announcements,
`fieldlevel.py`) are no longer scraped or shown; their old tables are left in MotherDuck untouched.

## Loading an export

The export is compliance-system data about student-athletes (NCAA IDs, aid). **Never commit it**: the files go in
`data/transfer_portal/`, which is gitignored, and MotherDuck is where the team reads them. Tests use made-up rows.

1. Download the summary and details CSVs for each sport and save them as
   `data/transfer_portal/ncaa_transfer_portal_D1_<MSO|WSO>_<YYYY-MM-DD>.csv` and
   `..._D1_<MSO|WSO>_details_<YYYY-MM-DD>.csv`. When the portal gives the details in parts, combine them first:
   `python -c "from transfers import portal; import glob; portal.combine_parts(sorted(glob.glob('part*.csv')), 'data/transfer_portal/ncaa_transfer_portal_D1_WSO_details_<date>.csv')"`.
2. `python -m transfers.run --portal data/transfer_portal` loads the newest pair of each sport (upsert on the
   transfer id: statuses are updated, earlier entries kept) and re-runs the matching.
3. `python -m dashboard.export`.

Reading the files:
- **Sport filter:** the men's details name the sport and only `Men's Soccer` rows are kept (a few are football or
  cross country). The women's details leave it blank, so the summary's sport list decides.
- **Files downloaded apart:** a transfer in only one of the two files is kept. One only in the summary takes its
  name, school, status, dates, OK to contact and aid from the summary.
- **Dates:** `0026`-style years are read as 2026. Impossible notification dates (1924, 2203) are blanked in the
  typed table; the `*_raw_<mso|wso>` tables keep the files as written.
- **Schools:** the outgoing school is its name at the time (`fromInstitutionName`), with the current name as a
  fallback for matching.
- **Destinations:** named from `transfers.ncaa_orgs`, which holds both exports' own outgoing schools, plus
  `transfers/portal_org_names.csv` (org_id, name, division, conference) for schools outside D1 soccer. NCAA's
  directory API refuses scripts, so add names there by hand; until then the dashboard shows "NCAA org #<id>". The
  load prints how many destinations are unnamed.

Status on the dashboard: the player's **newest** portal entry, if they entered within 365 days. Matriculated =
confirmed, Signed = committed, Incomplete or Reactivated = in portal; Withdrawn gives no status. Older entries are
listed on the profile as history. Portal players not linked to Wyscout are listed in the finder as "not in
Wyscout" (dashboard id = minus their NCAA ID).

## Run

```
python -m transfers.run --portal data/transfer_portal   # after downloading new exports
python -m transfers.run                                 # only re-link (after a Wyscout update or an override)
python -m dashboard.export                              # put the result in the dashboard
```

`.github/workflows/transfers.yml` runs `python -m transfers.run` (re-linking only: the exports are never in the
repo) every day at 14:00 UTC, and can be started by hand. It needs the repository secret **`MOTHERDUCK_TOKEN`**;
the repository variable `MOTHERDUCK_DB` is optional (default `wyscout_dev`). Run the export to refresh the dashboard.

## Hometowns

The portal export has no hometown, so `hometowns.py` reads it off the outgoing school's public roster page, men's and
women's. A 2026-27 portal entry was made after the Fall 2026 season, so the player is on that school's 2026 (or 2025)
roster, which almost every school lists with hometown and high school.

```
python -m transfers.hometowns sites      # once, and when a school's site changes: school -> site -> roster slug
python -m transfers.hometowns scrape     # the last three portal years (--all-years for every year), then link
python -m transfers.hometowns missing    # current portal players with no hometown, by school
python -m transfers.hometowns set <NCAA ID> "Cleveland, Ohio" --note <url>     # one found by hand
python -m transfers.run && python -m dashboard.export                           # put them on the dashboard
```

- **Sites:** Wikidata's NCAA D1 athletics programs and their websites, matched on the university's name and aliases.
  `athletics_sites.csv` (committed: school sites only, no player data) overrides it: a site, a roster slug
  (`soc`), a URL template (`.../roster/?season={yy}`, `{y}` = 2024, `{yy}` = 2024-25), or `none`.
- **Rosters**, first that lists players: SIDEARM's JSON API (`/api/v2/Rosters/bySport/<slug>?season=<year>`), then
  the roster page (`/roster`, `/roster/<year>`, `/roster/season/<year>`, ...) read as SIDEARM cards, Nuxt page data
  (WMT and new SIDEARM sites), a `"players": [...]` script, or a table with a Hometown column. Past seasons are read
  once; the current one on every run. A team's seasons stop once all its portal players are found.
- **Matching:** within the outgoing school and sport, with `match.py`'s name rules; the newest entry wins.
- **By hand:** players the rosters miss go in `transfers.hometown_overrides` (MotherDuck, not the repo: a list of
  portal NCAA IDs or names must not be public). Harvard's and Bradley's sites refuse scripts some or all of the time.
- **Places:** `home_state` is a US state code from AP / postal / full names ("Calif.", "CA", "California");
  others get `home_country` ("Canada" for provinces). The finder's Home state filter uses them.

## Tables (`transfers.`)

| Table | Key | Contents |
|---|---|---|
| `portal_transfers` | `transfer_id` | NCAA Transfer Portal entries, men's and women's (`gender`, `sport_code`), every column of both CSVs, typed |
| `portal_summary_raw_<mso\|wso>`, `portal_details_raw_<mso\|wso>` | | Each sport's latest export as written (text) |
| `ncaa_orgs` | `org_id` | NCAA org id -> school name, for the portal's destination schools |
| `player_transfer_overrides` | `source, source_id` | Hand fixes: the right `player_id` for an entry (NULL = not in Wyscout) |
| `player_transfer_links` | `source, source_id` | Rebuilt every run: each entry's matched `player_id`, school team ids, method and score |
| `player_transfer_events` (view) | | Linked portal entries with every portal column, schools and crests |
| `portal_unlinked_events` (view) | | Portal entries of players not linked to Wyscout, by NCAA ID |
| `athletics_sites` | `org_id` | Each portal school's athletics site and men's / women's roster slug (Wikidata + `athletics_sites.csv`) |
| `roster_pages`, `roster_players` | `org_id, sport_code, season` (+ `name_key`) | Roster seasons read from the school sites, and their players' hometown, high school, previous school |
| `hometown_overrides` | `ncaa_id` | Hometowns found by hand (`hometowns set`) |
| `portal_hometowns` | `ncaa_id` | Rebuilt by `hometowns link`: one hometown per portal player, with `home_state` (US code) and `home_country` |
| `player_transfer_status` (view) | `player_id` | Status from the newest portal entry (see above) and its OK to contact |
| `tds_*`, `fieldlevel_announcements` | | The old public-site scrapes, no longer updated or used |

## Matching

`match.py` links an entry to a player in this order: an override; a player of the same gender who played for the
outgoing **or** incoming school in the last three seasons with the same name (accents, punctuation, Jr. ignored);
the same school with a similar name (similarity ≥ 0.85, or same last name and first initial, and clearly the best);
when the outgoing school is a D1 program (a conference member in `wyscout.team_seasons`), a player on its Wyscout
roster who has no recruiting-table rows (`roster+exact` / `roster+fuzzy`; the dashboard lists them as "no data
available"); when the school is not a Wyscout team but the source says it is D1, the only recent player with that name. On the same school, a name whose words all appear in the other one also matches
(`team+subset` / `roster+subset`): the portal's legal names against Wyscout's playing names, e.g. two surnames
("Mateo Lorca Ibarra" / "Mateo Lorca"), a second given name, a short first name ("Maxi" / "Maximiliano"), a
nickname (`NICKNAMES` in `match.py`) or first and last name swapped; at least one exact 4+ letter word other than the
first must be shared. A portal entry whose NCAA ID has another matched entry gets the same player (`ncaa_id`). Anything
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
