# Coach recruiting dashboard

A React app for coaches, built on the recruiting table (`gold_stats/`) and the archetypes (`player_archetypes/`).
It focuses on **Fall 2026** players; 2025 rows are included so last year's players can be similar-player
references. Five tabs:

| Tab | What it shows |
|---|---|
| Player finder | Filters, in a sidebar that can be hidden to widen the table (transfer status: in portal / committed / confirmed transfer, none picked = everyone; players carry the matching tag in the table, and with a status picked, transfer players without enough minutes for stats are listed under the table as "no data available"; season, position group, offense / defense / passing archetype, minutes, height, estimated seasons, conference, name) and a sortable table of the position group's category scores plus opponent strength (the average rating of the teams faced, as a percentile of that season's D1 teams) (hover for the stats behind each), or switch to one category's stats as columns. CSV export with the scores and every stat. |
| Similar players | Pick a reference player (search, or ★ from the watchlist), then rank players of the same position group in one of two modes. **Playing style**: similarity in archetype space, with Ignore / Low / Med / High weights for offense, defense and passing. **Quality**: match = 100 − the weighted average gap between the two players' index scores, with a weight per index and an option to keep only players scoring at least as high; works for keepers too. |
| Profile | Bio (photo, team, conference, height, weight, foot, age, opponent strength), transfer news (confirmed move or portal announcement, with the source link and the player's statement), archetypes, category radar (the 5 category scores; keepers: their 8 stats; optional comparison player), one card per category with its stats plus style (pass, dribble and duel risk scores, risky-pass share, share of actions per phase), VAEP percentile by season. |
| Watchlist | Players starred (☆) in the finder or on a profile, kept in the browser, grouped by position with their category scores; tick two for a side-by-side comparison (overlaid radar, each category's stats as paired percentile bars). Players from different positions can be compared on the stats they share, with a warning that each is ranked within their own position. |
| Event types | One player's events by event cluster, drawn like the archetype viewer: a pitch per event type, size = share, colour = more / less than the group (or the player's archetypes), plus most above / below and pass style. |
| Definitions | How the five indexes are built and each position's index weights (tier, stability, weight per stat); what VAEP is; the archetype explorer (the archetypes of a gender × group × dimension as in the archetype viewer, and the 2026 players in each); a searchable glossary of every stat. |

## How it works

`python -m dashboard.export` reads MotherDuck and the archetype caches and writes static JSON to
`web/public/data/`; the React app (`web/`) only reads those files. The database token never reaches the browser,
and the built app is plain static files that can go on any static host.

| File | Role |
|---|---|
| `stat_groups.py` | The stats shown, their direction (higher / lower is better / style) and the 3-5 stats of each category per position group, with how they were chosen. **Change this file to change what coaches see.** |
| `players.py` | Gold rows with bio, team, conference; percentiles and category scores |
| `similarity.py` | Archetype-space feature vectors for the similar-players search |
| `events.py` | Event-type shares per player-season, group and archetype averages; the archetype viewer's panels |
| `export.py` | Writes every JSON file |
| `web/` | Vite + React + TypeScript app (`src/tabs/` one file per tab, `src/components/` radar, pitch, bars) |

**Percentiles.** Each stat is ranked within gender × position group against a fixed reference pool: 2021-2025
seasons with at least 900 minutes. Stats where less is better (turnover %, lost duels that led to a chance) are flipped, so a high percentile is always good. Percentiles are rounded down, so 100 means at or above
every pool season.

**Categories (the five indexes).** Buildup, Chance creation, Finishing, Defending and Dribbling (keepers: Buildup and
Goalkeeping), each with the stats the coaching staff chose for that position group (`stat_groups.py`). For each
player-season:

1. Every stat is ranked against the reference pool of the same gender and position group (2021-2025, 900+ minutes)
   and turned into a percentile; lower-is-better stats (turnover %, lost duels that led to a chance) are flipped.
2. The category score is a weighted mean of those percentiles, rounded down. Each stat's weight is its coach tier
   (3 core, 2 supporting, 1 minor, 0 not in the score) x a stability factor (1 if the player's value predicts
   next season's at r >= 0.45, 0.6 from 0.25, 0.3 below) / (1 + 0.5 x the number of near-duplicate stats in the
   index, rank r > 0.6), normalised per index. Tiers are in `stat_groups.TIERS`; the weights are computed from
   the reference pool at export (`players.index_weights`) and shown next to each stat on the profile. A stat that is missing
   for the player (e.g. too few dribbles for a success %) is left out of the mean rather than counted as zero.
3. Style stats (pass, dribble and defensive-duel risk scores, risky-pass share, the share of passes / dribbles / defensive duels in each phase)
   describe how a player plays, not how well, so they are shown on the profile but are not in the score.

Because a score averages several percentiles, scores spread less than single stats: 70+ is strong across the whole
category. Derived ratios (shots on target %, dribble success %, risky-pass share, phase shares) are computed from the
adjusted per-90 columns and are null below a minimum count (5 shots, 10 dribbles, 50 passes, 30 passes / 10 dribbles
/ 10 duels for the phase shares).

**Adjusted vs raw.** The toggle in the top bar switches every tab between adjusted values (the gold `final_`
columns: context-adjusted, with the low-minute ridge estimate for 150-750 minute seasons) and raw values (`raw_`:
as recorded). Percentiles and category scores are computed separately for each version, each against its own values
for the same reference pool, so a raw percentile ranks a raw value against raw values.

**Similarity.** Per dimension, the same weighted z-scored features the archetype K-means uses
(`player_archetypes/assign.py::assign`: per-90 volumes and event-cluster shares, scaled with the fit rows' mean and
sd and the fit's column weights). Distance is Euclidean; similarity = 100 × max(0, 1 − d / d99), where d99 is the
99th percentile of distances between random pairs of fit rows. Overall = the coach-weighted mean. Comparisons stay
within one position group because each group has its own event clusters. Goalkeepers have no archetypes.

**Event types.** Shares are the player's actual shares of each event type per cluster (event types with fewer than 5
events are marked). The comparison is the mean over the fit rows (2021-2025, at least 270 minutes in the group),
the same average the archetype viewer uses, or the mean of the player's own archetype in that dimension.

**Player information.** From `wyscout.players`. Coverage for 2026 is partial: real photos about 27% (Wyscout's
default silhouette is treated as no photo and shows initials), height about 60%, weight 39% for men and almost none
for women, birth date 22-36%, foot under 5%. Missing values show as "—". Conference = the team's Fall
competition in that year, leaving out cups, tournaments and non-conference matches (147 2026 players have none).

## Setup

1. Python: the root README's setup (`.env` with `MOTHERDUCK_TOKEN`). The archetype caches must exist: run
   `gold_stats/notebooks/03_archetypes.ipynb` first (it writes `player_archetypes/results/archetype_refs.pkl`
   and the 2026 event clusters), and `player_archetypes/notebooks/player_data.ipynb` for the event caches.
2. Node.js 20 or later (`winget install OpenJS.NodeJS.LTS` on Windows), for the web app.

## How to run

From the repo root:

    python -m dashboard.export          # ~2 minutes; writes dashboard/web/public/data/ (about 40 MB)
    cd dashboard/web
    npm install
    npm run dev                         # http://localhost:5173

`npm run build` type-checks and writes the static site to `web/dist/`, data files included. Serve
`dist/` with any static host; the data files compress well (enable gzip / brotli).

The exported data is Wyscout data: `web/public/data/` and `web/dist/` are in `.gitignore`. Share the built site
only with people allowed to see the data.

## Hosting on Cloudflare Pages (behind a login)

The site is hosted on Cloudflare Pages, with Cloudflare Access in front of it so only the email addresses
you allow can open it. Both are free for up to 50 users. GitHub Pages would make the data public, so it
isn't used. Deploys run from your machine, because the export needs the local `player_archetypes/results/`.

**One-time setup.** Do these steps in this order. The login has to be in place before any data is uploaded.

1. Sign in to Cloudflare from `dashboard/web`: `npx wrangler login` (opens a browser).
2. Create the empty project. No files are uploaded yet:

       npx wrangler pages project create recruiting-dashboard --production-branch main --force

   It prints the site's address, `https://recruiting-dashboard.pages.dev`, or that name with a suffix if
   it's taken. The project name stays `recruiting-dashboard`, so use the address from this step
   below. `--force` keeps it on classic Pages; new wrangler versions otherwise try to make a Worker.
3. In the Cloudflare dashboard, open **Zero Trust**. The first time, pick a team name and the Free plan.
   Then go to **Access → Applications → Add an application → Self-hosted** and set:
   - Application domains: `recruiting-dashboard.pages.dev` and `*.recruiting-dashboard.pages.dev`.
     The second covers preview deployments.
   - Policy: action **Allow**. Include either **Emails** (list the people) or **Emails ending in**
     (e.g. your school's domain).
   - Login method: **One-time PIN**. Visitors get a code by email, so they need no account.
4. Open the address in a private window. You should see Cloudflare's login page, not a 404 or the app.
5. Deploy: `npm run deploy`.

**Updating the site.** Re-run `python -m dashboard.export`, then `npm run deploy` from `dashboard/web`.
Each deploy builds the app and uploads `dist/`. To let someone else in, edit the Access policy. No
redeploy is needed.

**Shared watchlist.** On the hosted site the watchlist is one list for the whole team. It's stored in a
Cloudflare D1 database (`recruiting-dashboard`) and served by `web/functions/api/watchlist.ts`, and each star
records the email of whoever added it. Locally (`npm run dev`) there is no backend, so the watchlist stays in
the browser as before. The first time someone opens the hosted site, their browser's old stars are copied
into the team list. The table is created by `web/migrations/`. On a new Cloudflare account, create the
database with `npx wrangler d1 create recruiting-dashboard`, put its id in `wrangler.toml`, then run
`npx wrangler d1 migrations apply recruiting-dashboard --remote`.

Limits: Cloudflare Pages accepts files of at most 25 MiB. The biggest data file, `players_female.json`,
is about 21 MB now. If an export grows past the limit, the deploy fails and names the file.

Tests: `python -m pytest dashboard/tests` (the export checks are skipped until the export has run).
