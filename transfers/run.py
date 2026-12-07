"""Scrape transfer news and link it to Wyscout players: python -m transfers.run

    python -m transfers.run                     daily: TopDrawerSoccer trackers + new FieldLevel announcements + matching
    python -m transfers.run --skip-fieldlevel   TopDrawerSoccer only (no browser needed)
    python -m transfers.run --full              read every FieldLevel listing page (first run / backfill)
    python -m transfers.run --match-only        only rebuild the player links (e.g. after adding an override)

Needs MOTHERDUCK_TOKEN (and MOTHERDUCK_DB, default wyscout_dev) in the environment or .env. FieldLevel needs
Playwright's Chromium: python -m playwright install chromium
"""
import argparse

from transfers import match, store


def run(skip_fieldlevel=False, full=False, match_only=False, con=None, say=print):
    con = con or store.connect()
    store.ensure_schema(con)
    if not match_only:
        from transfers import tds
        say("TopDrawerSoccer trackers ...")
        say(f"  {tds.scrape(con, say=say)} new transfers")
        if not skip_fieldlevel:
            from transfers import fieldlevel
            say("FieldLevel announcements ...")
            say(f"  {fieldlevel.scrape(con, full=full, say=say)} new announcements")
    say("matching to Wyscout players ...")
    links = match.run(con, say=say)
    matched = links["player_id"].notna()
    say(f"done: {matched.sum()} of {len(links)} entries linked to a player")
    return links


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-fieldlevel", action="store_true")
    parser.add_argument("--full", action="store_true", help="read every FieldLevel listing page")
    parser.add_argument("--match-only", action="store_true")
    args = parser.parse_args()
    run(skip_fieldlevel=args.skip_fieldlevel, full=args.full, match_only=args.match_only)


if __name__ == "__main__":
    main()
