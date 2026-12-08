"""Load NCAA Transfer Portal exports and link them to Wyscout players: python -m transfers.run

    python -m transfers.run --portal data/transfer_portal
                                  load the newest men's and women's export in the folder, then rebuild the links
    python -m transfers.run       only rebuild the player links (after a Wyscout update or a new override)

Needs MOTHERDUCK_TOKEN (and MOTHERDUCK_DB, default wyscout_dev) in the environment or .env.
"""
import argparse

from transfers import match, store


def run(portal_dir=None, con=None, say=print):
    con = con or store.connect()
    store.ensure_schema(con)
    if portal_dir:
        from transfers import portal
        portal.load_folder(con, portal_dir, say=say)
    say("matching to Wyscout players ...")
    links = match.run(con, say=say)
    matched = links["player_id"].notna()
    say(f"done: {matched.sum()} of {len(links)} entries linked to a player")
    return links


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--portal", metavar="DIR", help="load the newest NCAA Transfer Portal exports in DIR first")
    parser.add_argument("--match-only", action="store_true", help="the default; kept so older commands still work")
    args = parser.parse_args()
    run(portal_dir=args.portal)


if __name__ == "__main__":
    main()
