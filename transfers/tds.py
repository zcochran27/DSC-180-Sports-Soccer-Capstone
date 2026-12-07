"""TopDrawerSoccer DI transfer trackers: confirmed transfers with the outgoing and incoming school.

Each tracker is one article with a table "Name | Outgoing College | Incoming College", where the name starts with
the position ("F Ryan Farr"). Trackers are found on the article index; the index only lists recent articles, so
every tracker seen before (transfers.tds_trackers) is read again too, and SEEDS lists known ones.
"""
import hashlib
import re
import time
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE = "https://www.topdrawersoccer.com"
INDEX = f"{BASE}/search/articles"
SEEDS = [
    f"{BASE}/college-soccer-articles/mens-di-transfer-tracker:-winter-2026_aid56680",
    f"{BASE}/college-soccer-articles/womens-di-transfer-tracker:-winter-2026_aid56681",
]
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; college-soccer-research/1.0)"}
PAUSE = 1.0                                     # seconds between requests

TRACKER_HREF = re.compile(r"/college-soccer-articles/(mens|womens)-di-transfer-tracker[^\"]*?_aid(\d+)$", re.I)
POSITIONS = {"F", "M", "D", "GK", "MF", "DF", "FW", "W", "CB", "FB", "LB", "RB", "CM", "DM", "AM", "ST", "WB", "MID",
             "DEF", "FWD"}
TRACKER_COLUMNS = ["article_id", "url", "title", "gender", "published_date", "first_seen", "last_scraped", "n_rows"]


def get(url, session=None):
    r = (session or requests).get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    time.sleep(PAUSE)
    return r.text


def article_id(url):
    m = re.search(r"_aid(\d+)", url)
    return int(m.group(1)) if m else None


def gender_of(text):
    return "female" if re.search(r"women", text, re.I) else "male"


def find_trackers(index_html):
    """{article_id: url} of the DI transfer trackers linked from the article index."""
    soup = BeautifulSoup(index_html, "html.parser")
    found = {}
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not TRACKER_HREF.search(href):
            continue
        aid = article_id(href)
        # the index links some articles twice, once with a space instead of ':'; keep the one with text
        if aid not in found or a.get_text(strip=True):
            found[aid] = urljoin(BASE, href)
    return found


def clean(text):
    return re.sub(r"\s+", " ", (text or "").replace("\xa0", " ")).strip()


def split_position(cell):
    """'GK Cal L'Hommedieu' -> ('GK', "Cal L'Hommedieu"); a first word that is not a position stays in the name."""
    words = clean(cell).split(" ")
    first = words[0].upper().rstrip(".") if words else ""
    if len(words) > 1 and all(part in POSITIONS for part in first.split("/")):
        return first, " ".join(words[1:])
    return None, " ".join(words)


def school_name(cell):
    """School text without the '(w)' marker TDS adds to some women's schools."""
    return re.sub(r"\s*\(w\)\s*$", "", clean(cell.get_text(" ")), flags=re.I) or None


def link(cell):
    a = cell.find("a", href=True)
    return urljoin(BASE, a["href"]) if a else None


def parse_date(text):
    try:
        return pd.to_datetime(clean(text), format="%B %d, %Y").date()
    except (ValueError, TypeError):
        return None


def parse_tracker(html, url):
    """(tracker info dict, DataFrame of transfers) from one tracker article."""
    soup = BeautifulSoup(html, "html.parser")
    h1 = soup.find("h1", class_="title-context")
    title = clean(h1.get_text()) if h1 else None
    date_el = soup.select_one(".date span")
    info = {"article_id": article_id(url), "url": url, "title": title,
            "gender": gender_of(title or url), "published_date": parse_date(date_el.get_text()) if date_el else None}

    rows = []
    for table in soup.find_all("table"):
        trs = table.find_all("tr")
        if not trs:
            continue
        head = [clean(td.get_text()).lower() for td in trs[0].find_all(["td", "th"])]
        if not (head and head[0] == "name" and any("outgoing" in h for h in head)):
            continue
        out_i = next(i for i, h in enumerate(head) if "outgoing" in h)
        in_i = next((i for i, h in enumerate(head) if "incoming" in h), None)
        for tr in trs[1:]:
            cells = tr.find_all(["td", "th"])
            if len(cells) <= out_i or not clean(cells[0].get_text()):
                continue
            position, name = split_position(cells[0].get_text(" "))
            to_cell = cells[in_i] if in_i is not None and len(cells) > in_i else None
            rows.append({
                "position": position, "player_name": name,
                "from_school": school_name(cells[out_i]), "to_school": school_name(to_cell) if to_cell else None,
                "from_url": link(cells[out_i]), "to_url": link(to_cell) if to_cell else None,
                "player_url": link(cells[0]),
            })
    frame = pd.DataFrame(rows, columns=["position", "player_name", "from_school", "to_school", "from_url", "to_url",
                                        "player_url"])
    frame.insert(0, "article_id", info["article_id"])
    frame.insert(1, "gender", info["gender"])
    frame["tracker_url"] = url
    frame["tracker_title"] = title
    frame["published_date"] = info["published_date"]
    frame.insert(0, "source_id", [source_id(info["article_id"], r) for r in frame.itertuples()])
    return info, frame


def source_id(aid, row):
    text = "|".join(str(x or "").lower() for x in (aid, row.player_name, row.from_school, row.to_school))
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def scrape(con, say=print):
    """Read every known tracker, upsert its rows, and drop rows a tracker no longer lists. Returns new-row count."""
    from transfers import store
    session = requests.Session()
    known = dict(con.execute("SELECT article_id, url FROM transfers.tds_trackers").fetchall())
    urls = {article_id(u): u for u in SEEDS} | known
    try:
        for aid, url in find_trackers(get(INDEX, session)).items():
            urls.setdefault(aid, url)
    except requests.RequestException as e:
        say(f"  tds: article index failed ({e}); reading known trackers only")
    now = store.now()
    new = 0
    for aid, url in sorted(urls.items()):
        try:
            info, frame = parse_tracker(get(url, session), url)
        except requests.RequestException as e:
            say(f"  tds: {url} failed ({e})")
            continue
        if frame.empty:
            say(f"  tds: no transfer table in {url}")
            continue
        frame["first_seen"] = now
        frame["last_seen"] = now
        new += store.upsert(con, "tds_transfers", frame, ["source_id"])
        # the tracker is the source of truth: rows it no longer lists (corrected names, removed entries) go
        con.execute("DELETE FROM transfers.tds_transfers WHERE article_id = ? AND last_seen < ?", [aid, now])
        tracker = pd.DataFrame([{**info, "first_seen": now, "last_scraped": now, "n_rows": len(frame)}])
        store.upsert(con, "tds_trackers", tracker[TRACKER_COLUMNS], ["article_id"])
        say(f"  tds: {info['title']}: {len(frame)} rows")
    return new
