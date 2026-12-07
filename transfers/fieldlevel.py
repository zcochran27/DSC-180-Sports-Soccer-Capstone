"""FieldLevel transfer portal announcements (soccer): players saying they are open to transfer.

The pages are public but drawn by JavaScript, so they are rendered with Playwright (headless Chromium):
  - the listing  /app/portal-announcements?sportEnum=soccermen&page=N   (10 per page, newest first). Every run reads
    all of it (about 25 pages per gender): it gives the ids, whether each player has committed (the card says
    "Committed"), and which announcements are still up (last_listed);
  - each new announcement  /app/portal-announcements/<slug>/<sport>/<id>  is opened once for the full text.
Announcement ids are shared by every sport, so ids are only taken from the soccer listings. full=True opens every
listed announcement again (refreshes the text).
"""
import re
import time
from datetime import date, timedelta

import pandas as pd

BASE = "https://www.fieldlevel.com"
SPORTS = {"soccermen": "male", "soccerwomen": "female"}
PAUSE = 1.5                                     # seconds between page loads
COLUMNS = ["announcement_id", "sport", "gender", "url", "player_name", "position", "grad_year", "committed", "hometown",
           "posted_date", "statement", "from_school", "from_org", "from_level", "from_location", "eligibility", "major",
           "first_seen", "scraped_at", "last_listed"]

# For each announcement link on a listing page: its id and the text of its card (the box with "Transfer from").
CARDS_JS = """(sport) => {
  const out = [];
  for (const a of document.querySelectorAll('a[href*="/portal-announcements/"]')) {
    const parts = (a.getAttribute('href') || '').split('?')[0].split('/');
    if (parts.length < 2 || parts[parts.length - 2] !== sport) continue;
    const id = Number(parts[parts.length - 1]);
    if (!id) continue;
    let el = a;
    while (el && !(el.innerText || '').includes('Transfer from')) el = el.parentElement;
    out.push({ id, text: el ? el.innerText : '' });
  }
  return out;
}"""

ID_HREF = r"/app/portal-announcements/[^/\"?]+/{sport}/(\d+)"
BULLET = re.compile(r"\s+[•·•]\s+")
VIDEO_LINE = re.compile(r"^(\d{1,2}:\d{2}|\d+/\d+|Highlights|Game Footage|Skills|Full Game|Video)$", re.I)
HOMETOWN = re.compile(r"^[A-Za-z .'\-]+, [A-Z]{2}$")
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
                                      "dec"], start=1)}


def listing_url(sport, page):
    return f"{BASE}/app/portal-announcements?sportEnum={sport}&page={page}"


def detail_url(sport, announcement_id):
    return f"{BASE}/app/portal-announcements/x/{sport}/{announcement_id}"     # the slug is not checked


def ids_in(html, sport):
    return sorted({int(m) for m in re.findall(ID_HREF.format(sport=sport), html)}, reverse=True)


def parse_date(text, today):
    """'11/24/25', 'Dec 5', 'Yesterday', 'Today', '3h ago' -> date (relative to `today`)."""
    t = (text or "").strip().lower()
    if not t:
        return None
    if t == "today" or re.search(r"\d+\s*(m|min|mins|minutes?|h|hrs?|hours?)\s+ago|just now", t):
        return today
    if t == "yesterday":
        return today - timedelta(days=1)
    m = re.match(r"(\d+)\s*(d|days?)\s+ago", t)
    if m:
        return today - timedelta(days=int(m.group(1)))
    m = re.match(r"(\d{1,2})/(\d{1,2})/(\d{2,4})$", t)
    if m:
        y = int(m.group(3))
        return date(y + 2000 if y < 100 else y, int(m.group(1)), int(m.group(2)))
    m = re.match(r"([a-z]{3})[a-z]*\.? (\d{1,2})(?:, (\d{4}))?$", t)
    if m and m.group(1) in MONTHS:
        y = int(m.group(3)) if m.group(3) else today.year
        d = date(y, MONTHS[m.group(1)], int(m.group(2)))
        return d.replace(year=y - 1) if d > today and not m.group(3) else d
    return None


def parse_detail_text(text, today):
    """Fields of one announcement from the rendered page's text (body inner text). Returns a dict (empty if the
    page has no announcement)."""
    lines = [ln.strip() for ln in text.replace("\r", "").split("\n")]
    try:
        start = next(i for i, ln in enumerate(lines) if ln.lower() == "transfer portal announcement")
    except StopIteration:
        start = 0
    end = next((i for i, ln in enumerate(lines) if i > start and ln.lower().startswith("more transfer portal")),
               len(lines))
    body = [ln for ln in lines[start + 1:end]]
    head_i = next((i for i, ln in enumerate(body) if BULLET.search(ln) and not VIDEO_LINE.match(ln)), None)
    if head_i is None:
        return {}
    name, when = (BULLET.split(body[head_i], maxsplit=1) + [""])[:2]
    out = {"player_name": name.strip(), "posted_date": parse_date(when, today)}

    i = head_i + 1
    if i < len(body) and body[i].startswith("HS "):
        parts = BULLET.split(body[i])
        m = re.match(r"HS (\d{4})", parts[0])
        out["grad_year"] = int(m.group(1)) if m else None
        out["committed"] = any(p.lower() == "committed" for p in parts)
        out["position"] = next((p for p in parts[1:] if p.lower() != "committed" and "gpa" not in p.lower()), None)
        i += 1
    if i < len(body) and HOMETOWN.match(body[i]):
        out["hometown"] = body[i]
        i += 1

    try:
        from_i = next(j for j in range(i, len(body)) if body[j].lower() == "transfer from")
    except StopIteration:
        from_i = len(body)
    statement = "\n".join(body[i:from_i]).strip()
    out["statement"] = re.sub(r"\n{3,}", "\n\n", statement) or None

    tail = [ln for ln in body[from_i + 1:] if ln and ln.lower() != "share"]
    if tail:
        out["from_school"] = tail[0]
        rest = tail[1:]
        level = next((ln for ln in rest if re.match(r"^(NCAA|NAIA|NJCAA|CCCAA|USCAA|NCCAA|JUCO|D[123])", ln)), None)
        if level:
            m = re.match(r"^(.*?) in (.+)$", level)
            out["from_level"], out["from_location"] = (m.group(1), m.group(2)) if m else (level, None)
        out["eligibility"] = next((ln for ln in rest if "eligibility" in ln.lower()), None)
        major = [ln for ln in rest if ln not in (level, out["eligibility"])]
        out["major"] = None if not major or major[0].lower() == "no major entered" else major[0]
    return out


def org_from_html(html):
    """(organization slug, sport) of the 'Transfer from' school link."""
    m = re.search(r'href="/app/organization/([^/"]+)/([a-z]+)/', html)
    return (m.group(1), m.group(2)) if m else (None, None)


class Browser:
    """One headless Chromium page, reused for every load."""

    def __enter__(self):
        from playwright.sync_api import sync_playwright
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch()
        self.page = self._browser.new_page(user_agent="Mozilla/5.0 (compatible; college-soccer-research/1.0)")
        return self

    def __exit__(self, *exc):
        self._browser.close()
        self._pw.stop()

    def load(self, url, wait_for):
        self.page.goto(url, wait_until="domcontentloaded", timeout=45000)
        try:
            self.page.wait_for_selector(wait_for, timeout=20000)
        except Exception:                       # noqa: BLE001  (a page without the element is read as it is)
            pass
        self.page.wait_for_timeout(500)
        time.sleep(PAUSE)
        return self.page.content(), self.page.inner_text("body")


def card_committed(text):
    """True when a listing card's class line says "Committed" ("HS 2025 · Committed · F, M")."""
    for line in (text or "").split("\n"):
        line = line.strip()
        if line.startswith("HS ") or BULLET.search(line) and not VIDEO_LINE.match(line):
            if any(part.strip().lower() == "committed" for part in BULLET.split(line)):
                return True
    return False


def walk_listing(browser, sport, max_pages=200, say=print):
    """{announcement_id: committed} for every announcement on the soccer listing."""
    listed, page = {}, 1
    while page <= max_pages:
        browser.load(listing_url(sport, page), 'a[href*="/portal-announcements/"]')
        cards = browser.page.evaluate(CARDS_JS, sport)
        fresh = {c["id"]: card_committed(c["text"]) for c in cards if c["id"] not in listed}
        if not fresh:
            break
        listed |= fresh
        page += 1
    say(f"  fieldlevel {sport}: {page - 1} listing page(s), {len(listed)} announcements, "
        f"{sum(listed.values())} committed")
    return listed


def fetch(browser, sport, announcement_id, today):
    url = detail_url(sport, announcement_id)
    html, text = browser.load(url, "text=Transfer from")
    row = parse_detail_text(text, today)
    org, org_sport = org_from_html(html)
    own = re.search(rf'href="(/app/portal-announcements/[^/"?]+/[a-z]+/{announcement_id})"', html)
    row.update({"announcement_id": announcement_id, "sport": org_sport if org_sport in SPORTS else sport,
                "url": BASE + own.group(1) if own else url, "from_org": org})
    row["gender"] = SPORTS.get(row["sport"])
    return row


def scrape(con, full=False, say=print):
    """Read the soccer listings, open new announcements, and update every listed one's committed flag and
    last_listed. Returns the number of new rows."""
    from transfers import store
    known = {r[0] for r in con.execute("SELECT announcement_id FROM transfers.fieldlevel_announcements").fetchall()}
    now = store.now()
    today = now.date()
    rows, listed = [], {}
    with Browser() as browser:
        for sport in SPORTS:
            on_listing = walk_listing(browser, sport, say=say)
            listed |= on_listing
            todo = [i for i in on_listing if full or i not in known]
            say(f"  fieldlevel {sport}: opening {len(todo)} announcement(s)")
            for aid in todo:
                try:
                    row = fetch(browser, sport, aid, today)
                except Exception as e:          # noqa: BLE001  (one bad page should not stop the run)
                    say(f"  fieldlevel {aid}: failed ({e})")
                    continue
                if not row.get("player_name"):
                    say(f"  fieldlevel {aid}: no announcement on the page")
                    continue
                rows.append(row)
    new = 0
    if rows:
        frame = pd.DataFrame(rows).reindex(columns=COLUMNS)
        frame["first_seen"] = now
        frame["scraped_at"] = now
        frame["last_listed"] = now
        frame["grad_year"] = frame["grad_year"].astype("Int64")
        frame["committed"] = frame["committed"].astype("boolean")
        new = store.upsert(con, "fieldlevel_announcements", frame, ["announcement_id"])
    if listed:                                  # the listing is the up-to-date view of who has committed
        flags = pd.DataFrame({"announcement_id": list(listed), "committed": list(listed.values())})
        con.register("_listed", flags)
        try:
            con.execute("""UPDATE transfers.fieldlevel_announcements a
                           SET committed = l.committed, last_listed = ?
                           FROM _listed l WHERE a.announcement_id = l.announcement_id""", [now])
        finally:
            con.unregister("_listed")
    return new
