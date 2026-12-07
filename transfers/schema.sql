-- College transfer data (python -m transfers.run). Lives next to the wyscout schema in the same database.
-- player_transfer_links and the two views are rebuilt by transfers/match.py on every run.
CREATE SCHEMA IF NOT EXISTS transfers;

-- TopDrawerSoccer DI transfer tracker articles we have read (the site's article index only lists recent ones).
CREATE TABLE IF NOT EXISTS transfers.tds_trackers (
    article_id      BIGINT PRIMARY KEY,      -- the _aid<N> in the URL
    url             VARCHAR NOT NULL,
    title           VARCHAR,
    gender          VARCHAR,                 -- 'male' / 'female'
    published_date  DATE,
    first_seen      TIMESTAMP,
    last_scraped    TIMESTAMP,
    n_rows          INTEGER
);

-- One row per transfer in a tracker: confirmed moves (outgoing and incoming school known).
CREATE TABLE IF NOT EXISTS transfers.tds_transfers (
    source_id       VARCHAR PRIMARY KEY,     -- md5 of article_id|name|from|to
    article_id      BIGINT,
    gender          VARCHAR,
    position        VARCHAR,
    player_name     VARCHAR,
    from_school     VARCHAR,
    to_school       VARCHAR,
    from_url        VARCHAR,
    to_url          VARCHAR,
    player_url      VARCHAR,
    tracker_url     VARCHAR,
    tracker_title   VARCHAR,
    published_date  DATE,
    first_seen      TIMESTAMP,
    last_seen       TIMESTAMP
);

-- FieldLevel transfer portal announcements (soccer only): a player saying they are open to transfer. Unconfirmed.
CREATE TABLE IF NOT EXISTS transfers.fieldlevel_announcements (
    announcement_id BIGINT PRIMARY KEY,
    sport           VARCHAR,                 -- 'soccermen' / 'soccerwomen'
    gender          VARCHAR,
    url             VARCHAR,
    player_name     VARCHAR,
    position        VARCHAR,                 -- e.g. 'F, M'
    grad_year       INTEGER,                 -- high-school class
    committed       BOOLEAN,                 -- FieldLevel shows 'Committed' once the player has picked a school
    hometown        VARCHAR,
    posted_date     DATE,
    statement       VARCHAR,
    from_school     VARCHAR,
    from_org        VARCHAR,                 -- FieldLevel's organization slug for the school
    from_level      VARCHAR,                 -- e.g. 'NCAA D1', 'NAIA'
    from_location   VARCHAR,
    eligibility     VARCHAR,                 -- e.g. '2 years eligibility left'
    major           VARCHAR,
    first_seen      TIMESTAMP,
    scraped_at      TIMESTAMP,
    last_listed     TIMESTAMP
);

-- added after the first version of the table: when the announcement was last on the listing (gone = taken down)
ALTER TABLE transfers.fieldlevel_announcements ADD COLUMN IF NOT EXISTS last_listed TIMESTAMP;

-- Hand-made fixes for the player matching: source_id -> the right Wyscout player (player_id NULL = not in Wyscout).
CREATE TABLE IF NOT EXISTS transfers.player_transfer_overrides (
    source          VARCHAR NOT NULL,        -- 'tds' / 'fieldlevel'
    source_id       VARCHAR NOT NULL,        -- tds_transfers.source_id or the announcement_id as text
    player_id       BIGINT,
    note            VARCHAR,
    PRIMARY KEY (source, source_id)
);
