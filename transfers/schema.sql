-- College transfer data: NCAA Transfer Portal exports (python -m transfers.run --portal ...). Same database as wyscout.
-- player_transfer_links and the two views are rebuilt by transfers/match.py on every run.
CREATE SCHEMA IF NOT EXISTS transfers;

-- Hand-made fixes for the player matching: source_id -> the right Wyscout player (player_id NULL = not in Wyscout).
CREATE TABLE IF NOT EXISTS transfers.player_transfer_overrides (
    source          VARCHAR NOT NULL,        -- 'portal'
    source_id       VARCHAR NOT NULL,        -- portal_transfers.transfer_id as text
    player_id       BIGINT,
    note            VARCHAR,
    PRIMARY KEY (source, source_id)
);

-- NCAA Transfer Portal exports, D1 men's and women's soccer (python -m transfers.portal data/transfer_portal; transfers/portal.py).
-- One row per portal entry; a player who entered more than once has one row per entry (same ncaa_id).
-- Compliance-system data about student-athletes: the CSVs stay out of git (data/transfer_portal/ is ignored).
CREATE TABLE IF NOT EXISTS transfers.portal_transfers (
    transfer_id             BIGINT PRIMARY KEY,
    ncaa_id                 BIGINT,
    first_name              VARCHAR,
    last_name               VARCHAR,
    portal_year             VARCHAR,                 -- '2026-27'
    institution_name        VARCHAR,                 -- outgoing school, its current name
    from_school             VARCHAR,                 -- outgoing school, its name at the time
    from_org_id             BIGINT,                  -- NCAA org id of the outgoing school
    conference              VARCHAR,                 -- outgoing conference at the time
    conf_id                 BIGINT,
    division                BIGINT,
    status_code             VARCHAR,                 -- INC / SIG / MAT / WTH
    portal_status           VARCHAR,                 -- Incomplete / Signed / Matriculated / Withdrawn
    status                  VARCHAR,                 -- portal / committed / confirmed / withdrawn (dashboard)
    date_entered            DATE,
    last_updated            DATE,
    initiated_at            TIMESTAMP,
    created_at              TIMESTAMP,
    updated_at              TIMESTAMP,
    notification_date       DATE,
    ok_to_contact           BOOLEAN,
    contact_restrictions    BOOLEAN,
    grad_transfer           BOOLEAN,
    expected_graduation     DATE,
    postgraduate            BOOLEAN,
    eligibility_model       VARCHAR,                 -- AGE / OLD / NA
    eligibility_start       VARCHAR,                 -- 'Fall 2025'
    eligibility_end         VARCHAR,
    receiving_aid           BOOLEAN,
    aid_cancelled_code      VARCHAR,
    previously_attended_4yr BOOLEAN,
    transferred_in_4yr      BOOLEAN,
    recruited               BOOLEAN,
    prior_exception         BOOLEAN,
    exception_type          VARCHAR,
    exception_date          DATE,
    app_postseason_ban      BOOLEAN,
    tracer_status           VARCHAR,
    tracer_only_request     BOOLEAN,
    multiple_transfers      BOOLEAN,
    to_org_id               BIGINT,                  -- NCAA org id of the school the player enrolled at
    matriculated_at         TIMESTAMP,
    matriculated_year       VARCHAR,
    mat_enrolled_full_time  BOOLEAN,
    mat_receiving_aid       BOOLEAN,
    sport                   VARCHAR,
    sports_registered       VARCHAR,
    designated_sa_sports    VARCHAR,
    snapshot_date           DATE,                    -- the export this row was last read from
    first_seen              TIMESTAMP,
    last_seen               TIMESTAMP
);

-- NCAA org id -> school name (rebuilt on every portal load): the export's own outgoing schools, plus
-- transfers/portal_org_names.csv for destinations outside D1 men's soccer.
CREATE TABLE IF NOT EXISTS transfers.ncaa_orgs (
    org_id      BIGINT PRIMARY KEY,
    name        VARCHAR,
    division    VARCHAR,
    conference  VARCHAR,
    source      VARCHAR
);

-- added when the women's export arrived (both sports in one table)
ALTER TABLE transfers.portal_transfers ADD COLUMN IF NOT EXISTS gender VARCHAR;       -- 'male' / 'female'
ALTER TABLE transfers.portal_transfers ADD COLUMN IF NOT EXISTS sport_code VARCHAR;   -- 'MSO' / 'WSO'
