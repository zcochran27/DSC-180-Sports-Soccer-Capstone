-- The team's shared watchlist: one row per starred player-season.
CREATE TABLE IF NOT EXISTS watchlist (
    player_key TEXT PRIMARY KEY,   -- "<player_id>_<year>", the dashboard's Player.key
    added_by   TEXT,               -- email of whoever starred it (from the Cloudflare Access login)
    added_at   TEXT NOT NULL       -- ISO timestamp
);
