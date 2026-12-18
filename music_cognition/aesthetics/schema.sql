-- Ombre Musical Cognition Engine — aesthetics module schema (SQLite)
-- Model-independent: nothing here stores raw model output or embeddings.
-- Observations are in canonical descriptor space with provenance, so a new
-- audio model only adds new rows; taste state never needs rebuilding.

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- A track as known to this module. `external_ref` links to module 5
-- (fingerprint / similarity / long-term music memory) without depending on it.
CREATE TABLE IF NOT EXISTS tracks (
    track_id     TEXT PRIMARY KEY,
    title        TEXT DEFAULT '',
    artist       TEXT DEFAULT '',
    external_ref TEXT DEFAULT '',
    created_at   TEXT NOT NULL
);

-- Evidence. layer is 'detected' (signal processing) or 'inferred' (model).
-- Never 'subjective': the engine's own opinions are in `judgments`.
CREATE TABLE IF NOT EXISTS observations (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id       TEXT NOT NULL REFERENCES tracks(track_id),
    descriptor     TEXT NOT NULL,
    value          REAL NOT NULL CHECK (value BETWEEN 0 AND 1),
    layer          TEXT NOT NULL CHECK (layer IN ('detected', 'inferred')),
    source         TEXT NOT NULL,
    source_version TEXT DEFAULT '',
    confidence     REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    t_start        REAL,
    t_end          REAL,
    note           TEXT DEFAULT '',
    extra_json     TEXT DEFAULT '{}',
    created_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_obs_track ON observations(track_id);
CREATE INDEX IF NOT EXISTS idx_obs_source ON observations(source, source_version);

-- Learned trust per evidence source (e.g. a model that keeps contradicting
-- detected facts gets down-weighted). Keyed by source name only.
CREATE TABLE IF NOT EXISTS source_trust (
    source     TEXT PRIMARY KEY,
    trust      REAL NOT NULL DEFAULT 1.0,
    conflicts  INTEGER NOT NULL DEFAULT 0,
    checks     INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

-- The engine's current taste. One row per aesthetic value (principle).
CREATE TABLE IF NOT EXISTS aesthetic_values (
    name         TEXT PRIMARY KEY,
    weight       REAL NOT NULL,
    prior_weight REAL NOT NULL,   -- personality anchor; weights are pulled back toward it
    updated_at   TEXT NOT NULL
);

-- Scalar taste parameters (e.g. preferred complexity for the Berlyne curve).
CREATE TABLE IF NOT EXISTS taste_params (
    name       TEXT PRIMARY KEY,
    value      REAL NOT NULL,
    updated_at TEXT NOT NULL
);

-- Listening exposure: drives habituation and novelty. Stores the
-- consolidated descriptor vector, not any model embedding.
CREATE TABLE IF NOT EXISTS exposures (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id         TEXT NOT NULL REFERENCES tracks(track_id),
    descriptors_json TEXT NOT NULL,
    heard_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_exp_track ON exposures(track_id);

-- The engine's subjective evaluations. Formed BEFORE user feedback is seen
-- (blind-first), and tagged with the taste version that produced them.
CREATE TABLE IF NOT EXISTS judgments (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id           TEXT NOT NULL REFERENCES tracks(track_id),
    taste_version      INTEGER NOT NULL,
    score              REAL NOT NULL,        -- 0..1
    stance             TEXT NOT NULL,
    confidence         REAL NOT NULL,
    value_scores_json  TEXT NOT NULL,
    reasons_json       TEXT NOT NULL,
    evidence_json      TEXT NOT NULL,        -- consolidated descriptors used
    created_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_judg_track ON judgments(track_id);

-- User reactions. A separate channel: it can nudge taste only through the
-- bounded update in reflect(), never overwrite a judgment.
CREATE TABLE IF NOT EXISTS user_feedback (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id    TEXT NOT NULL REFERENCES tracks(track_id),
    judgment_id INTEGER REFERENCES judgments(id),
    user_id     TEXT DEFAULT '',
    rating      REAL NOT NULL CHECK (rating BETWEEN 0 AND 1),
    comment     TEXT DEFAULT '',
    created_at  TEXT NOT NULL,
    consumed    INTEGER NOT NULL DEFAULT 0  -- 1 once a reflection cycle used it
);

-- Every reflection writes a full snapshot so taste evolution is auditable
-- and can be rolled back.
CREATE TABLE IF NOT EXISTS taste_versions (
    version     INTEGER PRIMARY KEY,
    created_at  TEXT NOT NULL,
    reason      TEXT NOT NULL,
    state_json  TEXT NOT NULL,
    report_json TEXT NOT NULL DEFAULT '{}'
);

-- External identifiers (Ombre Brain contract: netease / sha256 / chromaprint /
-- isrc / telegram_file_unique_id). Any match resolves to the same track.
CREATE TABLE IF NOT EXISTS track_identifiers (
    scheme   TEXT NOT NULL,
    value    TEXT NOT NULL,
    track_id TEXT NOT NULL REFERENCES tracks(track_id),
    PRIMARY KEY (scheme, value)
);

-- Latest user rating per track is read only when *exporting* a judgment
-- (to fill the contract's `stance`), never when forming it.
