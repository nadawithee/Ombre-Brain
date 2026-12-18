-- Version comparison store (SQLite). 版本比较数据库结构。
-- All statements are idempotent so the file can run on every startup.

CREATE TABLE IF NOT EXISTS vc_recordings (
    recording_id  TEXT PRIMARY KEY,          -- sha256 of source file, or fingerprint id from thread 5
    work_id       TEXT,                      -- groups versions of the same piece
    title         TEXT,
    performer     TEXT,
    source_uri    TEXT,
    duration_s    REAL,
    sample_rate   INTEGER,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_vc_recordings_work ON vc_recordings(work_id);

-- Model-independent features. Rebuilt only when feature_version changes.
CREATE TABLE IF NOT EXISTS vc_features (
    recording_id    TEXT NOT NULL REFERENCES vc_recordings(recording_id) ON DELETE CASCADE,
    feature_version TEXT NOT NULL,
    data            BLOB NOT NULL,           -- compressed npz (FeatureTrack.to_bytes)
    created_at      TEXT NOT NULL,
    PRIMARY KEY (recording_id, feature_version)
);

CREATE TABLE IF NOT EXISTS vc_comparisons (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    reference_id    TEXT NOT NULL REFERENCES vc_recordings(recording_id),
    candidate_id    TEXT NOT NULL REFERENCES vc_recordings(recording_id),
    engine_version  TEXT NOT NULL,
    feature_version TEXT NOT NULL,
    params_json     TEXT,
    segments_json   TEXT,
    alignment_json  TEXT,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_vc_comparisons_pair ON vc_comparisons(reference_id, candidate_id);

-- One row per statement. layer separates measurement / inference / opinion.
CREATE TABLE IF NOT EXISTS vc_findings (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    comparison_id     INTEGER NOT NULL REFERENCES vc_comparisons(id) ON DELETE CASCADE,
    finding_key       TEXT NOT NULL,         -- D3 / I2 / M1 / S1 (unique within a comparison)
    layer             TEXT NOT NULL CHECK (layer IN ('detected', 'inferred', 'subjective')),
    kind              TEXT NOT NULL,
    label             TEXT NOT NULL,
    value_json        TEXT,
    unit              TEXT,
    confidence        REAL CHECK (confidence IS NULL OR (confidence >= 0 AND confidence <= 1)),
    ref_start_s       REAL,
    ref_end_s         REAL,
    cand_start_s      REAL,
    cand_end_s        REAL,
    source            TEXT NOT NULL,         -- engine / rules/v1 / model:<id> / judge:<id>
    method            TEXT,
    evidence_json     TEXT,                  -- ids of findings this rests on
    alternatives_json TEXT,
    flags_json        TEXT,                  -- e.g. ["contradicts_measurement"]
    created_at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_vc_findings_cmp ON vc_findings(comparison_id, layer);
CREATE INDEX IF NOT EXISTS idx_vc_findings_source ON vc_findings(source);
