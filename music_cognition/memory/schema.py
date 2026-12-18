# ============================================================
# music_memory.schema — SQLite schemas (memory DB + fingerprint DB)
# 数据库结构：长期记忆库 与 指纹索引库 分为两个独立 SQLite 文件
#
# Design rules / 设计原则
#   1. Nothing in the memory DB depends on a specific audio-understanding
#      model. Model output is stored as *rows with provenance*
#      (source, source_version), never as columns or as the primary key.
#      记忆库不依赖任何具体模型；模型输出只是带来源标记的行。
#   2. Embeddings live in named vector spaces. A new model = a new space;
#      old memories, observations and links are untouched.
#      向量存于命名空间；换模型 = 新增空间，旧记忆不动。
#   3. Every observation carries ``kind``:
#        detected  — measured from the signal (DSP / fingerprint)
#        inferred  — produced by a model, may be wrong, has confidence
#        aesthetic — a subjective judgement (the AI's own taste)
#      每条观察都区分：实际检测 / 模型推断 / 主观审美。
#   4. The fingerprint DB depends only on audio + FP algorithm version and
#      can be deleted and rebuilt from audio at any time.
#      指纹库只依赖音频与算法版本，可随时删除重建。
# ============================================================

MEMORY_SCHEMA_VERSION = 1
FP_SCHEMA_VERSION = 1

MEMORY_SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- A composition / song independent of any performance.
-- 作品（与具体演奏无关）
CREATE TABLE IF NOT EXISTS works (
    id          INTEGER PRIMARY KEY,
    uuid        TEXT NOT NULL UNIQUE,
    title       TEXT,
    composer    TEXT,
    meta_json   TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL
);

-- A concrete audio recording (one performance / one master).
-- 具体录音（某一次演奏 / 某个母带）
CREATE TABLE IF NOT EXISTS recordings (
    id           INTEGER PRIMARY KEY,
    uuid         TEXT NOT NULL UNIQUE,
    work_id      INTEGER REFERENCES works(id) ON DELETE SET NULL,
    title        TEXT,
    artist       TEXT,
    performer    TEXT,
    album        TEXT,
    duration_s   REAL,
    pcm_sha256   TEXT UNIQUE,
    file_sha256  TEXT,
    source       TEXT,          -- telegram / netease / upload / ...
    source_ref   TEXT,          -- e.g. telegram file_unique_id, netease song id
    meta_json    TEXT NOT NULL DEFAULT '{}',
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_recordings_work ON recordings(work_id);
CREATE INDEX IF NOT EXISTS idx_recordings_source ON recordings(source, source_ref);

-- Each time someone (user or AI) listened. 收听事件
CREATE TABLE IF NOT EXISTS listening_events (
    id             INTEGER PRIMARY KEY,
    recording_id   INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
    listener       TEXT NOT NULL DEFAULT 'ai',     -- ai / user / <name>
    channel        TEXT,                            -- telegram / netease / ...
    context        TEXT,                            -- free text: why / mood / chat
    segment_start  REAL,
    segment_end    REAL,
    occurred_at    TEXT NOT NULL,
    meta_json      TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_listen_rec ON listening_events(recording_id, occurred_at);

-- Observations with explicit epistemic kind and provenance.
-- 观察：明确区分 detected / inferred / aesthetic，带来源与置信度
CREATE TABLE IF NOT EXISTS observations (
    id              INTEGER PRIMARY KEY,
    recording_id    INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
    kind            TEXT NOT NULL CHECK (kind IN ('detected', 'inferred', 'aesthetic')),
    aspect          TEXT NOT NULL,     -- tempo / key / timbre / structure / emotion / ...
    content         TEXT NOT NULL,     -- human-readable statement
    value_json      TEXT,              -- optional structured value
    confidence      REAL CHECK (confidence IS NULL OR (confidence >= 0 AND confidence <= 1)),
    t_start         REAL,              -- timestamped auditory evidence (seconds)
    t_end           REAL,
    source          TEXT NOT NULL,     -- extractor or model id, e.g. builtin / librosa / gemini-2.5-pro
    source_version  TEXT,
    superseded_by   INTEGER REFERENCES observations(id) ON DELETE SET NULL,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_obs_rec ON observations(recording_id, kind, aspect);

-- Long-term memories about music (episodic + semantic), with decay.
-- 长期音乐记忆（情景与语义），带衰减
CREATE TABLE IF NOT EXISTS memories (
    id                INTEGER PRIMARY KEY,
    uuid              TEXT NOT NULL UNIQUE,
    recording_id      INTEGER REFERENCES recordings(id) ON DELETE CASCADE,
    work_id           INTEGER REFERENCES works(id) ON DELETE CASCADE,
    kind              TEXT NOT NULL DEFAULT 'episodic',   -- episodic / semantic / preference
    summary           TEXT NOT NULL,
    salience          REAL NOT NULL DEFAULT 0.5 CHECK (salience >= 0 AND salience <= 1),
    valence           REAL CHECK (valence IS NULL OR (valence >= 0 AND valence <= 1)),
    arousal           REAL CHECK (arousal IS NULL OR (arousal >= 0 AND arousal <= 1)),
    pinned            INTEGER NOT NULL DEFAULT 0,
    recall_count      INTEGER NOT NULL DEFAULT 0,
    created_at        TEXT NOT NULL,
    last_recalled_at  TEXT,
    ombre_bucket_id   TEXT,          -- id of mirrored Ombre Brain bucket, if any
    meta_json         TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_mem_rec ON memories(recording_id);
CREATE INDEX IF NOT EXISTS idx_mem_work ON memories(work_id);

-- Relations between recordings (version comparison uses these).
-- 录音之间的关系（版本比较模块会用到）
CREATE TABLE IF NOT EXISTS recording_links (
    id            INTEGER PRIMARY KEY,
    recording_a   INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
    recording_b   INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
    relation      TEXT NOT NULL CHECK (relation IN
                    ('same_audio', 'same_recording', 'same_work', 'cover', 'live',
                     'remix', 'excerpt', 'similar')),
    score         REAL,
    kind          TEXT NOT NULL DEFAULT 'detected' CHECK (kind IN ('detected', 'inferred', 'aesthetic')),
    source        TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    UNIQUE (recording_a, recording_b, relation, source),
    CHECK (recording_a <> recording_b)
);

-- Named embedding / feature spaces. 命名向量空间
CREATE TABLE IF NOT EXISTS vector_spaces (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,     -- e.g. objective:builtin-v1, model:clap-laion-v1
    kind        TEXT NOT NULL CHECK (kind IN ('objective', 'model')),
    dim         INTEGER NOT NULL,
    normalize   TEXT NOT NULL DEFAULT 'zscore' CHECK (normalize IN ('zscore', 'l2', 'none')),
    description TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS vectors (
    recording_id  INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
    space_id      INTEGER NOT NULL REFERENCES vector_spaces(id) ON DELETE CASCADE,
    vec           BLOB NOT NULL,          -- little-endian float32
    created_at    TEXT NOT NULL,
    PRIMARY KEY (recording_id, space_id)
);
CREATE INDEX IF NOT EXISTS idx_vectors_space ON vectors(space_id);
"""

FP_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- One fingerprint DB holds exactly one algorithm (recorded in schema_meta.algo).
-- 每个指纹库只对应一种算法版本（记录在 schema_meta.algo）
CREATE TABLE IF NOT EXISTS fp_recordings (
    id              INTEGER PRIMARY KEY,
    recording_uuid  TEXT NOT NULL UNIQUE,
    n_hashes        INTEGER NOT NULL,
    duration_s      REAL,
    created_at      TEXT NOT NULL
);

-- Inverted index. WITHOUT ROWID keeps it clustered and compact.
-- 倒排索引；WITHOUT ROWID 让存储紧凑
CREATE TABLE IF NOT EXISTS fp_hashes (
    hash     INTEGER NOT NULL,
    rec      INTEGER NOT NULL,   -- fp_recordings.id
    t        INTEGER NOT NULL,   -- anchor frame
    PRIMARY KEY (hash, rec, t)
) WITHOUT ROWID;
"""
