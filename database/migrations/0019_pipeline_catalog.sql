-- One authoritative recipe per name. Historical executions retain their own snapshots.
CREATE TABLE pipelines (
    pipeline_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name text NOT NULL UNIQUE CHECK (btrim(name) <> ''),
    description text,
    recipe_json text NOT NULL,
    recipe_hash text NOT NULL CHECK (recipe_hash ~ '^[0-9a-f]{64}$'),
    created_by bigint NOT NULL REFERENCES users(user_id),
    created_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    updated_by bigint NOT NULL REFERENCES users(user_id),
    updated_at timestamptz NOT NULL DEFAULT statement_timestamp()
);
