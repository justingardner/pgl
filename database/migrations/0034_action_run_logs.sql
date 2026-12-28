-- 0034_action_run_logs.sql
-- A pipeline run's log (action_runs.log_path: a file on the computer that runs it) is kept in the database's storage
-- too, so the database viewer shows it from any computer, while the run goes on and after it ends.
--
-- The runner's process stores the log (gzip) in the main storage root as a file of its own, registered as checkpoints'
-- files are (files, storage_locations), under database-<databaseID>/actionRuns/run<runID>/. It stores it about once a
-- minute while the run goes on (less often when storing takes long, so it never takes much of a slow link), soon after
-- each step ends, and once more as the run ends, and points the run at the copy stored last (log_file_id). Each copy is
-- a new object (log-<n>.txt.gz, never overwritten), uploaded and verified with no transaction open, then registered,
-- with the run pointed at it and the copy it replaces unregistered, in one short transaction; the replaced object is
-- deleted after it commits. A process stopped in between leaves at most an unregistered object, which storage cleanup
-- (pglDatabase.cleanUp) deletes once it is a day old. Storage cleanup keeps the copy a run points at.
--
-- Only the reference is kept in the database, never the log's text.
--
-- The migration runner supplies the transaction and search_path.
-- Application access is as for the rest of action_runs (pglDatabase._grantApplicationAccess: SELECT, INSERT, UPDATE).

SELECT set_config('search_path', format('%I, pg_catalog, pg_temp', current_schema()), true);

ALTER TABLE action_runs
    ADD COLUMN log_file_id bigint REFERENCES files(file_id),
    -- when the copy it points at was stored (the database's clock)
    ADD COLUMN log_stored_at timestamptz;

COMMENT ON COLUMN action_runs.log_file_id IS
    'The run''s log as last stored (gzip), in files and storage_locations; NULL until it is first stored.';

CREATE INDEX action_runs_log_file ON action_runs (log_file_id) WHERE log_file_id IS NOT NULL;
