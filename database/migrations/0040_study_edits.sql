-- 0040_study_edits.sql
-- A saved study can be edited (pglDatabase.saveStudy): its name, study plan, target number of subjects, the form
-- of its subjects' IDs and its notes, within what its subjects and sessions allow. Its target can't be fewer than
-- the subjects enrolled, the form of its subject IDs can't change once any are (their IDs have that form), and its
-- study plan can't change once it has sessions (they were run from it). Its ID, UUID and who made it and when
-- never change.
--
-- An edit of a study and an enrollment in it wait for each other (a transaction-scoped advisory lock on the
-- study), so each sees what the other did: a subject's ID is checked against the form the study has once an edit
-- of it is committed, and an edit counts the subjects enrolled once an enrollment is.
--
-- The migration runner supplies the transaction and search_path.
-- Application access (pglDatabase._grantApplicationAccess): edit may UPDATE the studies columns named above.

SELECT set_config('search_path', format('%I, pg_catalog, pg_temp', current_schema()), true);

-- an edit keeps to what the study's subjects and sessions need
CREATE FUNCTION studies_check_edit() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    enrolled bigint;
BEGIN
    IF NEW.study_id IS DISTINCT FROM OLD.study_id OR NEW.study_uuid IS DISTINCT FROM OLD.study_uuid
        OR NEW.created_by IS DISTINCT FROM OLD.created_by OR NEW.created_at IS DISTINCT FROM OLD.created_at THEN
        RAISE EXCEPTION 'Study %: its ID, UUID and who made it and when can''t be changed.', OLD.name USING ERRCODE = 'check_violation';
    END IF;
    -- after any enrollment in it that is under way (see study_subjects_check_id)
    PERFORM pg_advisory_xact_lock(hashtext('pgl study'), (NEW.study_id % 2147483647)::integer);
    SELECT count(*) INTO enrolled FROM study_subjects WHERE study_id = NEW.study_id;
    IF NEW.target_subjects < enrolled THEN
        RAISE EXCEPTION 'Study % has % subjects enrolled, so its target can''t be %.', OLD.name, enrolled, NEW.target_subjects USING ERRCODE = 'check_violation';
    END IF;
    IF enrolled > 0 AND (NEW.subject_id_prefix IS DISTINCT FROM OLD.subject_id_prefix OR NEW.subject_id_digits IS DISTINCT FROM OLD.subject_id_digits) THEN
        RAISE EXCEPTION 'Study % has subjects enrolled, so the form of its subject IDs (%, then % digits) can''t change.', OLD.name, OLD.subject_id_prefix, OLD.subject_id_digits USING ERRCODE = 'check_violation';
    END IF;
    IF NEW.study_plan_uuid IS DISTINCT FROM OLD.study_plan_uuid AND EXISTS (SELECT 1 FROM study_sessions WHERE study_id = NEW.study_id) THEN
        RAISE EXCEPTION 'Study % has sessions, which were run from its study plan, so it can''t follow another.', OLD.name USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER studies_check_edit BEFORE UPDATE ON studies
    FOR EACH ROW EXECUTE FUNCTION studies_check_edit();

-- 0039's check of an enrolled subject's ID, now after any edit of the study that is under way
CREATE OR REPLACE FUNCTION study_subjects_check_id() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    prefix text;
    digits integer;
BEGIN
    PERFORM pg_advisory_xact_lock(hashtext('pgl study'), (NEW.study_id % 2147483647)::integer);
    SELECT subject_id_prefix, subject_id_digits INTO prefix, digits FROM studies WHERE study_id = NEW.study_id;
    IF NEW.subject_id !~ ('^' || prefix || '[0-9]{' || digits || '}$') THEN
        RAISE EXCEPTION 'Subject ID % is not of the form study % takes: %, then % digits.', NEW.subject_id, NEW.study_id, prefix, digits;
    END IF;
    RETURN NEW;
END;
$$;
