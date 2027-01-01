-- 0039_study_subject_ids.sql
-- Each study sets the form of its subjects' IDs (pglStudy.subjectIDPrefix and subjectIDDigits; pglSubjectID
-- checks it): a prefix of letters (or - and _), then a number of digits, e.g. s0123 (prefix s, 4 digits,
-- the default, which studies saved before get). A subject is enrolled in a study only with an ID of its form.
--
-- The migration runner supplies the transaction and search_path.
-- Application access is unchanged (0038).

SELECT set_config('search_path', format('%I, pg_catalog, pg_temp', current_schema()), true);

ALTER TABLE studies ADD COLUMN subject_id_prefix text NOT NULL DEFAULT 's' CHECK (subject_id_prefix ~ '^[A-Za-z_-]*$');
ALTER TABLE studies ADD COLUMN subject_id_digits integer NOT NULL DEFAULT 4 CHECK (subject_id_digits BETWEEN 1 AND 12);

-- a subject enrolled in a study has an ID of its form (the prefix holds only letters, - and _, so it is matched as it is)
CREATE FUNCTION study_subjects_check_id() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    prefix text;
    digits integer;
BEGIN
    SELECT subject_id_prefix, subject_id_digits INTO prefix, digits FROM studies WHERE study_id = NEW.study_id;
    IF NEW.subject_id !~ ('^' || prefix || '[0-9]{' || digits || '}$') THEN
        RAISE EXCEPTION 'Subject ID % is not of the form study % takes: %, then % digits.', NEW.subject_id, NEW.study_id, prefix, digits;
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER study_subjects_check_id BEFORE INSERT OR UPDATE ON study_subjects
    FOR EACH ROW EXECUTE FUNCTION study_subjects_check_id();
