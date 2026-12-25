-- 0024_plan_order.sql
-- A session plan's run order (pglSessionPlan.runOrder). A session plan's
-- members (plan_members, 0023) are now the run plans its runs are chosen
-- from, in no particular order; the run order says which of them each run
-- uses. A session plan has nRuns runs (in its JSON); a run not chosen yet has
-- no row. Like members, the order refers to plans by ID, so it survives
-- renames, and a run plan a run uses cannot be deleted.
--
-- The migration runner supplies the transaction and search_path.
-- Application access is SELECT/INSERT/UPDATE/DELETE.

-- a session plan's run order: the run plan of each run (slot, from 0) that has one chosen; runs
-- not yet chosen have no row. Each is one of the session plan's run plans (plan_members)
CREATE TABLE plan_order (
    parent_plan_id bigint NOT NULL REFERENCES plans(plan_id) ON DELETE CASCADE,
    slot integer NOT NULL CHECK (slot >= 0),
    member_plan_id bigint NOT NULL REFERENCES plans(plan_id) ON DELETE RESTRICT,
    PRIMARY KEY (parent_plan_id, slot)
);

CREATE INDEX plan_order_member ON plan_order(member_plan_id);

CREATE FUNCTION plan_order_check_member() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM plan_members WHERE parent_plan_id = NEW.parent_plan_id AND member_plan_id = NEW.member_plan_id) THEN
        RAISE EXCEPTION 'Run % of plan % uses plan %, which is not one of its run plans.', NEW.slot + 1, NEW.parent_plan_id, NEW.member_plan_id;
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER plan_order_check_member BEFORE INSERT OR UPDATE ON plan_order
    FOR EACH ROW EXECUTE FUNCTION plan_order_check_member();
