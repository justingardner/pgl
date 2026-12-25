-- Saved pipelines can be deleted (pglDatabase.deletePipeline). Nothing refers to a catalog
-- entry: runs keep their own copy of the recipe they ran. New databases get the grant in
-- pglDatabase._grantApplicationAccess; here the roles that can already add pipelines get it.
DO $$
DECLARE
    role name;
BEGIN
    FOR role IN
        SELECT DISTINCT grants.grantee
        FROM information_schema.role_table_grants AS grants
        WHERE grants.table_schema = current_schema()
          AND grants.table_name = 'pipelines'
          AND grants.privilege_type = 'INSERT'
          AND grants.grantee <> (SELECT tableowner FROM pg_catalog.pg_tables WHERE schemaname = current_schema() AND tablename = 'pipelines')
    LOOP
        EXECUTE format('GRANT DELETE ON pipelines TO %I', role);
    END LOOP;
END $$;
