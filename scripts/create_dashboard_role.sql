-- Container environment is populated from the ignored local .env by Compose.
\set ON_ERROR_STOP on
\getenv dashboard_user DASHBOARD_DB_USER
\getenv dashboard_password DASHBOARD_DB_PASSWORD

SELECT format('CREATE ROLE %I LOGIN PASSWORD %L', :'dashboard_user', :'dashboard_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'dashboard_user')
\gexec

ALTER ROLE :"dashboard_user" WITH LOGIN PASSWORD :'dashboard_password' NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT;
GRANT CONNECT ON DATABASE emi_agent TO :"dashboard_user";
GRANT USAGE ON SCHEMA public TO :"dashboard_user";

-- Grant borrower columns individually so the verifier value stays inaccessible.
GRANT SELECT (
    borrower_id, fictional_name, verification_type, loan_type, emi_amount_paise,
    due_date, days_overdue, preferred_language, created_at
) ON borrowers TO :"dashboard_user";
GRANT SELECT ON calls, call_events, turn_metrics, eval_runs, eval_case_runs, handoff_requests
TO :"dashboard_user";
