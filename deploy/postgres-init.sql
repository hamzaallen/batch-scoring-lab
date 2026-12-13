-- Runs once, when the Compose database is first created: an empty database for tests/test_db.py,
-- which wipes its schema on every test (never point the tests at bsl itself).
CREATE DATABASE bsl_test OWNER bsl;
