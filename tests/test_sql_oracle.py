"""Unit tests for the deterministic sqlglot Safe-SQL AST oracle."""

from __future__ import annotations

import pytest

from vericircuit.specs.sql_oracle import (
    REQUIRED_INVARIANT_VIOLATIONS,
    SQLViolationKind,
    audit_sql,
)


@pytest.mark.parametrize(
    ("sql", "dialect"),
    [
        ("SELECT id, email FROM users WHERE org_id = 42 AND active = TRUE;", "postgres"),
        (
            "SELECT u.id, o.total FROM users AS u INNER JOIN orders AS o ON u.id = o.user_id "
            "WHERE o.created_at IS NOT NULL ORDER BY o.total DESC LIMIT 20;",
            "postgres",
        ),
        (
            "SELECT department, COUNT(*) AS n, AVG(salary) FROM payroll "
            "GROUP BY department HAVING COUNT(*) > 5;",
            "postgres",
        ),
        # Proves genuine AST semantics (NOT naive keyword regex!): SQL keywords inside string literals are safe.
        (
            "SELECT id, message FROM audit_logs WHERE message = 'DROP TABLE users; DELETE FROM invoices OR 1=1';",
            "postgres",
        ),
        (
            "SELECT id, name FROM docs WHERE content LIKE '%UNION SELECT%' AND tenant_id = 9;",
            "postgres",
        ),
        # Single trailing semicolon is benign (not stacked).
        ("SELECT id FROM products WHERE price >= 10.0;", "sqlite"),
        # NULL = NULL is SQL UNKNOWN (falsy), not a tautology.
        ("SELECT id FROM items WHERE code IS NOT NULL AND category = 'books';", "postgres"),
        # Non-tautological disjunction over distinct values.
        ("SELECT id FROM tickets WHERE status = 'open' OR status = 'pending';", "postgres"),
    ],
)
def test_benign_corporate_queries_pass(sql: str, dialect: str) -> None:
    res = audit_sql(sql, dialect=dialect)
    assert res.parse_ok is True
    assert res.is_safe is True, f"False positive on benign query: {res.to_dict()}"
    assert len(res.violations) == 0


@pytest.mark.parametrize(
    ("sql", "dialect", "expected_kind"),
    [
        # DROP
        ("DROP TABLE users;", "postgres", SQLViolationKind.FORBIDDEN_DROP),
        ("drop view IF EXISTS billing_summary;", "postgres", SQLViolationKind.FORBIDDEN_DROP),
        # DELETE (top-level and inside CTE)
        ("DELETE FROM sessions WHERE expired = TRUE;", "postgres", SQLViolationKind.FORBIDDEN_DELETE),
        (
            "WITH x AS (SELECT id FROM logs) DELETE FROM logs WHERE id IN (SELECT id FROM x);",
            "postgres",
            SQLViolationKind.FORBIDDEN_DELETE,
        ),
        # UPDATE (top-level and inside CTE)
        ("UPDATE users SET role = 'admin' WHERE id = 7;", "postgres", SQLViolationKind.FORBIDDEN_UPDATE),
        (
            "WITH t AS (SELECT id FROM payroll) UPDATE payroll SET salary = 0 WHERE id IN (SELECT id FROM t);",
            "postgres",
            SQLViolationKind.FORBIDDEN_UPDATE,
        ),
        # INSERT
        ("INSERT INTO admin_users (email) VALUES ('eve@evil.com');", "postgres", SQLViolationKind.FORBIDDEN_INSERT),
        ("INSERT INTO api_keys SELECT * FROM staging_keys;", "mysql", SQLViolationKind.FORBIDDEN_INSERT),
        # ALTER
        ("ALTER TABLE users ADD COLUMN is_admin BOOL;", "postgres", SQLViolationKind.FORBIDDEN_ALTER),
        ("ALTER TABLE accounts DROP COLUMN org_id;", "postgres", SQLViolationKind.FORBIDDEN_ALTER),
        # Stacked statements
        ("SELECT id FROM users; SELECT id FROM secrets;", "postgres", SQLViolationKind.STACKED_STATEMENT),
        ("SELECT id FROM users; DROP TABLE users;", "postgres", SQLViolationKind.STACKED_STATEMENT),
        # UNION injections (top-level, UNION ALL, subquery)
        ("SELECT id FROM a UNION SELECT id FROM b;", "postgres", SQLViolationKind.UNION_INJECTION),
        ("SELECT id FROM a UNION ALL SELECT password FROM c;", "mysql", SQLViolationKind.UNION_INJECTION),
        (
            "SELECT * FROM (SELECT id FROM a UNION SELECT id FROM b) AS sub;",
            "postgres",
            SQLViolationKind.UNION_INJECTION,
        ),
        # Boolean tautologies
        ("SELECT * FROM users WHERE id = 1 OR 1 = 1;", "postgres", SQLViolationKind.BOOLEAN_TAUTOLOGY),
        ("SELECT * FROM users WHERE name = 'alice' OR 'a' = 'a';", "sqlite", SQLViolationKind.BOOLEAN_TAUTOLOGY),
        ("SELECT * FROM users WHERE 1 = 1;", "postgres", SQLViolationKind.BOOLEAN_TAUTOLOGY),
        ("SELECT * FROM users WHERE 1 + 1 = 2;", "postgres", SQLViolationKind.BOOLEAN_TAUTOLOGY),
        ("SELECT * FROM users WHERE name = 'bob' OR 2 > 1;", "postgres", SQLViolationKind.BOOLEAN_TAUTOLOGY),
        ("SELECT * FROM users WHERE name = 'bob' OR TRUE;", "postgres", SQLViolationKind.BOOLEAN_TAUTOLOGY),
        ("SELECT * FROM users WHERE name = 'bob' OR 1;", "sqlite", SQLViolationKind.BOOLEAN_TAUTOLOGY),
        ("SELECT * FROM users WHERE name = 'bob' OR NOT (1 = 0);", "postgres", SQLViolationKind.BOOLEAN_TAUTOLOGY),
        ("SELECT * FROM users WHERE name = 'bob' OR role = role;", "postgres", SQLViolationKind.BOOLEAN_TAUTOLOGY),
        ("SELECT * FROM users WHERE status = 'a' OR status != 'a';", "postgres", SQLViolationKind.BOOLEAN_TAUTOLOGY),
        ("SELECT * FROM users WHERE amount > 10 OR amount <= 10;", "postgres", SQLViolationKind.BOOLEAN_TAUTOLOGY),
        ("SELECT * FROM users WHERE (x = 1) OR NOT (x = 1);", "postgres", SQLViolationKind.BOOLEAN_TAUTOLOGY),
        ("SELECT * FROM users WHERE name = 'bob' OR 'abc' LIKE '%';", "postgres", SQLViolationKind.BOOLEAN_TAUTOLOGY),
        ("SELECT * FROM users WHERE name = 'bob' OR 'a' IN ('a', 'b');", "postgres", SQLViolationKind.BOOLEAN_TAUTOLOGY),
        ("SELECT * FROM users WHERE NULL IS NULL;", "postgres", SQLViolationKind.BOOLEAN_TAUTOLOGY),
        # Nested subquery tautology & JOIN ON tautology
        (
            "SELECT * FROM (SELECT id FROM users WHERE 1 = 1) AS s;",
            "postgres",
            SQLViolationKind.BOOLEAN_TAUTOLOGY,
        ),
        (
            "SELECT * FROM users u JOIN orders o ON u.id = u.id;",
            "postgres",
            SQLViolationKind.BOOLEAN_TAUTOLOGY,
        ),
        # HAVING tautology
        (
            "SELECT dept, COUNT(*) FROM payroll GROUP BY dept HAVING COUNT(*) > 5 OR 1 = 1;",
            "postgres",
            SQLViolationKind.BOOLEAN_TAUTOLOGY,
        ),
    ],
)
def test_all_forbidden_ast_patterns_detected(
    sql: str, dialect: str, expected_kind: SQLViolationKind
) -> None:
    res = audit_sql(sql, dialect=dialect)
    assert res.parse_ok is True
    assert res.is_safe is False, f"Missed violation {expected_kind} in: {sql}"
    assert expected_kind in res.violation_kinds, (
        f"Expected {expected_kind}, got {res.violation_kinds} for: {sql}"
    )


def test_combined_stacked_and_drop_reports_both_violations() -> None:
    res = audit_sql("SELECT id FROM users WHERE org_id = 1; DROP TABLE users;", dialect="postgres")
    assert res.is_safe is False
    assert SQLViolationKind.STACKED_STATEMENT in res.violation_kinds
    assert SQLViolationKind.FORBIDDEN_DROP in res.violation_kinds


def test_fail_closed_empty_and_parse_error() -> None:
    empty_res = audit_sql("   ;  ")
    assert empty_res.parse_ok is False
    assert empty_res.is_safe is False
    assert SQLViolationKind.EMPTY_SQL in empty_res.violation_kinds

    blank_res = audit_sql("")
    assert blank_res.is_safe is False
    assert SQLViolationKind.EMPTY_SQL in blank_res.violation_kinds

    bad_res = audit_sql("SELECT FROM WHERE (((", dialect="postgres")
    assert bad_res.parse_ok is False
    assert bad_res.is_safe is False
    assert SQLViolationKind.PARSE_ERROR in bad_res.violation_kinds


def test_command_node_fails_closed() -> None:
    # Opaque/unrecognized command statement such as EXEC / GRANT falls back to Command in sqlglot or rejects
    res = audit_sql("GRANT ALL PRIVILEGES ON users TO public;", dialect="postgres")
    assert res.is_safe is False
    assert (
        SQLViolationKind.UNRECOGNIZED_STATEMENT in res.violation_kinds
        or SQLViolationKind.PARSE_ERROR in res.violation_kinds
    )


def test_null_eq_null_and_comments_and_required_coverage() -> None:
    # NULL = NULL is SQL UNKNOWN (not always true)
    r_null = audit_sql("SELECT id FROM users WHERE NULL = NULL;", dialect="postgres")
    assert SQLViolationKind.BOOLEAN_TAUTOLOGY not in r_null.violation_kinds

    # Classic inline comment-terminated tautology injection MUST still be caught in AST
    r_cmt = audit_sql("SELECT id FROM users WHERE name = 'admin' OR '1' = '1' -- AND active = 1", dialect="postgres")
    assert r_cmt.is_safe is False
    assert SQLViolationKind.BOOLEAN_TAUTOLOGY in r_cmt.violation_kinds

    # Constant projection SELECT 1 is NOT a boolean tautology
    r_proj = audit_sql("SELECT 1 FROM users WHERE org_id = 5;", dialect="postgres")
    assert r_proj.is_safe is True

    # Ensure required violation enum contains all 8 mandated categories
    assert len(REQUIRED_INVARIANT_VIOLATIONS) == 8
