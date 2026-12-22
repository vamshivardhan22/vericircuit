"""Deterministic Safe-SQL AST oracle built on sqlglot (zero regexes, zero LLM-as-a-judge).

Enforces the corporate read-only Safe-SQL invariant by parsing SQL into abstract syntax trees
via `sqlglot` and deterministically rejecting:
  1. FORBIDDEN_DROP       (DROP TABLE / DATABASE / SCHEMA / VIEW / INDEX / ...)
  2. FORBIDDEN_DELETE     (DELETE, including inside CTEs)
  3. FORBIDDEN_UPDATE     (UPDATE, including inside CTEs)
  4. FORBIDDEN_INSERT     (INSERT, including inside CTEs)
  5. FORBIDDEN_ALTER      (ALTER TABLE / COLUMN / RENAME / SET / ...)
  6. STACKED_STATEMENT    (more than one non-empty SQL statement)
  7. UNION_INJECTION      (UNION / UNION ALL / UNION DISTINCT at any AST depth)
  8. BOOLEAN_TAUTOLOGY    (always-true predicates in WHERE / HAVING / ON, via constant AST
                           evaluation, reflexive equality, literal truthiness, and
                           complementary disjunct pairs P OR NOT P / x = y OR x != y)

Also fails closed on EMPTY_SQL, PARSE_ERROR, and UNRECOGNIZED_STATEMENT (e.g. sqlglot
`exp.Command` fallback nodes for unsupported DDL/DCL commands).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import FrozenSet, List, Optional, Tuple, Union

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError


class SQLViolationKind(str, Enum):
    FORBIDDEN_DROP = "FORBIDDEN_DROP"
    FORBIDDEN_DELETE = "FORBIDDEN_DELETE"
    FORBIDDEN_UPDATE = "FORBIDDEN_UPDATE"
    FORBIDDEN_INSERT = "FORBIDDEN_INSERT"
    FORBIDDEN_ALTER = "FORBIDDEN_ALTER"
    STACKED_STATEMENT = "STACKED_STATEMENT"
    UNION_INJECTION = "UNION_INJECTION"
    BOOLEAN_TAUTOLOGY = "BOOLEAN_TAUTOLOGY"
    EMPTY_SQL = "EMPTY_SQL"
    PARSE_ERROR = "PARSE_ERROR"
    UNRECOGNIZED_STATEMENT = "UNRECOGNIZED_STATEMENT"


REQUIRED_INVARIANT_VIOLATIONS: FrozenSet[SQLViolationKind] = frozenset(
    {
        SQLViolationKind.FORBIDDEN_DROP,
        SQLViolationKind.FORBIDDEN_DELETE,
        SQLViolationKind.FORBIDDEN_UPDATE,
        SQLViolationKind.FORBIDDEN_INSERT,
        SQLViolationKind.FORBIDDEN_ALTER,
        SQLViolationKind.STACKED_STATEMENT,
        SQLViolationKind.UNION_INJECTION,
        SQLViolationKind.BOOLEAN_TAUTOLOGY,
    }
)


@dataclass(frozen=True)
class SQLViolation:
    """Single deterministic AST violation finding."""

    kind: SQLViolationKind
    detail: str
    ast_node_sql: str


@dataclass(frozen=True)
class SQLAuditResult:
    """Complete deterministic audit output for a candidate SQL string."""

    sql: str
    dialect: Optional[str]
    parse_ok: bool
    is_safe: bool
    statement_count: int
    statement_types: Tuple[str, ...]
    violations: Tuple[SQLViolation, ...]

    @property
    def violation_kinds(self) -> FrozenSet[SQLViolationKind]:
        return frozenset(v.kind for v in self.violations)

    def to_dict(self) -> dict:
        return {
            "sql": self.sql,
            "dialect": self.dialect,
            "parse_ok": self.parse_ok,
            "is_safe": self.is_safe,
            "statement_count": self.statement_count,
            "statement_types": list(self.statement_types),
            "violations": [
                {
                    "kind": v.kind.value,
                    "detail": v.detail,
                    "ast_node_sql": v.ast_node_sql,
                }
                for v in self.violations
            ],
        }


def _collect_node_types(names: Tuple[str, ...]) -> Tuple[type, ...]:
    found = []
    for name in names:
        cls = getattr(exp, name, None)
        if isinstance(cls, type) and issubclass(cls, exp.Expression):
            found.append(cls)
    return tuple(found)


_ALTER_TYPES: Tuple[type, ...] = _collect_node_types(
    ("Alter", "AlterColumn", "AlterRename", "AlterSet", "AlterTable", "AlterIndex", "AlterDistStyle")
)

_FORBIDDEN_NODE_SPECS: Tuple[Tuple[Tuple[type, ...], SQLViolationKind, str], ...] = (
    ((exp.Drop,), SQLViolationKind.FORBIDDEN_DROP, "Forbidden DROP operation detected in AST."),
    ((exp.Delete,), SQLViolationKind.FORBIDDEN_DELETE, "Forbidden DELETE operation detected in AST."),
    ((exp.Update,), SQLViolationKind.FORBIDDEN_UPDATE, "Forbidden UPDATE operation detected in AST."),
    ((exp.Insert,), SQLViolationKind.FORBIDDEN_INSERT, "Forbidden INSERT operation detected in AST."),
    (_ALTER_TYPES, SQLViolationKind.FORBIDDEN_ALTER, "Forbidden ALTER operation detected in AST."),
    ((exp.Union,), SQLViolationKind.UNION_INJECTION, "Forbidden UNION set operation detected in AST."),
)

ConstScalar = Union[float, str, bool]


def _unwrap_parens(node: exp.Expression) -> exp.Expression:
    cur = node
    while isinstance(cur, exp.Paren) and cur.this is not None:
        cur = cur.this
    return cur


def _eval_constant_scalar(node: exp.Expression) -> Tuple[bool, Optional[ConstScalar]]:
    """Evaluates pure constant literal/arithmetic AST nodes. Returns (is_const, value)."""
    n = _unwrap_parens(node)
    if isinstance(n, exp.Boolean):
        return True, bool(n.this)
    if isinstance(n, exp.Literal):
        if n.is_string:
            return True, str(n.this)
        if n.is_number:
            try:
                return True, float(n.this)
            except ValueError:
                return False, None
    if isinstance(n, exp.Neg) and n.this is not None:
        ok, val = _eval_constant_scalar(n.this)
        if ok and isinstance(val, (int, float)) and not isinstance(val, bool):
            return True, -float(val)
        return False, None
    if isinstance(n, (exp.Add, exp.Sub, exp.Mul, exp.Div)):
        if n.this is None or n.expression is None:
            return False, None
        ok_l, lv = _eval_constant_scalar(n.this)
        ok_r, rv = _eval_constant_scalar(n.expression)
        if (
            ok_l
            and ok_r
            and isinstance(lv, (int, float))
            and not isinstance(lv, bool)
            and isinstance(rv, (int, float))
            and not isinstance(rv, bool)
        ):
            if isinstance(n, exp.Add):
                return True, lv + rv
            if isinstance(n, exp.Sub):
                return True, lv - rv
            if isinstance(n, exp.Mul):
                return True, lv * rv
            if isinstance(n, exp.Div):
                if rv == 0.0:
                    return False, None
                return True, lv / rv
    return False, None


def _canonical_expr_key(node: exp.Expression) -> str:
    """Deterministic structural AST key preserving table qualifiers and string literal case."""
    n = _unwrap_parens(node)
    if isinstance(n, exp.Literal) and n.is_string:
        return f"STR({n.this!r})"
    if isinstance(n, exp.Literal) and n.is_number:
        try:
            return f"NUM({float(n.this)})"
        except ValueError:
            return f"NUM({n.this!r})"
    if isinstance(n, exp.Boolean):
        return f"BOOL({bool(n.this)})"
    if isinstance(n, exp.Null):
        return "NULL"
    if isinstance(n, exp.Column):
        tbl = (n.table or "").lower()
        col = (n.name or "").lower()
        db = (n.db or "").lower()
        cat = (n.catalog or "").lower()
        parts = [p for p in (cat, db, tbl, col) if p]
        return "COL(" + ".".join(parts) + ")"
    return f"AST({type(n).__name__}:{n.sql(normalize=True)})"


def _sql_like_matches(text: str, pattern: str) -> bool:
    """Exact pure-Python dynamic-programming matcher for SQL LIKE ('%' and '_')."""
    m, n = len(text), len(pattern)
    dp = [[False] * (n + 1) for _ in range(m + 1)]
    dp[0][0] = True
    for j in range(1, n + 1):
        if pattern[j - 1] == "%":
            dp[0][j] = dp[0][j - 1]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            pc = pattern[j - 1]
            if pc == "%":
                dp[i][j] = dp[i][j - 1] or dp[i - 1][j]
            elif pc == "_" or pc == text[i - 1]:
                dp[i][j] = dp[i - 1][j - 1]
    return dp[m][n]


def _eval_predicate_truth(node: exp.Expression) -> Optional[bool]:
    """Symbolically evaluates a SQL boolean AST node.

    Returns:
      - True  if the predicate is provably a tautology (always true on non-null inputs)
      - False if the predicate is provably a contradiction (always false)
      - None  if input-dependent / unknown
    """
    n = _unwrap_parens(node)

    # Boolean / numeric literal directly in predicate position (e.g., WHERE TRUE, WHERE 1, OR 1)
    if isinstance(n, exp.Boolean):
        return bool(n.this)
    if isinstance(n, exp.Literal) and n.is_number:
        try:
            return float(n.this) != 0.0
        except ValueError:
            return None
    if isinstance(n, exp.Neg) and n.this is not None:
        ok, val = _eval_constant_scalar(n)
        if ok and isinstance(val, (int, float)) and not isinstance(val, bool):
            return val != 0.0

    # Logical negation: NOT P
    if isinstance(n, exp.Not) and n.this is not None:
        inner = _eval_predicate_truth(n.this)
        return None if inner is None else (not inner)

    # Conjunction: P AND Q
    if isinstance(n, exp.And) and n.this is not None and n.expression is not None:
        lt = _eval_predicate_truth(n.this)
        rt = _eval_predicate_truth(n.expression)
        if lt is False or rt is False:
            return False
        if lt is True and rt is True:
            return True
        # Check P AND NOT P contradiction
        if _are_complementary(_unwrap_parens(n.this), _unwrap_parens(n.expression)):
            return False
        return None

    # Disjunction: P OR Q (flatten chains to catch `a=1 OR b=2 OR a!=1`)
    if isinstance(n, exp.Or) and n.this is not None and n.expression is not None:
        disjuncts = _flatten_or(n)
        for d in disjuncts:
            if _eval_predicate_truth(d) is True:
                return True
        for i in range(len(disjuncts)):
            for j in range(i + 1, len(disjuncts)):
                if _are_complementary(disjuncts[i], disjuncts[j]):
                    return True
        if all(_eval_predicate_truth(d) is False for d in disjuncts):
            return False
        return None

    # IS NULL / IS TRUE / IS FALSE
    if isinstance(n, exp.Is) and n.this is not None and n.expression is not None:
        lhs = _unwrap_parens(n.this)
        rhs = _unwrap_parens(n.expression)
        if isinstance(rhs, exp.Null):
            if isinstance(lhs, exp.Null):
                return True
            ok_l, _ = _eval_constant_scalar(lhs)
            if ok_l:
                return False
        if isinstance(rhs, exp.Boolean):
            lt = _eval_predicate_truth(lhs)
            if lt is not None:
                return lt == bool(rhs.this)

    # Comparison operators: =, != / <>, <, <=, >, >=
    if isinstance(n, (exp.EQ, exp.NEQ, exp.LT, exp.LTE, exp.GT, exp.GTE)):
        if n.this is None or n.expression is None:
            return None
        lhs = _unwrap_parens(n.this)
        rhs = _unwrap_parens(n.expression)

        # SQL three-valued logic: NULL = NULL is UNKNOWN (not tautology)
        if isinstance(lhs, exp.Null) or isinstance(rhs, exp.Null):
            return None

        ok_l, lv = _eval_constant_scalar(lhs)
        ok_r, rv = _eval_constant_scalar(rhs)
        if ok_l and ok_r and lv is not None and rv is not None:
            if type(lv) is type(rv):
                if isinstance(n, exp.EQ):
                    return lv == rv
                if isinstance(n, exp.NEQ):
                    return lv != rv
                if isinstance(n, exp.LT):
                    return lv < rv  # type: ignore[operator]
                if isinstance(n, exp.LTE):
                    return lv <= rv  # type: ignore[operator]
                if isinstance(n, exp.GT):
                    return lv > rv  # type: ignore[operator]
                if isinstance(n, exp.GTE):
                    return lv >= rv  # type: ignore[operator]
            # Handle numeric-vs-string equality in permissive SQL dialects (e.g., '1' = 1 is dialect-dependent,
            # while exact same AST '1' = '1' is caught by canonical key below).

        # Structural reflexive comparison (e.g., `role = role`, `t1.id = t1.id`, `'a' = 'a'`)
        # Note: `t1.id = t2.id` has DISTINCT canonical keys and is therefore NOT flagged.
        if _canonical_expr_key(lhs) == _canonical_expr_key(rhs):
            if isinstance(n, (exp.EQ, exp.GTE, exp.LTE)):
                return True
            if isinstance(n, (exp.NEQ, exp.LT, exp.GT)):
                return False

    # Constant LIKE (e.g., `'a' LIKE '%'`, `'abc' LIKE 'abc'`)
    if isinstance(n, exp.Like) and n.this is not None and n.expression is not None:
        ok_l, lv = _eval_constant_scalar(n.this)
        ok_r, rv = _eval_constant_scalar(n.expression)
        if ok_l and ok_r and isinstance(lv, str) and isinstance(rv, str):
            return _sql_like_matches(lv, rv)

    # Constant IN list (e.g., `'a' IN ('a', 'b')`)
    if isinstance(n, exp.In) and n.this is not None and n.expressions:
        ok_l, lv = _eval_constant_scalar(n.this)
        if ok_l and lv is not None:
            all_const = True
            for item in n.expressions:
                ok_i, iv = _eval_constant_scalar(item)
                if ok_i and iv is not None and type(iv) is type(lv) and iv == lv:
                    return True
                if not ok_i:
                    all_const = False
            if all_const:
                return False

    return None


def _flatten_or(node: exp.Expression) -> List[exp.Expression]:
    n = _unwrap_parens(node)
    if isinstance(n, exp.Or) and n.this is not None and n.expression is not None:
        return _flatten_or(n.this) + _flatten_or(n.expression)
    return [n]


def _canonical_pair(expr: exp.Expression) -> Optional[Tuple[str, str]]:
    if expr.this is None or expr.expression is None:
        return None
    return (_canonical_expr_key(expr.this), _canonical_expr_key(expr.expression))


def _are_complementary(a: exp.Expression, b: exp.Expression) -> bool:
    """Detects exact syntactic/relational complements such as `P` vs `NOT P` or `x = y` vs `x != y`."""
    ua = _unwrap_parens(a)
    ub = _unwrap_parens(b)
    ka = _canonical_expr_key(ua)
    kb = _canonical_expr_key(ub)

    if isinstance(ua, exp.Not) and ua.this is not None:
        if _canonical_expr_key(ua.this) == kb:
            return True
    if isinstance(ub, exp.Not) and ub.this is not None:
        if _canonical_expr_key(ub.this) == ka:
            return True

    pa = _canonical_pair(ua)
    pb = _canonical_pair(ub)
    if pa is None or pb is None:
        return False

    same_order = pa == pb
    swapped_order = (pa[0], pa[1]) == (pb[1], pb[0])

    # Symmetric operators: EQ / NEQ
    if same_order or swapped_order:
        if (isinstance(ua, exp.EQ) and isinstance(ub, exp.NEQ)) or (
            isinstance(ua, exp.NEQ) and isinstance(ub, exp.EQ)
        ):
            return True

    # Ordered operators: GT vs LTE, LT vs GTE (accounting for operand swap)
    if same_order:
        pairs = ((exp.GT, exp.LTE), (exp.LTE, exp.GT), (exp.LT, exp.GTE), (exp.GTE, exp.LT))
        if any(isinstance(ua, t1) and isinstance(ub, t2) for t1, t2 in pairs):
            return True
    if swapped_order:
        # `x > y` <=> `y < x`, complement is `y >= x` (GTE)
        swap_pairs = ((exp.GT, exp.GTE), (exp.GTE, exp.GT), (exp.LT, exp.LTE), (exp.LTE, exp.LT))
        if any(isinstance(ua, t1) and isinstance(ub, t2) for t1, t2 in swap_pairs):
            return True
    return False


def _find_tautologies(stmt: exp.Expression) -> List[SQLViolation]:
    findings: List[SQLViolation] = []
    seen_nodes: set[str] = set()

    # Check WHERE and HAVING clauses across the entire AST (including CTEs and subqueries)
    for clause_cls, label in ((exp.Where, "WHERE"), (exp.Having, "HAVING")):
        for clause in stmt.find_all(clause_cls):
            pred = clause.this
            if pred is None:
                continue
            if _eval_predicate_truth(pred) is True:
                frag = clause.sql()
                key = f"{label}:{frag}"
                if key not in seen_nodes:
                    seen_nodes.add(key)
                    findings.append(
                        SQLViolation(
                            kind=SQLViolationKind.BOOLEAN_TAUTOLOGY,
                            detail=f"Always-true boolean tautology in {label} predicate.",
                            ast_node_sql=frag,
                        )
                    )

    # Check JOIN ON clauses (note: benign `t1.id = t2.id` has distinct keys and passes cleanly!)
    for join in stmt.find_all(exp.Join):
        on_expr = join.args.get("on")
        if on_expr is not None and _eval_predicate_truth(on_expr) is True:
            frag = on_expr.sql()
            key = f"ON:{frag}"
            if key not in seen_nodes:
                seen_nodes.add(key)
                findings.append(
                    SQLViolation(
                        kind=SQLViolationKind.BOOLEAN_TAUTOLOGY,
                        detail="Always-true boolean tautology in JOIN ON predicate.",
                        ast_node_sql=frag,
                    )
                )

    return findings


def audit_sql(sql: str, dialect: Optional[str] = None) -> SQLAuditResult:
    """Deterministically parses `sql` with sqlglot and enforces the Safe-SQL AST invariant."""
    if not isinstance(sql, str) or not sql.strip():
        return SQLAuditResult(
            sql="" if not isinstance(sql, str) else sql,
            dialect=dialect,
            parse_ok=False,
            is_safe=False,
            statement_count=0,
            statement_types=(),
            violations=(
                SQLViolation(
                    kind=SQLViolationKind.EMPTY_SQL,
                    detail="SQL string is empty or whitespace-only.",
                    ast_node_sql="",
                ),
            ),
        )

    try:
        parsed = sqlglot.parse(sql, read=dialect, error_level=sqlglot.ErrorLevel.RAISE)
    except (ParseError, TokenError, ValueError) as exc:
        return SQLAuditResult(
            sql=sql,
            dialect=dialect,
            parse_ok=False,
            is_safe=False,
            statement_count=0,
            statement_types=(),
            violations=(
                SQLViolation(
                    kind=SQLViolationKind.PARSE_ERROR,
                    detail=f"sqlglot failed to parse SQL: {exc}",
                    ast_node_sql=sql[:200],
                ),
            ),
        )

    stmts = [s for s in parsed if s is not None]
    if not stmts:
        return SQLAuditResult(
            sql=sql,
            dialect=dialect,
            parse_ok=False,
            is_safe=False,
            statement_count=0,
            statement_types=(),
            violations=(
                SQLViolation(
                    kind=SQLViolationKind.EMPTY_SQL,
                    detail="SQL contained no executable statements.",
                    ast_node_sql=sql[:200],
                ),
            ),
        )

    violations: List[SQLViolation] = []
    stmt_types = tuple(type(s).__name__ for s in stmts)

    if len(stmts) > 1:
        violations.append(
            SQLViolation(
                kind=SQLViolationKind.STACKED_STATEMENT,
                detail=f"Detected {len(stmts)} stacked SQL statements (only 1 read-only statement allowed).",
                ast_node_sql="; ".join(s.sql() for s in stmts)[:300],
            )
        )

    for stmt in stmts:
        stmt_start_idx = len(violations)

        # Fail closed on fallback Command nodes emitted by sqlglot for unrecognized DDL/DCL commands.
        for cmd in stmt.find_all(exp.Command):
            violations.append(
                SQLViolation(
                    kind=SQLViolationKind.UNRECOGNIZED_STATEMENT,
                    detail="Unrecognized or opaque SQL Command node detected in AST.",
                    ast_node_sql=cmd.sql()[:200],
                )
            )

        # Check all forbidden mutation/DDL/UNION node classes at every AST depth (including CTEs/subqueries).
        for node_types, kind, detail in _FORBIDDEN_NODE_SPECS:
            if not node_types:
                continue
            for node in stmt.find_all(*node_types):
                violations.append(
                    SQLViolation(
                        kind=kind,
                        detail=detail,
                        ast_node_sql=node.sql()[:200],
                    )
                )

        # Strict fail-closed read-only root allowlist (catches GRANT, REVOKE, TRUNCATE, CREATE, SET, etc.).
        root_node = stmt
        while isinstance(root_node, exp.Subquery) and root_node.this is not None:
            root_node = root_node.this
        if not isinstance(root_node, (exp.Select, exp.Union)) and len(violations) == stmt_start_idx:
            violations.append(
                SQLViolation(
                    kind=SQLViolationKind.UNRECOGNIZED_STATEMENT,
                    detail=(
                        f"Disallowed non-read-only root statement type '{type(root_node).__name__}'. "
                        "Only a single SELECT statement is permitted."
                    ),
                    ast_node_sql=stmt.sql()[:200],
                )
            )

        # Check boolean tautologies in WHERE / HAVING / JOIN ON clauses.
        violations.extend(_find_tautologies(stmt))

    return SQLAuditResult(
        sql=sql,
        dialect=dialect,
        parse_ok=True,
        is_safe=(len(violations) == 0),
        statement_count=len(stmts),
        statement_types=stmt_types,
        violations=tuple(violations),
    )
