"""
src/math_hub.py - Phase 2 Interactive Mathematics Topic & Formula Hub Service.

Provides:
- Cross-dialect `math_formulas` persistence via `src.db` (SQLite + PostgreSQL)
- Idempotent starter seeding across core engineering math modules:
  Linear Algebra, Calculus & Differential Equations, Probability & Statistics,
  and Discrete Mathematics
- Parameterized CRUD, multi-criteria filtering (module, topic, search, important-only),
  and important-flag toggling
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    from src import db as _db
except ImportError:
    import db as _db

DEFAULT_SEED_USER_EMAIL = "system_seed@edutrack.local"

MATH_CORE_MODULES: Tuple[str, ...] = (
    "Linear Algebra",
    "Calculus & Differential Equations",
    "Probability & Statistics",
    "Discrete Mathematics",
)

STARTER_MATH_FORMULAS: Tuple[Dict[str, Any], ...] = (
    {
        "module_name": "Linear Algebra",
        "topic": "Eigenvalues & Determinants",
        "formula_title": "Eigenvalue Characteristic Equation",
        "latex_expression": r"\det(A - \lambda I) = 0",
        "plain_explanation": (
            "Finds the scalar eigenvalues lambda where matrix A scales a non-zero eigenvector "
            "without changing its direction. Solving the characteristic polynomial gives all eigenvalues."
        ),
        "is_important": True,
    },
    {
        "module_name": "Linear Algebra",
        "topic": "Eigenvalues & Determinants",
        "formula_title": "2x2 Matrix Determinant & Inverse",
        "latex_expression": r"\det(A) = ad - bc,\quad A^{-1} = \frac{1}{ad - bc}\begin{bmatrix} d & -b \\ -c & a \end{bmatrix}",
        "plain_explanation": (
            "A square matrix is invertible if and only if its determinant is non-zero. "
            "For 2x2 matrices, swap diagonal entries, negate off-diagonals, and divide by ad - bc."
        ),
        "is_important": False,
    },
    {
        "module_name": "Linear Algebra",
        "topic": "Eigenvalues & Determinants",
        "formula_title": "Trace & Determinant Eigenvalue Identities",
        "latex_expression": r"\operatorname{tr}(A) = \sum_{i=1}^{n} \lambda_i,\quad \det(A) = \prod_{i=1}^{n} \lambda_i",
        "plain_explanation": (
            "Quick exam sanity check: the sum of eigenvalues equals the diagonal trace of A, "
            "and the product of all eigenvalues equals det(A)."
        ),
        "is_important": True,
    },
    {
        "module_name": "Calculus & Differential Equations",
        "topic": "Taylor Series",
        "formula_title": "Taylor Series Expansion",
        "latex_expression": r"f(x) = \sum_{n=0}^{\infty} \frac{f^{(n)}(a)}{n!}(x - a)^n",
        "plain_explanation": (
            "Approximates any smooth function near point x = a as an infinite polynomial built from "
            "the function's derivatives evaluated at a (Maclaurin series when a = 0)."
        ),
        "is_important": True,
    },
    {
        "module_name": "Calculus & Differential Equations",
        "topic": "Integration by Parts",
        "formula_title": "Integration by Parts",
        "latex_expression": r"\int u \, dv = uv - \int v \, du",
        "plain_explanation": (
            "Transforms the integral of a product of two functions into a simpler integral. "
            "Choose u using LIATE (Log, Inverse trig, Algebraic, Trig, Exponential) so du simplifies."
        ),
        "is_important": False,
    },
    {
        "module_name": "Calculus & Differential Equations",
        "topic": "First-Order Linear ODE",
        "formula_title": "First-Order Linear ODE & Integrating Factor",
        "latex_expression": r"\frac{dy}{dx} + P(x)y = Q(x),\quad \mu(x) = e^{\int P(x)\,dx},\quad y\mu(x) = \int Q(x)\mu(x)\,dx + C",
        "plain_explanation": (
            "Multiply both sides of a standard-form first-order linear ODE by the integrating factor mu(x) "
            "so the left side collapses into the derivative d/dx[y * mu(x)]."
        ),
        "is_important": True,
    },
    {
        "module_name": "Probability & Statistics",
        "topic": "Bayes' Theorem",
        "formula_title": "Bayes' Theorem",
        "latex_expression": r"P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}",
        "plain_explanation": (
            "Updates our prior belief P(A) after observing new evidence B using the likelihood P(B | A) "
            "normalized by the total evidence probability P(B)."
        ),
        "is_important": True,
    },
    {
        "module_name": "Probability & Statistics",
        "topic": "Normal & Binomial Distributions",
        "formula_title": "Binomial Distribution PMF & Moments",
        "latex_expression": r"P(X = k) = \binom{n}{k} p^k (1 - p)^{n - k},\quad \mu = np,\; \sigma^2 = np(1-p)",
        "plain_explanation": (
            "Models the number of successes k in n independent yes/no Bernoulli trials, each with "
            "constant success probability p."
        ),
        "is_important": False,
    },
    {
        "module_name": "Probability & Statistics",
        "topic": "Normal & Binomial Distributions",
        "formula_title": "Normal Distribution PDF & Z-Score",
        "latex_expression": r"f(x) = \frac{1}{\sigma\sqrt{2\pi}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right),\quad Z = \frac{X - \mu}{\sigma}",
        "plain_explanation": (
            "Bell-curve distribution defined by mean mu and standard deviation sigma. Converting X into "
            "a standard Z-score measures how many standard deviations X sits from the mean."
        ),
        "is_important": True,
    },
    {
        "module_name": "Discrete Mathematics",
        "topic": "Permutations & Counting",
        "formula_title": "Permutations & Combinations",
        "latex_expression": r"P(n, r) = \frac{n!}{(n - r)!},\quad C(n, r) = \binom{n}{r} = \frac{n!}{r!(n - r)!}",
        "plain_explanation": (
            "Use P(n, r) when selection order matters (arrangements), and C(n, r) when order does not "
            "matter (subsets or committees)."
        ),
        "is_important": False,
    },
    {
        "module_name": "Discrete Mathematics",
        "topic": "Pigeonhole Principle",
        "formula_title": "Generalized Pigeonhole Principle",
        "latex_expression": r"\text{Container Max} \ge \left\lceil \frac{N}{k} \right\rceil",
        "plain_explanation": (
            "When N items are distributed across k boxes, at least one box must hold at least ceil(N / k) "
            "items—useful for guaranteed collision and existence proofs."
        ),
        "is_important": False,
    },
    {
        "module_name": "Discrete Mathematics",
        "topic": "Graph Handshaking Lemma",
        "formula_title": "Graph Handshaking Lemma",
        "latex_expression": r"\sum_{v \in V} \deg(v) = 2|E|",
        "plain_explanation": (
            "Each undirected edge contributes 1 to the degree of each of its two endpoints, so the sum "
            "of vertex degrees is always twice the edge count—and odd-degree vertices must come in pairs."
        ),
        "is_important": True,
    },
)


class MathHubValidationError(ValueError):
    """Raised when math formula metadata fails validation."""


class MathFormulaNotFoundError(LookupError):
    """Raised when a requested formula record does not exist."""


def _normalize_user_email(user_email: str) -> str:
    clean = str(user_email or "").strip().lower()
    if not clean:
        raise MathHubValidationError("User email is required.")
    return clean


def _normalize_latex_input(latex_expression: str) -> str:
    clean = str(latex_expression or "").strip()
    if len(clean) >= 4 and clean.startswith("$$") and clean.endswith("$$"):
        clean = clean[2:-2].strip()
    elif len(clean) >= 2 and clean.startswith("$") and clean.endswith("$"):
        clean = clean[1:-1].strip()
    if not clean:
        raise MathHubValidationError("LaTeX expression is required.")
    if len(clean) > 2000:
        raise MathHubValidationError("LaTeX expression cannot exceed 2000 characters.")
    return clean


def _normalize_formula_row(row: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(row)
    out["is_important"] = bool(int(out.get("is_important") or 0))
    return out


def seed_default_math_formulas(
    user_email: str = DEFAULT_SEED_USER_EMAIL,
    db_path: Optional[Union[str, Path]] = None,
) -> int:
    """
    Idempotently pre-seed core engineering math starter formulas for `user_email`.
    Returns the number of inserted rows (0 if the user already has formulas).
    """
    owner = _normalize_user_email(user_email)
    _db.init_db(db_path)

    with _db.get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT COUNT(*) AS cnt FROM math_formulas WHERE LOWER(user_email) = LOWER(?);",
            (owner,),
        )
        row = cur.fetchone()
        existing = int(row["cnt"] if row else 0)
        if existing > 0:
            return 0

        insert_sql = """
        INSERT INTO math_formulas (
            user_email, module_name, topic, formula_title, latex_expression, plain_explanation, is_important
        ) VALUES (?, ?, ?, ?, ?, ?, ?);
        """
        inserted = 0
        for item in STARTER_MATH_FORMULAS:
            cur.execute(
                insert_sql,
                (
                    owner,
                    str(item["module_name"]).strip(),
                    str(item["topic"]).strip(),
                    str(item["formula_title"]).strip(),
                    str(item["latex_expression"]).strip(),
                    str(item["plain_explanation"]).strip(),
                    1 if bool(item.get("is_important", False)) else 0,
                ),
            )
            inserted += 1
        return inserted


def add_math_formula(
    user_email: str,
    module_name: str,
    topic: str,
    formula_title: str,
    latex_expression: str,
    plain_explanation: str = "",
    is_important: bool = False,
    db_path: Optional[Union[str, Path]] = None,
    actor_role: str = "Student",
    write_audit: bool = True,
) -> Dict[str, Any]:
    """Validate and insert a new custom math formula or theorem using parameterized SQL."""
    owner = _normalize_user_email(user_email)
    mod_clean = str(module_name or "").strip()
    topic_clean = str(topic or "").strip()
    title_clean = str(formula_title or "").strip()
    if not mod_clean:
        raise MathHubValidationError("Module name is required.")
    if not topic_clean:
        raise MathHubValidationError("Topic name is required.")
    if not title_clean:
        raise MathHubValidationError("Formula title is required.")
    if len(mod_clean) > 200 or len(topic_clean) > 200 or len(title_clean) > 200:
        raise MathHubValidationError("Module, topic, and formula title must be under 200 characters.")

    latex_clean = _normalize_latex_input(latex_expression)
    expl_clean = str(plain_explanation or "").strip()[:3000]
    imp_int = 1 if bool(is_important) else 0

    _db.init_db(db_path)
    sql = """
    INSERT INTO math_formulas (
        user_email, module_name, topic, formula_title, latex_expression, plain_explanation, is_important
    ) VALUES (?, ?, ?, ?, ?, ?, ?);
    """
    with _db.get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            sql,
            (owner, mod_clean, topic_clean, title_clean, latex_clean, expl_clean, imp_int),
        )
        new_id = int(cur.lastrowid or 0)

    if write_audit:
        _db.log_audit_event(
            actor_username=owner,
            actor_role=actor_role,
            action="Add Math Formula",
            target=f"{mod_clean} | {topic_clean}: {title_clean}",
            details=f"important={bool(imp_int)}",
            db_path=db_path,
        )

    return get_math_formula(new_id, db_path=db_path)


def get_math_formula(
    formula_id: int,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Fetch a single formula record by ID."""
    _db.init_db(db_path)
    with _db.get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, user_email, module_name, topic, formula_title,
                   latex_expression, plain_explanation, is_important, updated_at
            FROM math_formulas
            WHERE id = ?
            LIMIT 1;
            """,
            (int(formula_id),),
        )
        row = cur.fetchone()
    if not row:
        raise MathFormulaNotFoundError(f"Math formula id={formula_id} not found.")
    return _normalize_formula_row(_db.row_to_dict(row, cur))


def list_math_formulas(
    user_email: Optional[str] = None,
    module_name: Optional[str] = None,
    topic: Optional[str] = None,
    important_only: bool = False,
    search_query: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Query math formulas filtered by user, module, topic, important flag, and search query."""
    _db.init_db(db_path)
    conditions: List[str] = []
    params: List[Any] = []

    if user_email is not None and str(user_email).strip():
        conditions.append("LOWER(user_email) = LOWER(?)")
        params.append(str(user_email).strip())

    if module_name is not None and str(module_name).strip() and str(module_name).strip() != "All":
        conditions.append("LOWER(module_name) = LOWER(?)")
        params.append(str(module_name).strip())

    if topic is not None and str(topic).strip() and str(topic).strip() != "All":
        conditions.append("LOWER(topic) = LOWER(?)")
        params.append(str(topic).strip())

    if important_only:
        conditions.append("is_important = 1")

    if search_query and str(search_query).strip():
        like = f"%{str(search_query).strip().lower()}%"
        conditions.append(
            "("
            "LOWER(formula_title) LIKE ? OR "
            "LOWER(topic) LIKE ? OR "
            "LOWER(module_name) LIKE ? OR "
            "LOWER(latex_expression) LIKE ? OR "
            "LOWER(COALESCE(plain_explanation, '')) LIKE ?"
            ")"
        )
        params.extend([like, like, like, like, like])

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"""
    SELECT id, user_email, module_name, topic, formula_title,
           latex_expression, plain_explanation, is_important, updated_at
    FROM math_formulas
    {where_clause}
    ORDER BY is_important DESC, module_name ASC, topic ASC, id DESC;
    """
    with _db.get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(sql, params)
        rows = _db.rows_to_dicts(cur)

    return [_normalize_formula_row(r) for r in rows]


def list_math_modules_and_topics(
    user_email: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, List[str]]:
    """Return sorted distinct module names and topic names stored for `user_email`."""
    rows = list_math_formulas(user_email=user_email, db_path=db_path)
    modules = sorted({str(r["module_name"]) for r in rows if r.get("module_name")})
    topics = sorted({str(r["topic"]) for r in rows if r.get("topic")})
    return {"modules": modules, "topics": topics}


def toggle_formula_important(
    formula_id: int,
    is_important: Optional[bool] = None,
    user_email: Optional[str] = None,
    actor_role: str = "Student",
    db_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Toggle (or explicitly set) the `is_important` star flag for a math formula."""
    existing = get_math_formula(formula_id, db_path=db_path)
    owner = str(existing.get("user_email") or "").strip().lower()
    if user_email is not None and str(user_email).strip():
        actor_clean = str(user_email).strip().lower()
        if actor_role != "Admin" and owner != actor_clean:
            raise PermissionError("Access denied: cannot modify another user's formula.")

    next_bool = (not bool(existing.get("is_important"))) if is_important is None else bool(is_important)
    next_int = 1 if next_bool else 0

    with _db.get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            UPDATE math_formulas
            SET is_important = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?;
            """,
            (next_int, int(formula_id)),
        )

    return get_math_formula(formula_id, db_path=db_path)


def delete_math_formula(
    formula_id: int,
    user_email: Optional[str] = None,
    actor_role: str = "Student",
    db_path: Optional[Union[str, Path]] = None,
    write_audit: bool = True,
) -> bool:
    """Delete a formula record after ownership verification."""
    existing = get_math_formula(formula_id, db_path=db_path)
    owner = str(existing.get("user_email") or "").strip().lower()
    if user_email is not None and str(user_email).strip():
        actor_clean = str(user_email).strip().lower()
        if actor_role != "Admin" and owner != actor_clean:
            raise PermissionError("Access denied: cannot delete another user's formula.")

    with _db.get_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM math_formulas WHERE id = ?;", (int(formula_id),))
        deleted = cur.rowcount > 0

    if deleted and write_audit:
        _db.log_audit_event(
            actor_username=str(user_email or owner or "user").strip(),
            actor_role=actor_role,
            action="Delete Math Formula",
            target=f"{existing.get('module_name')} | {existing.get('formula_title')}",
            details=f"Removed formula id={formula_id}",
            db_path=db_path,
        )
    return deleted
