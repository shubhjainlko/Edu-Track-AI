"""
tests/test_math_hub.py - Unit & UI Tests for Phase 2 Mathematics Topic & Formula Hub.

Covers:
1. Idempotent starter seeding across Linear Algebra, Calculus & Differential Equations,
   Probability & Statistics, and Discrete Mathematics.
2. Formula creation, LaTeX normalization, validation errors, and deletion.
3. Filtering by module, topic, search query (title/topic/LaTeX/intuition), SQLi safety,
   and `important_only` filter.
4. Important-flag toggling (`toggle_formula_important`) and per-user ownership isolation.
5. Cross-dialect PostgreSQL compatibility and UI rendering (`st.latex`, `st.toggle`, `html.escape`).
"""

from __future__ import annotations

import sqlite3
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def test_starter_seeding_is_idempotent_and_covers_core_modules(tmp_path: Path) -> None:
    from src.math_hub import (
        MATH_CORE_MODULES,
        list_math_formulas,
        list_math_modules_and_topics,
        seed_default_math_formulas,
    )

    db_file = tmp_path / "math_seed.db"
    user_a = "aarav.sharma@edutrack.local"
    user_b = "ishaan.verma@edutrack.local"

    inserted_first = seed_default_math_formulas(user_email=user_a, db_path=db_file)
    assert inserted_first >= 10
    assert seed_default_math_formulas(user_email=user_a, db_path=db_file) == 0

    meta = list_math_modules_and_topics(user_email=user_a, db_path=db_file)
    for mod in MATH_CORE_MODULES:
        assert mod in meta["modules"]
    for expected_topic in (
        "Eigenvalues & Determinants",
        "Taylor Series",
        "Integration by Parts",
        "First-Order Linear ODE",
        "Bayes' Theorem",
        "Normal & Binomial Distributions",
        "Pigeonhole Principle",
        "Graph Handshaking Lemma",
    ):
        assert expected_topic in meta["topics"]

    # Separate user receives independent starter set
    inserted_b = seed_default_math_formulas(user_email=user_b, db_path=db_file)
    assert inserted_b == inserted_first
    assert len(list_math_formulas(user_email=user_a, db_path=db_file)) == inserted_first


def test_formula_creation_validation_and_search_filtering(tmp_path: Path) -> None:
    from src.math_hub import (
        MathHubValidationError,
        add_math_formula,
        delete_math_formula,
        list_math_formulas,
        seed_default_math_formulas,
    )

    db_file = tmp_path / "math_filter.db"
    owner = "student@edutrack.local"
    seed_default_math_formulas(user_email=owner, db_path=db_file)

    # Validation checks
    with pytest.raises(MathHubValidationError):
        add_math_formula(owner, "", "Topic", "Title", r"x^2", db_path=db_file)
    with pytest.raises(MathHubValidationError):
        add_math_formula(owner, "Linear Algebra", "", "Title", r"x^2", db_path=db_file)
    with pytest.raises(MathHubValidationError):
        add_math_formula(owner, "Linear Algebra", "Topic", "  ", r"x^2", db_path=db_file)
    with pytest.raises(MathHubValidationError):
        add_math_formula(owner, "Linear Algebra", "Topic", "Title", "   ", db_path=db_file)

    # Create custom formula with outer $$ markers normalized cleanly
    created = add_math_formula(
        user_email=owner,
        module_name="Module 3: Vector Calculus",
        topic="Stokes' Theorem",
        formula_title="Stokes Surface-Contour Identity",
        latex_expression=r"$$\iint_S (\nabla \times \mathbf{F}) \cdot d\mathbf{S} = \oint_{\partial S} \mathbf{F} \cdot d\mathbf{r}$$",
        plain_explanation="Converts surface curl integral into a boundary line integral.",
        is_important=True,
        db_path=db_file,
    )
    assert created["id"] > 0
    assert not created["latex_expression"].startswith("$$")
    assert created["is_important"] is True

    # Filter by module & topic
    mod_filtered = list_math_formulas(
        user_email=owner,
        module_name="Module 3: Vector Calculus",
        topic="Stokes' Theorem",
        db_path=db_file,
    )
    assert [f["id"] for f in mod_filtered] == [created["id"]]

    # Search across title / explanation / LaTeX
    curl_hits = list_math_formulas(user_email=owner, search_query="boundary line integral", db_path=db_file)
    assert any(f["id"] == created["id"] for f in curl_hits)

    bayes_hits = list_math_formulas(user_email=owner, search_query="bayes", db_path=db_file)
    assert len(bayes_hits) == 1
    assert bayes_hits[0]["topic"] == "Bayes' Theorem"

    # SQL injection payload in search query remains safe
    sqli = list_math_formulas(user_email=owner, search_query="'; DROP TABLE math_formulas; --", db_path=db_file)
    assert sqli == []
    assert len(list_math_formulas(user_email=owner, db_path=db_file)) >= 11

    assert delete_math_formula(created["id"], user_email=owner, db_path=db_file) is True


def test_important_flag_toggling_and_ownership(tmp_path: Path) -> None:
    from src.math_hub import (
        add_math_formula,
        list_math_formulas,
        toggle_formula_important,
    )

    db_file = tmp_path / "math_important.db"
    owner = "owner@edutrack.local"
    other = "other@edutrack.local"

    f1 = add_math_formula(
        user_email=owner,
        module_name="Discrete Mathematics",
        topic="Recurrence Relations",
        formula_title="Master Theorem Case 2",
        latex_expression=r"T(n) = aT(n/b) + \Theta(n^{\log_b a})",
        plain_explanation="Balanced work across recursion tree levels adds a log n factor.",
        is_important=False,
        db_path=db_file,
    )
    assert f1["is_important"] is False
    assert list_math_formulas(user_email=owner, important_only=True, db_path=db_file) == []

    # Flip False -> True
    flipped_on = toggle_formula_important(f1["id"], user_email=owner, db_path=db_file)
    assert flipped_on["is_important"] is True
    imp_list = list_math_formulas(user_email=owner, important_only=True, db_path=db_file)
    assert [row["id"] for row in imp_list] == [f1["id"]]

    # Non-owner student cannot toggle another user's formula
    with pytest.raises(PermissionError):
        toggle_formula_important(f1["id"], user_email=other, actor_role="Student", db_path=db_file)

    # Flip True -> False
    flipped_off = toggle_formula_important(f1["id"], user_email=owner, db_path=db_file)
    assert flipped_off["is_important"] is False
    assert list_math_formulas(user_email=owner, important_only=True, db_path=db_file) == []


def test_math_hub_postgresql_translation_and_ui_xss_escaping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.db as db_mod
    from src.math_hub import add_math_formula, list_math_formulas

    # 1. PostgreSQL RETURNING id translation
    t_sql, bound = db_mod._translate_sql_for_sa(
        "INSERT INTO math_formulas (user_email, module_name, topic, formula_title, latex_expression, plain_explanation, is_important) VALUES (?, ?, ?, ?, ?, ?, ?);",
        ("u@x.com", "Linear Algebra", "Rank", "Rank-Nullity", r"\operatorname{rank}(A)+\operatorname{nullity}(A)=n", "", 1),
        dialect="postgresql",
        add_returning_id=True,
    )
    assert "RETURNING id" in t_sql
    assert bound["p_1"] == "Linear Algebra"

    # 2. Mocked PostgreSQL persistence check
    pg_shadow = tmp_path / "pg_math.db"
    db_mod.init_db(pg_shadow)
    monkeypatch.setenv("DATABASE_URL", "postgresql://pg:Secret99@localhost:5432/edutrack")

    @contextmanager
    def _mock_pg_conn(_db_path=None):
        conn = sqlite3.connect(pg_shadow)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    with (
        patch.object(db_mod, "get_connection", side_effect=_mock_pg_conn),
        patch.object(db_mod, "init_db", return_value=None),
    ):
        pg_row = add_math_formula(
            user_email="pg.student@edutrack.local",
            module_name="Linear Algebra",
            topic="Rank-Nullity Theorem",
            formula_title="Rank-Nullity Identity",
            latex_expression=r"\operatorname{rank}(A) + \operatorname{nullity}(A) = n",
            plain_explanation="Dimension of column space plus null space equals column count.",
            is_important=True,
        )
        assert pg_row["id"] > 0
        assert len(list_math_formulas(user_email="pg.student@edutrack.local")) == 1

    # 3. UI render & HTML XSS escaping verification
    monkeypatch.setenv("DATABASE_URL", "")
    sqlite_ui_db = tmp_path / "math_ui.db"
    ui_owner = "math.ui@edutrack.local"
    add_math_formula(
        user_email=ui_owner,
        module_name='<script>alert("mod")</script>Linear Algebra',
        topic="Eigenvalues",
        formula_title='<img src=x onerror=alert(1)>Characteristic Poly',
        latex_expression=r"\det(A - \lambda I) = 0",
        plain_explanation='<script>alert("xss")</script>Eigenvalues scale vectors.',
        is_important=True,
        db_path=sqlite_ui_db,
    )

    from ui.subject_hub import render_my_five_subjects_view

    def _make_ctx() -> MagicMock:
        ctx = MagicMock()
        ctx.__enter__ = lambda _self=None: ctx
        ctx.__exit__ = lambda *_args: False
        return ctx

    rendered_markdowns: list[str] = []
    mock_st = MagicMock()
    mock_st.session_state = {}
    mock_st.columns.side_effect = lambda spec: [_make_ctx() for _ in range(spec if isinstance(spec, int) else len(spec))]
    mock_st.expander.side_effect = lambda *a, **kw: _make_ctx()
    mock_st.form.side_effect = lambda *a, **kw: _make_ctx()
    mock_st.container.side_effect = lambda *a, **kw: _make_ctx()
    mock_st.radio.return_value = "Mathematics"
    mock_st.selectbox.return_value = "All"
    mock_st.text_input.return_value = ""
    mock_st.number_input.return_value = 1
    mock_st.file_uploader.return_value = None
    mock_st.form_submit_button.return_value = False
    mock_st.toggle.return_value = False
    mock_st.checkbox.return_value = False
    mock_st.button.return_value = False
    mock_st.markdown.side_effect = lambda body, **kw: rendered_markdowns.append(str(body))

    with patch("ui.subject_hub.st", mock_st):
        render_my_five_subjects_view(
            user_email=ui_owner,
            user_role="Student",
            db_path=sqlite_ui_db,
            upload_root=tmp_path / "uploads",
            key_prefix="test_math_ui",
        )

    assert mock_st.toggle.called
    assert mock_st.latex.called
    joined_html = "\n".join(rendered_markdowns)
    assert "<script>" not in joined_html
    assert "<img " not in joined_html
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in joined_html
    assert "&lt;img src=x onerror=alert(1)&gt;" in joined_html
