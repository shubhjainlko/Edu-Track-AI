"""
db.py - SQLite Database Management Module for Edu Track AI.

Manages relational persistence for student profiles, enrollment status,
and academic metadata with configurable database paths, context-managed connections,
and schema initialization.
"""

import os
import re
import sqlite3
from collections.abc import Iterable, Mapping, Sequence as ABCSequence
from contextlib import contextmanager
from pathlib import Path
import threading
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Type, Union
from urllib.parse import urlparse

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "dataset" / "edutrack.db"
_ENGINE_CACHE: Dict[str, Any] = {}
_INITIALIZED_PG_URLS: set[str] = set()
_INITIALIZED_SQLITE_PATHS: set[str] = set()
_WAL_INITIALIZED_SQLITE: set[str] = set()
_INIT_DB_LOCK = threading.Lock()


def get_integrity_error_types() -> Tuple[Type[BaseException], ...]:
    """Return tuple of DB IntegrityError exception classes across SQLite, SQLAlchemy, and psycopg2."""
    err_types: List[Type[BaseException]] = [sqlite3.IntegrityError]
    try:
        from sqlalchemy.exc import IntegrityError as SAIntegrityError

        err_types.append(SAIntegrityError)
    except ImportError:
        pass
    try:
        import psycopg2

        err_types.append(psycopg2.IntegrityError)
    except ImportError:
        pass
    return tuple(err_types)


DB_INTEGRITY_ERRORS: Tuple[Type[BaseException], ...] = get_integrity_error_types()


def is_unique_constraint_error(err: BaseException) -> bool:
    """Return True if an IntegrityError indicates a unique constraint / duplicate key violation on SQLite or PostgreSQL."""
    msg = str(err or "").lower()
    return any(tok in msg for tok in ("unique", "duplicate key", "already exists"))


def _is_default_target(custom_path: Optional[Union[str, Path]]) -> bool:
    """Return True when caller did not specify an explicit non-default SQLite path."""
    if custom_path is None:
        return True
    try:
        return Path(custom_path).resolve() == DEFAULT_DB_PATH.resolve()
    except Exception:
        return False


def _load_dotenv_if_available() -> None:
    """Load local .env file if python-dotenv is installed (skipped during pytest isolation)."""
    if os.getenv("PYTEST_CURRENT_TEST"):
        return
    try:
        from dotenv import load_dotenv

        pkg_env = Path(__file__).resolve().parent.parent / ".env"
        root_env = Path(__file__).resolve().parent.parent.parent / ".env"
        if pkg_env.exists():
            load_dotenv(dotenv_path=pkg_env, override=False)
        elif root_env.exists():
            load_dotenv(dotenv_path=root_env, override=False)
        else:
            load_dotenv(override=False)
    except ImportError:
        pass


def _normalize_database_url(raw_url: str) -> str:
    """Normalize PostgreSQL connection URLs for SQLAlchemy and validate scheme."""
    cleaned = str(raw_url or "").strip()
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if not scheme.startswith("postgres"):
        raise ValueError("READ_DATABASE_URL must use a PostgreSQL scheme.")
    if cleaned.startswith("postgres://"):
        return "postgresql+psycopg2://" + cleaned[len("postgres://"):]
    if cleaned.startswith("postgresql://"):
        return "postgresql+psycopg2://" + cleaned[len("postgresql://"):]
    return cleaned


def resolve_database_config(custom_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """
    Resolve database backend configuration from `DATABASE_URL` (env / `.env` / `st.secrets`)
    for cloud PostgreSQL deployments, falling back cleanly to local SQLite (`dataset/edutrack.db`).
    Credentials are always masked in `masked_url`.
    """
    _load_dotenv_if_available()
    raw_url = os.getenv("DATABASE_URL", "").strip()
    if not raw_url:
        try:
            import streamlit as st
            sec_url = st.secrets.get("DATABASE_URL", "")
            if isinstance(sec_url, str) and sec_url.strip():
                raw_url = sec_url.strip()
        except Exception:
            pass

    if raw_url and _is_default_target(custom_path):
        parsed = urlparse(raw_url)
        scheme = (parsed.scheme or "").lower()
        if scheme.startswith("postgres"):
            sa_url = raw_url
            if sa_url.startswith("postgres://"):
                sa_url = "postgresql+psycopg2://" + sa_url[len("postgres://"):]
            elif sa_url.startswith("postgresql://"):
                sa_url = "postgresql+psycopg2://" + sa_url[len("postgresql://"):]
            host = parsed.hostname or "localhost"
            port = f":{parsed.port}" if parsed.port else ""
            dbname = parsed.path or "/edutrack"
            return {
                "backend": "postgresql",
                "is_external": True,
                "url": raw_url,
                "sqlalchemy_url": sa_url,
                "masked_url": f"postgresql://***@{host}{port}{dbname}",
                "sqlite_path": get_db_path(custom_path),
            }

    db_file = get_db_path(custom_path)
    sqlite_url = f"sqlite:///{db_file.as_posix()}"
    return {
        "backend": "sqlite",
        "is_external": False,
        "url": sqlite_url,
        "sqlalchemy_url": sqlite_url,
        "masked_url": sqlite_url,
        "sqlite_path": db_file,
    }


def get_pool_config() -> Dict[str, Any]:
    """Return SQLAlchemy connection pool settings tuned for high-concurrency traffic."""
    return {
        "pool_pre_ping": True,
        "pool_size": max(1, int(os.getenv("DB_POOL_SIZE", "20"))),
        "max_overflow": max(0, int(os.getenv("DB_MAX_OVERFLOW", "40"))),
        "pool_timeout": max(5, int(os.getenv("DB_POOL_TIMEOUT", "30"))),
        "pool_recycle": max(60, int(os.getenv("DB_POOL_RECYCLE", "1800"))),
    }


def get_sqlalchemy_engine(custom_path: Optional[Union[str, Path]] = None) -> Any:
    """Return a cached SQLAlchemy Engine for PostgreSQL (`DATABASE_URL`) or SQLite fallback."""
    from sqlalchemy import create_engine

    cfg = resolve_database_config(custom_path=custom_path)
    sa_url = cfg["sqlalchemy_url"]
    cached = _ENGINE_CACHE.get(sa_url)
    if cached is not None:
        return cached
    pool_cfg = get_pool_config()
    kwargs: Dict[str, Any] = {"future": True, "pool_pre_ping": pool_cfg["pool_pre_ping"]}
    if cfg["backend"] == "sqlite":
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        kwargs["pool_size"] = pool_cfg["pool_size"]
        kwargs["max_overflow"] = pool_cfg["max_overflow"]
        kwargs["pool_timeout"] = pool_cfg["pool_timeout"]
        kwargs["pool_recycle"] = pool_cfg["pool_recycle"]
    engine = create_engine(sa_url, **kwargs)
    _ENGINE_CACHE[sa_url] = engine
    return engine


def get_database_backend(custom_path: Optional[Union[str, Path]] = None) -> str:
    """Return active database backend name: `'postgresql'` or `'sqlite'`."""
    return str(resolve_database_config(custom_path=custom_path)["backend"])


class _CompatRow:
    """Row wrapper supporting mapping access (`row['col']`), index access (`row[0]`), `_mapping`, and `dict(row)`."""

    def __init__(self, keys: Sequence[str], values: Sequence[Any]) -> None:
        self._keys = list(keys)
        self._values = list(values)
        self._mapping = dict(zip(self._keys, self._values))

    def __getitem__(self, item: Union[str, int]) -> Any:
        if isinstance(item, int):
            return self._values[item]
        return self._mapping[item]

    def get(self, key: str, default: Any = None) -> Any:
        return self._mapping.get(key, default)

    def keys(self) -> List[str]:
        return list(self._keys)

    def values(self) -> List[Any]:
        return list(self._values)

    def items(self) -> List[Tuple[str, Any]]:
        return list(zip(self._keys, self._values))

    def to_dict(self) -> Dict[str, Any]:
        return dict(self._mapping)

    def __contains__(self, key: object) -> bool:
        return key in self._mapping

    def __iter__(self) -> Iterator[Any]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return f"_CompatRow({self._mapping!r})"


def row_to_dict(row: Any, cursor: Optional[Any] = None) -> Dict[str, Any]:
    """
    Safely convert any database row (`sqlite3.Row`, SQLAlchemy `Row` or `RowMapping`,
    `_CompatRow`, `dict`, `Mapping`, or raw DB-API tuple with `cursor.description`)
    into a plain Python dictionary.
    """
    if row is None:
        return {}
    if isinstance(row, Mapping):
        return dict(row)
    if hasattr(row, "_mapping"):
        return dict(row._mapping)
    if hasattr(row, "keys") and callable(row.keys):
        return {k: row[k] for k in row.keys()}
    if isinstance(row, (tuple, list)):
        desc = getattr(cursor, "description", None) if cursor is not None else None
        if desc:
            cols = [col[0] for col in desc]
            return dict(zip(cols, row))
        return {str(i): v for i, v in enumerate(row)}
    return dict(row)


def _is_connection_like(obj: Any) -> bool:
    """Return True if obj looks like a DB connection rather than a cursor, Result, or row container."""
    if isinstance(obj, sqlite3.Connection) or isinstance(obj, _SQLAlchemyCompatConnection):
        return True
    if (
        hasattr(obj, "execute")
        and not hasattr(obj, "fetchall")
        and not hasattr(obj, "mappings")
        and not hasattr(obj, "_mapping")
        and not isinstance(obj, (Mapping, ABCSequence))
    ):
        return True
    return False


def _is_single_row_obj(obj: Any) -> bool:
    """Return True if obj represents a single row or mapping rather than a sequence of rows."""
    if isinstance(obj, (Mapping, _CompatRow)):
        return True
    if hasattr(obj, "_mapping"):
        return True
    if hasattr(obj, "keys") and callable(obj.keys) and not hasattr(obj, "all") and not hasattr(obj, "fetchall"):
        return True
    return False


def rows_to_dicts(obj: Any, cursor: Optional[Any] = None) -> List[Dict[str, Any]]:
    """
    Convert query results from any connection/cursor/result type into a list of dicts:
    - SQLAlchemy `Result` / `CursorResult` (`obj.mappings().all()`)
    - SQLAlchemy `MappingResult` (`obj.all()`)
    - DB-API cursors (`sqlite3.Cursor`, `_SQLAlchemyCompatCursor`, `psycopg2` cursor)
    - Lists/tuples/iterables of `RowMapping` / `Row` / `sqlite3.Row` / `_CompatRow` / `dict` / tuples
    Raises a clear `TypeError` if a connection object is passed directly.
    """
    if obj is None:
        return []
    if _is_connection_like(obj):
        raise TypeError(
            "rows_to_dicts() received a database connection instead of a cursor, SQLAlchemy Result, "
            "or row sequence. Execute the query via `cursor = conn.cursor(); cursor.execute(...)` "
            "or pass the cursor/Result returned by `conn.execute(...)`."
        )
    if hasattr(obj, "mappings") and callable(obj.mappings):
        mapped = obj.mappings()
        items = mapped.all() if hasattr(mapped, "all") and callable(mapped.all) else mapped
        return [dict(m) if isinstance(m, Mapping) else row_to_dict(m, cursor=cursor) for m in items]
    if hasattr(obj, "all") and callable(obj.all) and not hasattr(obj, "fetchall"):
        return [row_to_dict(r, cursor=cursor or obj) for r in obj.all()]
    if hasattr(obj, "fetchall") and callable(obj.fetchall):
        fetched = obj.fetchall()
        return [row_to_dict(r, cursor=cursor or obj) for r in fetched]
    if _is_single_row_obj(obj):
        return [row_to_dict(obj, cursor=cursor)]
    if isinstance(obj, (str, bytes)):
        raise TypeError(f"rows_to_dicts() expected a cursor, Result, or row sequence, got {type(obj).__name__}.")
    if isinstance(obj, Iterable):
        return [row_to_dict(r, cursor=cursor) for r in obj]
    raise TypeError(f"rows_to_dicts() cannot convert unsupported object of type {type(obj).__name__}.")


class _CompatResult:
    """Cursor-like wrapper around SQLAlchemy Result."""

    def __init__(
        self,
        rows: List[_CompatRow],
        rowcount: int = 0,
        lastrowid: int = 0,
        description: Optional[List[Tuple[str, Any, None, None, None, None, None]]] = None,
    ) -> None:
        self._rows = rows
        self.rowcount = rowcount
        self.lastrowid = lastrowid
        self.description = description

    def fetchone(self) -> Optional[_CompatRow]:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> List[_CompatRow]:
        return list(self._rows)


def _translate_sql_for_sa(
    sql: str,
    params: Any,
    dialect: str = "postgresql",
    add_returning_id: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    """Convert `?` positional placeholders and SQLite `INSERT OR IGNORE` / `RETURNING id` for SQLAlchemy."""
    out_sql = sql.strip()
    if dialect == "postgresql":
        if re.match(r"^INSERT\s+OR\s+IGNORE\s+INTO\s+", out_sql, flags=re.IGNORECASE):
            out_sql = re.sub(r"^INSERT\s+OR\s+IGNORE\s+INTO\s+", "INSERT INTO ", out_sql, flags=re.IGNORECASE)
            out_sql = out_sql.rstrip(";") + " ON CONFLICT DO NOTHING"
        elif (
            add_returning_id
            and re.match(
                r"^INSERT\s+INTO\s+(students|subjects|academic_records|attendance_records|users|interventions|study_checkins|audit_logs|study_materials|quiz_attempts|code_snippets)\b",
                out_sql,
                flags=re.IGNORECASE,
            )
            and "RETURNING" not in out_sql.upper()
            and "DO NOTHING" not in out_sql.upper()
        ):
            out_sql = out_sql.rstrip(";") + " RETURNING id"

    if isinstance(params, dict):
        bound: Dict[str, Any] = dict(params)
        final_sql = out_sql
    elif params is None:
        bound = {}
        final_sql = out_sql
    else:
        seq = list(params)
        bound = {}
        parts: List[str] = []
        p_idx = 0
        in_single_quote = False
        i = 0
        n = len(out_sql)
        while i < n:
            ch = out_sql[i]
            if ch == "'":
                if in_single_quote and i + 1 < n and out_sql[i + 1] == "'":
                    parts.append("''")
                    i += 2
                    continue
                in_single_quote = not in_single_quote
                parts.append(ch)
            elif ch == "?" and not in_single_quote and p_idx < len(seq):
                pname = f"p_{p_idx}"
                parts.append(f":{pname}")
                bound[pname] = seq[p_idx]
                p_idx += 1
            else:
                parts.append(ch)
            i += 1
        final_sql = "".join(parts)

    if dialect == "postgresql":
        final_sql = re.sub(
            r"\bCOALESCE\s*\(\s*([^,()]+?)\s*,\s*CURRENT_DATE\s*\)",
            r"COALESCE(CAST(\1 AS TEXT), CAST(CURRENT_DATE AS TEXT))",
            final_sql,
            flags=re.IGNORECASE,
        )

    return final_sql, bound


class _SQLAlchemyCompatCursor:
    """Stateful DB-API-like cursor backed by a SQLAlchemy Connection."""

    def __init__(self, sa_conn: Any, dialect: str = "postgresql") -> None:
        self._conn = sa_conn
        self._dialect = dialect
        self._rows: List[_CompatRow] = []
        self._pos: int = 0
        self.rowcount: int = 0
        self.lastrowid: int = 0
        self.description: Optional[List[Tuple[str, Any, None, None, None, None, None]]] = None

    def execute(self, sql: str, params: Any = None) -> "_SQLAlchemyCompatCursor":
        from sqlalchemy import text

        t_sql, bound = _translate_sql_for_sa(
            sql,
            params,
            dialect=self._dialect,
            add_returning_id=(self._dialect == "postgresql"),
        )
        res = self._conn.execute(text(t_sql), bound)
        rows: List[_CompatRow] = []
        desc = None
        if res.returns_rows:
            cols = list(res.keys())
            desc = [(c, None, None, None, None, None, None) for c in cols]
            rows = [_CompatRow(cols, tuple(r)) for r in res.fetchall()]
        last_id = 0
        if rows and "RETURNING" in t_sql.upper() and len(rows[0]) > 0:
            try:
                last_id = int(rows[0][0] or 0)
            except Exception:
                last_id = 0
            if "RETURNING" not in sql.upper():
                # Preserve normal cursor semantics for callers not expecting RETURNING rows
                rows = []
                desc = None
        else:
            raw_lastrowid = getattr(res, "lastrowid", None)
            if raw_lastrowid is not None:
                try:
                    last_id = int(raw_lastrowid or 0)
                except Exception:
                    last_id = 0
            else:
                try:
                    pk = res.inserted_primary_key
                    if pk:
                        last_id = int(pk[0] or 0)
                except Exception:
                    last_id = 0

        self._rows = rows
        self._pos = 0
        self.description = desc
        self.rowcount = int(res.rowcount or 0)
        self.lastrowid = last_id
        return self

    def executemany(self, sql: str, seq_of_params: Sequence[Any]) -> "_SQLAlchemyCompatCursor":
        from sqlalchemy import text

        items = list(seq_of_params)
        self._rows = []
        self._pos = 0
        self.description = None
        if not items:
            self.rowcount = 0
            self.lastrowid = 0
            return self

        first = items[0]
        if isinstance(first, Mapping) and all(isinstance(p, Mapping) for p in items):
            t_sql, _ = _translate_sql_for_sa(sql, first, dialect=self._dialect, add_returning_id=False)
            batch = [dict(p) for p in items]
            res = self._conn.execute(text(t_sql), batch)
            self.rowcount = int(res.rowcount or len(batch))
            self.lastrowid = int(getattr(res, "lastrowid", 0) or 0)
            return self

        if isinstance(first, (tuple, list)) and all(isinstance(p, (tuple, list)) and len(p) == len(first) for p in items):
            t_sql, first_bound = _translate_sql_for_sa(sql, first, dialect=self._dialect, add_returning_id=False)
            if len(first_bound) == len(first):
                batch = [{f"p_{i}": val for i, val in enumerate(p)} for p in items]
                res = self._conn.execute(text(t_sql), batch)
                self.rowcount = int(res.rowcount or len(batch))
                self.lastrowid = int(getattr(res, "lastrowid", 0) or 0)
                return self

        total = 0
        last_id = 0
        for p in items:
            self.execute(sql, p)
            total += max(0, self.rowcount)
            last_id = self.lastrowid
        self._rows = []
        self._pos = 0
        self.rowcount = total
        self.lastrowid = last_id
        return self

    def fetchone(self) -> Optional[_CompatRow]:
        if self._pos >= len(self._rows):
            return None
        row = self._rows[self._pos]
        self._pos += 1
        return row

    def fetchmany(self, size: int = 1) -> List[_CompatRow]:
        if size <= 0 or self._pos >= len(self._rows):
            return []
        end = min(len(self._rows), self._pos + int(size))
        chunk = self._rows[self._pos:end]
        self._pos = end
        return chunk

    def fetchall(self) -> List[_CompatRow]:
        if self._pos >= len(self._rows):
            return []
        rest = self._rows[self._pos:]
        self._pos = len(self._rows)
        return rest

    def close(self) -> None:
        self._rows = []
        self._pos = 0

    def __iter__(self) -> Iterator[_CompatRow]:
        return iter(self.fetchall())


class _SQLAlchemyCompatConnection:
    """Lightweight DB-API-like wrapper over a SQLAlchemy Connection for dual-dialect SQL."""

    def __init__(self, sa_conn: Any, dialect: str = "postgresql") -> None:
        self._conn = sa_conn
        self._dialect = dialect

    def execute(self, sql: str, params: Any = None) -> _SQLAlchemyCompatCursor:
        cur = _SQLAlchemyCompatCursor(self._conn, dialect=self._dialect)
        return cur.execute(sql, params)

    def executemany(self, sql: str, seq_of_params: Sequence[Any]) -> _SQLAlchemyCompatCursor:
        cur = _SQLAlchemyCompatCursor(self._conn, dialect=self._dialect)
        return cur.executemany(sql, seq_of_params)

    def cursor(self) -> _SQLAlchemyCompatCursor:
        return _SQLAlchemyCompatCursor(self._conn, dialect=self._dialect)

    def commit(self) -> None:
        """No-op inside `engine.begin()` context; commits if explicit transaction exists."""
        return None

    def rollback(self) -> None:
        """Roll back current SQLAlchemy transaction if active."""
        try:
            self._conn.rollback()
        except Exception:
            pass

    def close(self) -> None:
        """No-op for pooled context-managed connections."""
        return None

    def executemany(self, sql: str, seq_of_params: Sequence[Any]) -> _SQLAlchemyCompatCursor:
        cur = _SQLAlchemyCompatCursor(self._conn, dialect=self._dialect)
        return cur.executemany(sql, seq_of_params)

    def cursor(self) -> _SQLAlchemyCompatCursor:
        return _SQLAlchemyCompatCursor(self._conn, dialect=self._dialect)


def get_db_path(custom_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolve database path from argument, env variable, or default dataset/edutrack.db."""
    if custom_path is not None:
        target = Path(custom_path)
    elif os.getenv("EDUTRACK_DB_PATH"):
        target = Path(os.getenv("EDUTRACK_DB_PATH"))
    else:
        target = DEFAULT_DB_PATH

    if not target.is_absolute():
        if not target.exists():
            candidate = Path(__file__).resolve().parent.parent / target
            if candidate.exists() or candidate.parent.exists():
                target = candidate

    target.parent.mkdir(parents=True, exist_ok=True)
    return target


@contextmanager
def get_connection(db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH) -> Iterator[Any]:
    """
    Context manager providing a transactional database connection:
    - Uses SQLAlchemy + PostgreSQL when `DATABASE_URL` is configured (and no custom SQLite path is given).
    - Falls back to local SQLite (`PRAGMA foreign_keys = ON`) for local development and tests.
    """
    cfg = resolve_database_config(custom_path=db_path)
    if cfg["backend"] == "postgresql":
        engine = get_sqlalchemy_engine(custom_path=db_path)
        with engine.begin() as sa_conn:
            yield _SQLAlchemyCompatConnection(sa_conn, dialect="postgresql")
        return

    resolved_path = get_db_path(db_path)
    conn = sqlite3.connect(resolved_path, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 15000;")
    if str(resolved_path) not in _WAL_INITIALIZED_SQLITE:
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
        except sqlite3.Error:
            pass
        _WAL_INITIALIZED_SQLITE.add(str(resolved_path))
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# Alias for backward compatibility
get_db_connection = get_connection


@contextmanager
def get_read_connection(
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
    allow_sqlite_fallback: bool = True,
) -> Iterator[Any]:
    """
    Read-optimized connection with failover:
      - Uses `READ_DATABASE_URL` if configured and reachable,
      - Falls back to primary `DATABASE_URL` or local SQLite (`get_db_path(db_path)`).
    """
    read_url = os.getenv("READ_DATABASE_URL", "").strip()
    if read_url and (db_path is None or Path(str(db_path)).resolve() == DEFAULT_DB_PATH.resolve()):
        try:
            sa_url = _normalize_database_url(read_url)
            engine = create_engine(sa_url, pool_pre_ping=True, future=True)
            with engine.connect() as sa_conn:
                yield _SQLAlchemyCompatConnection(sa_conn, dialect="postgresql")
            return
        except Exception:
            try:
                from src.failover import record_failover_event
                record_failover_event("Read replica unavailable; falling back to primary/SQLite.", mode="failover")
            except Exception:
                pass

    try:
        with get_connection(db_path) as conn:
            yield conn
    except Exception:
        if not allow_sqlite_fallback:
            raise
        try:
            from src.failover import record_failover_event
            record_failover_event("Primary DB unavailable; falling back to local SQLite.", mode="sqlite_fallback")
        except Exception:
            pass
        resolved_path = get_db_path(db_path)
        conn = sqlite3.connect(resolved_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()


def init_db(db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH, force: bool = False) -> None:
    """
    Initialize database schema and indices across both SQLite and PostgreSQL.
    Idempotent and safe to run multiple times; skips redundant DDL round-trips
    for an already-initialized PostgreSQL URL in the current process unless `force=True`.
    """
    cfg = resolve_database_config(custom_path=db_path)
    is_pg = cfg["backend"] == "postgresql"
    sa_url = str(cfg.get("sqlalchemy_url", ""))
    sqlite_key = str(get_db_path(db_path))
    with _INIT_DB_LOCK:
        if is_pg and not force and sa_url in _INITIALIZED_PG_URLS:
            return
        if not is_pg and not force and sqlite_key in _INITIALIZED_SQLITE_PATHS:
            return
        pk_def = "SERIAL PRIMARY KEY" if is_pg else "INTEGER PRIMARY KEY AUTOINCREMENT"
        real_type = "DOUBLE PRECISION" if is_pg else "REAL"

    with get_connection(db_path) as conn:
        if not is_pg:
            conn.execute("PRAGMA foreign_keys = ON;")

        # 1. Students table
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS students (
                id {pk_def},
                student_id TEXT NOT NULL UNIQUE,
                full_name TEXT NOT NULL,
                email TEXT,
                department TEXT NOT NULL,
                semester INTEGER NOT NULL CHECK (semester BETWEEN 1 AND 12),
                enrollment_year INTEGER,
                section TEXT DEFAULT 'Sec-A',
                cluster_id TEXT DEFAULT 'Cluster-1',
                cluster_label TEXT DEFAULT 'Steady Core Learners',
                status TEXT NOT NULL DEFAULT 'Active',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_students_student_id ON students(student_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_students_department ON students(department);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_students_status ON students(status);")

        # 2. Subjects table
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS subjects (
                id {pk_def},
                subject_code TEXT NOT NULL UNIQUE,
                subject_name TEXT NOT NULL,
                department TEXT NOT NULL,
                semester INTEGER NOT NULL CHECK (semester BETWEEN 1 AND 12),
                max_marks {real_type} NOT NULL DEFAULT 100,
                credits INTEGER NOT NULL DEFAULT 4,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_subjects_code ON subjects(subject_code);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_subjects_dept_sem ON subjects(department, semester);")

        # 3. Academic records table
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS academic_records (
                id {pk_def},
                student_id TEXT NOT NULL,
                subject_code TEXT NOT NULL,
                topic TEXT,
                assessment_type TEXT NOT NULL,
                marks_obtained {real_type} NOT NULL,
                max_marks {real_type} NOT NULL DEFAULT 100,
                recorded_date TEXT NOT NULL DEFAULT CURRENT_DATE,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE ON UPDATE CASCADE,
                FOREIGN KEY (subject_code) REFERENCES subjects(subject_code) ON DELETE CASCADE ON UPDATE CASCADE
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_academic_student ON academic_records(student_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_academic_subject ON academic_records(subject_code);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_academic_type ON academic_records(assessment_type);")

        # 4. Attendance records table
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS attendance_records (
                id {pk_def},
                student_id TEXT NOT NULL,
                subject_code TEXT NOT NULL,
                section TEXT,
                session_date TEXT NOT NULL DEFAULT CURRENT_DATE,
                status TEXT NOT NULL CHECK (status IN ('Present', 'Absent', 'Late')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE ON UPDATE CASCADE,
                FOREIGN KEY (subject_code) REFERENCES subjects(subject_code) ON DELETE CASCADE ON UPDATE CASCADE
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_attendance_student ON attendance_records(student_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_attendance_subject ON attendance_records(subject_code);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance_records(session_date);")

        # 5. Users table
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS users (
                id {pk_def},
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('Admin', 'Teacher', 'Student', 'Parent', 'Guardian')),
                full_name TEXT NOT NULL,
                student_id TEXT UNIQUE,
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_users_username ON users(username);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_users_role ON users(role);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_users_student_id ON users(student_id);")

        # 6. Interventions table
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS interventions (
                id {pk_def},
                student_id TEXT NOT NULL,
                subject_code TEXT,
                topic TEXT,
                action_taken TEXT NOT NULL,
                notes TEXT,
                status TEXT NOT NULL DEFAULT 'Open'
                    CHECK (status IN ('Open', 'In Progress', 'Completed', 'Resolved', 'Cancelled')),
                due_date TEXT,
                helped_status TEXT NOT NULL DEFAULT 'Pending',
                follow_up_notes TEXT DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_interventions_student ON interventions(student_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_interventions_status ON interventions(status);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_interventions_due ON interventions(due_date);")

        # 7. Study check-ins table
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS study_checkins (
                id {pk_def},
                student_id TEXT NOT NULL,
                checkin_date TEXT NOT NULL DEFAULT CURRENT_DATE,
                topic TEXT NOT NULL,
                minutes_studied INTEGER NOT NULL CHECK (minutes_studied >= 0),
                completed_target INTEGER NOT NULL DEFAULT 0 CHECK (completed_target IN (0, 1)),
                notes TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_study_checkins_student ON study_checkins(student_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_study_checkins_date ON study_checkins(checkin_date);")

        # 8. Audit logs table
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS audit_logs (
                id {pk_def},
                actor_username TEXT NOT NULL,
                actor_role TEXT NOT NULL,
                action TEXT NOT NULL,
                target TEXT,
                details TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_logs_created ON audit_logs(created_at);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_students_student_id ON students(student_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_students_section ON students(section);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_students_department ON students(department);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_academic_student_id ON academic_records(student_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_academic_subject_code ON academic_records(subject_code);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_attendance_student_id ON attendance_records(student_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_attendance_session_date ON attendance_records(session_date);")

        # 8c. Denormalized Student Performance Summary Table
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS student_performance_summary (
                student_id TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                department TEXT,
                semester INTEGER,
                section TEXT,
                attendance_pct REAL NOT NULL DEFAULT 0.0,
                assessment_avg REAL NOT NULL DEFAULT 0.0,
                records_count INTEGER NOT NULL DEFAULT 0,
                risk_indicator TEXT NOT NULL DEFAULT 'Low Risk',
                cluster_label TEXT NOT NULL DEFAULT 'Steady Learner',
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        # 8b. Phase 3 Onboarding, Usage Analytics & Error Tracking tables
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS user_onboarding (
                id {pk_def},
                username TEXT NOT NULL UNIQUE,
                role TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'completed', 'skipped')),
                current_step INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS usage_events (
                id {pk_def},
                event_name TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'navigation',
                role TEXT NOT NULL DEFAULT 'Anonymous',
                page_or_feature TEXT,
                metadata_json TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_events_created ON usage_events(created_at);")
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS error_events (
                id {pk_def},
                error_type TEXT NOT NULL,
                severity TEXT NOT NULL DEFAULT 'error',
                source TEXT NOT NULL DEFAULT 'app',
                message_sanitized TEXT NOT NULL,
                status_code INTEGER NOT NULL DEFAULT 500,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_error_events_created ON error_events(created_at);")

        # 8d. Model Governance Registry & Human-in-the-Loop Risk Feedback tables
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS model_versions (
                id {pk_def},
                version_tag TEXT NOT NULL,
                model_type TEXT NOT NULL,
                algorithm TEXT NOT NULL,
                metrics_json TEXT NOT NULL DEFAULT '{{}}',
                primary_metric_name TEXT,
                primary_metric_value REAL,
                training_rows INTEGER NOT NULL DEFAULT 0,
                features_json TEXT NOT NULL DEFAULT '[]',
                is_active INTEGER NOT NULL DEFAULT 1,
                trained_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_model_versions_type ON model_versions(model_type);")
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS risk_feedback (
                id {pk_def},
                student_id TEXT NOT NULL,
                original_risk_label TEXT NOT NULL,
                reviewed_risk_label TEXT NOT NULL,
                action_type TEXT NOT NULL CHECK (action_type IN ('confirm', 'override')),
                reviewer_username TEXT NOT NULL,
                reviewer_role TEXT NOT NULL,
                reason_notes TEXT DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_risk_feedback_student ON risk_feedback(student_id);")

        # 8e. Early-Warning Alerts Log table
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS alerts_log (
                id {pk_def},
                student_id TEXT NOT NULL,
                severity TEXT NOT NULL DEFAULT 'warning',
                alert_type TEXT NOT NULL,
                message TEXT NOT NULL,
                recipient_role TEXT NOT NULL DEFAULT 'Teacher',
                channel TEXT NOT NULL DEFAULT 'in_app',
                delivery_status TEXT NOT NULL DEFAULT 'logged',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_alerts_log_student ON alerts_log(student_id);")

        # 8f. Student Goals & Target Progress Tracking table
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS student_goals (
                id {pk_def},
                student_id TEXT NOT NULL,
                goal_type TEXT NOT NULL CHECK (goal_type IN ('marks', 'attendance', 'study_hours')),
                subject_code TEXT DEFAULT '',
                target_value REAL NOT NULL,
                current_value REAL NOT NULL DEFAULT 0.0,
                milestone_note TEXT DEFAULT '',
                status TEXT NOT NULL DEFAULT 'Active' CHECK (status IN ('Active', 'Achieved', 'Paused')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_student_goals_student ON student_goals(student_id);")

        # 8g. Individual Learner Profile & Personal Subjects (Personalized AI Study Planning Agent)
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS learner_profile (
                id {pk_def},
                profile_key TEXT NOT NULL UNIQUE,
                full_name TEXT NOT NULL DEFAULT 'Self-Directed Learner',
                target_goal TEXT NOT NULL DEFAULT 'Semester Exams',
                target_deadline TEXT DEFAULT '',
                daily_hours REAL NOT NULL DEFAULT 3.0,
                preferred_window TEXT NOT NULL DEFAULT 'Evening'
                    CHECK (preferred_window IN ('Morning', 'Afternoon', 'Evening', 'Night')),
                learning_pace TEXT NOT NULL DEFAULT 'Balanced'
                    CHECK (learning_pace IN ('Steady', 'Balanced', 'Intensive')),
                weekly_goal_note TEXT DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_learner_profile_key ON learner_profile(profile_key);")

        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS personal_subjects (
                id {pk_def},
                profile_key TEXT NOT NULL,
                subject_name TEXT NOT NULL,
                topic_focus TEXT DEFAULT '',
                baseline_score REAL NOT NULL DEFAULT 65.0,
                target_score REAL NOT NULL DEFAULT 85.0,
                priority_weight INTEGER NOT NULL DEFAULT 3 CHECK (priority_weight BETWEEN 1 AND 5),
                hours_completed REAL NOT NULL DEFAULT 0.0,
                status TEXT NOT NULL DEFAULT 'Active' CHECK (status IN ('Active', 'Mastered', 'Paused')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(profile_key, subject_name)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_personal_subjects_key ON personal_subjects(profile_key);")

        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS study_blocks (
                id {pk_def},
                profile_key TEXT NOT NULL,
                scheduled_date TEXT NOT NULL,
                time_range TEXT NOT NULL,
                subject_name TEXT NOT NULL,
                topic_focus TEXT DEFAULT '',
                block_type TEXT NOT NULL DEFAULT 'Deep Work'
                    CHECK (block_type IN ('Deep Work', 'Active Recall / Quiz', 'Spaced Review')),
                duration_mins INTEGER NOT NULL DEFAULT 45,
                priority_boost INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'Pending'
                    CHECK (status IN ('Pending', 'Completed', 'Rescheduled', 'NeedPractice')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_study_blocks_key_date ON study_blocks(profile_key, scheduled_date);")

        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS flashcards (
                id {pk_def},
                profile_key TEXT NOT NULL,
                material_id INTEGER,
                subject_name TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                mastered INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_flashcards_profile ON flashcards(profile_key);")

        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS mistake_notebook (
                id {pk_def},
                user_id TEXT NOT NULL,
                subject TEXT NOT NULL DEFAULT 'General',
                topic TEXT NOT NULL DEFAULT '',
                question_text TEXT NOT NULL,
                user_answer TEXT DEFAULT '',
                correct_answer TEXT NOT NULL,
                explanation TEXT DEFAULT '',
                mastery_box INTEGER NOT NULL DEFAULT 1 CHECK (mastery_box BETWEEN 1 AND 4),
                next_review_date TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_mistake_notebook_due ON mistake_notebook(user_id, next_review_date);")

        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS xp_events (
                id {pk_def},
                user_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                xp_points INTEGER NOT NULL,
                description TEXT DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_xp_events_user ON xp_events(user_id);")

        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS daily_reflections (
                id {pk_def},
                user_email TEXT NOT NULL,
                log_date TEXT NOT NULL,
                morning_top3 TEXT DEFAULT '',
                energy_level INTEGER NOT NULL DEFAULT 3 CHECK (energy_level BETWEEN 1 AND 5),
                evening_wins TEXT DEFAULT '',
                evening_blockers TEXT DEFAULT '',
                target_hit INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(user_email, log_date)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_daily_reflections_user_date ON daily_reflections(user_email, log_date);")

        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS video_study_notes (
                id {pk_def},
                user_email TEXT NOT NULL,
                subject TEXT NOT NULL DEFAULT 'General',
                topic TEXT DEFAULT '',
                video_id TEXT NOT NULL,
                video_title TEXT NOT NULL DEFAULT '',
                watched INTEGER NOT NULL DEFAULT 0,
                notes TEXT DEFAULT '',
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(user_email, video_id)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_video_study_notes_user ON video_study_notes(user_email, subject);")

        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS mock_exam_results (
                id {pk_def},
                user_email TEXT NOT NULL,
                subjects_json TEXT NOT NULL DEFAULT '[]',
                duration_label TEXT NOT NULL,
                duration_seconds INTEGER NOT NULL,
                elapsed_seconds INTEGER NOT NULL DEFAULT 0,
                total_questions INTEGER NOT NULL,
                correct_count INTEGER NOT NULL,
                overall_pct REAL NOT NULL,
                sec_per_question REAL NOT NULL DEFAULT 0.0,
                section_breakdown_json TEXT NOT NULL DEFAULT '{{}}',
                auto_submitted INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_mock_exam_user ON mock_exam_results(user_email);")

        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS subject_topics (
                id {pk_def},
                user_email TEXT NOT NULL,
                subject_name TEXT NOT NULL,
                topic_name TEXT NOT NULL,
                order_index INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL DEFAULT 'Not Started'
                    CHECK (status IN ('Not Started', 'In Progress', 'Needs Revision', 'Mastered')),
                mastery_score REAL NOT NULL DEFAULT 50.0,
                est_hours_remaining REAL NOT NULL DEFAULT 2.0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(user_email, subject_name, topic_name)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_subject_topics_user_subj ON subject_topics(user_email, subject_name);")

        # Safe additive migration for interventions effectiveness columns on existing DBs
        if is_pg:
            conn.execute("ALTER TABLE interventions ADD COLUMN IF NOT EXISTS helped_status TEXT NOT NULL DEFAULT 'Pending';")
            conn.execute("ALTER TABLE interventions ADD COLUMN IF NOT EXISTS follow_up_notes TEXT DEFAULT '';")
        else:
            int_cols = {r["name"] for r in conn.execute("PRAGMA table_info(interventions);").fetchall()}
            if "helped_status" not in int_cols:
                conn.execute("ALTER TABLE interventions ADD COLUMN helped_status TEXT NOT NULL DEFAULT 'Pending';")
            if "follow_up_notes" not in int_cols:
                conn.execute("ALTER TABLE interventions ADD COLUMN follow_up_notes TEXT DEFAULT '';")

        # 9. BMSIT Study Materials table
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS study_materials (
                id {pk_def},
                title TEXT NOT NULL,
                semester INTEGER NOT NULL CHECK (semester BETWEEN 1 AND 8),
                subject TEXT NOT NULL,
                module_name TEXT NOT NULL,
                material_type TEXT NOT NULL,
                tags TEXT DEFAULT '',
                file_name TEXT,
                mime_type TEXT,
                file_path TEXT,
                external_url TEXT,
                uploaded_by TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_materials_sem_subj ON study_materials(semester, subject);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_materials_type ON study_materials(material_type);")

        # 10. Quiz & GATE / Lab Practice Attempts table
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS quiz_attempts (
                id {pk_def},
                student_id TEXT,
                mode TEXT NOT NULL,
                topic TEXT NOT NULL,
                score {real_type} NOT NULL,
                max_score {real_type} NOT NULL,
                accuracy_pct {real_type} NOT NULL,
                duration_sec {real_type} NOT NULL DEFAULT 0,
                submitted_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_quiz_attempts_student ON quiz_attempts(student_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_quiz_attempts_mode ON quiz_attempts(mode);")

        # 11. Built-in Code Editor Snippets table
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS code_snippets (
                id {pk_def},
                user_id INTEGER,
                student_id TEXT,
                title TEXT NOT NULL,
                language TEXT NOT NULL,
                module_or_lab TEXT DEFAULT '',
                code_text TEXT NOT NULL,
                stdin_text TEXT DEFAULT '',
                last_output TEXT DEFAULT '',
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_code_snippets_user ON code_snippets(user_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_code_snippets_student ON code_snippets(student_id);")

        # 12. Login Events Audit table (Creator Monitor)
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS login_events (
                id {pk_def},
                email TEXT NOT NULL,
                user_name TEXT DEFAULT '',
                status TEXT NOT NULL CHECK(status IN ('SUCCESS', 'FAILED')),
                login_mode TEXT NOT NULL CHECK(login_mode IN ('email', 'demo')),
                logged_in_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_login_events_email ON login_events(email);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_login_events_time ON login_events(logged_in_at);")

        # Safe idempotent column migrations for existing databases
        if is_pg:
            stu_cols = {
                r["column_name"]
                for r in conn.execute(
                    "SELECT column_name FROM information_schema.columns WHERE table_name = 'students'"
                ).fetchall()
            }
            att_cols = {
                r["column_name"]
                for r in conn.execute(
                    "SELECT column_name FROM information_schema.columns WHERE table_name = 'attendance_records'"
                ).fetchall()
            }
        else:
            stu_cols = {r["name"] for r in conn.execute("PRAGMA table_info(students);").fetchall()}
            att_cols = {r["name"] for r in conn.execute("PRAGMA table_info(attendance_records);").fetchall()}

        if "section" not in stu_cols:
            conn.execute("ALTER TABLE students ADD COLUMN section TEXT DEFAULT 'Sec-A';")
        if "cluster_id" not in stu_cols:
            conn.execute("ALTER TABLE students ADD COLUMN cluster_id TEXT DEFAULT 'Cluster-1';")
        if "cluster_label" not in stu_cols:
            conn.execute("ALTER TABLE students ADD COLUMN cluster_label TEXT DEFAULT 'Steady Core Learners';")
        if "section" not in att_cols:
            conn.execute("ALTER TABLE attendance_records ADD COLUMN section TEXT;")

    if is_pg and sa_url:
        _INITIALIZED_PG_URLS.add(sa_url)
    elif not is_pg:
        _INITIALIZED_SQLITE_PATHS.add(sqlite_key)


def log_audit_event(
    actor_username: str,
    actor_role: str,
    action: str,
    target: Optional[str] = None,
    details: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> int:
    """Record an Admin or Faculty action in the SQLite `audit_logs` table."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO audit_logs (actor_username, actor_role, action, target, details)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(actor_username or "system").strip(),
                str(actor_role or "System").strip(),
                str(action or "action").strip(),
                str(target).strip() if target else None,
                str(details).strip() if details else None,
            ),
        )
        return int(cur.lastrowid)


def list_audit_logs(
    limit: int = 100,
    db_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Return recent audit log entries ordered newest-first."""
    init_db(db_path)
    safe_limit = max(1, min(int(limit or 100), 500))
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, actor_username, actor_role, action, target, details, created_at
            FROM audit_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()
    return rows_to_dicts(rows)


def upsert_student(
    student_data: Dict[str, Any],
    db_path: Union[str, Path] = DEFAULT_DB_PATH
) -> int:
    """Insert a new student profile or update an existing record on student_id conflict."""
    sql = """
    INSERT INTO students (
        student_id, full_name, email, department, semester, enrollment_year, status
    ) VALUES (
        :student_id, :full_name, :email, :department, :semester, :enrollment_year, :status
    )
    ON CONFLICT(student_id) DO UPDATE SET
        full_name = excluded.full_name,
        email = COALESCE(excluded.email, students.email),
        department = excluded.department,
        semester = excluded.semester,
        enrollment_year = COALESCE(excluded.enrollment_year, students.enrollment_year),
        status = excluded.status,
        updated_at = CURRENT_TIMESTAMP;
    """
    payload = {
        "student_id": student_data["student_id"],
        "full_name": student_data["full_name"],
        "email": student_data.get("email"),
        "department": student_data["department"],
        "semester": int(student_data["semester"]),
        "enrollment_year": student_data.get("enrollment_year"),
        "status": student_data.get("status", "Active"),
    }

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, payload)
        return cursor.lastrowid or 0


def get_student_by_id(
    student_id: str,
    db_path: Union[str, Path] = DEFAULT_DB_PATH
) -> Optional[Dict[str, Any]]:
    """Retrieve a single student record by their unique student_id."""
    sql = "SELECT * FROM students WHERE student_id = ? LIMIT 1;"
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, (student_id,))
        row = cursor.fetchone()
        return row_to_dict(row, cursor=cursor) if row else None


def list_students(
    department: Optional[str] = None,
    status: Optional[str] = "Active",
    db_path: Union[str, Path] = DEFAULT_DB_PATH
) -> List[Dict[str, Any]]:
    """List students filtered by department and/or status."""
    conditions = []
    params = []

    if department:
        conditions.append("department = ?")
        params.append(department)

    if status:
        conditions.append("status = ?")
        params.append(status)

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"SELECT * FROM students {where_clause} ORDER BY student_id ASC;"

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(sql, params)
        return rows_to_dicts(cursor)


_HEALTH_CORE_TABLES: Tuple[str, ...] = (
    "students",
    "users",
    "academic_records",
    "attendance_records",
    "audit_logs",
)


def create_sqlite_snapshot(
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
    backup_dir: Union[str, Path] = "dataset/backups",
    keep_last: int = 10,
) -> Dict[str, Any]:
    """Create a transaction-safe SQLite snapshot when SQLite is active; no-op notice on PostgreSQL."""
    cfg = resolve_database_config(custom_path=db_path)
    if cfg["backend"] != "sqlite":
        return {
            "ok": False,
            "backend": cfg["backend"],
            "message": "Managed PostgreSQL uses server-side snapshots rather than local SQLite backups.",
        }
    try:
        from src.backup import create_db_backup
    except ImportError:
        from backup import create_db_backup
    return create_db_backup(db_path=cfg["sqlite_path"], backup_dir=backup_dir, keep_last=keep_last)


def get_system_health_summary(
    db_path: Optional[Union[str, Path]] = DEFAULT_DB_PATH,
    create_backup: bool = False,
    backup_dir: Union[str, Path] = "dataset/backups",
) -> Dict[str, Any]:
    """
    Inspect database connectivity, active backend (`postgresql` or `sqlite`), and core
    table row counts without ever exposing raw credentials or connection strings.
    """
    cfg = resolve_database_config(custom_path=db_path)
    backend = str(cfg["backend"])
    masked_target = str(cfg["masked_url"]) if backend == "postgresql" else str(cfg["sqlite_path"].name)
    table_counts: Dict[str, int] = {tbl: 0 for tbl in _HEALTH_CORE_TABLES}
    connected = False
    error_message: Optional[str] = None

    try:
        init_db(db_path)
        with get_connection(db_path) as conn:
            cur = conn.cursor()
            cur.execute("SELECT 1;")
            cur.fetchone()
            for tbl in _HEALTH_CORE_TABLES:
                cur.execute(f"SELECT COUNT(*) AS cnt FROM {tbl};")
                row = cur.fetchone()
                table_counts[tbl] = int(row["cnt"] if row else 0)
            connected = True
    except Exception as exc:
        error_message = type(exc).__name__

    db_size_bytes = 0
    if backend == "sqlite":
        sqlite_file = Path(cfg["sqlite_path"])
        if sqlite_file.exists():
            db_size_bytes = sqlite_file.stat().st_size

    summary: Dict[str, Any] = {
        "backend": backend,
        "connected": connected,
        "status": "online" if connected else "degraded",
        "masked_target": masked_target,
        "table_counts": table_counts,
        "db_size_bytes": db_size_bytes,
        "backup_supported": backend == "sqlite",
        "error": error_message,
    }
    if create_backup:
        summary["backup_result"] = create_sqlite_snapshot(db_path=db_path, backup_dir=backup_dir)
    return summary


# Re-export high-level student manager operations for direct access via src.db
from src.student_manager import (
    add_student,
    get_all_students,
    search_students,
    filter_students,
    update_student,
    delete_student,
    seed_students_from_csv,
    ValidationError,
    DuplicateStudentError,
    StudentManagerError
)

if __name__ == "__main__":
    init_db()
    print(f"Edu Track AI database initialized successfully at: {get_db_path()}")
