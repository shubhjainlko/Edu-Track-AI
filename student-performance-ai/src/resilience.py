"""
src/resilience.py - Zero-Error Boundaries, Latency Tracking & Graceful Degradation.

Provides:
- `safe_call(fn, *args, default=None, context="", **kwargs)`
- `@zero_error_boundary(default=None, context="")`
- `measure_latency(operation)` context manager, `record_latency(...)`, and `get_latency_metrics()`

All exceptions are captured via `src.error_tracking.capture_exception` with secrets
and tracebacks stripped, ensuring the UI never crashes with raw 500 errors.
"""

from __future__ import annotations

import copy
import functools
import logging
import math
import re
import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

_FALLBACK_SECRET_RE = re.compile(
    r"(postgres(?:ql)?|mysql|sqlite)://[^\s\"']+|AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z]{16,}",
    re.IGNORECASE,
)
_FALLBACK_TRACEBACK_RE = re.compile(r"Traceback \(most recent call last\):.*", re.DOTALL)

_LATENCY_LOCK = threading.Lock()
_LATENCY_SAMPLES: Dict[str, Deque[Dict[str, Any]]] = {}
_MAX_SAMPLES_PER_OP = 100


def record_latency(operation: str, duration_ms: float, ok: bool = True) -> None:
    """Record a single operation latency sample (in milliseconds) in a bounded ring buffer."""
    op_key = str(operation or "unknown").strip()[:80] or "unknown"
    sample = {"ms": round(max(0.0, float(duration_ms)), 2), "ok": bool(ok)}
    with _LATENCY_LOCK:
        buf = _LATENCY_SAMPLES.get(op_key)
        if buf is None:
            buf = deque(maxlen=_MAX_SAMPLES_PER_OP)
            _LATENCY_SAMPLES[op_key] = buf
        buf.append(sample)


def get_latency_metrics() -> Dict[str, Any]:
    """Return aggregated latency metrics (count, avg_ms, max_ms, last_ms, error_count) per operation."""
    ops: List[Dict[str, Any]] = []
    total_samples = 0
    with _LATENCY_LOCK:
        items = [(k, list(v)) for k, v in _LATENCY_SAMPLES.items()]

    for op_name, samples in sorted(items):
        if not samples:
            continue
        durations = [s["ms"] for s in samples]
        err_cnt = sum(1 for s in samples if not s["ok"])
        total_samples += len(samples)
        ops.append(
            {
                "operation": op_name,
                "count": len(samples),
                "avg_ms": round(sum(durations) / len(durations), 2),
                "max_ms": round(max(durations), 2),
                "last_ms": round(durations[-1], 2),
                "error_count": err_cnt,
            }
        )
    return {"total_samples": total_samples, "operations": ops}


def clear_latency_metrics() -> None:
    """Clear all recorded latency samples."""
    with _LATENCY_LOCK:
        _LATENCY_SAMPLES.clear()


@contextmanager
def measure_latency(operation: str) -> Iterator[None]:
    """Context manager that records elapsed wall-clock latency in milliseconds."""
    start = time.perf_counter()
    ok = True
    try:
        yield
    except Exception:
        ok = False
        raise
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        record_latency(operation, elapsed_ms, ok=ok)


def _clone_default(default: Any) -> Any:
    if isinstance(default, (dict, list, set)):
        return copy.deepcopy(default)
    return default


def safe_call(
    fn: Callable[..., T],
    *args: Any,
    default: Any = None,
    context: str = "",
    record_error: bool = True,
    **kwargs: Any,
) -> Any:
    """
    Execute `fn(*args, **kwargs)` inside a zero-error boundary with latency tracking.

    On exception, logs safely via `capture_exception` (redacting secrets/tracebacks)
    and returns `default` (deep-copied for mutable containers).
    """
    op_name = context or getattr(fn, "__name__", "safe_call")
    start = time.perf_counter()
    try:
        result = fn(*args, **kwargs)
        record_latency(op_name, (time.perf_counter() - start) * 1000.0, ok=True)
        return result
    except Exception as exc:
        record_latency(op_name, (time.perf_counter() - start) * 1000.0, ok=False)
        logger.warning("Zero-error boundary caught %s in '%s'", type(exc).__name__, op_name)
        if record_error:
            try:
                from src.error_tracking import capture_exception
                capture_exception(exc, source=op_name, severity="error", status_code=500)
            except Exception:
                pass
        return _clone_default(default)


def zero_error_boundary(
    default: Any = None,
    context: str = "",
    record_error: bool = True,
) -> Callable[[Callable[..., T]], Callable[..., Any]]:
    """Decorator wrapping a function with `safe_call` so exceptions never crash callers."""

    def _decorator(fn: Callable[..., T]) -> Callable[..., Any]:
        op_name = context or getattr(fn, "__name__", "boundary")

        @functools.wraps(fn)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            return safe_call(
                fn,
                *args,
                default=default,
                context=op_name,
                record_error=record_error,
                **kwargs,
            )

        return _wrapper

    return _decorator


def safe_get(obj: Any, key: Any, default: Any = None) -> Any:
    """
    Safely read `key` from a dict, Mapping, sqlite3.Row, st.session_state, or fallback object.
    Never raises KeyError, AttributeError, IndexError, or TypeError.
    """
    if obj is None:
        return default
    getter = getattr(obj, "get", None)
    if callable(getter):
        try:
            return getter(key, default)
        except TypeError:
            try:
                val = getter(key)
                return default if val is None else val
            except Exception:
                return default
        except Exception:
            return default
    if hasattr(obj, "__getitem__"):
        try:
            return obj[key]
        except (KeyError, IndexError, TypeError, AttributeError):
            return default
    if isinstance(key, str) and hasattr(obj, key):
        try:
            return getattr(obj, key)
        except Exception:
            return default
    return default


def safe_nested_get(obj: Any, *keys: Any, default: Any = None) -> Any:
    """Safely traverse nested dicts/mappings, returning `default` if any level is missing."""
    curr = obj
    sentinel = object()
    for key in keys:
        curr = safe_get(curr, key, sentinel)
        if curr is sentinel:
            return default
    return curr


def safe_dict(obj: Any, default: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return `obj` coerced to a plain dict when mapping-like, else a copy of `default` or `{}`."""
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "keys") and callable(obj.keys):
        try:
            return {k: obj[k] for k in obj.keys()}
        except Exception:
            pass
    return copy.deepcopy(default) if isinstance(default, dict) else {}


def safe_float(val: Any, default: float = 0.0) -> float:
    """Convert `val` to a finite float, returning `default` for None, NaN, inf, or invalid values."""
    if val is None or isinstance(val, bool):
        return float(default)
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return float(default)
    if math.isnan(parsed) or math.isinf(parsed):
        return float(default)
    return parsed


def safe_int(val: Any, default: int = 0) -> int:
    """Convert `val` to int safely, returning `default` for None, NaN, or invalid values."""
    if val is None or isinstance(val, bool):
        return int(default)
    try:
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return int(default)
        return int(val)
    except (TypeError, ValueError):
        return int(default)


def _format_safe_error_reason(exc: BaseException) -> str:
    """Format an exception into a short, secret-free, traceback-free reason string."""
    err_type = type(exc).__name__
    cleaned = ""
    try:
        from src.error_tracking import sanitize_error_message
        cleaned = str(sanitize_error_message(exc) or "").strip()
    except Exception:
        raw = str(exc or "").strip()
        raw = _FALLBACK_TRACEBACK_RE.sub("", raw).strip()
        cleaned = _FALLBACK_SECRET_RE.sub("[redacted]", raw)[:300]
    if not cleaned or cleaned == "Unexpected runtime condition":
        return err_type
    return f"{err_type}: {cleaned}"


def _is_streamlit_control_exception(exc: BaseException) -> bool:
    """Return True for Streamlit rerun/stop control-flow exceptions that must propagate."""
    return type(exc).__name__ in ("RerunException", "StopException", "ScriptControlException")


@contextmanager
def tab_error_boundary(
    tab_name: str,
    context: str = "",
    warn_fn: Optional[Callable[[str], Any]] = None,
    record_error: bool = True,
) -> Iterator[None]:
    """
    Per-tab UI exception boundary.

    Catches runtime exceptions inside an individual workspace tab/widget, records latency
    and sanitized error telemetry, and renders a clean inline warning instead of crashing
    the entire Streamlit application.
    """
    clean_tab = str(tab_name or "Workspace Section").strip() or "Workspace Section"
    op_name = context or f"ui.tab.{clean_tab.lower().replace(' ', '_')}"
    start = time.perf_counter()
    try:
        yield
        record_latency(op_name, (time.perf_counter() - start) * 1000.0, ok=True)
    except Exception as exc:
        if _is_streamlit_control_exception(exc):
            raise
        record_latency(op_name, (time.perf_counter() - start) * 1000.0, ok=False)
        logger.warning("Tab boundary caught %s in '%s'", type(exc).__name__, clean_tab)
        if record_error:
            try:
                from src.error_tracking import capture_exception
                capture_exception(exc, source=op_name[:80], severity="warning", status_code=500)
            except Exception:
                pass
        safe_reason = _format_safe_error_reason(exc)
        warning_msg = (
            f"⚠️ **{clean_tab}** encountered a temporary issue ({safe_reason}). "
            "Other sections remain active."
        )
        if warn_fn is not None:
            try:
                warn_fn(warning_msg)
            except Exception:
                pass
        else:
            try:
                import streamlit as st
                st.warning(warning_msg)
            except Exception:
                pass


def run_with_tab_boundary(
    tab_name: str,
    fn: Callable[..., T],
    *args: Any,
    context: str = "",
    warn_fn: Optional[Callable[[str], Any]] = None,
    default: Any = None,
    record_error: bool = True,
    **kwargs: Any,
) -> Any:
    """Execute `fn(*args, **kwargs)` inside `tab_error_boundary`, returning `default` on failure."""
    with tab_error_boundary(
        tab_name=tab_name,
        context=context,
        warn_fn=warn_fn,
        record_error=record_error,
    ):
        return fn(*args, **kwargs)
    return _clone_default(default)
