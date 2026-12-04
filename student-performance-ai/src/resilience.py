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
import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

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


def render_tab_with_boundary(
    tab_name: str,
    render_fn: Callable[..., Any],
    *args: Any,
    warning_fn: Optional[Callable[[str], Any]] = None,
    **kwargs: Any,
) -> bool:
    """
    Execute a workspace tab render callable inside a per-tab exception boundary.

    Returns True when rendering succeeds, or logs the exception safely, shows a
    clean inline warning via `warning_fn`, and returns False on failure.
    """
    op_name = f"ui.tab.{str(tab_name or 'workspace').strip()}"
    start = time.perf_counter()
    try:
        render_fn(*args, **kwargs)
        record_latency(op_name, (time.perf_counter() - start) * 1000.0, ok=True)
        return True
    except Exception as exc:
        if type(exc).__name__ in ("RerunException", "StopException", "ScriptControlException"):
            raise
        record_latency(op_name, (time.perf_counter() - start) * 1000.0, ok=False)
        logger.warning("Tab boundary caught %s in '%s'", type(exc).__name__, tab_name)
        if warning_fn is not None:
            try:
                from src.error_tracking import capture_exception
                capture_exception(exc, source=op_name, severity="error", status_code=500)
            except Exception:
                pass
            warning_fn(
                f"⚠️ Unable to load **{tab_name}** cleanly right now. "
                "Other workspace tabs remain available—please retry or switch tabs."
            )
        return False
