"""In-process telemetry safety wrappers ensuring hooks never crash user agent code."""

from __future__ import annotations

import functools
import inspect
import sys
from typing import Any, Callable


WARNING_PREFIX = "[Agent Guardian Warning]"


def log_telemetry_warning(message: str, exc: BaseException | None = None) -> None:
    """Write a non-fatal warning to sys.stderr without ever raising."""
    try:
        detail = f"{message}: {exc}" if exc is not None else message
        print(f"{WARNING_PREFIX} {detail}", file=sys.stderr, flush=True)
    except Exception:
        pass


def safe_telemetry(
    func: Callable[..., Any] | None = None,
    *,
    default: Any = None,
) -> Any:
    """Decorator that catches all telemetry exceptions and logs to sys.stderr."""

    def decorator(target: Callable[..., Any]) -> Callable[..., Any]:
        if inspect.iscoroutinefunction(target):

            @functools.wraps(target)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                try:
                    return await target(*args, **kwargs)
                except Exception as exc:
                    log_telemetry_warning(f"Telemetry error in {target.__name__}", exc)
                    return default

            return async_wrapper

        @functools.wraps(target)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return target(*args, **kwargs)
            except Exception as exc:
                log_telemetry_warning(f"Telemetry error in {target.__name__}", exc)
                return default

        return sync_wrapper

    if func is not None and callable(func):
        return decorator(func)
    return decorator
