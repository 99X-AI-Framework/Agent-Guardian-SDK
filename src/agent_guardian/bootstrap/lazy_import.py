"""Thread-safe lazy import hook using one shared sys.meta_path finder.

Allows Agent Guardian hooks to arm at startup without eagerly importing heavy
third-party libraries (httpx, requests, openai, langchain_core, langgraph).
"""

from __future__ import annotations

import copy
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
import sys
import threading
from types import ModuleType
from typing import Any, Callable, Sequence

from agent_guardian.bootstrap.safety import log_telemetry_warning


__all__ = ["when_imported"]


def _invoke_callback_safely(module_name: str, callback: Callable[[], None]) -> None:
    """Run a lazy-import callback without ever letting exceptions reach the agent."""
    try:
        callback()
    except Exception as exc:
        log_telemetry_warning(f"Lazy import callback failed for {module_name!r}", exc)


class _CallbackLoader(Loader):
    """Wraps a real module loader so registered callbacks fire once after exec_module finishes."""

    def __init__(
        self,
        original_loader: Any,
        fullname: str,
        finder: _LazyImportFinder,
    ) -> None:
        self._original_loader = original_loader
        self._fullname = fullname
        self._finder = finder

    def create_module(self, spec: ModuleSpec) -> ModuleType | None:
        create_fn = getattr(self._original_loader, "create_module", None)
        if callable(create_fn):
            return create_fn(spec)
        return None

    def exec_module(self, module: ModuleType) -> None:
        # Restore the real loader on the module and its spec before executing user code.
        module.__loader__ = self._original_loader
        spec = getattr(module, "__spec__", None)
        if spec is not None:
            spec.loader = self._original_loader

        self._finder._mark_loading(self._fullname)
        try:
            self._original_loader.exec_module(module)
        except BaseException:
            self._finder._unmark_loading(self._fullname)
            raise

        callbacks = self._finder._consume_callbacks(self._fullname)
        for cb in callbacks:
            _invoke_callback_safely(self._fullname, cb)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original_loader, name)


class _LegacyCallbackLoader:
    """Fallback wrapper for legacy loaders implementing only load_module()."""

    def __init__(
        self,
        original_loader: Any,
        fullname: str,
        finder: _LazyImportFinder,
    ) -> None:
        self._original_loader = original_loader
        self._fullname = fullname
        self._finder = finder

    def load_module(self, fullname: str) -> ModuleType:
        self._finder._mark_loading(fullname)
        try:
            module = self._original_loader.load_module(fullname)
        except BaseException:
            self._finder._unmark_loading(fullname)
            raise

        module.__loader__ = self._original_loader
        spec = getattr(module, "__spec__", None)
        if spec is not None:
            spec.loader = self._original_loader

        callbacks = self._finder._consume_callbacks(fullname)
        for cb in callbacks:
            _invoke_callback_safely(fullname, cb)
        return module

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original_loader, name)


class _LazyImportFinder(MetaPathFinder):
    """Single shared meta-path finder that runs post-import callbacks once and removes itself when empty."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._callbacks: dict[str, list[Callable[[], None]]] = {}
        self._loading: set[str] = set()
        self._thread_local = threading.local()

    def _in_find_set(self) -> set[str]:
        active = getattr(self._thread_local, "in_find", None)
        if active is None:
            active = set()
            self._thread_local.in_find = active
        return active

    def _install_locked(self) -> None:
        if self not in sys.meta_path:
            sys.meta_path.insert(0, self)

    def _uninstall_if_empty_locked(self) -> None:
        if not self._callbacks and not self._loading:
            try:
                sys.meta_path.remove(self)
            except ValueError:
                pass

    def _mark_loading(self, fullname: str) -> None:
        with self._lock:
            self._loading.add(fullname)

    def _unmark_loading(self, fullname: str) -> None:
        with self._lock:
            self._loading.discard(fullname)
            self._uninstall_if_empty_locked()

    def _consume_callbacks(self, fullname: str) -> list[Callable[[], None]]:
        with self._lock:
            self._loading.discard(fullname)
            callbacks = self._callbacks.pop(fullname, [])
            self._uninstall_if_empty_locked()
            return callbacks

    def register(self, module_name: str, callback: Callable[[], None]) -> bool:
        """Register callback or signal immediate execution if module_name is already loaded.

        Returns True when the caller should invoke callback immediately (outside lock).
        """
        with self._lock:
            if module_name not in self._loading and sys.modules.get(module_name) is not None:
                return True
            self._callbacks.setdefault(module_name, []).append(callback)
            self._install_locked()
            return False

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        with self._lock:
            if fullname not in self._callbacks:
                return None

        in_find = self._in_find_set()
        if fullname in in_find:
            return None

        in_find.add(fullname)
        try:
            real_spec: ModuleSpec | None = None
            for finder in list(sys.meta_path):
                if finder is self:
                    continue
                find_spec_fn = getattr(finder, "find_spec", None)
                if not callable(find_spec_fn):
                    continue
                real_spec = find_spec_fn(fullname, path, target)
                if real_spec is not None:
                    break
        finally:
            in_find.discard(fullname)

        if real_spec is None or real_spec.loader is None:
            return real_spec

        orig_loader = real_spec.loader
        wrapped_spec = copy.copy(real_spec)
        if hasattr(orig_loader, "exec_module"):
            wrapped_spec.loader = _CallbackLoader(orig_loader, fullname, self)
        elif hasattr(orig_loader, "load_module"):
            wrapped_spec.loader = _LegacyCallbackLoader(orig_loader, fullname, self)  # type: ignore[assignment]
        return wrapped_spec


_FINDER = _LazyImportFinder()


def when_imported(module_name: str, callback: Callable[[], None]) -> None:
    """Run callback once when module_name finishes importing, or immediately if already loaded.

    Exceptions raised by callback are reported via log_telemetry_warning and never propagate.
    Safe across multiple threads; removes the shared sys.meta_path finder when no hooks wait.
    """
    if not isinstance(module_name, str) or not module_name:
        raise ValueError("module_name must be a non-empty string")
    if not callable(callback):
        raise TypeError("callback must be callable")

    if _FINDER.register(module_name, callback):
        _invoke_callback_safely(module_name, callback)
