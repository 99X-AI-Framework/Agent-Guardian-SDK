"""Hook activation status reporting, supervision level calculation, and coverage labelling (REQ-1.3, REQ-1.4, SRS 2.1, 3.1.1, 4.1)."""

from __future__ import annotations

import builtins
from dataclasses import dataclass
import importlib.metadata
import importlib.util
import sys
from typing import Any, Sequence

from agent_guardian.bootstrap.safety import log_telemetry_warning


HOOK_STATE_ACTIVE = "ACTIVE"
HOOK_STATE_SKIPPED = "SKIPPED_NOT_INSTALLED"
HOOK_STATE_UNSUPPORTED = "UNSUPPORTED_VERSION"
HOOK_STATE_FAILED = "FAILED"

VALID_HOOK_STATES = frozenset(
    {
        HOOK_STATE_ACTIVE,
        HOOK_STATE_SKIPPED,
        HOOK_STATE_UNSUPPORTED,
        HOOK_STATE_FAILED,
    }
)

COVERAGE_FULL = "FULL"
COVERAGE_REDUCED = "REDUCED"
COVERAGE_UNAVAILABLE = "UNAVAILABLE"

HTTPX_HOOK_NAME = "httpx"
REQUESTS_HOOK_NAME = "requests"
OPENAI_HOOK_NAME = "openai"
PROTOCOL_HOOK_NAMES = frozenset({HTTPX_HOOK_NAME, REQUESTS_HOOK_NAME, OPENAI_HOOK_NAME})
LANGCHAIN_HOOK_NAME = "langchain"
LANGGRAPH_HOOK_NAME = "langgraph"
PROTOCOL_V1_0_UNAVAILABLE_NOTE = "report unavailable (protocol 1.0)"
ARMED_HOOK_REASON = "armed: attaches when the agent imports it"

_BUILTIN_IMPORT = builtins.__import__


@dataclass(frozen=True)
class ModuleAvailability:
    """Result of a startup library availability check that avoids importing the library."""

    installed: bool
    already_loaded: bool
    spec: Any = None
    error: BaseException | None = None
    missing_error: ModuleNotFoundError | None = None


def check_module_available(module_name: str) -> ModuleAvailability:
    """Check whether *module_name* is installed via importlib.util.find_spec without importing it."""
    loaded = sys.modules.get(module_name)
    if loaded is not None:
        return ModuleAvailability(
            installed=True,
            already_loaded=True,
            spec=getattr(loaded, "__spec__", None),
        )

    # Respect custom builtins.__import__ overrides (e.g. import blockers or unit-test stubs).
    if builtins.__import__ is not _BUILTIN_IMPORT:
        try:
            builtins.__import__(module_name)
        except ModuleNotFoundError as exc:
            if is_missing_module_error(exc, module_name):
                return ModuleAvailability(installed=False, already_loaded=False, missing_error=exc)
            return ModuleAvailability(installed=True, already_loaded=False, error=exc)
        except Exception as exc:
            return ModuleAvailability(installed=True, already_loaded=False, error=exc)
        loaded_after = sys.modules.get(module_name)
        return ModuleAvailability(
            installed=True,
            already_loaded=loaded_after is not None,
            spec=getattr(loaded_after, "__spec__", None),
        )

    try:
        spec = importlib.util.find_spec(module_name)
    except ModuleNotFoundError as exc:
        if is_missing_module_error(exc, module_name):
            return ModuleAvailability(installed=False, already_loaded=False, missing_error=exc)
        return ModuleAvailability(installed=True, already_loaded=False, error=exc)
    except Exception as exc:
        return ModuleAvailability(installed=True, already_loaded=False, error=exc)

    if spec is None:
        return ModuleAvailability(installed=False, already_loaded=False)
    return ModuleAvailability(installed=True, already_loaded=False, spec=spec)


def report_late_hook_failure(worker: Any, failed_status: HookStatus) -> None:
    """Emit a follow-up BOOTSTRAP_STATUS with FAILED/REDUCED when deferred patching fails."""
    if worker is None:
        return
    try:
        if hasattr(worker, "report_hook_status_update") and callable(worker.report_hook_status_update):
            worker.report_hook_status_update(failed_status)
            return
        if hasattr(worker, "report_bootstrap_status") and callable(worker.report_bootstrap_status):
            existing = list(getattr(worker, "hook_statuses", []) or [])
            updated: list[HookStatus] = []
            replaced = False
            for item in existing:
                if isinstance(item, HookStatus) and item.hook_name == failed_status.hook_name:
                    updated.append(failed_status)
                    replaced = True
                elif isinstance(item, HookStatus):
                    updated.append(item)
            if not replaced:
                updated.append(failed_status)
            worker.report_bootstrap_status(updated)
    except Exception as exc:
        log_telemetry_warning(
            f"Failed to report late hook failure for {failed_status.hook_name!r}",
            exc,
        )


def is_missing_module_error(exc: ModuleNotFoundError, root_module: str) -> bool:
    """Return True when ModuleNotFoundError indicates root_module itself is not installed."""
    exc_name = getattr(exc, "name", None)
    if isinstance(exc_name, str) and exc_name:
        return exc_name.split(".")[0] == root_module
    msg = str(exc)
    return (
        f"No module named '{root_module}'" in msg
        or f'No module named "{root_module}"' in msg
        or f"No module named '{root_module}." in msg
    )


def detect_package_version(dist_name: str, module: Any = None) -> str | None:
    """Safely detect an installed package version via importlib.metadata or __version__."""
    try:
        ver = importlib.metadata.version(dist_name)
        if isinstance(ver, str) and ver.strip():
            return ver.strip()
    except Exception:
        pass
    if module is not None:
        raw_ver = getattr(module, "__version__", None)
        if isinstance(raw_ver, str) and raw_ver.strip():
            return raw_ver.strip()
    return None


@dataclass(frozen=True)
class HookStatus:
    """Activation outcome for a single protocol or framework hook (REQ-1.3)."""

    hook_name: str
    library: str
    detected_version: str | None
    state: str
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.state not in VALID_HOOK_STATES:
            raise ValueError(f"Invalid HookStatus state {self.state!r}; expected one of {sorted(VALID_HOOK_STATES)}")

    @property
    def is_active(self) -> bool:
        return self.state == HOOK_STATE_ACTIVE

    def __bool__(self) -> bool:
        """Backward-compatible truthiness: True only when state == 'ACTIVE'."""
        return self.state == HOOK_STATE_ACTIVE

    def to_dict(self) -> dict[str, Any]:
        return {
            "hook_name": self.hook_name,
            "library": self.library,
            "detected_version": self.detected_version,
            "state": self.state,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HookStatus:
        ver = data.get("detected_version")
        if ver is None:
            ver = data.get("version")
        return cls(
            hook_name=str(data["hook_name"]),
            library=str(data["library"]),
            detected_version=str(ver) if ver else None,
            state=str(data["state"]),
            reason=str(data["reason"]) if data.get("reason") is not None else None,
        )


@dataclass(frozen=True)
class BootstrapEvaluation:
    """Computed supervision level (0..3) and FULL/REDUCED coverage decision (REQ-1.3, REQ-1.4, SRS 2.1, 3.1.1)."""

    supervision_level: int
    coverage: str
    hooks: tuple[HookStatus, ...]
    failed_or_unsupported: tuple[HookStatus, ...]
    cause: str | None = None
    checkpointer_detected: bool = False


def evaluate_hook_report(
    hooks: Sequence[HookStatus],
    *,
    langgraph_importable: bool | None = None,
    checkpointer_detected: bool = False,
) -> BootstrapEvaluation:
    """Compute supervision level and coverage label from hook statuses.

    Required hooks rule (REQ-1.4, SRS 2.1, SRS 3.1.1):
    - At least one protocol hook (httpx / requests / openai SDK) must be ACTIVE.
    - The LangGraph adapter is required whenever langgraph is importable in the agent.
    - FULL is never returned when any required hook is inactive or any hook FAILED / UNSUPPORTED_VERSION.
    """
    hook_tuple = tuple(hooks)
    has_active_protocol = any(
        h.hook_name in PROTOCOL_HOOK_NAMES and h.state == HOOK_STATE_ACTIVE
        for h in hook_tuple
    )
    has_active_langgraph = any(
        h.hook_name == LANGGRAPH_HOOK_NAME and h.state == HOOK_STATE_ACTIVE
        for h in hook_tuple
    )

    if langgraph_importable is None:
        lg_importable = any(
            h.hook_name == LANGGRAPH_HOOK_NAME and h.state != HOOK_STATE_SKIPPED
            for h in hook_tuple
        )
    else:
        lg_importable = bool(langgraph_importable)

    if not has_active_protocol:
        level = 0
    elif not has_active_langgraph:
        level = 1
    elif checkpointer_detected:
        level = 3
    else:
        level = 2

    failed_or_unsupported = tuple(
        h for h in hook_tuple if h.state in {HOOK_STATE_FAILED, HOOK_STATE_UNSUPPORTED}
    )

    causes: list[str] = []
    if not has_active_protocol:
        proto_failures = [
            f"{h.hook_name}: {h.reason or h.state}"
            for h in hook_tuple
            if h.hook_name in PROTOCOL_HOOK_NAMES and h.state != HOOK_STATE_ACTIVE
        ]
        detail = f" ({'; '.join(proto_failures)})" if proto_failures else ""
        causes.append(f"required protocol hook inactive{detail}")

    if lg_importable and not has_active_langgraph:
        lg_failures = [
            f"{h.hook_name}: {h.reason or h.state}"
            for h in hook_tuple
            if h.hook_name == LANGGRAPH_HOOK_NAME and h.state != HOOK_STATE_ACTIVE
        ]
        detail = f" ({'; '.join(lg_failures)})" if lg_failures else ""
        causes.append(f"required LangGraph adapter inactive{detail}")

    for bad in failed_or_unsupported:
        # Avoid duplicating protocol/langgraph message if already covered above
        if bad.hook_name in PROTOCOL_HOOK_NAMES and not has_active_protocol:
            continue
        if bad.hook_name == LANGGRAPH_HOOK_NAME and lg_importable and not has_active_langgraph:
            continue
        causes.append(f"{bad.hook_name} {bad.state.lower()} ({bad.reason or 'no detail'})")

    if causes or failed_or_unsupported or not has_active_protocol or (lg_importable and not has_active_langgraph):
        return BootstrapEvaluation(
            supervision_level=level,
            coverage=COVERAGE_REDUCED,
            hooks=hook_tuple,
            failed_or_unsupported=failed_or_unsupported,
            cause="; ".join(causes) if causes else "required hook failed or unsupported",
            checkpointer_detected=bool(checkpointer_detected),
        )

    return BootstrapEvaluation(
        supervision_level=level,
        coverage=COVERAGE_FULL,
        hooks=hook_tuple,
        failed_or_unsupported=(),
        cause=None,
        checkpointer_detected=bool(checkpointer_detected),
    )


def format_coverage_line(evaluation: BootstrapEvaluation) -> str:
    """Format the startup CLI coverage banner for FULL or REDUCED runs (SRS 4.1, REQ-1.3, REQ-1.4)."""
    if evaluation.coverage == COVERAGE_FULL:
        hooks_summary = ", ".join(f"{h.hook_name}={h.state}" for h in evaluation.hooks) or "none"
        return f"[Agent Guardian] Coverage: FULL Level {evaluation.supervision_level} hooks: {hooks_summary}"

    if evaluation.failed_or_unsupported:
        bad_summary = ", ".join(f"{h.hook_name}={h.state}" for h in evaluation.failed_or_unsupported)
    else:
        inactive_proto = [
            f"{h.hook_name}={h.state}"
            for h in evaluation.hooks
            if h.hook_name in PROTOCOL_HOOK_NAMES and h.state != HOOK_STATE_ACTIVE
        ]
        bad_summary = ", ".join(inactive_proto) if inactive_proto else "protocol_hook=INACTIVE"
    cause_text = evaluation.cause or "required hook failed or unsupported"
    return (
        f"[Agent Guardian] Coverage: REDUCED Level {evaluation.supervision_level} "
        f"failed/unsupported: {bad_summary} cause: {cause_text}"
    )


def format_unavailable_line(cause: str) -> str:
    """Format the startup CLI coverage banner for UNAVAILABLE runs (REQ-1.4, SRS 4.1)."""
    return f"[Agent Guardian] Coverage: UNAVAILABLE cause: {cause}"
