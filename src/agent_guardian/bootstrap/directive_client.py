"""Worker-side authenticated, version-negotiated, bounded DirectiveClient (Stage 9).

SRS references:
- REQ-5.4: Per-run random authentication token.
- REQ-5.5: Protocol version negotiation upon connection open (HELLO / HELLO_ACK).
- REQ-5.6: Sync blocking wait with strict timeout & bounded retries; async awaitable
           reads/writes with cancellation that never block the event-loop thread.
- REQ-5.8: Bounded wait followed by per-operation-class fail-open / fail-closed rule.
- REQ-5.9: Supervisor process failure handling and one-time loss-of-supervision logging.
- REQ-5.10: Reject invalid/expired directives; ignore already-consumed duplicate message_ids.
- REQ-10.6: Configurable supervisor_loss_policy (default 'fail-safe').
- SRS 5.1 / 5.2: Default directive timeout 30s; worker never waits indefinitely.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import errno
import json
import math
import os
import select
import socket
import struct
import sys
import threading
import time
from typing import Any, Callable, Sequence
from urllib.parse import urlsplit
import uuid

from agent_guardian.bootstrap.safety import log_telemetry_warning
from agent_guardian.bootstrap.sender import (
    DEFAULT_CONNECT_TIMEOUT_SEC,
    MAX_MESSAGE_BYTES,
    encode_frame,
    parse_connect_timeout,
)
from agent_guardian.contract import SUPPORTED_PROTOCOL_VERSIONS


DEFAULT_DIRECTIVE_TIMEOUT_SEC = 30.0  # SRS 5.1: directive timeout defaults to 30 seconds
MIN_APPROVAL_TIMEOUT_SEC = 1.0
MAX_APPROVAL_TIMEOUT_SEC = 3600.0
MAX_LLM_GATE_TIMEOUT_SEC = 2.0
DEFAULT_MAX_RETRIES = 1
MAX_CONSUMED_IDS = 4096
DEFAULT_MAX_DIRECTIVE_REISSUES = 3  # Local safety ceiling against directive retry loops (REQ-2.4)
MAX_RETRY_DELAY_SEC = 30.0  # Bounded sleep cap for RETRY{delay_ms} (SRS 5.2, Global Rule 5)
MAX_STEER_MESSAGE_CHARS = 4096
STEER_MESSAGE_PREFIX = "[Agent Guardian] "

_RECOVERABLE_HTTP_STATUSES = frozenset({429, 503})
_RECOVERABLE_TIMEOUT_CLASSES = frozenset(
    {
        "TIMEOUT",
        "Timeout",
        "APITimeoutError",
        "ReadTimeout",
        "ConnectTimeout",
        "WriteTimeout",
        "PoolTimeout",
    }
)
_KNOWN_VENDOR_PREFIXES = frozenset(
    {
        "openai",
        "anthropic",
        "google",
        "gemini",
        "mistral",
        "mistralai",
        "cohere",
        "bedrock",
        "vertex",
        "azure",
        "deepseek",
        "meta-llama",
        "xai",
    }
)
_VALID_STEER_ROLES = frozenset({"system", "user", "developer", "assistant"})


class GuardianToolRejected(Exception):
    """Raised when a gated tool is rejected, aborted, or fail-closed before execution (REQ-3.3, REQ-8.6)."""

    def __init__(
        self,
        tool_name: str,
        *,
        action: str = "REJECT",
        reason: str | None = None,
        correlation_id: str | None = None,
    ) -> None:
        self.tool_name = str(tool_name)
        self.action = str(action)
        self.reason = reason
        self.correlation_id = correlation_id
        detail = f" ({reason})" if reason else ""
        super().__init__(
            f"Execution of gated tool '{self.tool_name}' blocked by Agent Guardian [{self.action}]{detail}"
        )


class GuardianRunAborted(Exception):
    """Raised when the Supervisor aborts or terminates an LLM call at the pre-call llm_gate."""

    def __init__(
        self,
        *,
        action: str = "ABORT",
        reason: str | None = None,
        correlation_id: str | None = None,
        model: str | None = None,
    ) -> None:
        self.action = str(action)
        self.reason = reason
        self.correlation_id = correlation_id
        self.model = model
        detail = f" ({reason})" if reason else ""
        target = f" for model '{self.model}'" if self.model else ""
        super().__init__(
            f"LLM call{target} aborted by Agent Guardian [{self.action}]{detail}"
        )


def is_recoverable_protocol_failure(
    http_status: int | None,
    error_class: str | None,
) -> bool:
    """Return True when an HTTP/SDK failure (429, 503, or timeout) is eligible for a recovery directive."""
    if http_status in _RECOVERABLE_HTTP_STATUSES:
        return True
    if isinstance(error_class, str) and (
        error_class in _RECOVERABLE_TIMEOUT_CLASSES or "timeout" in error_class.lower()
    ):
        return True
    return False


def clamp_retry_delay_sec(
    parameters: dict[str, Any] | None,
    *,
    max_delay_sec: float = MAX_RETRY_DELAY_SEC,
) -> float:
    """Parse bounded RETRY delay in seconds from directive parameters {'delay_ms': ...} (SRS 5.2)."""
    if not isinstance(parameters, dict):
        return 0.0
    raw_ms = parameters.get("delay_ms")
    if raw_ms is None and "delay_sec" in parameters:
        raw_sec = parameters.get("delay_sec")
        if isinstance(raw_sec, (int, float)) and not isinstance(raw_sec, bool) and math.isfinite(raw_sec):
            return max(0.0, min(float(max_delay_sec), float(raw_sec)))
        return 0.0
    if isinstance(raw_ms, (int, float)) and not isinstance(raw_ms, bool) and math.isfinite(raw_ms):
        return max(0.0, min(float(max_delay_sec), float(raw_ms) / 1000.0))
    return 0.0


def _normalize_provider_family(provider: str | None) -> str:
    norm = (provider or "").strip().lower()
    if norm.startswith("sdk:"):
        norm = norm[4:]
    return norm


def _extract_host_from_url_or_host(value: str | None) -> str:
    raw = (value or "").strip().lower()
    if not raw:
        return ""
    if "://" in raw:
        parsed = urlsplit(raw)
        if parsed.hostname:
            return f"{parsed.hostname}:{parsed.port}" if parsed.port else parsed.hostname
    return raw.rstrip("/")


def validate_same_provider_fallback(
    *,
    parameters: dict[str, Any] | None,
    current_provider: str | None,
    current_host: str | None = None,
    current_base_url: str | None = None,
    current_model: str | None = None,
) -> tuple[str | None, str | None]:
    """Validate FALLBACK_MODEL parameters against REQ-7.3 (never rewrite across providers or endpoints).

    Returns (validated_model_name, None) when allowed, or (None, refusal_reason) when refused.
    """
    if not isinstance(parameters, dict):
        return None, "missing directive parameters"

    raw_target = parameters.get("model")
    if not isinstance(raw_target, str) or not raw_target.strip():
        return None, "FALLBACK_MODEL missing non-empty 'model'"
    target_model = raw_target.strip()
    if "://" in target_model:
        return None, f"FALLBACK_MODEL model {target_model!r} contains a URL scheme"

    cur_family = _normalize_provider_family(current_provider)
    cur_host_norm = _extract_host_from_url_or_host(current_host) or _extract_host_from_url_or_host(current_base_url)
    cur_base_norm = (current_base_url or "").strip().rstrip("/").lower()

    # 1. Explicit provider override check
    dir_provider = parameters.get("provider")
    if dir_provider is not None:
        if not isinstance(dir_provider, str) or _normalize_provider_family(dir_provider) != cur_family:
            return (
                None,
                f"cross-provider rewrite from {current_provider!r} to {dir_provider!r} is prohibited (REQ-7.3)",
            )

    # 2. Explicit base_url / url / host / endpoint override check
    for url_key in ("base_url", "url", "endpoint"):
        dir_url = parameters.get(url_key)
        if dir_url is not None:
            if not isinstance(dir_url, str):
                return None, f"invalid {url_key} in FALLBACK_MODEL"
            dir_url_norm = dir_url.strip().rstrip("/").lower()
            dir_host_norm = _extract_host_from_url_or_host(dir_url)
            if cur_base_norm and dir_url_norm and dir_url_norm != cur_base_norm:
                return (
                    None,
                    f"endpoint rewrite from {current_base_url!r} to {dir_url!r} is prohibited (REQ-7.3)",
                )
            if cur_host_norm and dir_host_norm and dir_host_norm != cur_host_norm:
                return (
                    None,
                    f"host rewrite from {cur_host_norm!r} to {dir_host_norm!r} is prohibited (REQ-7.3)",
                )

    dir_host = parameters.get("host")
    if dir_host is not None:
        if not isinstance(dir_host, str) or (
            cur_host_norm and _extract_host_from_url_or_host(dir_host) != cur_host_norm
        ):
            return (
                None,
                f"host rewrite from {cur_host_norm!r} to {dir_host!r} is prohibited (REQ-7.3)",
            )

    # 3. Model vendor-prefix check (e.g. 'anthropic/claude-3-5-sonnet' against direct OpenAI endpoint)
    is_openrouter_gateway = (
        cur_family == "openrouter"
        or "openrouter" in cur_host_norm
        or "openrouter" in cur_base_norm
    )
    if "/" in target_model and not is_openrouter_gateway:
        target_vendor = target_model.split("/", 1)[0].strip().lower()
        cur_vendor = (
            current_model.split("/", 1)[0].strip().lower()
            if isinstance(current_model, str) and "/" in current_model
            else ""
        )
        if cur_vendor and target_vendor != cur_vendor:
            return (
                None,
                f"cross-provider model prefix change from {cur_vendor!r} to {target_vendor!r} is prohibited (REQ-7.3)",
            )
        if not cur_vendor and target_vendor in _KNOWN_VENDOR_PREFIXES:
            if cur_family in _KNOWN_VENDOR_PREFIXES and target_vendor != cur_family:
                return (
                    None,
                    f"cross-provider model {target_model!r} incompatible with provider {current_provider!r} (REQ-7.3)",
                )
            if cur_family in {"local", "httpx", "requests"} and target_vendor != "openai":
                return (
                    None,
                    f"cross-provider model {target_model!r} refused on non-gateway endpoint (REQ-7.3)",
                )

    return target_model, None


def extract_steer_message(
    parameters: dict[str, Any] | None,
    *,
    prefix: str = "",
) -> tuple[dict[str, str] | None, str | None]:
    """Extract bounded advisory steering message dict {'role': ..., 'content': ...} (REQ-7.4, SRS 5.2).

    Note (SRS 5.2): Prompt steering is advisory and does not guarantee model obedience.
    """
    if not isinstance(parameters, dict):
        return None, "missing STEER parameters"
    raw_msg = parameters.get("message")
    if not isinstance(raw_msg, str) or not raw_msg.strip():
        return None, "STEER directive missing non-empty 'message'"
    raw_role = parameters.get("role", "system")
    role = str(raw_role).strip().lower() if isinstance(raw_role, str) else "system"
    if role not in _VALID_STEER_ROLES:
        role = "system"
    if prefix and not raw_msg.startswith(prefix):
        content = f"{prefix}{raw_msg}"[:MAX_STEER_MESSAGE_CHARS]
    else:
        content = raw_msg[:MAX_STEER_MESSAGE_CHARS]
    return {"role": role, "content": content}, None


def get_active_directive_client(worker: Any) -> DirectiveClient | None:
    """Return worker.directive_client when present and enabled for bidirectional control-plane calls."""
    if worker is None:
        return None
    dc = getattr(worker, "directive_client", None)
    if dc is None:
        return None
    if getattr(dc, "enabled", True) is False:
        return None
    return dc

OP_CLASS_READ_ONLY = "READ_ONLY"
OP_CLASS_IDEMPOTENT = "IDEMPOTENT"
OP_CLASS_IDEMPOTENT_MUTATION = "IDEMPOTENT_MUTATION"
OP_CLASS_NON_IDEMPOTENT = "NON_IDEMPOTENT"
OP_CLASS_UNKNOWN = "UNKNOWN"
VALID_OPERATION_CLASSES = frozenset(
    {
        OP_CLASS_READ_ONLY,
        OP_CLASS_IDEMPOTENT,
        OP_CLASS_NON_IDEMPOTENT,
        OP_CLASS_UNKNOWN,
    }
)

LOSS_POLICY_FAIL_SAFE = "fail-safe"
LOSS_POLICY_FAIL_OPEN = "fail-open"
LOSS_POLICY_FAIL_CLOSED = "fail-closed"
LOSS_POLICY_TERMINATE = "terminate"
VALID_LOSS_POLICIES = frozenset(
    {
        LOSS_POLICY_FAIL_SAFE,
        LOSS_POLICY_FAIL_OPEN,
        LOSS_POLICY_FAIL_CLOSED,
        LOSS_POLICY_TERMINATE,
    }
)

DECISION_PROCEED = "proceed"
DECISION_BLOCK = "block"
DECISION_TERMINATE = "terminate"

KNOWN_DIRECTIVE_ACTIONS = frozenset(
    {
        "RETRY",
        "FALLBACK_MODEL",
        "STEER",
        "APPROVE",
        "RESUME",
        "REJECT",
        "ABORT",
        "TERMINATE",
        "CONTINUE",
        "OBSERVE_ONLY",
        "RESUME_FROM_CHECKPOINT",
    }
)

_INPROGRESS_ERRNOS = frozenset(
    code
    for code in (
        getattr(errno, "EINPROGRESS", None),
        getattr(errno, "EALREADY", None),
        getattr(errno, "EWOULDBLOCK", None),
        getattr(errno, "WSAEWOULDBLOCK", 10035),
        getattr(errno, "WSAEINPROGRESS", 10036),
        getattr(errno, "WSAEALREADY", 10037),
    )
    if code is not None
)


def parse_directive_timeout(
    value: Any,
    default: float = DEFAULT_DIRECTIVE_TIMEOUT_SEC,
) -> float:
    """Parse a positive finite directive timeout in seconds, falling back to default (SRS 5.1)."""
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed) or parsed <= 0.0:
        return default
    return parsed


def parse_approval_timeout(
    value: Any,
    default: float = DEFAULT_DIRECTIVE_TIMEOUT_SEC,
) -> float:
    """Validate optional HELLO_ACK approval_timeout_sec in [1, 3600], falling back to default."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return default
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < MIN_APPROVAL_TIMEOUT_SEC or parsed > MAX_APPROVAL_TIMEOUT_SEC:
        return default
    return parsed


def parse_tool_classes(raw_value: Any) -> dict[str, str] | None:
    """Validate optional HELLO_ACK tool_classes mapping, ignoring non-dict values and bad entries."""
    if not isinstance(raw_value, dict):
        return None
    validated: dict[str, str] = {}
    for raw_name, raw_cls in raw_value.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue
        if not isinstance(raw_cls, str) or not raw_cls.strip():
            continue
        candidate = raw_cls.strip().upper().replace("-", "_")
        if candidate == OP_CLASS_IDEMPOTENT_MUTATION:
            candidate = OP_CLASS_IDEMPOTENT
        if candidate not in VALID_OPERATION_CLASSES:
            continue
        validated[raw_name.strip()] = candidate
    return validated


def parse_check_llm_calls(value: Any, default: bool = False) -> bool:
    """Validate optional HELLO_ACK check_llm_calls boolean, defaulting to False."""
    return value if isinstance(value, bool) else default


def normalize_loss_policy(raw_policy: str | None) -> str:
    """Normalize supervisor_loss_policy, defaulting to 'fail-safe' (REQ-10.6)."""
    if not isinstance(raw_policy, str) or not raw_policy.strip():
        return LOSS_POLICY_FAIL_SAFE
    candidate = raw_policy.strip().lower().replace("_", "-")
    if candidate in VALID_LOSS_POLICIES:
        return candidate
    log_telemetry_warning(
        f"Unknown supervisor_loss_policy {raw_policy!r}; defaulting to {LOSS_POLICY_FAIL_SAFE!r}"
    )
    return LOSS_POLICY_FAIL_SAFE


def normalize_operation_class(raw_op_class: Any) -> str:
    """Normalize an operation class string, defaulting unrecognized values to 'UNKNOWN'."""
    if not isinstance(raw_op_class, str) or not raw_op_class.strip():
        return OP_CLASS_UNKNOWN
    candidate = raw_op_class.strip().upper().replace("-", "_")
    if candidate == OP_CLASS_IDEMPOTENT_MUTATION:
        return OP_CLASS_IDEMPOTENT
    if candidate in VALID_OPERATION_CLASSES:
        return candidate
    return OP_CLASS_UNKNOWN


def parse_gated_tools(raw_value: Any) -> frozenset[str]:
    """Parse initial gated tool names from GUARDIAN_GATED_TOOLS JSON list or sequence."""
    if raw_value is None:
        return frozenset()
    if isinstance(raw_value, (frozenset, set, list, tuple)):
        return frozenset(
            str(item).strip()
            for item in raw_value
            if isinstance(item, str) and str(item).strip()
        )
    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if not stripped:
            return frozenset()
        try:
            parsed = json.loads(stripped)
        except Exception as exc:
            log_telemetry_warning("Invalid GUARDIAN_GATED_TOOLS JSON; defaulting to empty set", exc)
            return frozenset()
        if isinstance(parsed, list):
            return frozenset(
                str(item).strip()
                for item in parsed
                if isinstance(item, str) and str(item).strip()
            )
        log_telemetry_warning("GUARDIAN_GATED_TOOLS must decode to a JSON list; defaulting to empty set")
    return frozenset()


@dataclass(frozen=True)
class FailMode:
    """Fallback decision computed on directive timeout or Supervisor loss (REQ-5.8, REQ-5.9, REQ-10.6)."""

    decision: str  # "proceed" | "block" | "terminate"
    mode: str  # "fail-open" | "fail-closed"
    operation_class: str
    policy: str
    reason: str

    @property
    def should_proceed(self) -> bool:
        return self.decision == DECISION_PROCEED

    @property
    def should_block(self) -> bool:
        return self.decision != DECISION_PROCEED


@dataclass(frozen=True)
class Directive:
    """Validated Supervisor directive or bounded FailMode fallback decision (REQ-5.8..REQ-5.10)."""

    action: str
    message_id: str | None = None
    correlation_id: str | None = None
    expires_at: str | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    protocol_version: str = "1.1"
    is_fallback: bool = False
    fail_mode: FailMode | None = None

    @property
    def decision(self) -> str | None:
        return self.fail_mode.decision if self.fail_mode is not None else None

    @property
    def should_proceed(self) -> bool:
        if self.fail_mode is not None:
            return self.fail_mode.should_proceed
        return self.action in {"APPROVE", "RESUME", "CONTINUE", "OBSERVE_ONLY"}


def compute_fail_mode(
    operation_class: str | None,
    supervisor_loss_policy: str | None = LOSS_POLICY_FAIL_SAFE,
    *,
    reason: str = "timeout",
) -> FailMode:
    """Compute bounded fail-open / fail-closed decision from operation class & loss policy (REQ-5.8, REQ-10.6).

    Under default 'fail-safe':
    - READ_ONLY / IDEMPOTENT -> fail-open ('proceed')
    - NON_IDEMPOTENT / UNKNOWN -> fail-closed ('block')
    """
    op_cls = normalize_operation_class(operation_class)
    policy = normalize_loss_policy(supervisor_loss_policy)

    if policy == LOSS_POLICY_FAIL_OPEN:
        return FailMode(
            decision=DECISION_PROCEED,
            mode="fail-open",
            operation_class=op_cls,
            policy=policy,
            reason=reason,
        )
    if policy == LOSS_POLICY_TERMINATE:
        return FailMode(
            decision=DECISION_TERMINATE,
            mode="fail-closed",
            operation_class=op_cls,
            policy=policy,
            reason=reason,
        )
    if policy == LOSS_POLICY_FAIL_CLOSED:
        return FailMode(
            decision=DECISION_BLOCK,
            mode="fail-closed",
            operation_class=op_cls,
            policy=policy,
            reason=reason,
        )

    # Default policy == 'fail-safe'
    if op_cls in {OP_CLASS_READ_ONLY, OP_CLASS_IDEMPOTENT}:
        return FailMode(
            decision=DECISION_PROCEED,
            mode="fail-open",
            operation_class=op_cls,
            policy=policy,
            reason=reason,
        )
    return FailMode(
        decision=DECISION_BLOCK,
        mode="fail-closed",
        operation_class=op_cls,
        policy=policy,
        reason=reason,
    )


def _parse_iso8601_utc(raw_ts: Any) -> datetime | None:
    """Parse an ISO 8601 UTC timestamp ending in 'Z' or '+00:00' into an aware UTC datetime."""
    if not isinstance(raw_ts, str) or not (raw_ts.endswith("Z") or raw_ts.endswith("+00:00")):
        return None
    try:
        parsed = datetime.fromisoformat(raw_ts[:-1] + "+00:00" if raw_ts.endswith("Z") else raw_ts)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        return None
    return parsed


def validate_directive_message(
    raw: Any,
    *,
    expected_correlation_id: str | None = None,
    negotiated_version: str | None = None,
    now_utc: datetime | None = None,
) -> tuple[Directive | None, str | None]:
    """Validate a decoded Supervisor DIRECTIVE frame (REQ-5.10).

    Returns (Directive, None) when valid and unexpired, or (None, error_reason) when malformed/expired.
    """
    if not isinstance(raw, dict):
        return None, "directive frame must decode to a JSON object"

    msg_type = raw.get("type") or raw.get("event_type")
    if msg_type != "DIRECTIVE":
        return None, f"unexpected directive message type {msg_type!r}"

    proto_ver = raw.get("protocol_version", negotiated_version or "1.1")
    if not isinstance(proto_ver, str) or proto_ver not in SUPPORTED_PROTOCOL_VERSIONS:
        return None, f"invalid directive protocol_version {proto_ver!r}"
    if negotiated_version is not None and "protocol_version" in raw and proto_ver != negotiated_version:
        return None, f"directive protocol_version {proto_ver!r} does not match negotiated {negotiated_version!r}"

    msg_id = raw.get("message_id")
    if not isinstance(msg_id, str) or not msg_id.strip():
        return None, "directive missing non-empty string 'message_id'"

    corr_id = raw.get("correlation_id")
    if not isinstance(corr_id, str) or not corr_id.strip():
        return None, "directive missing non-empty string 'correlation_id'"
    if expected_correlation_id is not None and corr_id != expected_correlation_id:
        return None, f"directive correlation_id {corr_id!r} does not match request {expected_correlation_id!r}"

    expires_at = raw.get("expires_at")
    parsed_exp = _parse_iso8601_utc(expires_at)
    if parsed_exp is None:
        return None, "directive missing valid ISO 8601 UTC 'expires_at'"

    reference_now = now_utc if now_utc is not None else datetime.now(timezone.utc)
    if parsed_exp <= reference_now:
        return None, f"directive {msg_id!r} expired at {expires_at}"

    payload_obj = raw.get("payload")
    if payload_obj is not None and not isinstance(payload_obj, dict):
        return None, "directive 'payload' must be an object when present"

    raw_action = raw.get("action")
    if raw_action is None and isinstance(payload_obj, dict):
        raw_action = payload_obj.get("action")
    if not isinstance(raw_action, str) or not raw_action.strip():
        return None, "directive missing non-empty string 'action'"
    action = raw_action.strip().upper()
    if action not in KNOWN_DIRECTIVE_ACTIONS:
        return None, f"unknown directive action {action!r}"

    raw_params = raw.get("parameters")
    if raw_params is None and isinstance(payload_obj, dict):
        raw_params = payload_obj.get("parameters")
        if raw_params is None:
            raw_params = {k: v for k, v in payload_obj.items() if k != "action"}
    if raw_params is None:
        params: dict[str, Any] = {}
    elif isinstance(raw_params, dict):
        params = dict(raw_params)
    else:
        return None, "directive 'parameters' must be an object"

    return (
        Directive(
            action=action,
            message_id=msg_id.strip(),
            correlation_id=corr_id.strip(),
            expires_at=str(expires_at),
            parameters=params,
            protocol_version=proto_ver,
            is_fallback=False,
            fail_mode=None,
        ),
        None,
    )


class _AuthRejectedError(Exception):
    """Raised internally when HELLO_ACK explicitly rejects the worker's run token."""


class _ProtocolNegotiationError(Exception):
    """Raised internally when HELLO_ACK selects an unsupported or malformed version."""


def _recv_exact_with_deadline(sock: socket.socket, num_bytes: int, deadline: float) -> bytes:
    """Read exact byte count from a blocking/timeout socket without exceeding monotonic deadline."""
    chunks: list[bytes] = []
    remaining_bytes = num_bytes
    while remaining_bytes > 0:
        time_left = deadline - time.monotonic()
        if time_left <= 0.0:
            raise TimeoutError("directive socket read timed out")
        sock.settimeout(time_left)
        chunk = sock.recv(remaining_bytes)
        if not chunk:
            raise ConnectionError("Supervisor closed directive connection (EOF)")
        chunks.append(chunk)
        remaining_bytes -= len(chunk)
    return b"".join(chunks)


def _read_frame_sync(sock: socket.socket, deadline: float) -> dict[str, Any]:
    header = _recv_exact_with_deadline(sock, 4, deadline)
    length = struct.unpack(">I", header)[0]
    if length == 0 or length > MAX_MESSAGE_BYTES:
        raise ValueError(f"invalid directive frame length {length}")
    body = _recv_exact_with_deadline(sock, length, deadline)
    decoded = json.loads(body.decode("utf-8"))
    if not isinstance(decoded, dict):
        raise ValueError("directive frame payload must be a JSON object")
    return decoded


async def _read_frame_async(reader: asyncio.StreamReader, deadline: float) -> dict[str, Any]:
    time_left = deadline - time.monotonic()
    if time_left <= 0.0:
        raise TimeoutError("async directive read timed out")
    try:
        header = await asyncio.wait_for(reader.readexactly(4), timeout=time_left)
    except asyncio.IncompleteReadError as exc:
        raise ConnectionError("Supervisor closed async directive connection (EOF)") from exc
    length = struct.unpack(">I", header)[0]
    if length == 0 or length > MAX_MESSAGE_BYTES:
        raise ValueError(f"invalid directive frame length {length}")

    time_left = deadline - time.monotonic()
    if time_left <= 0.0:
        raise TimeoutError("async directive payload read timed out")
    try:
        body = await asyncio.wait_for(reader.readexactly(length), timeout=time_left)
    except asyncio.IncompleteReadError as exc:
        raise ConnectionError("Supervisor closed async directive connection mid-frame") from exc
    decoded = json.loads(body.decode("utf-8"))
    if not isinstance(decoded, dict):
        raise ValueError("directive frame payload must be a JSON object")
    return decoded


class DirectiveClient:
    """Bounded sync & async client for Supervisor version negotiation and directive waits."""

    def __init__(
        self,
        port: int | str,
        *,
        host: str = "127.0.0.1",
        run_id: str = "run-default",
        token: str | None = None,
        supported_versions: tuple[str, ...] | list[str] = SUPPORTED_PROTOCOL_VERSIONS,
        connect_timeout: float | str | None = None,
        default_timeout: float | str | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        supervisor_loss_policy: str | None = None,
        gated_tools: Sequence[str] | frozenset[str] | str | None = None,
        on_version_negotiated: Callable[[str], None] | None = None,
        enabled: bool = True,
    ) -> None:
        if host != "127.0.0.1":
            raise ValueError("DirectiveClient may connect only to loopback 127.0.0.1 (SRS 5.3)")
        self.host = "127.0.0.1"
        self.port = int(port)
        self.run_id = str(run_id)
        self.enabled = bool(enabled)
        # Never expose token in repr or logs (REQ-4.2, REQ-5.4, SRS 5.3).
        self._token = str(token) if token is not None else ""
        self.supported_versions: list[str] = [str(v) for v in supported_versions]
        self.connect_timeout = parse_connect_timeout(
            connect_timeout if connect_timeout is not None else os.environ.get("GUARDIAN_CONNECT_TIMEOUT_SEC"),
            default=DEFAULT_CONNECT_TIMEOUT_SEC,
        )
        self.default_timeout = parse_directive_timeout(
            default_timeout if default_timeout is not None else os.environ.get("GUARDIAN_DIRECTIVE_TIMEOUT_SEC"),
            default=DEFAULT_DIRECTIVE_TIMEOUT_SEC,
        )
        self.max_retries = max(0, int(max_retries))
        self.supervisor_loss_policy = normalize_loss_policy(
            supervisor_loss_policy
            if supervisor_loss_policy is not None
            else os.environ.get("GUARDIAN_SUPERVISOR_LOSS_POLICY")
        )
        self._on_version_negotiated = on_version_negotiated

        raw_initial_gated = (
            gated_tools if gated_tools is not None else os.environ.get("GUARDIAN_GATED_TOOLS")
        )
        self.negotiated_version: str | None = None
        self.gated_tools: frozenset[str] = parse_gated_tools(raw_initial_gated)
        self.tool_classes: dict[str, str] | None = None
        self.approval_timeout_sec: float = self.default_timeout
        self.check_llm_calls: bool = False
        self.auth_rejected: bool = False
        self.supervision_lost: bool = False

        self._state_lock = threading.Lock()
        self._sync_io_lock = threading.Lock()
        self._sync_sock: socket.socket | None = None

        self._async_locks: dict[int, asyncio.Lock] = {}
        self._async_reader: asyncio.StreamReader | None = None
        self._async_writer: asyncio.StreamWriter | None = None
        self._async_loop_id: int | None = None

        self._loss_logged_once = False
        self._handshake_attempted = False
        self._consumed_ids: OrderedDict[str, None] = OrderedDict()
        self.ignored_duplicate_count = 0
        self.rejected_count = 0

    def is_tool_gated(self, tool_name: str) -> bool:
        """Return True when the Supervisor marked *tool_name* (or '*') as gated (REQ-3.3, REQ-8.6)."""
        name = str(tool_name or "").strip()
        if not name:
            return False
        with self._state_lock:
            return name in self.gated_tools or "*" in self.gated_tools

    def is_wildcard_gated(self) -> bool:
        """Return True when the Supervisor gated every tool via '*'."""
        with self._state_lock:
            return "*" in self.gated_tools

    def get_tool_classes_snapshot(self) -> dict[str, str] | None:
        """Return a shallow copy of validated policy tool_classes, or None if not received."""
        with self._state_lock:
            return dict(self.tool_classes) if self.tool_classes is not None else None

    def get_approval_timeout_sec(self) -> float:
        """Return validated approval timeout for tool_gate requests (defaults to default_timeout)."""
        with self._state_lock:
            return self.approval_timeout_sec

    def should_check_llm_calls(self) -> bool:
        """Return True when the Supervisor enabled pre-call llm_gate checks in HELLO_ACK."""
        with self._state_lock:
            return self.check_llm_calls

    def _maybe_update_gated_tools(self, raw_frame: dict[str, Any]) -> None:
        """Update gated_tools if a Supervisor frame dynamically supplies a fresh list."""
        candidates = raw_frame.get("gated_tools")
        if candidates is None and isinstance(raw_frame.get("parameters"), dict):
            candidates = raw_frame["parameters"].get("gated_tools")
        if isinstance(candidates, list):
            updated = frozenset(str(x).strip() for x in candidates if isinstance(x, str) and x.strip())
            with self._state_lock:
                self.gated_tools = updated

    def ensure_handshake_sync(self, timeout: float | None = None) -> str | None:
        """Ensure HELLO handshake has run at least once so gated_tools are populated before tool runs."""
        if not self.enabled:
            return None
        with self._state_lock:
            if self.negotiated_version is not None or self._handshake_attempted:
                return self.negotiated_version
            self._handshake_attempted = True
        return self.handshake_sync(timeout=timeout)

    async def ensure_handshake_async(self, timeout: float | None = None) -> str | None:
        """Async variant of ensure_handshake_sync that never blocks the event loop."""
        if not self.enabled:
            return None
        with self._state_lock:
            if self.negotiated_version is not None or self._handshake_attempted:
                return self.negotiated_version
            self._handshake_attempted = True
        return await self.handshake_async(timeout=timeout)

    def __repr__(self) -> str:
        return (
            f"DirectiveClient(host={self.host!r}, port={self.port}, run_id={self.run_id!r}, "
            f"negotiated_version={self.negotiated_version!r})"
        )

    def _log_supervision_lost_once(self, cause: str) -> None:
        """Log loss of supervision to stderr at most once per run (REQ-5.9)."""
        should_log = False
        with self._state_lock:
            self.supervision_lost = True
            if not self._loss_logged_once:
                self._loss_logged_once = True
                should_log = True
        if should_log:
            try:
                print(f"[Agent Guardian] supervision lost: {cause}", file=sys.stderr, flush=True)
            except Exception:
                pass

    def _is_duplicate_message_id(self, message_id: str) -> bool:
        with self._state_lock:
            return message_id in self._consumed_ids

    def _mark_message_id_consumed(self, message_id: str) -> bool:
        """Atomically record message_id as consumed; returns False if already consumed (REQ-5.10)."""
        with self._state_lock:
            if message_id in self._consumed_ids:
                self.ignored_duplicate_count += 1
                return False
            self._consumed_ids[message_id] = None
            while len(self._consumed_ids) > MAX_CONSUMED_IDS:
                self._consumed_ids.popitem(last=False)
            return True

    def _record_rejected(self, reason: str) -> None:
        with self._state_lock:
            self.rejected_count += 1
        log_telemetry_warning(f"Rejected invalid Supervisor directive ({reason})")

    def _build_hello_frame(self) -> bytes:
        return encode_frame(
            {
                "type": "HELLO",
                "run_id": self.run_id,
                "token": self._token,
                "pid": os.getpid(),
                "supported_versions": list(self.supported_versions),
            }
        )

    def _process_hello_ack(self, reply: dict[str, Any]) -> str:
        """Validate HELLO_ACK and synchronize negotiated protocol_version (REQ-5.4, REQ-5.5)."""
        if reply.get("type") != "HELLO_ACK":
            raise _ProtocolNegotiationError(f"expected HELLO_ACK, got {reply.get('type')!r}")
        if reply.get("ok") is not True:
            err_msg = str(reply.get("error") or "authentication rejected")
            with self._state_lock:
                self.auth_rejected = True
            raise _AuthRejectedError(err_msg)

        chosen = reply.get("protocol_version")
        if not isinstance(chosen, str) or chosen not in self.supported_versions:
            raise _ProtocolNegotiationError(
                f"Supervisor chose unsupported protocol_version {chosen!r} (supported: {self.supported_versions})"
            )

        raw_gated = reply.get("gated_tools")
        gated_set = (
            frozenset(str(name).strip() for name in raw_gated if isinstance(name, str) and name.strip())
            if isinstance(raw_gated, list)
            else frozenset()
        )
        parsed_tool_classes = parse_tool_classes(reply.get("tool_classes"))
        parsed_approval_timeout = parse_approval_timeout(
            reply.get("approval_timeout_sec"),
            default=self.default_timeout,
        )
        parsed_check_llm_calls = parse_check_llm_calls(reply.get("check_llm_calls"), default=False)

        with self._state_lock:
            self.negotiated_version = chosen
            self.gated_tools = gated_set
            if parsed_tool_classes is not None:
                self.tool_classes = parsed_tool_classes
            elif "tool_classes" not in reply:
                self.tool_classes = None
            self.approval_timeout_sec = parsed_approval_timeout
            self.check_llm_calls = parsed_check_llm_calls
            self.auth_rejected = False
            self._handshake_attempted = True

        if self._on_version_negotiated is not None:
            try:
                self._on_version_negotiated(chosen)
            except Exception as exc:
                log_telemetry_warning("Failed to propagate negotiated protocol version", exc)
        return chosen

    def _prepare_request_envelope(self, request: dict[str, Any]) -> tuple[dict[str, Any], str, str]:
        if not isinstance(request, dict):
            raise TypeError("directive request must be a dictionary")
        raw_corr = request.get("correlation_id")
        corr_id = str(raw_corr).strip() if isinstance(raw_corr, str) and raw_corr.strip() else str(uuid.uuid4())
        op_class = normalize_operation_class(request.get("operation_class"))
        version = self.negotiated_version or "1.1"
        req_msg_id = (
            str(request["message_id"])
            if isinstance(request.get("message_id"), str) and request["message_id"].strip()
            else str(uuid.uuid4())
        )
        payload = {
            k: v
            for k, v in request.items()
            if k not in {"type", "event_type", "message_id", "run_id", "protocol_version"}
        }
        payload["correlation_id"] = corr_id
        payload["operation_class"] = op_class

        envelope: dict[str, Any] = {
            "type": "DIRECTIVE_REQUEST",
            "protocol_version": version,
            "message_id": req_msg_id,
            "run_id": self.run_id,
            "correlation_id": corr_id,
            "operation_class": op_class,
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "payload": payload,
        }
        return envelope, corr_id, op_class

    def _fallback_directive(self, correlation_id: str, operation_class: str, reason: str) -> Directive:
        fm = compute_fail_mode(operation_class, self.supervisor_loss_policy, reason=reason)
        if fm.decision == DECISION_PROCEED:
            action = "PROCEED"
        elif fm.decision == DECISION_TERMINATE:
            action = "TERMINATE"
        else:
            action = "BLOCK"
        return Directive(
            action=action,
            message_id=None,
            correlation_id=correlation_id,
            expires_at=None,
            parameters={"reason": reason, "mode": fm.mode, "decision": fm.decision},
            protocol_version=self.negotiated_version or "1.1",
            is_fallback=True,
            fail_mode=fm,
        )

    def _close_sync_socket_unlocked(self) -> None:
        sock = self._sync_sock
        self._sync_sock = None
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass

    def _connect_sync_with_deadline(self, deadline: float) -> socket.socket:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError("connect deadline expired")
        budget = min(self.connect_timeout, remaining)
        conn_deadline = time.monotonic() + max(0.005, budget)

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.setblocking(False)
            err = sock.connect_ex((self.host, self.port))
            if err != 0:
                if err not in _INPROGRESS_ERRNOS:
                    raise ConnectionError(f"connect_ex failed with errno {err}")
                while True:
                    wait_left = conn_deadline - time.monotonic()
                    if wait_left <= 0.0:
                        raise TimeoutError("directive TCP connect timed out")
                    _, writable, exceptional = select.select([], [sock], [sock], min(0.05, wait_left))
                    if writable or exceptional:
                        so_err = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
                        if so_err != 0 or (exceptional and not writable):
                            raise ConnectionError(f"directive TCP connect failed (SO_ERROR={so_err})")
                        break

            # Perform HELLO / HELLO_ACK authentication and version negotiation on connect (REQ-5.4, REQ-5.5)
            hello_frame = self._build_hello_frame()
            time_left = deadline - time.monotonic()
            if time_left <= 0.0:
                raise TimeoutError("handshake send deadline expired")
            sock.settimeout(time_left)
            sock.sendall(hello_frame)

            ack = _read_frame_sync(sock, deadline)
            self._process_hello_ack(ack)
            return sock
        except BaseException:
            try:
                sock.close()
            except Exception:
                pass
            raise

    def handshake_sync(self, timeout: float | None = None) -> str | None:
        """Open (if needed) and authenticate the sync directive socket, returning negotiated version."""
        eff_timeout = parse_directive_timeout(timeout, default=self.connect_timeout)
        deadline = time.monotonic() + eff_timeout
        with self._sync_io_lock:
            if self._sync_sock is not None and self.negotiated_version is not None:
                return self.negotiated_version
            try:
                self._sync_sock = self._connect_sync_with_deadline(deadline)
                return self.negotiated_version
            except _AuthRejectedError as exc:
                self._close_sync_socket_unlocked()
                self._log_supervision_lost_once(f"handshake rejected ({exc})")
                return None
            except Exception as exc:
                self._close_sync_socket_unlocked()
                self._log_supervision_lost_once(f"handshake failed ({type(exc).__name__}: {exc})")
                return None

    def request_directive_sync(
        self,
        request: dict[str, Any],
        timeout: float | None = None,
    ) -> Directive | None:
        """Request a Supervisor directive synchronously with strict timeout & bounded retries (REQ-5.6..5.10)."""
        req_start = time.monotonic()
        req_kind = request.get("kind") if isinstance(request, dict) else None
        is_tool_gate = req_kind == "tool_gate"
        is_llm_gate = req_kind == "llm_gate"
        if is_tool_gate:
            default_for_req = self.get_approval_timeout_sec()
        elif is_llm_gate:
            default_for_req = min(self.default_timeout, MAX_LLM_GATE_TIMEOUT_SEC)
        else:
            default_for_req = self.default_timeout
        eff_timeout = parse_directive_timeout(timeout, default=default_for_req)
        if is_llm_gate:
            eff_timeout = min(eff_timeout, MAX_LLM_GATE_TIMEOUT_SEC)
        deadline = req_start + eff_timeout
        _, corr_id, op_class = self._prepare_request_envelope(request)

        with self._sync_io_lock:
            last_loss_cause: str | None = None
            timed_out = False

            for attempt in range(self.max_retries + 1):
                if time.monotonic() >= deadline:
                    timed_out = True
                    break

                try:
                    if self._sync_sock is None:
                        self._sync_sock = self._connect_sync_with_deadline(deadline)
                        if timeout is None and is_tool_gate:
                            deadline = req_start + self.get_approval_timeout_sec()

                    # Rebuild envelope after handshake so negotiated_version is reflected
                    envelope, corr_id, op_class = self._prepare_request_envelope(request)
                    frame = encode_frame(envelope)
                    send_left = deadline - time.monotonic()
                    if send_left <= 0.0:
                        timed_out = True
                        self._close_sync_socket_unlocked()
                        break

                    self._sync_sock.settimeout(send_left)
                    self._sync_sock.sendall(frame)

                    while True:
                        raw_reply = _read_frame_sync(self._sync_sock, deadline)
                        raw_mid = raw_reply.get("message_id")
                        if isinstance(raw_mid, str) and raw_mid.strip() and self._is_duplicate_message_id(raw_mid.strip()):
                            with self._state_lock:
                                self.ignored_duplicate_count += 1
                            peek_budget = min(0.02, max(0.0, deadline - time.monotonic()))
                            if peek_budget > 0.0:
                                readable, _, _ = select.select([self._sync_sock], [], [], peek_budget)
                                if readable:
                                    continue
                            return None

                        directive, err_reason = validate_directive_message(
                            raw_reply,
                            expected_correlation_id=corr_id,
                            negotiated_version=self.negotiated_version,
                        )
                        if directive is None:
                            self._record_rejected(err_reason or "malformed directive")
                            return None

                        if not self._mark_message_id_consumed(directive.message_id or ""):
                            return None
                        self._maybe_update_gated_tools(raw_reply)
                        return directive

                except _AuthRejectedError as exc:
                    self._close_sync_socket_unlocked()
                    self._log_supervision_lost_once(f"authentication rejected ({exc})")
                    return self._fallback_directive(corr_id, op_class, reason="auth_rejected")
                except _ProtocolNegotiationError as exc:
                    self._close_sync_socket_unlocked()
                    self._log_supervision_lost_once(f"version negotiation failed ({exc})")
                    return self._fallback_directive(corr_id, op_class, reason="negotiation_failed")
                except (TimeoutError, socket.timeout):
                    timed_out = True
                    self._close_sync_socket_unlocked()
                    break
                except (ConnectionError, OSError) as exc:
                    self._close_sync_socket_unlocked()
                    last_loss_cause = f"{type(exc).__name__}: {exc}"
                    if attempt < self.max_retries:
                        backoff = min(0.02 * (attempt + 1), max(0.0, deadline - time.monotonic()))
                        if backoff > 0.0:
                            time.sleep(backoff)
                        continue
                    break
                except ValueError as exc:
                    # Malformed wire frame or non-JSON payload from Supervisor (REQ-5.3, REQ-5.10)
                    self._close_sync_socket_unlocked()
                    self._record_rejected(str(exc))
                    return None

            if last_loss_cause is not None and not timed_out:
                self._log_supervision_lost_once(last_loss_cause)
                return self._fallback_directive(corr_id, op_class, reason="supervisor_lost")
            if last_loss_cause is not None:
                self._log_supervision_lost_once(last_loss_cause)
            return self._fallback_directive(corr_id, op_class, reason="timeout")

    def _get_async_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        loop_id = id(loop)
        with self._state_lock:
            if self._async_loop_id is not None and self._async_loop_id != loop_id:
                self._async_reader = None
                self._async_writer = None
            self._async_loop_id = loop_id
            lock = self._async_locks.get(loop_id)
            if lock is None:
                lock = asyncio.Lock()
                self._async_locks[loop_id] = lock
            return lock

    async def _close_async_stream_unlocked(self) -> None:
        writer = self._async_writer
        self._async_reader = None
        self._async_writer = None
        if writer is not None:
            try:
                writer.close()
                await asyncio.wait_for(writer.wait_closed(), timeout=0.1)
            except Exception:
                pass

    async def _connect_async_with_deadline(
        self,
        deadline: float,
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError("async connect deadline expired")
        conn_budget = min(self.connect_timeout, remaining)
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(self.host, self.port),
            timeout=max(0.005, conn_budget),
        )
        try:
            hello_frame = self._build_hello_frame()
            writer.write(hello_frame)
            drain_left = deadline - time.monotonic()
            if drain_left <= 0.0:
                raise TimeoutError("async handshake send deadline expired")
            await asyncio.wait_for(writer.drain(), timeout=drain_left)

            ack = await _read_frame_async(reader, deadline)
            self._process_hello_ack(ack)
            return reader, writer
        except BaseException:
            try:
                writer.close()
            except Exception:
                pass
            raise

    async def handshake_async(self, timeout: float | None = None) -> str | None:
        """Open (if needed) and authenticate the async directive stream without blocking the loop."""
        eff_timeout = parse_directive_timeout(timeout, default=self.connect_timeout)
        deadline = time.monotonic() + eff_timeout
        lock = self._get_async_lock()
        async with lock:
            if self._async_writer is not None and self.negotiated_version is not None:
                return self.negotiated_version
            try:
                self._async_reader, self._async_writer = await self._connect_async_with_deadline(deadline)
                return self.negotiated_version
            except asyncio.CancelledError:
                await self._close_async_stream_unlocked()
                raise
            except _AuthRejectedError as exc:
                await self._close_async_stream_unlocked()
                self._log_supervision_lost_once(f"handshake rejected ({exc})")
                return None
            except Exception as exc:
                await self._close_async_stream_unlocked()
                self._log_supervision_lost_once(f"handshake failed ({type(exc).__name__}: {exc})")
                return None

    async def request_directive_async(
        self,
        request: dict[str, Any],
        timeout: float | None = None,
    ) -> Directive | None:
        """Request a Supervisor directive asynchronously without blocking the event loop (REQ-5.6..5.10)."""
        req_start = time.monotonic()
        req_kind = request.get("kind") if isinstance(request, dict) else None
        is_tool_gate = req_kind == "tool_gate"
        is_llm_gate = req_kind == "llm_gate"
        if is_tool_gate:
            default_for_req = self.get_approval_timeout_sec()
        elif is_llm_gate:
            default_for_req = min(self.default_timeout, MAX_LLM_GATE_TIMEOUT_SEC)
        else:
            default_for_req = self.default_timeout
        eff_timeout = parse_directive_timeout(timeout, default=default_for_req)
        if is_llm_gate:
            eff_timeout = min(eff_timeout, MAX_LLM_GATE_TIMEOUT_SEC)
        deadline = req_start + eff_timeout
        _, corr_id, op_class = self._prepare_request_envelope(request)
        lock = self._get_async_lock()

        async with lock:
            last_loss_cause: str | None = None
            timed_out = False

            for attempt in range(self.max_retries + 1):
                if time.monotonic() >= deadline:
                    timed_out = True
                    break

                try:
                    if self._async_reader is None or self._async_writer is None:
                        self._async_reader, self._async_writer = await self._connect_async_with_deadline(deadline)
                        if timeout is None and is_tool_gate:
                            deadline = req_start + self.get_approval_timeout_sec()

                    envelope, corr_id, op_class = self._prepare_request_envelope(request)
                    frame = encode_frame(envelope)
                    send_left = deadline - time.monotonic()
                    if send_left <= 0.0:
                        timed_out = True
                        await self._close_async_stream_unlocked()
                        break

                    self._async_writer.write(frame)
                    await asyncio.wait_for(self._async_writer.drain(), timeout=send_left)

                    while True:
                        raw_reply = await _read_frame_async(self._async_reader, deadline)
                        raw_mid = raw_reply.get("message_id")
                        if isinstance(raw_mid, str) and raw_mid.strip() and self._is_duplicate_message_id(raw_mid.strip()):
                            with self._state_lock:
                                self.ignored_duplicate_count += 1
                            # Briefly check whether a fresh frame was pipelined right behind the duplicate
                            peek_budget = min(0.02, max(0.0, deadline - time.monotonic()))
                            if peek_budget <= 0.0:
                                return None
                            try:
                                next_reply = await _read_frame_async(
                                    self._async_reader,
                                    time.monotonic() + peek_budget,
                                )
                            except (TimeoutError, asyncio.TimeoutError):
                                return None
                            raw_reply = next_reply
                            raw_mid2 = raw_reply.get("message_id")
                            if isinstance(raw_mid2, str) and raw_mid2.strip() and self._is_duplicate_message_id(raw_mid2.strip()):
                                with self._state_lock:
                                    self.ignored_duplicate_count += 1
                                return None

                        directive, err_reason = validate_directive_message(
                            raw_reply,
                            expected_correlation_id=corr_id,
                            negotiated_version=self.negotiated_version,
                        )
                        if directive is None:
                            self._record_rejected(err_reason or "malformed directive")
                            return None

                        if not self._mark_message_id_consumed(directive.message_id or ""):
                            return None
                        self._maybe_update_gated_tools(raw_reply)
                        return directive

                except asyncio.CancelledError:
                    await self._close_async_stream_unlocked()
                    raise
                except _AuthRejectedError as exc:
                    await self._close_async_stream_unlocked()
                    self._log_supervision_lost_once(f"authentication rejected ({exc})")
                    return self._fallback_directive(corr_id, op_class, reason="auth_rejected")
                except _ProtocolNegotiationError as exc:
                    await self._close_async_stream_unlocked()
                    self._log_supervision_lost_once(f"version negotiation failed ({exc})")
                    return self._fallback_directive(corr_id, op_class, reason="negotiation_failed")
                except (TimeoutError, asyncio.TimeoutError):
                    timed_out = True
                    await self._close_async_stream_unlocked()
                    break
                except (ConnectionError, OSError) as exc:
                    await self._close_async_stream_unlocked()
                    last_loss_cause = f"{type(exc).__name__}: {exc}"
                    if attempt < self.max_retries:
                        backoff = min(0.02 * (attempt + 1), max(0.0, deadline - time.monotonic()))
                        if backoff > 0.0:
                            await asyncio.sleep(backoff)
                        continue
                    break
                except ValueError as exc:
                    await self._close_async_stream_unlocked()
                    self._record_rejected(str(exc))
                    return None

            if last_loss_cause is not None and not timed_out:
                self._log_supervision_lost_once(last_loss_cause)
                return self._fallback_directive(corr_id, op_class, reason="supervisor_lost")
            if last_loss_cause is not None:
                self._log_supervision_lost_once(last_loss_cause)
            return self._fallback_directive(corr_id, op_class, reason="timeout")

    def close(self) -> None:
        """Close open directive sockets cleanly."""
        with self._sync_io_lock:
            self._close_sync_socket_unlocked()
        writer = self._async_writer
        self._async_reader = None
        self._async_writer = None
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
