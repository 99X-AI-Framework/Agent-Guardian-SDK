"""Pure request fingerprinting, redacted preview, and safe response sampling helpers for direct HTTP calls.

Used by httpx_hook and requests_hook under protocol v1.1 for canonical non-LLM HTTP calls so
M2's loop detector can distinguish requests without leaking secrets or consuming streams.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from agent_guardian.supervisor.normaliser.redaction import (
    _is_sensitive_key,
    redact,
)


MAX_FINGERPRINT_BODY_BYTES = 1024 * 1024  # 1 MiB cap on request/response body work
MAX_REQUEST_PREVIEW_CHARS = 200
LLM_ENDPOINT_SUFFIXES = (
    "/chat/completions",
    "/completions",
    "/responses",
    "/embeddings",
)


def is_llm_endpoint_path(path: str | None) -> bool:
    """Return True when *path* ends with a known AI model API endpoint suffix."""
    if not isinstance(path, str) or not path:
        return False
    normalized = path.rstrip("/").lower()
    return any(normalized.endswith(suffix) for suffix in LLM_ENDPOINT_SUFFIXES)


def _bound_body_bytes(
    body: bytes | bytearray | memoryview | str | None,
    max_body_bytes: int = MAX_FINGERPRINT_BODY_BYTES,
) -> bytes:
    """Convert materialized body content to at most *max_body_bytes* bytes without consuming streams."""
    if body is None or max_body_bytes <= 0:
        return b""
    if isinstance(body, bytes):
        return body[:max_body_bytes]
    if isinstance(body, (bytearray, memoryview)):
        return bytes(body[:max_body_bytes])
    if isinstance(body, str):
        return body.encode("utf-8", errors="replace")[:max_body_bytes]
    return b""


def canonicalize_url(url: str) -> str:
    """Normalize a URL by sorting query parameters deterministically."""
    parsed = urlsplit(str(url or ""))
    sorted_query = urlencode(
        sorted(parse_qsl(parsed.query, keep_blank_values=True), key=lambda kv: (kv[0], kv[1])),
        doseq=True,
    )
    return urlunsplit(
        (
            parsed.scheme.lower(),
            parsed.netloc,
            parsed.path or "/",
            sorted_query,
            parsed.fragment,
        )
    )


def compute_request_fingerprint(
    method: str,
    url: str,
    body: bytes | bytearray | memoryview | str | None = None,
    *,
    max_body_bytes: int = MAX_FINGERPRINT_BODY_BYTES,
) -> str:
    """Return SHA-256 hex digest of method, canonical URL (sorted query), and up to 1 MiB of body bytes."""
    norm_method = str(method or "GET").strip().upper()
    canon_url = canonicalize_url(url)
    body_bytes = _bound_body_bytes(body, max_body_bytes=max_body_bytes)

    hasher = hashlib.sha256()
    hasher.update(norm_method.encode("utf-8"))
    hasher.update(b"\n")
    hasher.update(canon_url.encode("utf-8"))
    hasher.update(b"\n")
    hasher.update(body_bytes)
    return hasher.hexdigest()


def build_request_preview(
    url: str,
    body: bytes | bytearray | memoryview | str | None = None,
    *,
    max_chars: int = MAX_REQUEST_PREVIEW_CHARS,
    max_body_bytes: int = MAX_FINGERPRINT_BODY_BYTES,
) -> str:
    """Build a secret-redacted preview (<=200 chars) from query parameters and JSON body (no headers/cookies)."""
    if max_chars <= 0:
        return ""

    parts: list[str] = []

    parsed = urlsplit(str(url or ""))
    if parsed.query:
        pairs = sorted(
            parse_qsl(parsed.query, keep_blank_values=True),
            key=lambda kv: (kv[0], kv[1]),
        )
        redacted_pairs: list[str] = []
        for key, value in pairs:
            safe_val = "[REDACTED]" if _is_sensitive_key(key) else str(redact(value))
            redacted_pairs.append(f"{key}={safe_val}")
        if redacted_pairs:
            parts.append("&".join(redacted_pairs))

    body_bytes = _bound_body_bytes(body, max_body_bytes=max_body_bytes)
    if body_bytes:
        try:
            decoded = body_bytes.decode("utf-8")
            if decoded.strip():
                parsed_json = json.loads(decoded)
                redacted_json = redact(parsed_json)
                parts.append(
                    json.dumps(
                        redacted_json,
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=False,
                    )
                )
        except Exception:
            # Non-JSON bodies are intentionally omitted from request_preview.
            pass

    return " ".join(parts)[:max_chars]


def _extract_content_type(response: Any) -> str:
    """Extract lowercase media type (without parameters) from response headers."""
    headers = getattr(response, "headers", None)
    if headers is None:
        return ""
    raw_ct: Any = None
    if hasattr(headers, "items"):
        try:
            for k, v in headers.items():
                if str(k).strip().lower() == "content-type":
                    raw_ct = v
                    break
        except Exception:
            raw_ct = None
    elif hasattr(headers, "get"):
        try:
            raw_ct = headers.get("Content-Type") or headers.get("content-type")
        except Exception:
            raw_ct = None
    if not isinstance(raw_ct, str):
        return ""
    return raw_ct.split(";", 1)[0].strip().lower()


def is_text_or_json_content_type(content_type: str | None) -> bool:
    """Return True only for text/* or JSON media types."""
    if not isinstance(content_type, str) or not content_type:
        return False
    media = content_type.split(";", 1)[0].strip().lower()
    return media.startswith("text/") or media == "application/json" or media.endswith("+json")


_JSON_FIELD_RE = re.compile(
    r'("([^"\\]+)"\s*:\s*)(?:"(?:\\.|[^"\\])*(?:"|$)|[^,\}\]\s]+)'
)


def _redact_unparsed_json_text(text: str) -> str:
    """Fallback secret redaction for malformed or >1 MiB truncated JSON text, reusing _is_sensitive_key."""

    def _replace(match: re.Match[str]) -> str:
        prefix, key = match.groups()
        if _is_sensitive_key(key):
            return f'{prefix}"[REDACTED]"'
        return match.group(0)

    return str(redact(_JSON_FIELD_RE.sub(_replace, text)))


def extract_response_output_sample(
    response: Any,
    *,
    max_chars: int = 500,
    is_stream_request: bool = False,
    max_body_bytes: int = MAX_FINGERPRINT_BODY_BYTES,
) -> str:
    """Return redacted text/JSON response sample ONLY if the body was already read in memory.

    Never reads or consumes a streaming response, and skips non-text/non-JSON content types.
    """
    if response is None or is_stream_request or max_chars <= 0:
        return ""

    # Never touch unread streams (httpx sets is_stream_consumed=False; requests sets _content_consumed=False).
    if getattr(response, "is_stream_consumed", None) is False:
        return ""
    if getattr(response, "_content_consumed", None) is False:
        return ""

    # Inspect instance __dict__ directly so property getters (.content/.text) are never triggered.
    raw_content = getattr(response, "__dict__", {}).get("_content")
    if not isinstance(raw_content, (bytes, bytearray)):
        return ""
    if not raw_content:
        return ""

    media_type = _extract_content_type(response)
    if not is_text_or_json_content_type(media_type):
        return ""

    bounded = bytes(raw_content[:max_body_bytes])
    decoded = bounded.decode("utf-8", errors="replace")
    if not decoded:
        return ""

    if media_type == "application/json" or media_type.endswith("+json"):
        try:
            parsed_json = json.loads(decoded)
            redacted_json = redact(parsed_json)
            safe_text = json.dumps(
                redacted_json,
                separators=(",", ":"),
                ensure_ascii=False,
            )
            return safe_text[:max_chars]
        except Exception:
            return _redact_unparsed_json_text(decoded[: max_chars * 4])[:max_chars]

    return str(redact(decoded))[:max_chars]
