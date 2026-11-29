from __future__ import annotations

import re
from typing import Any

SUBSTRING_SECRET_TOKENS = (
    "authorization",
    "api_key",
    "apikey",
    "password",
    "passwd",
    "secret",
)

SAFE_TOKEN_METRIC_KEYS = (
    "max_tokens",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "token_count",
    "input_tokens",
    "output_tokens",
)

SK_PATTERN = re.compile(r"sk-[a-zA-Z0-9_-]{20,}")
BEARER_PATTERN = re.compile(r"Bearer\s+[a-zA-Z0-9._+/=-]+", re.IGNORECASE)


def _is_sensitive_key(key: Any) -> bool:
    norm = str(key).lower().replace("-", "_")
    if norm in SAFE_TOKEN_METRIC_KEYS or norm.endswith("_tokens") or norm == "token_count":
        return False
    if any(token in norm for token in SUBSTRING_SECRET_TOKENS):
        return True
    if norm == "token" or norm.endswith("_token") or norm.startswith("token_"):
        return True
    return False


def _redact_string(s: str) -> str:
    s = BEARER_PATTERN.sub("Bearer [REDACTED]", s)
    s = SK_PATTERN.sub("[REDACTED]", s)
    return s


def redact(val: Any) -> Any:
    if isinstance(val, dict):
        new_dict: dict[Any, Any] = {}
        for k, v in val.items():
            if _is_sensitive_key(k):
                new_dict[k] = "[REDACTED]"
            else:
                new_dict[k] = redact(v)
        return new_dict
    if isinstance(val, (list, tuple)):
        return [redact(item) for item in val]
    if isinstance(val, str):
        return _redact_string(val)
    return val

