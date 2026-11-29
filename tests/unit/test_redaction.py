from __future__ import annotations

import copy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pytest

from agent_guardian.supervisor.normaliser.redaction import (
    SAFE_TOKEN_METRIC_KEYS,
    SUBSTRING_SECRET_TOKENS,
    _is_sensitive_key,
    redact,
)


def test_sensitive_key_classification():
    sensitive_keys = [
        "Authorization",
        "authorization",
        "API_KEY",
        "api_key",
        "apikey",
        "openai_api_key",
        "x-api-key",
        "access_token",
        "X-Auth-Token",
        "password",
        "passwd",
        "client_secret",
        "token",
        "token_type",
        "csrf_token",
    ]
    for key in sensitive_keys:
        assert _is_sensitive_key(key), f"Expected '{key}' to be classified as sensitive"


def test_safe_token_metrics_not_classified_as_sensitive():
    safe_keys = [
        "max_tokens",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "token_count",
        "input_tokens",
        "output_tokens",
        "custom_tokens",
        "cached_tokens",
    ]
    for key in safe_keys:
        assert not _is_sensitive_key(key), f"Expected '{key}' to be classified as safe"


def test_redact_nested_dict_and_preserves_safe_keys():
    data = {
        "Authorization": "Bearer my-secret-token",
        "API_KEY": "sk-secret12345678901234567890",
        "openai_api_key": "sk-another12345678901234567890",
        "x-api-key": "secret-x",
        "access_token": "token-xyz",
        "X-Auth-Token": "auth-xyz",
        "password": "mypassword123",
        "safe_section": {
            "max_tokens": 4096,
            "prompt_tokens": 150,
            "token_count": 200,
            "completion_tokens": 50,
            "total_tokens": 200,
            "input_tokens": 150,
            "output_tokens": 50,
            "extra_config": {
                "secret": "top_secret_val",
            },
        },
    }
    redacted = redact(data)

    assert redacted["Authorization"] == "[REDACTED]"
    assert redacted["API_KEY"] == "[REDACTED]"
    assert redacted["openai_api_key"] == "[REDACTED]"
    assert redacted["x-api-key"] == "[REDACTED]"
    assert redacted["access_token"] == "[REDACTED]"
    assert redacted["X-Auth-Token"] == "[REDACTED]"
    assert redacted["password"] == "[REDACTED]"

    safe = redacted["safe_section"]
    assert safe["max_tokens"] == 4096
    assert safe["prompt_tokens"] == 150
    assert safe["token_count"] == 200
    assert safe["completion_tokens"] == 50
    assert safe["total_tokens"] == 200
    assert safe["input_tokens"] == 150
    assert safe["output_tokens"] == 50
    assert safe["extra_config"]["secret"] == "[REDACTED]"


def test_redact_strings_and_patterns():
    # sk- pattern
    s1 = "Key is sk-1234567890abcdefghij in prompt"
    assert redact(s1) == "Key is [REDACTED] in prompt"

    # Bearer with sk-
    s2 = "Header: Bearer sk-1234567890abcdefghij"
    assert redact(s2) == "Header: Bearer [REDACTED]"

    # Bearer with dotted/hyphenated JWT
    s3 = "Header: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.xyz_123-abc"
    assert redact(s3) == "Header: Bearer [REDACTED]"

    # Bearer with base64 '=' padding
    s4 = "Header: Bearer dG9rZW4tcGFkZGVk=="
    assert redact(s4) == "Header: Bearer [REDACTED]"


def test_redact_lists_and_tuples():
    items = (
        "Bearer abc.def-123",
        "sk-abcdefghijklmnopqrstuvwxyz",
        {"password": "secret", "count": 10},
        123,
        True,
        None,
    )
    redacted = redact(items)
    assert isinstance(redacted, list)
    assert redacted[0] == "Bearer [REDACTED]"
    assert redacted[1] == "[REDACTED]"
    assert redacted[2] == {"password": "[REDACTED]", "count": 10}
    assert redacted[3] == 123
    assert redacted[4] is True
    assert redacted[5] is None


def test_redact_never_mutates_caller_input():
    original = {
        "headers": {"Authorization": "Bearer secret123", "User-Agent": "agent"},
        "list": [{"api_key": "secret456"}, 100],
    }
    snapshot = copy.deepcopy(original)
    _ = redact(original)
    assert original == snapshot
