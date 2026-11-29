from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pytest

from agent_guardian.supervisor.normaliser.hashing import (
    canonical_hash,
    make_arguments_preview,
)


def test_canonical_hash_none():
    assert canonical_hash(None) is None


def test_canonical_hash_key_order_invariance():
    flat_a = {"b": 2, "a": 1, "c": 3}
    flat_b = {"a": 1, "c": 3, "b": 2}
    assert canonical_hash(flat_a) == canonical_hash(flat_b)

    nested_a = {"outer": {"z": 10, "y": 20}, "list": [1, 2]}
    nested_b = {"list": [1, 2], "outer": {"y": 20, "z": 10}}
    assert canonical_hash(nested_a) == canonical_hash(nested_b)


def test_canonical_hash_empty_dict_and_string():
    h_dict = canonical_hash({})
    assert h_dict is not None
    assert len(h_dict) == 64
    assert h_dict == h_dict.lower()

    h_str = canonical_hash("")
    assert h_str is not None
    assert len(h_str) == 64
    assert h_str == h_str.lower()
    assert h_dict != h_str


def test_make_arguments_preview_llm_call():
    args = {
        "method": "POST",
        "host": "api.openai.com",
        "path": "/v1/chat/completions",
    }
    preview = make_arguments_preview(args, "LLM_CALL")
    assert preview == "POST api.openai.com /v1/chat/completions"

    local_args = {
        "method": "POST",
        "host": "127.0.0.1:9100",
        "path": "/v1/chat/completions",
    }
    assert make_arguments_preview(local_args, "LLM_CALL") == "POST 127.0.0.1:9100 /v1/chat/completions"


def test_make_arguments_preview_llm_call_fallback_if_not_standard():
    args = {"other": "value"}
    preview = make_arguments_preview(args, "LLM_CALL")
    assert preview == '{"other":"value"}'


def test_make_arguments_preview_tool_execution_compact_sorted():
    args = {"z": 1, "a": 2, "m": {"b": 1, "a": 2}}
    preview = make_arguments_preview(args, "TOOL_EXECUTION")
    assert preview == '{"a":2,"m":{"a":2,"b":1},"z":1}'


def test_make_arguments_preview_truncation():
    long_args = {"data": "x" * 300}
    preview = make_arguments_preview(long_args, "TOOL_EXECUTION", max_len=200)
    assert len(preview) == 200
    assert preview.endswith("...")

    custom_preview = make_arguments_preview(
        {"msg": "12345678901234567890"}, "TOOL_EXECUTION", max_len=15
    )
    assert len(custom_preview) == 15
    assert custom_preview.endswith("...")

