from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_hash(obj: Any) -> str | None:
    if obj is None:
        return None
    serialized = json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest().lower()


def make_arguments_preview(args: Any, event_type: str, max_len: int = 200) -> str:
    if (
        event_type == "LLM_CALL"
        and isinstance(args, dict)
        and {"method", "host", "path"}.issubset(args.keys())
    ):
        preview = f"{args['method']} {args['host']} {args['path']}"
    else:
        preview = json.dumps(
            args,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )

    if len(preview) > max_len:
        preview = preview[: max_len - 3] + "..."
    return preview

