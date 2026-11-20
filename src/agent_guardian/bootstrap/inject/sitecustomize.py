"""Agent Guardian injection-site placeholder.

This file is package data, deliberately outside a Python package, so it is
available after both editable and non-editable installs. A future Worker hook
implementation may place this directory on the supervised process's import path.

It intentionally has no import-time side effects until that hook implementation
exists: merely installing the SDK must never change an unrelated Python process.
"""
