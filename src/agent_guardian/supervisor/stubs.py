"""Backward-compatible import aliases for early project exercises.

New code imports the concrete db, normaliser, and detection modules directly.
"""

from agent_guardian.supervisor.db.database import init_db, insert_event, update_run
from agent_guardian.supervisor.detection.exact_loop import detect
from agent_guardian.supervisor.normaliser.normalise import normalize

__all__ = ["init_db", "normalize", "detect", "insert_event", "update_run"]
