"""Supervisor SQLite API; kept as the stable import surface for integrations."""

from agent_guardian.supervisor.stubs import init_db, insert_event, update_run

__all__ = ["init_db", "insert_event", "update_run"]
