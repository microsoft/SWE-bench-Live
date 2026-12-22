"""Expose the installed Change2Task verification commands to SWE-bench-Live."""

from change2task.cli.replay_cmd import replay, verify

__all__ = ["replay", "verify"]
