"""
Email Triage & Response OpenEnv Environment.

A real-world environment where AI agents learn to triage corporate email inboxes:
categorize, prioritize, reply, forward, and flag emails.
"""

from .models import (
    Email,
    EmailTriageAction,
    EmailTriageObservation,
    EmailTriageState,
)

__all__ = [
    "Email",
    "EmailTriageAction",
    "EmailTriageObservation",
    "EmailTriageState",
]
