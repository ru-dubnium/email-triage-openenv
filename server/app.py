"""
FastAPI application for the Email Triage OpenEnv Environment.

Exposes all OpenEnv-required endpoints plus additional competition endpoints.

Usage:
    uvicorn server.app:app --host 0.0.0.0 --port 8000
"""

import os
import sys
import subprocess
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Add parent of the package to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from email_triage_env.models import EmailTriageAction, EmailTriageState, EmailCategory
from email_triage_env.tasks import get_task_list
from server.email_triage_environment import EmailTriageEnvironment


# ── App Setup ────────────────────────────────────────────────────────

app = FastAPI(
    title="Email Triage OpenEnv Environment",
    description=(
        "A real-world OpenEnv environment where AI agents learn to triage "
        "corporate email inboxes: categorize, prioritize, reply, forward, and flag."
    ),
    version="1.0.0",
)

# Single environment instance (one episode at a time)
env = EmailTriageEnvironment()


# ── Request Models ───────────────────────────────────────────────────

class ResetRequest(BaseModel):
    task_id: str = "email_categorization"
    seed: int = 42
    episode_id: Optional[str] = None


# ── Core OpenEnv Endpoints ───────────────────────────────────────────

@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy", "environment": "email_triage_env"}


@app.post("/reset")
async def reset(request: ResetRequest):
    """
    Reset the environment for a new episode.

    Accepts task_id ('email_categorization', 'priority_triage', 'full_inbox_management')
    and a seed for deterministic email generation.
    """
    try:
        observation = env.reset(
            task_id=request.task_id,
            seed=request.seed,
            episode_id=request.episode_id,
        )
        return {
            "observation": observation.model_dump(),
            "reward": 0.0,
            "done": False,
            "info": {
                "task_id": request.task_id,
                "seed": request.seed,
                "episode_id": env.state.episode_id,
            },
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/step")
async def step(action: EmailTriageAction):
    """
    Execute one triage action in the environment.

    The action specifies which email to act on and what action to take.
    """
    try:
        observation = env.step(action)
        return {
            "observation": observation.model_dump(),
            "reward": observation.reward,
            "done": observation.done,
            "info": {
                "step": env.state.step_count,
                "cumulative_reward": observation.cumulative_reward,
                "feedback": observation.feedback,
            },
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/state")
async def state():
    """Get current environment state (episode metadata)."""
    return env.state.model_dump()


# ── Additional Competition Endpoints ─────────────────────────────────

@app.get("/tasks")
async def tasks():
    """
    List all available tasks with action schema.

    Returns task definitions including difficulty, description, and
    the complete action schema showing required fields.
    """
    return {"tasks": get_task_list()}


@app.post("/grader")
async def grader():
    """
    Get grader score for the completed episode.

    Returns the final score (0.0–1.0) with component breakdowns.
    Must be called after an episode is done.
    """
    result = env.get_grader_result()
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return result


@app.post("/baseline")
async def baseline():
    """
    Trigger baseline inference and return scores for all 3 tasks.

    This runs a simple rule-based baseline (no LLM required) that
    demonstrates the environment works correctly.
    """
    from email_triage_env.email_data import generate_inbox
    from email_triage_env.tasks import TASKS, EmailTriageGrader
    from email_triage_env.models import (
        EmailTriageAction, ActionType, EmailCategory, EmailPriority,
    )
    from email_triage_env.email_data import (
        CATEGORY_PRIORITY_MAP, REQUIRES_REPLY, SHOULD_FORWARD, HAS_DEADLINE,
    )

    results = {}

    for task_id in TASKS:
        seed = 42
        emails = generate_inbox(task_id, seed)
        grader = EmailTriageGrader(task_id, emails)

        for email in emails:
            # Rule-based baseline: use keyword heuristics
            guessed_category = _guess_category(email.subject, email.body)
            guessed_priority = CATEGORY_PRIORITY_MAP.get(
                guessed_category, EmailPriority.MEDIUM
            )

            # Categorize action
            cat_action = EmailTriageAction(
                email_id=email.id,
                action_type=ActionType.CATEGORIZE,
                category=guessed_category,
                priority=guessed_priority,
            )
            grader.record_action(cat_action)
            grader.compute_step_reward(cat_action)

            # Reply if needed
            if REQUIRES_REPLY.get(guessed_category, False):
                reply_action = EmailTriageAction(
                    email_id=email.id,
                    action_type=ActionType.REPLY,
                    reply_text=(
                        f"Thank you for your email regarding '{email.subject}'. "
                        "I've received your message and will review it promptly. "
                        "I'll get back to you with a detailed response shortly."
                    ),
                )
                grader.record_action(reply_action)
                grader.compute_step_reward(reply_action)

            # Forward customer complaints
            fwd_to, should_fwd = SHOULD_FORWARD.get(guessed_category, (None, False))
            if should_fwd and fwd_to:
                fwd_action = EmailTriageAction(
                    email_id=email.id,
                    action_type=ActionType.FORWARD,
                    forward_to=fwd_to,
                )
                grader.record_action(fwd_action)
                grader.compute_step_reward(fwd_action)

            # Flag emails with deadlines
            if HAS_DEADLINE.get(guessed_category, False):
                flag_action = EmailTriageAction(
                    email_id=email.id,
                    action_type=ActionType.FLAG,
                )
                grader.record_action(flag_action)
                grader.compute_step_reward(flag_action)

            # Archive spam/newsletters
            if guessed_category in (EmailCategory.SPAM, EmailCategory.NEWSLETTER):
                archive_action = EmailTriageAction(
                    email_id=email.id,
                    action_type=ActionType.ARCHIVE,
                )
                grader.record_action(archive_action)
                grader.compute_step_reward(archive_action)

        results[task_id] = grader.compute_final_score()

    return {"baseline_scores": results}


def _guess_category(subject: str, body: str) -> EmailCategory:
    """Simple keyword-based category guesser for baseline."""
    text = (subject + " " + body).lower()

    # Spam signals
    spam_keywords = ["won", "congratulations", "free", "guarantee", "click here",
                     "claim", "lottery", "prince", "transfer", "pre-approved"]
    if sum(1 for kw in spam_keywords if kw in text) >= 2:
        return EmailCategory.SPAM

    # Urgent business signals
    urgent_keywords = ["urgent", "critical", "immediate", "p0", "action required",
                       "asap", "eod", "board", "revenue shortfall", "production down"]
    if sum(1 for kw in urgent_keywords if kw in text) >= 2:
        return EmailCategory.URGENT_BUSINESS

    # Customer complaint signals
    complaint_keywords = ["complaint", "unhappy", "unresolved", "escalation",
                          "refund", "frustration", "not working", "downtime"]
    if sum(1 for kw in complaint_keywords if kw in text) >= 2:
        return EmailCategory.CUSTOMER_COMPLAINT

    # Meeting request signals
    meeting_keywords = ["meeting", "sync", "calendar", "1:1", "standup",
                        "available", "schedule", "rescheduled"]
    if sum(1 for kw in meeting_keywords if kw in text) >= 2:
        return EmailCategory.MEETING_REQUEST

    # Newsletter signals
    newsletter_keywords = ["newsletter", "digest", "weekly", "unsubscribe",
                           "top stories", "roundup", "subscribe"]
    if sum(1 for kw in newsletter_keywords if kw in text) >= 2:
        return EmailCategory.NEWSLETTER

    # Internal update signals
    internal_keywords = ["fyi", "deployment", "sprint", "team update",
                         "announcement", "milestone", "internal"]
    if sum(1 for kw in internal_keywords if kw in text) >= 1:
        return EmailCategory.INTERNAL_UPDATE

    return EmailCategory.INTERNAL_UPDATE  # default fallback


# ── Entry point ──────────────────────────────────────────────────────

def main():
    """Run the server directly."""
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
