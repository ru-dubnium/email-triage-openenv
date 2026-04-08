"""
Baseline inference script for the Email Triage OpenEnv Environment.

Runs an LLM agent (via OpenAI API) against all 4 tasks and reports scores.
Falls back to a rule-based agent if no API key is available.

The environment supports multiple trajectories (long sequences of actions) and
multiple routes (different strategies like priority-first vs linear processing).

Usage:
    # With OpenAI API:
    OPENAI_API_KEY=sk-... python baseline.py

    # Without API key (rule-based fallback):
    python baseline.py
"""

import os
import sys
import json
import requests
from typing import Optional

# Configuration
BASE_URL = os.getenv("ENV_BASE_URL", "http://localhost:8000")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

TASKS = [
    "email_categorization",
    "priority_triage",
    "full_inbox_management",
    "strategic_inbox_cleanup"
]
SEED = 42


def call_openai(system_prompt: str, user_prompt: str) -> str:
    """Call OpenAI API and return the response text."""
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=1000,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"  OpenAI API error: {e}")
        return ""


def format_emails_for_llm(emails: list) -> str:
    """Format email list into a readable string for the LLM."""
    parts = []
    for email in emails:
        parts.append(
            f"--- Email ID: {email['id']} ---\n"
            f"From: {email['from_addr']}\n"
            f"Subject: {email['subject']}\n"
            f"Body:\n{email['body']}\n"
            f"Timestamp: {email['timestamp']}\n"
        )
    return "\n".join(parts)


SYSTEM_PROMPT = """You are an email triage AI assistant. You must analyze emails and decide actions.

For each email, output a JSON array of actions. Each action is an object with:
- "email_id": the email ID
- "action_type": one of "categorize", "reply", "forward", "archive", "flag", "skip"
- "category": (for categorize) one of "urgent_business", "meeting_request", "newsletter", "spam", "customer_complaint", "internal_update"
- "priority": (optional) one of "low", "medium", "high", "urgent"
- "reply_text": (for reply) the reply text (at least 20 characters)
- "forward_to": (for forward) email address to forward to

Rules:
- Always categorize every email first
- Set priority based on urgency
- Reply to emails that need a response (urgent business, customer complaints, meeting requests)
- Forward customer complaints to support.team@company.com
- Flag emails with deadlines
- Archive spam and newsletters after categorizing

Output ONLY the JSON array, no explanation."""


def run_llm_agent(task_id: str) -> dict:
    """Run the LLM-based agent for a task."""
    print(f"\n  Running LLM agent on task: {task_id}")

    # Reset environment
    reset_resp = requests.post(
        f"{BASE_URL}/reset",
        json={"task_id": task_id, "seed": SEED}
    )
    reset_data = reset_resp.json()
    observation = reset_data["observation"]

    emails = observation["emails"]
    print(f"  Inbox: {len(emails)} emails")

    # Ask LLM to decide actions
    email_text = format_emails_for_llm(emails)
    user_prompt = (
        f"Task: {observation['task_description']}\n\n"
        f"Emails in inbox:\n{email_text}\n\n"
        f"Decide the actions to take for ALL emails. "
        f"Output a JSON array of action objects."
    )

    llm_response = call_openai(SYSTEM_PROMPT, user_prompt)
    if not llm_response:
        print("  LLM returned empty response, falling back to rule-based")
        return run_rule_based_agent(task_id)

    # Parse actions from LLM response
    try:
        # Strip markdown code fences if present
        response_text = llm_response
        if response_text.startswith("```"):
            response_text = response_text.split("\n", 1)[1]
            if response_text.endswith("```"):
                response_text = response_text[:-3]
        actions = json.loads(response_text)
    except json.JSONDecodeError:
        print(f"  Failed to parse LLM response as JSON, falling back to rule-based")
        return run_rule_based_agent(task_id)

    # Execute actions
    last_step_data = None
    for action in actions:
        step_resp = requests.post(f"{BASE_URL}/step", json=action)
        if step_resp.status_code == 200:
            last_step_data = step_resp.json()
            print(f"    Step {last_step_data['info']['step']}: {action.get('action_type', '?')} "
                  f"on {action.get('email_id', '?')} → reward={last_step_data['reward']:.3f}")
        else:
            print(f"    Step error: {step_resp.text}")

    # Get grader score
    grader_resp = requests.post(f"{BASE_URL}/grader")
    return grader_resp.json()


def run_rule_based_agent(task_id: str) -> dict:
    """Run a simple rule-based agent for a task (no LLM needed)."""
    print(f"\n  Running rule-based agent on task: {task_id}")

    # Reset environment
    reset_resp = requests.post(
        f"{BASE_URL}/reset",
        json={"task_id": task_id, "seed": SEED}
    )
    reset_data = reset_resp.json()
    observation = reset_data["observation"]

    emails = observation["emails"]
    print(f"  Inbox: {len(emails)} emails")

    step_count = 0
    for email in emails:
        category = _guess_category(email["subject"], email["body"])
        priority = _category_to_priority(category)

        # Categorize
        action = {
            "email_id": email["id"],
            "action_type": "categorize",
            "category": category,
            "priority": priority,
        }
        step_resp = requests.post(f"{BASE_URL}/step", json=action)
        step_count += 1
        if step_resp.status_code == 200:
            data = step_resp.json()
            print(f"    Step {step_count}: categorize {email['id']} as {category} "
                  f"→ reward={data['reward']:.3f}")

        # Reply if needed
        if category in ("urgent_business", "customer_complaint", "meeting_request"):
            reply_action = {
                "email_id": email["id"],
                "action_type": "reply",
                "reply_text": (
                    f"Thank you for your email regarding '{email['subject']}'. "
                    "I've received your message and will review it promptly. "
                    "I'll get back to you with a detailed response shortly."
                ),
            }
            step_resp = requests.post(f"{BASE_URL}/step", json=reply_action)
            step_count += 1
            if step_resp.status_code == 200:
                data = step_resp.json()
                print(f"    Step {step_count}: reply to {email['id']} "
                      f"→ reward={data['reward']:.3f}")

        # Forward customer complaints
        if category == "customer_complaint":
            fwd_action = {
                "email_id": email["id"],
                "action_type": "forward",
                "forward_to": "support.team@company.com",
            }
            step_resp = requests.post(f"{BASE_URL}/step", json=fwd_action)
            step_count += 1

        # Flag deadlines
        if category in ("urgent_business", "customer_complaint", "meeting_request"):
            flag_action = {
                "email_id": email["id"],
                "action_type": "flag",
            }
            step_resp = requests.post(f"{BASE_URL}/step", json=flag_action)
            step_count += 1

        # Archive spam/newsletters
        if category in ("spam", "newsletter"):
            archive_action = {
                "email_id": email["id"],
                "action_type": "archive",
            }
            step_resp = requests.post(f"{BASE_URL}/step", json=archive_action)
            step_count += 1

    # Get grader score
    grader_resp = requests.post(f"{BASE_URL}/grader")
    return grader_resp.json()


def _guess_category(subject: str, body: str) -> str:
    """Simple keyword-based category guesser."""
    text = (subject + " " + body).lower()

    spam_kw = ["won", "congratulations", "free", "guarantee", "click here",
               "claim", "lottery", "prince", "transfer", "pre-approved"]
    if sum(1 for kw in spam_kw if kw in text) >= 2:
        return "spam"

    urgent_kw = ["urgent", "critical", "immediate", "p0", "action required",
                 "asap", "eod", "board", "revenue shortfall", "production down"]
    if sum(1 for kw in urgent_kw if kw in text) >= 2:
        return "urgent_business"

    complaint_kw = ["complaint", "unhappy", "unresolved", "escalation",
                    "refund", "frustration", "not working", "downtime"]
    if sum(1 for kw in complaint_kw if kw in text) >= 2:
        return "customer_complaint"

    meeting_kw = ["meeting", "sync", "calendar", "1:1", "standup",
                  "available", "schedule", "rescheduled"]
    if sum(1 for kw in meeting_kw if kw in text) >= 2:
        return "meeting_request"

    newsletter_kw = ["newsletter", "digest", "weekly", "unsubscribe",
                     "top stories", "roundup", "subscribe"]
    if sum(1 for kw in newsletter_kw if kw in text) >= 2:
        return "newsletter"

    internal_kw = ["fyi", "deployment", "sprint", "team update",
                   "announcement", "milestone", "internal"]
    if sum(1 for kw in internal_kw if kw in text) >= 1:
        return "internal_update"

    return "internal_update"


def _category_to_priority(category: str) -> str:
    """Map category to expected priority."""
    return {
        "urgent_business": "urgent",
        "customer_complaint": "high",
        "meeting_request": "medium",
        "internal_update": "medium",
        "newsletter": "low",
        "spam": "low",
    }.get(category, "medium")


def main():
    """Run baseline inference on all tasks."""
    print("=" * 60)
    print("Email Triage OpenEnv — Baseline Inference")
    print("=" * 60)

    use_llm = bool(OPENAI_API_KEY)
    if use_llm:
        print(f"Using LLM agent: {OPENAI_MODEL}")
    else:
        print("No OPENAI_API_KEY set — using rule-based baseline")

    print(f"Environment URL: {BASE_URL}")
    print(f"Seed: {SEED}")

    # Check server health
    try:
        health = requests.get(f"{BASE_URL}/health", timeout=5)
        health.raise_for_status()
        print("Server: ✅ healthy")
    except Exception as e:
        print(f"Server: ❌ not reachable ({e})")
        print("Start the server first: uvicorn server.app:app --host 0.0.0.0 --port 8000")
        sys.exit(1)

    all_scores = {}
    for task_id in TASKS:
        print(f"\n{'─' * 50}")
        print(f"Task: {task_id}")
        print(f"{'─' * 50}")

        if use_llm:
            result = run_llm_agent(task_id)
        else:
            result = run_rule_based_agent(task_id)

        all_scores[task_id] = result
        print(f"\n  Final Score: {result.get('score', 'N/A')}")
        if "component_scores" in result:
            for comp, score in result["component_scores"].items():
                print(f"    {comp}: {score:.4f}")

    # Summary
    print(f"\n{'=' * 60}")
    print("BASELINE RESULTS SUMMARY")
    print(f"{'=' * 60}")
    for task_id, result in all_scores.items():
        score = result.get("score", "N/A")
        difficulty = result.get("difficulty", "?")
        print(f"  {task_id} ({difficulty}): {score}")
    print(f"{'=' * 60}")

    return all_scores


if __name__ == "__main__":
    main()
