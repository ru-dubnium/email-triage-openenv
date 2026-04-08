"""
Inference script for the Email Triage OpenEnv Environment.

Following strictly the required structure for environment variables, 
OpenAI client configuration, and logging format.
"""

import os
import sys
import json
import requests
from typing import Optional
from openai import OpenAI

# ── Environment Variables ─────────────────────────────────────────────

# Defaults are set only for API_BASE_URL and MODEL_NAME
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")

# HF_TOKEN has no default
HF_TOKEN = os.getenv("HF_TOKEN")

# Optional if using from_docker_image()
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")

# For OpenAI client configuration (OpenAI API Key is still needed if not using a custom base)
# We use MODEL_NAME for the LLM call.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# ── Configuration ─────────────────────────────────────────────────────

TASKS = [
    "email_categorization",
    "priority_triage",
    "full_inbox_management",
    "strategic_inbox_cleanup"
]
SEED = 42

# ── OpenAI Client Setup ──────────────────────────────────────────────

# Initializing the client as requested
client = OpenAI(api_key=OPENAI_API_KEY)

def call_llm(system_prompt: str, user_prompt: str) -> str:
    """Call the LLM using the OpenAI client and configured MODEL_NAME."""
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=1000,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"ERROR: LLM call failed: {e}")
        return ""

# ── Prompts ───────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an email triage AI assistant. You must analyze emails and decide actions.

For each email, output a JSON array of actions. Each action is an object with:
- "email_id": the email ID
- "action_type": one of "categorize", "reply", "forward", "archive", "flag", "skip"
- "category": (required for categorize) one of "urgent_business", "meeting_request", "newsletter", "spam", "customer_complaint", "internal_update"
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

def format_emails(emails: list) -> str:
    """Format emails for LLM prompt."""
    return "\n".join([
        f"--- Email ID: {e['id']} ---\nFrom: {e['from_addr']}\nSubject: {e['subject']}\nBody: {e['body']}"
        for e in emails
    ])

# ── Inference Logic ───────────────────────────────────────────────────

def run_inference(task_id: str):
    """Run agent on a single task with structured logging."""
    
    # [START] log
    print(f"START: {task_id}")

    # Reset environment
    try:
        resp = requests.post(
            f"{API_BASE_URL}/reset",
            json={"task_id": task_id, "seed": SEED}
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print(f"ERROR: Failed to reset environment: {e}")
        print(f"END: {task_id} | 0.0")
        return

    observation = data["observation"]
    emails = observation["emails"]
    
    # Get actions from LLM
    user_prompt = f"Inbox:\n{format_emails(emails)}\n\nDecide actions for all emails."
    llm_output = call_llm(SYSTEM_PROMPT, user_prompt)
    
    if not llm_output:
        print(f"END: {task_id} | 0.0")
        return

    # Parse actions
    try:
        if llm_output.startswith("```"):
            llm_output = llm_output.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        actions = json.loads(llm_output)
    except Exception as e:
        print(f"ERROR: Failed to parse LLM output: {e}")
        print(f"END: {task_id} | 0.0")
        return

    # Execute actions with [STEP] log
    for action in actions:
        try:
            step_resp = requests.post(f"{API_BASE_URL}/step", json=action)
            if step_resp.status_code == 200:
                step_data = step_resp.json()
                step_num = step_data["info"]["step"]
                reward = step_data["reward"]
                # [STEP] log
                print(f"STEP: {step_num} | {action.get('action_type')} | {action.get('email_id')} | {reward:.3f}")
            else:
                print(f"ERROR: Step failed for {action.get('email_id')}: {step_resp.text}")
        except Exception as e:
            print(f"ERROR: Step execution error: {e}")

    # Get final grader score
    try:
        grader_resp = requests.post(f"{API_BASE_URL}/grader")
        grader_data = grader_resp.json()
        score = grader_data.get("score", 0.0)
    except Exception:
        score = 0.0
    
    # [END] log
    print(f"END: {task_id} | {score}")

# ── Main ─────────────────────────────────────────────────────────────

def main():
    if not HF_TOKEN:
        print("WARNING: HF_TOKEN environment variable is not set.")
        
    for task_id in TASKS:
        run_inference(task_id)

if __name__ == "__main__":
    main()
