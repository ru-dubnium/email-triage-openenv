"""
Task definitions and deterministic graders for the Email Triage environment.

Three tasks with increasing difficulty, each with a programmatic grader
that scores agent performance from 0.0 to 1.0.
"""

from typing import Dict, List, Any, Optional
from .models import (
    Email, EmailTriageAction, ActionType,
    EmailCategory, EmailPriority,
)
from .email_data import REQUIRES_REPLY, SHOULD_FORWARD, HAS_DEADLINE


# ── Task Definitions ─────────────────────────────────────────────────

TASKS = {
    "email_categorization": {
        "name": "Email Categorization",
        "difficulty": "easy",
        "description": (
            "Categorize each email in the inbox into the correct category. "
            "For each email, use the 'categorize' action with the appropriate category. "
            "Categories: urgent_business, meeting_request, newsletter, spam, "
            "customer_complaint, internal_update."
        ),
        "num_emails": 5,
        "max_steps": 15,
        "grader_weights": {"category": 1.0},
    },
    "priority_triage": {
        "name": "Priority Triage",
        "difficulty": "medium",
        "description": (
            "Triage the inbox by categorizing each email, assigning the correct "
            "priority level (low/medium/high/urgent), and replying to emails that "
            "require a response. Use 'categorize' with both category and priority, "
            "then 'reply' for emails needing a response."
        ),
        "num_emails": 10,
        "max_steps": 35,
        "grader_weights": {"category": 0.40, "priority": 0.30, "reply": 0.30},
    },
    "full_inbox_management": {
        "name": "Full Inbox Management",
        "difficulty": "hard",
        "description": (
            "Fully manage the inbox: categorize all emails, set priorities, "
            "reply to emails needing responses, forward customer complaints to "
            "support.team@company.com, and flag emails with deadlines. "
            "Archive spam and newsletters after categorizing. "
            "This requires multiple actions per email."
        ),
        "num_emails": 20,
        "max_steps": 80,
        "grader_weights": {
            "category": 0.25,
            "priority": 0.25,
            "reply": 0.20,
            "forward": 0.15,
            "flag": 0.15,
        },
    },
    "strategic_inbox_cleanup": {
        "name": "Strategic Inbox Cleanup",
        "difficulty": "pro",
        "description": (
            "A high-volume, long-running task requiring strategic management of 50 emails. "
            "You must categorize, prioritize, reply, forward, and flag all relevant items. "
            "Archive newsletters and spam. Efficiency and accuracy are critical. "
            "This task tests long-term planning and decision consistency across multiple trajectories."
        ),
        "num_emails": 50,
        "max_steps": 200,
        "grader_weights": {
            "category": 0.20,
            "priority": 0.20,
            "reply": 0.20,
            "forward": 0.20,
            "flag": 0.20,
        },
    },
}


def get_task_list() -> List[Dict[str, Any]]:
    """Return list of tasks with their descriptions and action schema."""
    action_schema = {
        "email_id": {"type": "string", "required": True, "description": "ID of the email to act on"},
        "action_type": {
            "type": "enum",
            "required": True,
            "values": ["categorize", "reply", "forward", "archive", "flag", "skip"],
            "description": "Type of action to take",
        },
        "category": {
            "type": "enum",
            "required": False,
            "values": ["urgent_business", "meeting_request", "newsletter", "spam",
                       "customer_complaint", "internal_update"],
            "description": "Category (required for 'categorize' action)",
        },
        "priority": {
            "type": "enum",
            "required": False,
            "values": ["low", "medium", "high", "urgent"],
            "description": "Priority level",
        },
        "reply_text": {
            "type": "string",
            "required": False,
            "description": "Reply content (required for 'reply' action)",
        },
        "forward_to": {
            "type": "string",
            "required": False,
            "description": "Forward recipient (required for 'forward' action)",
        },
    }

    return [
        {
            "task_id": tid,
            "name": info["name"],
            "difficulty": info["difficulty"],
            "description": info["description"],
            "num_emails": info["num_emails"],
            "max_steps": info["max_steps"],
            "action_schema": action_schema,
        }
        for tid, info in TASKS.items()
    ]


# ── Grader ───────────────────────────────────────────────────────────

class EmailTriageGrader:
    """
    Deterministic grader that scores agent performance on email triage tasks.

    Compares the agent's actions against ground truth labels and produces
    a score between 0.0 and 1.0.
    """

    def __init__(self, task_id: str, emails: List[Email]):
        self.task_id = task_id
        self.task_config = TASKS[task_id]
        self.emails = {e.id: e for e in emails}
        self.actions: List[EmailTriageAction] = []

    def record_action(self, action: EmailTriageAction):
        """Record an action taken by the agent."""
        self.actions.append(action)

    def compute_step_reward(self, action: EmailTriageAction) -> tuple:
        """
        Compute immediate reward for a single action.

        Returns:
            (reward: float, feedback: str)
        """
        email = self.emails.get(action.email_id)
        if email is None:
            return -0.1, f"Unknown email_id: {action.email_id}"

        reward = 0.0
        feedback_parts = []

        gt_category = email._gt_category
        gt_priority = email._gt_priority

        # Categorize action rewards
        if action.action_type == ActionType.CATEGORIZE:
            if action.category is not None:
                if action.category == gt_category:
                    reward += 0.2
                    feedback_parts.append(f"✅ Correct category: {gt_category.value}")
                else:
                    reward -= 0.1
                    feedback_parts.append(
                        f"❌ Wrong category: {action.category.value} "
                        f"(expected {gt_category.value})"
                    )
            else:
                reward -= 0.05
                feedback_parts.append("⚠️ Categorize action without category specified")

            if action.priority is not None:
                if action.priority == gt_priority:
                    reward += 0.15
                    feedback_parts.append(f"✅ Correct priority: {gt_priority.value}")
                elif self._priority_distance(action.priority, gt_priority) == 1:
                    reward += 0.05
                    feedback_parts.append(
                        f"⚡ Close priority: {action.priority.value} "
                        f"(expected {gt_priority.value})"
                    )
                else:
                    reward -= 0.05
                    feedback_parts.append(
                        f"❌ Wrong priority: {action.priority.value} "
                        f"(expected {gt_priority.value})"
                    )

        # Reply action rewards
        elif action.action_type == ActionType.REPLY:
            if email._gt_requires_reply:
                if action.reply_text and len(action.reply_text.strip()) > 10:
                    reward += 0.15
                    feedback_parts.append("✅ Good reply to email that needed response")
                elif action.reply_text:
                    reward += 0.05
                    feedback_parts.append("⚡ Reply is too short, add more substance")
                else:
                    reward -= 0.05
                    feedback_parts.append("⚠️ Reply action with no reply text")
            else:
                reward -= 0.05
                feedback_parts.append("⚠️ Unnecessary reply to email that didn't need one")

        # Forward action rewards
        elif action.action_type == ActionType.FORWARD:
            fwd_to, should_fwd = SHOULD_FORWARD.get(gt_category, (None, False))
            if should_fwd:
                if action.forward_to and fwd_to and action.forward_to.lower() == fwd_to.lower():
                    reward += 0.15
                    feedback_parts.append(f"✅ Correctly forwarded to {fwd_to}")
                elif action.forward_to:
                    reward += 0.05
                    feedback_parts.append(
                        f"⚡ Forwarded but to wrong address: {action.forward_to} "
                        f"(expected {fwd_to})"
                    )
                else:
                    reward -= 0.05
                    feedback_parts.append("⚠️ Forward action without forward_to address")
            else:
                reward -= 0.05
                feedback_parts.append("⚠️ Email doesn't need forwarding")

        # Archive action rewards
        elif action.action_type == ActionType.ARCHIVE:
            if gt_category in (EmailCategory.SPAM, EmailCategory.NEWSLETTER):
                reward += 0.1
                feedback_parts.append(f"✅ Good to archive {gt_category.value}")
            elif gt_category == EmailCategory.URGENT_BUSINESS:
                reward -= 0.2
                feedback_parts.append("❌ Archived an urgent business email!")
            elif gt_category == EmailCategory.CUSTOMER_COMPLAINT:
                reward -= 0.15
                feedback_parts.append("❌ Archived a customer complaint!")
            else:
                reward -= 0.05
                feedback_parts.append("⚠️ Archived email that might need attention")

        # Flag action rewards
        elif action.action_type == ActionType.FLAG:
            if email._gt_has_deadline:
                reward += 0.1
                feedback_parts.append("✅ Correctly flagged email with deadline")
            else:
                reward -= 0.03
                feedback_parts.append("⚠️ Flagged email without deadline")

        # Skip action — small penalty for not processing
        elif action.action_type == ActionType.SKIP:
            if gt_category == EmailCategory.URGENT_BUSINESS:
                reward -= 0.2
                feedback_parts.append("❌ Skipped an urgent business email!")
            elif gt_category == EmailCategory.CUSTOMER_COMPLAINT:
                reward -= 0.15
                feedback_parts.append("❌ Skipped a customer complaint!")
            else:
                reward -= 0.02
                feedback_parts.append("⚠️ Skipped email")

        feedback = " | ".join(feedback_parts) if feedback_parts else "Action recorded."
        return reward, feedback

    def compute_final_score(self) -> dict:
        """
        Compute the final grader score for the episode.

        Returns:
            Dict with 'score' (0.0–1.0), component scores, and details.
        """
        weights = self.task_config["grader_weights"]
        component_scores = {}

        # --- Category scoring ---
        if "category" in weights:
            categorize_actions = [
                a for a in self.actions if a.action_type == ActionType.CATEGORIZE
            ]
            if not categorize_actions:
                component_scores["category"] = 0.0
            else:
                correct = 0
                total = len(self.emails)
                categorized_ids = set()
                for action in categorize_actions:
                    email = self.emails.get(action.email_id)
                    if email and action.email_id not in categorized_ids:
                        categorized_ids.add(action.email_id)
                        if action.category == email._gt_category:
                            correct += 1
                # Penalty for uncategorized emails
                component_scores["category"] = correct / total if total > 0 else 0.0

        # --- Priority scoring ---
        if "priority" in weights:
            actions_with_priority = [
                a for a in self.actions if a.priority is not None
            ]
            if not actions_with_priority:
                component_scores["priority"] = 0.0
            else:
                correct = 0
                partial = 0
                total = len(self.emails)
                scored_ids = set()
                for action in actions_with_priority:
                    email = self.emails.get(action.email_id)
                    if email and action.email_id not in scored_ids:
                        scored_ids.add(action.email_id)
                        if action.priority == email._gt_priority:
                            correct += 1
                        elif self._priority_distance(action.priority, email._gt_priority) == 1:
                            partial += 1
                component_scores["priority"] = (correct + 0.5 * partial) / total if total > 0 else 0.0

        # --- Reply scoring ---
        if "reply" in weights:
            emails_needing_reply = [
                e for e in self.emails.values() if e._gt_requires_reply
            ]
            reply_actions = [
                a for a in self.actions if a.action_type == ActionType.REPLY
            ]
            if not emails_needing_reply:
                component_scores["reply"] = 1.0  # Nothing to reply to = perfect
            else:
                replied_ids = set()
                good_replies = 0
                for action in reply_actions:
                    email = self.emails.get(action.email_id)
                    if email and email._gt_requires_reply and action.email_id not in replied_ids:
                        replied_ids.add(action.email_id)
                        if action.reply_text and len(action.reply_text.strip()) > 10:
                            good_replies += 1
                # Penalty for unnecessary replies
                unnecessary = len([
                    a for a in reply_actions
                    if a.email_id in self.emails and not self.emails[a.email_id]._gt_requires_reply
                ])
                score = good_replies / len(emails_needing_reply)
                score = max(0.0, score - 0.1 * unnecessary)
                component_scores["reply"] = min(1.0, score)

        # --- Forward scoring ---
        if "forward" in weights:
            emails_needing_forward = [
                e for e in self.emails.values() if e._gt_should_forward
            ]
            if not emails_needing_forward:
                component_scores["forward"] = 1.0
            else:
                forward_actions = [
                    a for a in self.actions if a.action_type == ActionType.FORWARD
                ]
                correct_forwards = 0
                for action in forward_actions:
                    email = self.emails.get(action.email_id)
                    if email and email._gt_should_forward:
                        if action.forward_to and email._gt_forward_to:
                            if action.forward_to.lower() == email._gt_forward_to.lower():
                                correct_forwards += 1
                component_scores["forward"] = (
                    correct_forwards / len(emails_needing_forward)
                )

        # --- Flag scoring ---
        if "flag" in weights:
            emails_with_deadlines = [
                e for e in self.emails.values() if e._gt_has_deadline
            ]
            if not emails_with_deadlines:
                component_scores["flag"] = 1.0
            else:
                flag_actions = [
                    a for a in self.actions if a.action_type == ActionType.FLAG
                ]
                correct_flags = 0
                flagged_ids = set()
                for action in flag_actions:
                    email = self.emails.get(action.email_id)
                    if email and email._gt_has_deadline and action.email_id not in flagged_ids:
                        flagged_ids.add(action.email_id)
                        correct_flags += 1
                component_scores["flag"] = (
                    correct_flags / len(emails_with_deadlines)
                )

        # Weighted final score
        final_score = sum(
            weights[component] * component_scores.get(component, 0.0)
            for component in weights
        )
        final_score = max(0.0, min(1.0, final_score))

        return {
            "score": round(final_score, 4),
            "component_scores": {k: round(v, 4) for k, v in component_scores.items()},
            "task_id": self.task_id,
            "difficulty": self.task_config["difficulty"],
            "total_actions": len(self.actions),
            "total_emails": len(self.emails),
            "weights": weights,
        }

    @staticmethod
    def _priority_distance(p1: Optional[EmailPriority], p2: Optional[EmailPriority]) -> int:
        """Compute distance between two priority levels."""
        if p1 is None or p2 is None:
            return 4
        order = [EmailPriority.LOW, EmailPriority.MEDIUM, EmailPriority.HIGH, EmailPriority.URGENT]
        return abs(order.index(p1) - order.index(p2))
