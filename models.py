"""
Pydantic models for the Email Triage OpenEnv environment.

Defines typed Action, Observation, and State contracts.
"""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


# ── Enums ──────────────────────────────────────────────────────────────

class EmailCategory(str, Enum):
    URGENT_BUSINESS = "urgent_business"
    MEETING_REQUEST = "meeting_request"
    NEWSLETTER = "newsletter"
    SPAM = "spam"
    CUSTOMER_COMPLAINT = "customer_complaint"
    INTERNAL_UPDATE = "internal_update"


class EmailPriority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class ActionType(str, Enum):
    CATEGORIZE = "categorize"
    REPLY = "reply"
    FORWARD = "forward"
    ARCHIVE = "archive"
    FLAG = "flag"
    SKIP = "skip"


# ── Data Models ───────────────────────────────────────────────────────

class Email(BaseModel):
    """An email message in the inbox."""
    id: str = Field(description="Unique email identifier")
    from_addr: str = Field(description="Sender email address")
    to_addr: str = Field(default="agent@company.com", description="Recipient email")
    subject: str = Field(description="Email subject line")
    body: str = Field(description="Email body text")
    timestamp: str = Field(description="ISO-format timestamp")
    # Ground truth labels (hidden from agent in observation, used by grader)
    _gt_category: Optional[EmailCategory] = None
    _gt_priority: Optional[EmailPriority] = None
    _gt_requires_reply: bool = False
    _gt_should_forward: bool = False
    _gt_forward_to: Optional[str] = None
    _gt_has_deadline: bool = False


class EmailVisible(BaseModel):
    """Email as seen by the agent (no ground truth labels)."""
    id: str
    from_addr: str
    to_addr: str
    subject: str
    body: str
    timestamp: str


# ── Action Model ──────────────────────────────────────────────────────

class EmailTriageAction(BaseModel):
    """An action the agent takes on a single email."""
    email_id: str = Field(description="ID of the email to act on")
    action_type: ActionType = Field(description="Type of action to take")
    category: Optional[EmailCategory] = Field(
        default=None,
        description="Category assignment (required for 'categorize' action)"
    )
    priority: Optional[EmailPriority] = Field(
        default=None,
        description="Priority level (optional, recommended for all actions)"
    )
    reply_text: Optional[str] = Field(
        default=None,
        description="Reply content (required for 'reply' action)"
    )
    forward_to: Optional[str] = Field(
        default=None,
        description="Forward recipient (required for 'forward' action)"
    )


# ── Observation Model ────────────────────────────────────────────────

class EmailTriageObservation(BaseModel):
    """What the agent sees after each action."""
    emails: List[EmailVisible] = Field(
        default_factory=list,
        description="Emails currently in the inbox (unprocessed)"
    )
    inbox_size: int = Field(default=0, description="Total emails remaining")
    processed_count: int = Field(default=0, description="Emails processed so far")
    current_step: int = Field(default=0, description="Current step number")
    max_steps: int = Field(default=50, description="Maximum allowed steps")
    done: bool = Field(default=False, description="Whether the episode is finished")
    reward: float = Field(default=0.0, description="Reward for the last action")
    cumulative_reward: float = Field(default=0.0, description="Total reward so far")
    feedback: str = Field(
        default="",
        description="Human-readable feedback about the last action"
    )
    task_id: str = Field(default="", description="Current task identifier")
    task_description: str = Field(default="", description="What the agent should do")


# ── State Model ──────────────────────────────────────────────────────

class EmailTriageState(BaseModel):
    """Internal state of the environment (episode metadata)."""
    episode_id: str = Field(default="", description="Unique episode identifier")
    step_count: int = Field(default=0, description="Steps taken this episode")
    task_id: str = Field(default="", description="Active task identifier")
    seed: int = Field(default=42, description="Random seed for this episode")
    total_emails: int = Field(default=0, description="Total emails in inbox")
    correctly_processed: int = Field(default=0, description="Correctly processed count")
    score: float = Field(default=0.0, description="Current grader score (0.0–1.0)")
    done: bool = Field(default=False, description="Whether episode has ended")


# ── Step Result ──────────────────────────────────────────────────────

class StepResult(BaseModel):
    """Result returned from a step() call."""
    observation: EmailTriageObservation
    reward: float
    done: bool
    info: dict = Field(default_factory=dict)
