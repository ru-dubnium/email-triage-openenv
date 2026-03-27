"""
Core Email Triage Environment implementation.

Implements the OpenEnv Environment interface with step(), reset(), and state().
"""

from typing import Any, Optional
from uuid import uuid4

from email_triage_env.models import (
    Email, EmailVisible, EmailTriageAction, EmailTriageObservation,
    EmailTriageState, ActionType,
)
from email_triage_env.email_data import generate_inbox
from email_triage_env.tasks import TASKS, EmailTriageGrader


class EmailTriageEnvironment:
    """
    Email Triage & Response environment.

    Simulates a corporate email inbox where the agent must triage emails
    by categorizing, prioritizing, replying, forwarding, and flagging.
    """

    def __init__(self):
        self._state = EmailTriageState(episode_id=str(uuid4()))
        self._emails: dict[str, Email] = {}
        self._unprocessed_ids: list[str] = []
        self._processed_ids: set[str] = set()
        self._grader: Optional[EmailTriageGrader] = None
        self._cumulative_reward: float = 0.0
        self._max_steps: int = 50
        self._task_description: str = ""
        self._last_feedback: str = ""

    def reset(
        self,
        task_id: str = "email_categorization",
        seed: int = 42,
        episode_id: Optional[str] = None,
        **kwargs: Any,
    ) -> EmailTriageObservation:
        """
        Reset the environment for a new episode.

        Args:
            task_id: One of 'email_categorization', 'priority_triage', 'full_inbox_management'
            seed: Random seed for deterministic email generation
            episode_id: Optional custom episode ID

        Returns:
            Initial observation with all emails in the inbox
        """
        if task_id not in TASKS:
            raise ValueError(
                f"Unknown task_id: {task_id}. "
                f"Valid tasks: {list(TASKS.keys())}"
            )

        task_config = TASKS[task_id]
        self._max_steps = task_config["max_steps"]
        self._task_description = task_config["description"]

        # Generate deterministic inbox
        emails = generate_inbox(task_id, seed)
        self._emails = {e.id: e for e in emails}
        self._unprocessed_ids = [e.id for e in emails]
        self._processed_ids = set()
        self._cumulative_reward = 0.0
        self._last_feedback = "Inbox loaded. Begin triaging your emails."

        # Initialize grader
        self._grader = EmailTriageGrader(task_id, emails)

        # Initialize state
        self._state = EmailTriageState(
            episode_id=episode_id or str(uuid4()),
            step_count=0,
            task_id=task_id,
            seed=seed,
            total_emails=len(emails),
            correctly_processed=0,
            score=0.0,
            done=False,
        )

        return self._build_observation()

    def step(
        self,
        action: EmailTriageAction,
        **kwargs: Any,
    ) -> EmailTriageObservation:
        """
        Execute one triage action.

        Args:
            action: The triage action to perform

        Returns:
            Updated observation with reward and feedback
        """
        if self._state.done:
            return self._build_observation(
                reward=0.0,
                feedback="Episode already finished. Call reset() to start a new one.",
            )

        # Increment step count
        self._state.step_count += 1

        # Validate email_id exists
        if action.email_id not in self._emails:
            reward = -0.1
            feedback = f"Invalid email_id: {action.email_id}. Available: {list(self._emails.keys())}"
            self._cumulative_reward += reward
            return self._build_observation(reward=reward, feedback=feedback)

        # Record action in grader
        self._grader.record_action(action)

        # Compute step reward
        reward, feedback = self._grader.compute_step_reward(action)
        self._cumulative_reward += reward

        # Track processed emails for categorize/archive actions
        if action.action_type in (ActionType.CATEGORIZE, ActionType.ARCHIVE, ActionType.SKIP):
            if action.email_id in self._unprocessed_ids:
                self._unprocessed_ids.remove(action.email_id)
                self._processed_ids.add(action.email_id)

        self._last_feedback = feedback

        # Check if episode is done
        all_processed = len(self._unprocessed_ids) == 0
        max_steps_reached = self._state.step_count >= self._max_steps

        if all_processed or max_steps_reached:
            self._state.done = True
            # Compute final grader score
            grader_result = self._grader.compute_final_score()
            self._state.score = grader_result["score"]
            self._state.correctly_processed = sum(
                1 for v in grader_result["component_scores"].values() if v > 0.5
            )

            if max_steps_reached and not all_processed:
                feedback += " | ⏰ Max steps reached. Episode ended."
            else:
                feedback += f" | 🏁 Episode complete! Final score: {grader_result['score']}"

        return self._build_observation(reward=reward, feedback=feedback)

    @property
    def state(self) -> EmailTriageState:
        """Get current environment state."""
        return self._state

    def get_grader_result(self) -> dict:
        """Get the final grader result for a completed episode."""
        if self._grader is None:
            return {"error": "No episode started. Call reset() first."}
        return self._grader.compute_final_score()

    def _build_observation(
        self,
        reward: float = 0.0,
        feedback: str = "",
    ) -> EmailTriageObservation:
        """Build an observation from current state."""
        visible_emails = [
            EmailVisible(
                id=self._emails[eid].id,
                from_addr=self._emails[eid].from_addr,
                to_addr=self._emails[eid].to_addr,
                subject=self._emails[eid].subject,
                body=self._emails[eid].body,
                timestamp=self._emails[eid].timestamp,
            )
            for eid in self._unprocessed_ids
            if eid in self._emails
        ]

        return EmailTriageObservation(
            emails=visible_emails,
            inbox_size=len(self._unprocessed_ids),
            processed_count=len(self._processed_ids),
            current_step=self._state.step_count,
            max_steps=self._max_steps,
            done=self._state.done,
            reward=reward,
            cumulative_reward=self._cumulative_reward,
            feedback=feedback or self._last_feedback,
            task_id=self._state.task_id,
            task_description=self._task_description,
        )
