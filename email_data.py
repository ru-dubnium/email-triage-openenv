"""
Deterministic synthetic email corpus generator.

Generates reproducible inboxes for each task difficulty level using seeded randomness.
"""

import random
from typing import List, Tuple
from .models import Email, EmailCategory, EmailPriority


# ── Email Templates ──────────────────────────────────────────────────

SENDERS = {
    EmailCategory.URGENT_BUSINESS: [
        ("ceo@company.com", "Sarah Chen, CEO"),
        ("vp.sales@company.com", "Marcus Johnson, VP Sales"),
        ("director.ops@company.com", "Priya Patel, Director of Ops"),
    ],
    EmailCategory.MEETING_REQUEST: [
        ("team.lead@company.com", "Alex Rivera"),
        ("project.mgr@company.com", "Dana Kim"),
        ("hr@company.com", "HR Department"),
    ],
    EmailCategory.NEWSLETTER: [
        ("newsletter@techdigest.com", "Tech Digest Weekly"),
        ("updates@industryinsight.io", "Industry Insight"),
        ("digest@hackernews.com", "HN Digest"),
    ],
    EmailCategory.SPAM: [
        ("prince@totallylegit.ng", "Prince Okafor"),
        ("winner@freelottery.com", "Lottery Winner"),
        ("deals@amazingoffers.biz", "Amazing Deals"),
    ],
    EmailCategory.CUSTOMER_COMPLAINT: [
        ("john.davis@bigclient.com", "John Davis, BigClient Inc."),
        ("support.ticket@enterprise.co", "Enterprise Corp Ticket"),
        ("maria.garcia@startup.io", "Maria Garcia, Startup.io"),
    ],
    EmailCategory.INTERNAL_UPDATE: [
        ("engineering@company.com", "Engineering Team"),
        ("finance@company.com", "Finance Department"),
        ("allhands@company.com", "All-Hands Update"),
    ],
}

SUBJECT_TEMPLATES = {
    EmailCategory.URGENT_BUSINESS: [
        "URGENT: Q{q} Revenue Shortfall — Action Required by EOD",
        "Critical: Client {client} threatening to leave — need response NOW",
        "IMMEDIATE: Production system down, revenue impact ${amount}K/hour",
        "P0: Board presentation tomorrow — missing {item} data",
        "URGENT: Regulatory compliance deadline {date} — sign-off needed",
    ],
    EmailCategory.MEETING_REQUEST: [
        "Meeting Request: {topic} Discussion — {day}",
        "Can we sync on {topic}? Proposing {day} at {time}",
        "Calendar invite: Weekly {topic} Standup",
        "1:1 Request: {topic} Review",
        "Team meeting rescheduled to {day} {time}",
    ],
    EmailCategory.NEWSLETTER: [
        "This Week in Tech: {topic} and More",
        "[Newsletter] {n} trends shaping {industry} in 2026",
        "Your weekly digest: Top stories in {industry}",
        "Industry Report: The State of {topic}",
        "Don't miss: {topic} conference keynote highlights",
    ],
    EmailCategory.SPAM: [
        "YOU WON $1,{amount}000!!! Click here to claim",
        "Congratulations! You've been selected for a FREE {item}",
        "Make ${amount}K/month from home — GUARANTEED",
        "LAST CHANCE: {percent}% off everything — expires in {hours} HOURS",
        "Dear friend, I need your help transferring ${amount} million",
    ],
    EmailCategory.CUSTOMER_COMPLAINT: [
        "RE: Ongoing issue with {product} — still unresolved after {days} days",
        "COMPLAINT: {product} not working as advertised",
        "Unhappy with support response RE: {ticket}",
        "Escalation: {product} downtime affecting our business",
        "Request for refund — {product} item #{ticket}",
    ],
    EmailCategory.INTERNAL_UPDATE: [
        "FYI: {topic} deployment completed successfully",
        "Team update: {topic} milestone reached",
        "[Internal] New {policy} policy effective {date}",
        "Weekly engineering update — Sprint {sprint}",
        "Announcement: {topic} team restructuring",
    ],
}

BODY_TEMPLATES = {
    EmailCategory.URGENT_BUSINESS: [
        "Hi,\n\nWe're seeing a significant shortfall in Q{q} revenue projections. Current numbers show we're {percent}% below target.\n\nI need you to:\n1. Pull the latest pipeline report\n2. Identify the top 3 at-risk deals\n3. Prepare a recovery plan\n\nThis needs to be on my desk by end of day. The board is asking questions.\n\nBest,\n{sender}",
        "Team,\n\n{client} just called — they're considering moving to a competitor. Their contract is worth ${amount}K annually.\n\nWe need an immediate response plan:\n- Schedule a call with their VP for tomorrow\n- Prepare a retention offer\n- Document what went wrong\n\nThis is our top priority right now.\n\n{sender}",
        "ALERT: Our production system has been down for {hours} hours. Estimated revenue impact is ${amount}K per hour.\n\nEngineering is working on it but we need all hands on deck. Please:\n1. Notify affected clients\n2. Prepare status update for leadership\n3. Draft customer communication\n\nWill send updates every 30 minutes.\n\n{sender}",
    ],
    EmailCategory.MEETING_REQUEST: [
        "Hi there,\n\nWould you be available for a {duration}-minute meeting on {day} to discuss {topic}?\n\nI've got a few items to cover:\n- Progress update on current sprint\n- Resource allocation for next quarter\n- Any blockers we need to address\n\nLet me know if the time works or suggest an alternative.\n\nThanks,\n{sender}",
        "Hey,\n\nJust wanted to check if we can do a quick sync on {topic}. I'm thinking {day} at {time} would work.\n\nWe should cover:\n- Status update\n- Next steps\n- Action items from last meeting\n\nCheers,\n{sender}",
    ],
    EmailCategory.NEWSLETTER: [
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n{publication}\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\nThis week's top stories:\n\n1. {topic1} is changing the landscape\n2. New developments in {topic2}\n3. Expert analysis: What {topic3} means for you\n\nRead more at our website.\n\nTo unsubscribe, click here.",
        "Hello Reader,\n\nHere's your weekly roundup of {industry} news:\n\n📰 {topic1}\n📰 {topic2}\n📰 {topic3}\n\nStay informed. Stay ahead.\n\n— The {publication} Team\n\nUnsubscribe | Manage preferences",
    ],
    EmailCategory.SPAM: [
        "Dear Lucky Winner,\n\nCongratulations! You have been randomly selected to receive ${amount}000 USD.\n\nTo claim your prize, simply reply with:\n- Your full name\n- Bank account number\n- Social security number\n\nAct now before this offer expires!\n\nSincerely,\nDr. {sender}",
        "ATTENTION!\n\nYou have been pre-approved for a special offer!\n\n💰 Make ${amount}K per month working from home\n💰 No experience required\n💰 100% GUARANTEED results\n\nClick the link below to get started:\nhttp://totally-not-a-scam.example.com\n\nDon't miss out!",
    ],
    EmailCategory.CUSTOMER_COMPLAINT: [
        "To whom it may concern,\n\nI've been trying to get help with {product} for {days} days now and still haven't received a satisfactory resolution.\n\nOriginal ticket: #{ticket}\nIssue: {issue}\n\nThis is affecting our business operations and we need this resolved ASAP. If I don't hear back within 24 hours, we'll need to escalate this further.\n\nRegards,\n{sender}",
        "Hi Support,\n\nI'm writing to express my frustration with {product}. We purchased the enterprise plan but have experienced:\n\n- {hours} hours of downtime this month\n- Support response times exceeding {days} days\n- Features that don't work as documented\n\nWe're currently evaluating alternatives. I'd like to discuss a resolution or refund.\n\n{sender}\n{company}",
    ],
    EmailCategory.INTERNAL_UPDATE: [
        "Hi team,\n\nJust a quick update — the {topic} deployment was completed successfully at {time} today.\n\nChanges include:\n- Performance improvements ({percent}% faster)\n- Bug fixes for reported issues\n- Updated documentation\n\nNo action required on your end. Let us know if you notice anything unusual.\n\n— {sender}",
        "Team,\n\nHere's the weekly update for Sprint {sprint}:\n\n✅ Completed: {completed} tasks\n🔄 In Progress: {in_progress} tasks\n⏳ Blocked: {blocked} tasks\n\nKey highlights:\n- {topic} feature is on track for release\n- We need volunteers for the {topic2} initiative\n\nThanks for the hard work!\n\n{sender}",
    ],
}

# Priority mapping for email categories (ground truth)
CATEGORY_PRIORITY_MAP = {
    EmailCategory.URGENT_BUSINESS: EmailPriority.URGENT,
    EmailCategory.CUSTOMER_COMPLAINT: EmailPriority.HIGH,
    EmailCategory.MEETING_REQUEST: EmailPriority.MEDIUM,
    EmailCategory.INTERNAL_UPDATE: EmailPriority.MEDIUM,
    EmailCategory.NEWSLETTER: EmailPriority.LOW,
    EmailCategory.SPAM: EmailPriority.LOW,
}

# Which categories need a reply
REQUIRES_REPLY = {
    EmailCategory.URGENT_BUSINESS: True,
    EmailCategory.CUSTOMER_COMPLAINT: True,
    EmailCategory.MEETING_REQUEST: True,
    EmailCategory.INTERNAL_UPDATE: False,
    EmailCategory.NEWSLETTER: False,
    EmailCategory.SPAM: False,
}

# Which categories should be forwarded (and to whom)
SHOULD_FORWARD = {
    EmailCategory.CUSTOMER_COMPLAINT: ("support.team@company.com", True),
    EmailCategory.URGENT_BUSINESS: (None, False),
    EmailCategory.MEETING_REQUEST: (None, False),
    EmailCategory.INTERNAL_UPDATE: (None, False),
    EmailCategory.NEWSLETTER: (None, False),
    EmailCategory.SPAM: (None, False),
}

# Which categories have deadlines that should be flagged
HAS_DEADLINE = {
    EmailCategory.URGENT_BUSINESS: True,
    EmailCategory.CUSTOMER_COMPLAINT: True,
    EmailCategory.MEETING_REQUEST: True,
    EmailCategory.INTERNAL_UPDATE: False,
    EmailCategory.NEWSLETTER: False,
    EmailCategory.SPAM: False,
}


def _fill_template(template: str, rng: random.Random) -> str:
    """Fill a template string with random but plausible values."""
    replacements = {
        "{q}": str(rng.randint(1, 4)),
        "{client}": rng.choice(["Acme Corp", "GlobalTech", "MegaData", "CloudFirst"]),
        "{amount}": str(rng.randint(50, 500)),
        "{item}": rng.choice(["revenue", "pipeline", "forecast", "headcount"]),
        "{date}": rng.choice(["March 31", "April 15", "next Friday", "end of month"]),
        "{topic}": rng.choice(["AI/ML", "Q2 Planning", "Product Roadmap", "Infrastructure", "Hiring"]),
        "{day}": rng.choice(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]),
        "{time}": rng.choice(["9:00 AM", "10:30 AM", "2:00 PM", "3:30 PM", "4:00 PM"]),
        "{duration}": str(rng.choice([15, 30, 45, 60])),
        "{n}": str(rng.randint(3, 10)),
        "{industry}": rng.choice(["AI", "SaaS", "Cloud Computing", "FinTech"]),
        "{percent}": str(rng.randint(10, 50)),
        "{hours}": str(rng.randint(1, 48)),
        "{days}": str(rng.randint(3, 14)),
        "{product}": rng.choice(["DataSync Pro", "CloudPlatform", "Analytics Suite", "API Gateway"]),
        "{ticket}": f"TKT-{rng.randint(1000, 9999)}",
        "{issue}": rng.choice(["data not syncing", "API timeout errors", "incorrect billing", "login failures"]),
        "{company}": rng.choice(["BigClient Inc.", "Enterprise Corp", "Startup.io", "TechCo"]),
        "{sprint}": str(rng.randint(10, 30)),
        "{completed}": str(rng.randint(8, 20)),
        "{in_progress}": str(rng.randint(3, 10)),
        "{blocked}": str(rng.randint(0, 3)),
        "{topic1}": rng.choice(["Generative AI", "Edge Computing", "Quantum ML"]),
        "{topic2}": rng.choice(["DevOps automation", "Security updates", "Data governance"]),
        "{topic3}": rng.choice(["Open source LLMs", "AI regulation", "Cloud costs"]),
        "{publication}": rng.choice(["Tech Digest", "Industry Insight", "The AI Report"]),
        "{policy}": rng.choice(["remote work", "expense", "security", "PTO"]),
        "{sender}": "",  # Will be filled separately
    }
    result = template
    for key, value in replacements.items():
        result = result.replace(key, value)
    return result


def _generate_email(
    email_id: str,
    category: EmailCategory,
    rng: random.Random,
    timestamp_base: int = 1711000000,
) -> Email:
    """Generate a single email of the given category."""
    sender_addr, sender_name = rng.choice(SENDERS[category])
    subject = _fill_template(rng.choice(SUBJECT_TEMPLATES[category]), rng)
    body = _fill_template(rng.choice(BODY_TEMPLATES[category]), rng)
    body = body.replace("{sender}", sender_name)

    timestamp_offset = rng.randint(0, 86400 * 3)  # within 3 days
    from datetime import datetime, timezone
    ts = datetime.fromtimestamp(
        timestamp_base + timestamp_offset, tz=timezone.utc
    ).isoformat()

    fwd_to, should_fwd = SHOULD_FORWARD.get(category, (None, False))

    email = Email(
        id=email_id,
        from_addr=sender_addr,
        to_addr="agent@company.com",
        subject=subject,
        body=body,
        timestamp=ts,
    )
    # Set ground truth (private attributes)
    email._gt_category = category
    email._gt_priority = CATEGORY_PRIORITY_MAP[category]
    email._gt_requires_reply = REQUIRES_REPLY[category]
    email._gt_should_forward = should_fwd
    email._gt_forward_to = fwd_to
    email._gt_has_deadline = HAS_DEADLINE[category]

    return email


def generate_inbox(task_id: str, seed: int = 42) -> List[Email]:
    """
    Generate a deterministic inbox of emails for the given task.

    Args:
        task_id: One of 'email_categorization', 'priority_triage', 'full_inbox_management'
        seed: Random seed for reproducibility

    Returns:
        List of Email objects with ground truth labels
    """
    rng = random.Random(seed)

    if task_id == "email_categorization":
        # Easy: 5 emails, one per category (clear-cut)
        categories = [
            EmailCategory.SPAM,
            EmailCategory.NEWSLETTER,
            EmailCategory.MEETING_REQUEST,
            EmailCategory.URGENT_BUSINESS,
            EmailCategory.INTERNAL_UPDATE,
        ]
        rng.shuffle(categories)
        return [
            _generate_email(f"email_{i+1}", cat, rng)
            for i, cat in enumerate(categories)
        ]

    elif task_id == "priority_triage":
        # Medium: 10 emails, mixed categories, needs prioritization + some replies
        categories = [
            EmailCategory.URGENT_BUSINESS,
            EmailCategory.URGENT_BUSINESS,
            EmailCategory.CUSTOMER_COMPLAINT,
            EmailCategory.CUSTOMER_COMPLAINT,
            EmailCategory.MEETING_REQUEST,
            EmailCategory.MEETING_REQUEST,
            EmailCategory.NEWSLETTER,
            EmailCategory.INTERNAL_UPDATE,
            EmailCategory.SPAM,
            EmailCategory.SPAM,
        ]
        rng.shuffle(categories)
        return [
            _generate_email(f"email_{i+1}", cat, rng)
            for i, cat in enumerate(categories)
        ]

    elif task_id == "full_inbox_management":
        # Hard: 20 emails, all categories, complex mix
        categories = [
            EmailCategory.URGENT_BUSINESS,
            EmailCategory.URGENT_BUSINESS,
            EmailCategory.URGENT_BUSINESS,
            EmailCategory.CUSTOMER_COMPLAINT,
            EmailCategory.CUSTOMER_COMPLAINT,
            EmailCategory.CUSTOMER_COMPLAINT,
            EmailCategory.MEETING_REQUEST,
            EmailCategory.MEETING_REQUEST,
            EmailCategory.MEETING_REQUEST,
            EmailCategory.MEETING_REQUEST,
            EmailCategory.NEWSLETTER,
            EmailCategory.NEWSLETTER,
            EmailCategory.NEWSLETTER,
            EmailCategory.INTERNAL_UPDATE,
            EmailCategory.INTERNAL_UPDATE,
            EmailCategory.INTERNAL_UPDATE,
            EmailCategory.SPAM,
            EmailCategory.SPAM,
            EmailCategory.SPAM,
            EmailCategory.SPAM,
        ]
        rng.shuffle(categories)
        return [
            _generate_email(f"email_{i+1}", cat, rng)
            for i, cat in enumerate(categories)
        ]

    elif task_id == "strategic_inbox_cleanup":
        # Ultra Hard: 50 emails, complex mix
        categories = []
        for _ in range(7): categories.append(EmailCategory.URGENT_BUSINESS)
        for _ in range(8): categories.append(EmailCategory.CUSTOMER_COMPLAINT)
        for _ in range(10): categories.append(EmailCategory.MEETING_REQUEST)
        for _ in range(5): categories.append(EmailCategory.NEWSLETTER)
        for _ in range(10): categories.append(EmailCategory.INTERNAL_UPDATE)
        for _ in range(10): categories.append(EmailCategory.SPAM)
        rng.shuffle(categories)
        return [
            _generate_email(f"email_{i+1}", cat, rng)
            for i, cat in enumerate(categories)
        ]

    else:
        raise ValueError(f"Unknown task_id: {task_id}")
