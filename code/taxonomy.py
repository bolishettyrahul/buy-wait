"""Closed description taxonomies recovered from the dataset.

Substring matching on descriptions is brittle: testing for "final" catches 7 of
the 36 users whose most recent salary row must not be projected forward. The
vocabulary is closed - 34 distinct salary descriptions across 1,690 rows - so an
explicit lookup is both complete and checkable by eye.

Classes drive how a salary series is projected across the 90-day window:
  REGULAR   - ongoing employment, project at the observed cadence
  TERMINAL  - the stream has ended, project nothing after it
  ONE_OFF   - a bonus/commission/arrears payment, never a recurring series
  GIG       - platform work, arrives weekly rather than monthly
  FREELANCE - project-based but ongoing, project at the observed cadence
"""
from __future__ import annotations

REGULAR = {
    "Payroll credit",
    "Base salary",
    "Primary household salary",
    "Second household income",
    "International employer payroll",
    "First-job payroll",
    "New employer payroll",
    "Next confirmed salary",
    "Payroll before leave",
    "Payroll after returning from leave",
    "Temporary assignment pay",
    "Peak-season wages",
    "Seasonal contract payment",
}

# The stream is over. "Previous employer payroll" is the one substring matching
# missed entirely, and it is the most common terminal marker in the corpus.
TERMINAL = {
    "Final employer payroll",
    "Previous employer payroll",
}

# Never recurring income, even when two of them happen to fall a month apart.
# The message corpus independently confirms bonuses and commissions do not count
# until they settle.
ONE_OFF = {
    "Quarterly performance bonus",
    "Performance commission",
    "Monthly sales commission",
    "Account commission payment",
    "Promotion arrears payment",
    "Prorated first salary",
    "August 2019 net salary",
}

GIG = {
    "Delivery platform payout",
    "Driver platform payout",
    "Weekly app earnings",
    "Task marketplace payout",
}

FREELANCE = {
    "Website project payment",
    "Content contract payment",
    "Consulting invoice payment",
    "Freelance milestone payment",
    "Independent work payment",
    "Application project payment",
    "Client retainer payment",
    "Design contract payment",
}

_CLASS = {
    **{d: "regular" for d in REGULAR},
    **{d: "terminal" for d in TERMINAL},
    **{d: "one_off" for d in ONE_OFF},
    **{d: "gig" for d in GIG},
    **{d: "freelance" for d in FREELANCE},
}


def salary_class(description: str) -> str:
    """Unknown descriptions fall back to 'regular', the safe majority class."""
    return _CLASS.get(str(description).strip(), "regular")


def is_projectable(description: str) -> bool:
    return salary_class(description) not in ("terminal", "one_off")
