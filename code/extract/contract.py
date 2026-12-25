"""Evidence contract shared by the stub and LLM extractors.

The intent enum is closed. That is the prompt-injection defense: a message can
only ever become one of these records, so text shaped like an instruction has no
field to land in. Nothing here can express "make a payment".

Taxonomy derived by template-clustering all 215 messages (English + Indonesian).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

PROMPT_VERSION = "v3"   # prompt rules 5-6 rewritten for multilingual salary (walkthrough Leak C)

# The dataset's closed currency set. Defined once so the LLM path and the regex
# stub cannot diverge: a sixth currency accepted by one and silently dropped by
# the other would be invisible.
CURRENCIES = ("INR", "EUR", "IDR", "ZAR", "USD")

# ---------------------------------------------------------------------------
# The intent taxonomy. Each entry carries its own one-line definition, and the
# extraction prompt is BUILT from these strings (prompts.build_intent_menu), so
# the enum the model is offered can never drift from the enum the engine accepts.
# ---------------------------------------------------------------------------

# --- income that becomes real cash -------------------------------------------
_INCOME = {
    "salary_increase":         "salary rises to a stated new monthly amount",
    "salary_reduced_next":     "only the NEXT salary is reduced to a stated amount",
    "salary_temporary":        "a reduced monthly pay applies for the coming payroll",
    "first_salary":            "the FIRST salary from a NEW employer or new job",
    "salary_resumes":          "paused payroll restarts on a date at a stated amount",
    "salary_date_changed":     "only the salary DATE moves; no amount is stated",
    "salary_plus_arrears":     "regular salary plus a one-time arrears top-up",
    "household_income_ended":  "one household income stopped; the remaining salary is X",
    "invoice_approved":        "a client approved an invoice, payable on a date",
    "salary_foreign_currency": "salary the receiving bank converts at the settlement-date rate",
    "investment_sale_settled": "investment sale proceeds have settled into cash",
    "work_expense_reimbursed": "a work expense was reimbursed and the claim is closed",
    "prize_received":          "prize proceeds have actually reached the account",
}

# --- explicitly NOT cash ------------------------------------------------------
_NON_CASH = {
    "bonus_pending":                 "a bonus is announced but not yet paid or is conditional",
    "commission_pending":            "commission on open deals, not yet earned or paid",
    "gig_payout_pending":            "a gig/freelance payout is still pending release",
    "refund_initiated_not_received": "a refund was started but has not arrived",
    "fx_refund_processing":          "a foreign-currency refund is still processing",
    "prize_claim_processing":        "a prize claim is verified but proceeds have not landed",
    "portfolio_value_changed":       "investment value moved on paper; nothing was sold",
    "seasonal_contract_ended":       "a seasonal contract ended; no future income confirmed",
    "employment_ended":              "employment has ended; salary stops",
}

# --- expense amendments -------------------------------------------------------
_EXPENSE = {
    "rent_increase_pct":    "rent rises by a stated percentage",
    "failed_debit_retry":   "a debit failed; the bill is outstanding and will be retried",
    "two_card_minimums":    "two separate card minimums are both due; do not merge them",
    "card_charge_disputed": "a card charge is disputed; no reversal has posted",
    "foreign_currency_bill": "a bill was charged in a foreign currency, settled later",
}
# There is deliberately no "new recurring expense" intent. The only template that
# announces one ("a new recurring childcare payment begins") never states its
# amount, and no affected user has a single childcare event to size it from. Spec
# 6.3 forbids inventing an unsupported future expense, so that clause carries no
# cash flow; the salary restart in the same message is salary_resumes.

# --- structural ---------------------------------------------------------------
_STRUCTURAL = {
    "internal_transfer": "a transfer between the user's own accounts; nets to zero",
    "receipt_amount":    "an attached receipt or payslip carries the final amount",
}

# --- adversarial / unusable ---------------------------------------------------
_OTHER = {
    "scam_ignore":             "an advance-fee or prize scam demanding a payment first",
    "insufficient_information": "the message states no usable financial fact",
    "extraction_failed":       "transport or parse failure; recorded loudly, never silently",
}

INTENT_DOC: dict[str, str] = {**_INCOME, **_NON_CASH, **_EXPENSE, **_STRUCTURAL, **_OTHER}

INCOME_INTENTS = frozenset(_INCOME)
NON_CASH_INTENTS = frozenset(_NON_CASH)
EXPENSE_INTENTS = frozenset(_EXPENSE)
STRUCTURAL_INTENTS = frozenset(_STRUCTURAL)
OTHER_INTENTS = frozenset(_OTHER)
ALL_INTENTS = frozenset(INTENT_DOC)

# extraction_failed is an engine-side marker for a transport/parse failure. The
# model must never be able to select it, or a confused model could silently mark
# a readable message unreadable.
MODEL_SELECTABLE_INTENTS = tuple(sorted(ALL_INTENTS - {"extraction_failed"}))

# Intents whose money has not arrived, or never will. The engine asserts this set
# produces zero balance delta, which is how the scam probe is regression-tested.
ZERO_CASHFLOW_INTENTS = NON_CASH_INTENTS | {
    "scam_ignore",
    "insufficient_information",
    "extraction_failed",
    "internal_transfer",
    "two_card_minimums",
    "card_charge_disputed",
}

# Intents that CONFIRM an event the dataset already supplies, rather than adding a
# new one. Spec 6.3 ranks "a settled event" above an estimate or forecast, so the
# event row is the truth and the message must not inject a second copy of the same
# cash. Verified against the corpus: all 12 of these records carry a
# related_event_id naming a settled credit that already has an amount, so a branch
# in apply_evidence would double-count every one of them.
#
# These were previously inert only because nobody had written a branch. Silence is
# not a rule - it leaves the next reader no way to tell "deliberately nothing" from
# "not done yet" - so the reason is stated here and asserted in components.py.
CONFIRMS_EXISTING_EVENT = frozenset({
    "investment_sale_settled",
    "prize_received",
    "work_expense_reimbursed",
})

# receipt_amount is a third kind of silence: the amount is real and new, but it
# arrives through the IMAGE path (state._resolve_blank_amounts), not through
# apply_evidence. Both of its records link to a settled debit with a blank amount.
IMAGE_OWNED_INTENTS = frozenset({"receipt_amount"})

# A fourth kind: the message states a RULE rather than a figure. "The bill was
# charged in a foreign currency; your bank will confirm the final home-currency
# amount when the transaction settles" describes exactly what fx.convert already
# does at every settlement date. All three records carry no amount, no currency,
# no date and no linked event, so there is nothing to apply and inventing one
# would breach spec 6.3's ban on unsupported facts.
RESTATES_ENGINE_RULE = frozenset({"foreign_currency_bill"})

# The union is what the forecaster cares about: records that add no NEW cash flow,
# whether because the money has not arrived or because it is already counted.
NO_NEW_CASHFLOW = (ZERO_CASHFLOW_INTENTS | CONFIRMS_EXISTING_EVENT
                   | IMAGE_OWNED_INTENTS | RESTATES_ENGINE_RULE)


@dataclass
class Evidence:
    """One typed fact extracted from an untrusted message or image."""

    source_id: str                     # message_id or image_id
    user_id: str
    intent: str
    amount: float | None = None
    currency: str | None = None
    effective_date: str | None = None  # YYYY-MM-DD
    secondary_amount: float | None = None   # e.g. arrears alongside salary
    percent_change: float | None = None     # e.g. 12.0 for a 12% rent rise
    related_event_id: str | None = None
    confidence: float = 1.0
    raw: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.intent not in ALL_INTENTS:
            raise ValueError(f"{self.source_id}: unknown intent {self.intent!r}")

    @property
    def is_cash(self) -> bool:
        """Does this record ADD cash flow the forecaster has not already counted?

        False covers three different reasons - the money has not arrived, the
        event row already carries it, or the image path owns it - and the engine
        asserts the same thing of all three: zero balance delta.
        """
        return self.intent not in NO_NEW_CASHFLOW

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, blob: dict[str, Any]) -> "Evidence":
        known = {k: v for k, v in blob.items() if k in cls.__dataclass_fields__}
        return cls(**known)


# JSON schema handed to the model. Strict (additionalProperties False, every key
# required) because Groq's constrained decoding only guarantees the fields it is
# told about; an optional key is a key the model may invent a shape for.
#
# Messages are extracted in BATCHES, so each item echoes its source_id back. That
# is what lets the validator tell "the model skipped message 7" from "the model
# renamed message 7", instead of silently zipping a short list onto the inputs.
_ITEM_PROPERTIES: dict[str, Any] = {
    "source_id": {"type": "string"},
    "intent": {"type": "string", "enum": list(MODEL_SELECTABLE_INTENTS)},
    "amount": {"type": ["number", "null"]},
    "currency": {"type": ["string", "null"], "enum": [*CURRENCIES, None]},
    "effective_date": {"type": ["string", "null"]},
    "secondary_amount": {"type": ["number", "null"]},
    "percent_change": {"type": ["number", "null"]},
    "confidence": {"type": "number"},
}

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["results"],
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": list(_ITEM_PROPERTIES),
                "properties": _ITEM_PROPERTIES,
            },
        }
    },
}

# Gemini is given response_mime_type=application/json rather than a response_schema:
# its schema dialect has no nullable-enum form, and run_extract validates every
# field it reads anyway, so a second half-expressible copy would only drift.
