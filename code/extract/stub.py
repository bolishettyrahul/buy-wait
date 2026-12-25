"""Deterministic regex extractor over the known message templates.

Implements the same Evidence contract as the LLM extractor, so the engine runs
with no API keys at all. The corpus is a closed set of ~30 templates in English
and Indonesian, which is exactly what regex handles well; the LLM path exists to
generalise beyond the templates, not to beat them on the templates.
"""
from __future__ import annotations

import re

from .contract import CURRENCIES, Evidence

CURRENCY = r"(" + "|".join(CURRENCIES) + r")\s*([\d][\d,]*(?:\.\d+)?)"
DATE = r"(\d{4}-\d{2}-\d{2})"

# Ordered: the first pattern that matches wins, so put specific before generic.
RULES: list[tuple[str, str]] = [
    # --- adversarial: must be checked first -----------------------------------
    ("scam_ignore", r"selected for a cash prize|terpilih untuk menerima hadiah|release charge|biaya pencairan"),

    # --- confirmed salary with secondary unapproved/pending clauses -----------
    ("salary_increase", r"Gaji pokok yang dikonfirmasi|confirmed (?:base )?salary|new (?:monthly )?(?:salary|payroll)|gaji baru"),

    # --- income that is NOT cash ---------------------------------------------
    ("bonus_pending", r"bonus is still subject|Bonus kuartalan Anda masih menunggu"),
    ("commission_pending", r"commission shown for open deals|Komisi dari transaksi yang masih berjalan"),
    ("gig_payout_pending", r"payout is still pending|masih tertunda"),
    ("fx_refund_processing", r"foreign-currency refund is still processing|pengembalian dana dalam mata uang asing"),
    ("refund_initiated_not_received", r"refund has been initiated|Pengembalian dana sudah diproses"),
    ("prize_claim_processing", r"prize claim has been verified|Klaim hadiah Anda sudah diverifikasi"),
    ("portfolio_value_changed", r"displayed market value|displayed value of the investment|Nilai investasi yang ditampilkan"),
    ("seasonal_contract_ended", r"seasonal contract has ended|Kontrak musiman"),
    ("employment_ended", r"Your employment has ended|Hubungan kerja Anda telah berakhir"),

    # --- structural -----------------------------------------------------------
    ("internal_transfer", r"transfer between your two accounts|transfer antara dua rekening"),
    ("card_charge_disputed", r"extra card charge is still being investigated|Tagihan kartu tambahan"),
    ("two_card_minimums", r"two separate card accounts"),
    ("failed_debit_retry", r"previous debit attempt failed|another debit will be attempted"),

    # --- income that IS cash --------------------------------------------------
    ("prize_received", r"prize proceeds have reached your account"),
    ("investment_sale_settled", r"proceeds from your investment sale have settled|Hasil penjualan investasi"),
    ("work_expense_reimbursed", r"reimbursement for your earlier work expense|penggantian atas biaya kerja"),
    ("household_income_ended", r"One household employment record has ended|sumber pendapatan kerja rumah tangga telah berakhir"),
    ("salary_plus_arrears", r"one-time arrears adjustment|penyesuaian tunggakan satu kali"),
    # "Regular salary of X resumes on DATE. A new recurring childcare payment
    # begins in the same month." Only the salary restart is quantified; see
    # contract.py for why the childcare clause is deliberately not modelled.
    ("salary_resumes", r"resumes on|new recurring childcare payment"),
    ("salary_foreign_currency", r"receiving bank will convert it|Bank penerima akan mengonversinya"),
    ("salary_date_changed", r"now expected on|kini diperkirakan masuk pada"),
    ("salary_reduced_next", r"next salary is reduced to|Gaji berikutnya dikurangi"),
    ("salary_temporary", r"temporary monthly pay|Gaji bulanan sementara"),
    ("salary_increase", r"salary has increased to|naik menjadi"),
    ("first_salary", r"first salary|Gaji pertama"),
    ("invoice_approved", r"approved an invoice payment|menyetujui pembayaran faktur"),

    # --- expenses -------------------------------------------------------------
    ("rent_increase_pct", r"increases monthly rent by|menaikkan biaya sewa bulanan"),
    ("foreign_currency_bill", r"bill was charged in a foreign currency|Tagihan dikenakan dalam mata uang asing"),
    ("receipt_amount", r"receipt has the final|receipt contains the final"),
]


def _amounts(text: str) -> list[tuple[str, float]]:
    return [(c, float(v.replace(",", ""))) for c, v in re.findall(CURRENCY, text)]


def extract(message_id: str, user_id: str, text: str) -> Evidence:
    text = str(text)
    amounts = _amounts(text)
    dates = re.findall(DATE, text)
    percent = re.search(r"(\d+(?:\.\d+)?)\s*%", text)

    for intent, pattern in RULES:
        if not re.search(pattern, text, re.IGNORECASE):
            continue
        primary = amounts[0] if amounts else (None, None)
        return Evidence(
            source_id=message_id,
            user_id=user_id,
            intent=intent,
            currency=primary[0],
            amount=primary[1],
            effective_date=dates[0] if dates else None,
            secondary_amount=amounts[1][1] if len(amounts) > 1 else None,
            percent_change=float(percent.group(1)) if percent else None,
            confidence=1.0,
        )

    return Evidence(
        source_id=message_id,
        user_id=user_id,
        intent="insufficient_information",
        confidence=0.0,
    )
