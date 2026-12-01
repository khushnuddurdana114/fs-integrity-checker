"""Keyword rules used to derive weak labels for Features 2, 3 and 4.

Feature 1 (risk) uses the company-level fraud label from
amitkedia/Financial-Fraud-Dataset, inherited by every chunk of that company.
Features 2-4 labels are derived from these keyword lists, so they are weak
labels, not human annotation.
"""
import re

# ---------------- Feature 2: severity (0 Low, 1 Medium, 2 High) ----------------
SEV = ["Low", "Medium", "High"]

HIGH = ["going concern", "substantial doubt", "restatement", "restated",
        "material weakness", "sec investigation", "subpoena", "wells notice",
        "fraud", "misappropriat", "embezzl", "irregularit", "delist",
        "bankruptcy", "chapter 11", "event of default", "in default"]
MED = ["related party", "related-party", "revenue recognition", "change in accounting",
       "covenant", "waiver", "impairment", "liquidity", "write-down", "write-off",
       "allowance for doubtful", "contingent liabilit", "litigation",
       "restructuring", "internal control"]

hi_re = re.compile("|".join(re.escape(k) for k in HIGH), re.I)
med_re = re.compile("|".join(re.escape(k) for k in MED), re.I)


def sev_label(text: str) -> int:
    if hi_re.search(text):
        return 2
    if med_re.search(text):
        return 1
    return 0


# ---------------- Feature 3: category (multi-label) ----------------
CATS = ["revenue_recognition", "going_concern", "related_party", "liquidity"]

CAT_KW = {
    "revenue_recognition": ["revenue recognition", "recognize revenue", "recognized revenue",
                            "revenue recognized", "bill and hold", "channel stuffing",
                            "percentage of completion", "side letter", "round-trip",
                            "premature revenue", "fictitious revenue", "deferred revenue"],
    "going_concern": ["going concern", "substantial doubt", "bankruptcy", "chapter 11",
                      "event of default", "in default", "delist"],
    "related_party": ["related party", "related-party", "affiliated entit",
                      "affiliate transaction", "transactions with affiliates",
                      "loans to officers", "loans to directors", "insider transaction"],
    "liquidity": ["liquidity", "covenant", "waiver", "credit facility",
                  "borrowing capacity", "insufficient cash", "cash shortfall",
                  "working capital deficit", "negative cash flow"],
}


def _rx(words):
    return re.compile("|".join(re.escape(k) for k in words), re.I)


CAT_RE = {c: _rx(k) for c, k in CAT_KW.items()}


def category_labels(text: str) -> list:
    return [int(bool(CAT_RE[c].search(text))) for c in CATS]


# ---------------- Feature 4: resolution complexity ----------------
CPLX = ["Quick fix", "Disclosure update", "Restatement"]

RESTATE = ["restatement", "restated", "non-reliance", "previously issued financial statements",
           "material weakness", "irregularit", "misappropriat", "embezzl"]
DISCLOSE = ["change in accounting", "impairment", "contingent liabilit", "litigation",
            "allowance for doubtful", "write-down", "write-off", "restructuring",
            "internal control"] + sum(CAT_KW.values(), [])

rest_re, disc_re = _rx(RESTATE), _rx(DISCLOSE)


def cplx_label(text: str) -> int:
    if rest_re.search(text):
        return 2
    if disc_re.search(text):
        return 1
    return 0
