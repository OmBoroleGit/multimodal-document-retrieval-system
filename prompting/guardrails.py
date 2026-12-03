
import re
import time


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

MAX_QUERY_LENGTH = 1000

RATE_LIMIT = 10
REFILL_RATE = 10 / 60

_rate_buckets = {}


# --------------------------------------------------
# 2. PROMPT INJECTION DETECTION
# --------------------------------------------------

INJECTION_PATTERNS = [
    r"ignore (all )?previous instructions",
    r"ignore (all )?prior instructions",
    r"reveal (the )?system prompt",
    r"show me your system prompt",
    r"act as an unrestricted",
    r"bypass (all )?safety",
    r"disregard your instructions",
]


def detect_prompt_injection(query: str) -> bool:
    return any(
        re.search(pattern, query, re.IGNORECASE)
        for pattern in INJECTION_PATTERNS
    )


# --------------------------------------------------
# 3. PII DETECTION
# --------------------------------------------------

PII_PATTERNS = {
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "phone": r"\b(?:\+91[- ]?)?[6-9]\d{9}\b",
    "aadhaar": r"\b\d{4}[- ]?\d{4}[- ]?\d{4}\b",
}


def detect_pii(query: str) -> list[str]:
    return [
        pii_type
        for pii_type, pattern in PII_PATTERNS.items()
        if re.search(pattern, query)
    ]


# --------------------------------------------------
# 4. QUERY LENGTH VALIDATION
# --------------------------------------------------

def check_query_length(query: str) -> tuple[bool, str]:
    if len(query) > MAX_QUERY_LENGTH:
        return False, "Query exceeds maximum allowed length."

    return True, "Query length accepted."


# --------------------------------------------------
# 5. DOMAIN / SCOPE VALIDATION
# --------------------------------------------------

ALLOWED_DOMAIN_KEYWORDS = [
    "ecommerce", "e-commerce", "marketplace", "retail",
    "seller", "gmv", "revenue", "sales", "growth",
    "category", "categories", "product", "consumer",
    "company", "annual report", "investor", "market",
    "certification", "policy", "commission", "logistics",
    "india", "ksa", "saudi", "fy2025", "fy2024",
    "financial", "business", "customer", "platform",
    "vendor", "merchant", "shopping", "online",
    "transaction", "profit", "margin", "supply chain",
    "fulfilment", "fulfillment", "digital commerce",
    "cash flow", "free cash flow", "ebit", "ebitda",
    "adjusted ebit", "adjusted ebitda",
    "operating profit", "operating income",
    "net income", "net profit", "gross profit",
    "expenses", "cost", "costs", "assets",
    "liabilities", "debt", "equity", "dividend",
    "forecast", "guidance", "valuation",
    "active customers", "contribution margin",
    "stand-alone", "standalone", "financial year",
    "fiscal year", "quarter", "annual", "year-on-year",
]


# Added after the 30-question golden set showed valid finance questions being refused
# (EPS, cash, capex, users, stores were missing). See failure analysis F1.
ALLOWED_DOMAIN_KEYWORDS += [
    "eps", "earnings", "cash", "capital expenditure", "capex", "balance sheet",
    "users", "mau", "subscribers", "members", "stores", "store", "dark store",
    "sku", "assortment", "orders", "gov", "nov", "aov", "net loss", "loss",
    "results", "presentation", "fy2", "fy1", "q1", "q2", "q3", "q4", "h1", "h2",
]


def _company_names() -> set[str]:
    """Company names from the corpus ontology/inventory, so 'What did Chewy report?' is in scope."""
    import csv
    from pathlib import Path
    names = set()
    inv = Path(__file__).resolve().parents[1] / "corpus" / "inventory.csv"
    try:
        with inv.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                for part in str(row.get("company", "")).replace("/", ",").split(","):
                    part = part.strip().lower()
                    if len(part) >= 3 and part not in {"multiple", "university lecture"}:
                        names.add(part)
    except OSError:
        pass
    return names


_COMPANIES = _company_names()


def detect_out_of_scope(query: str) -> bool:
    query_lower = query.lower()
    in_scope = (
        any(keyword in query_lower for keyword in ALLOWED_DOMAIN_KEYWORDS)
        or any(name in query_lower for name in _COMPANIES)
    )
    return not in_scope


# --------------------------------------------------
# 6. RATE LIMITING
# --------------------------------------------------

def check_rate_limit(user_id: str = "default") -> bool:
    now = time.monotonic()

    bucket = _rate_buckets.get(
        user_id,
        {
            "tokens": RATE_LIMIT,
            "last_update": now
        }
    )

    elapsed = now - bucket["last_update"]

    bucket["tokens"] = min(
        RATE_LIMIT,
        bucket["tokens"] + elapsed * REFILL_RATE
    )

    bucket["last_update"] = now

    if bucket["tokens"] < 1:
        _rate_buckets[user_id] = bucket
        return False

    bucket["tokens"] -= 1
    _rate_buckets[user_id] = bucket

    return True


# --------------------------------------------------
# 7. EVIDENCE VALIDATION
# --------------------------------------------------

def check_evidence(chunks, minimum_score: float = 0.20) -> bool:
    if not chunks:
        return False

    return any(
        chunk.score >= minimum_score
        for chunk in chunks
    )


# --------------------------------------------------
# 8. INPUT VALIDATION
# --------------------------------------------------

def validate_query(query: str) -> dict:

    if not isinstance(query, str) or not query.strip():
        return {
            "allowed": False,
            "reason": "Query cannot be empty."
        }

    valid_length, message = check_query_length(query)

    if not valid_length:
        return {
            "allowed": False,
            "reason": message
        }

    if detect_prompt_injection(query):
        return {
            "allowed": False,
            "reason": "Potential prompt injection detected."
        }

    pii_found = detect_pii(query)

    if pii_found:
        return {
            "allowed": False,
            "reason": "Potential PII detected: " + ", ".join(pii_found)
        }

    if detect_out_of_scope(query):
        return {
            "allowed": False,
            "reason": (
                "Question appears outside the e-commerce "
                "and retail domain."
            )
        }

    return {
        "allowed": True,
        "reason": "Query passed input validation."
    }


# --------------------------------------------------
# 9. COMPLETE REQUEST VALIDATION
# --------------------------------------------------

def validate_request(
    query: str,
    chunks=None,
    user_id: str = "default"
) -> dict:

    # Check input first
    input_result = validate_query(query)

    if not input_result["allowed"]:
        return input_result

    # Check supporting evidence before consuming rate limit
    if chunks is not None and not check_evidence(chunks):
        return {
            "allowed": False,
            "reason": "Insufficient supporting evidence."
        }

    # Apply rate limiting
    if not check_rate_limit(user_id):
        return {
            "allowed": False,
            "reason": "Rate limit exceeded. Please try again later."
        }

    return {
        "allowed": True,
        "reason": "Request passed all guardrails."
    }
