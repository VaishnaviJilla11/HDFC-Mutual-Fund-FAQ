"""Input PII detection and defensive redaction (Phase 6).

The service checks the raw question with :func:`check` **before** any logging,
retrieval, or LLM call. Detected identifiers are never echoed or persisted.
:func:`redact` is a defensive helper for sanitized previews / generated text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Order is used for deterministic pii_types lists in logs.
PII_TYPE_ORDER = ("pan", "aadhaar", "otp", "email", "phone", "account_number")
PII_TYPES = PII_TYPE_ORDER

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.IGNORECASE)
AADHAAR_RE = re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[-\s]?)?[6-9]\d{4}[-\s]?\d{5}(?!\d)")
OTP_KEYWORD_RE = re.compile(r"\botp\b|\bone[-\s]?time\s+password\b|\bpasscode\b", re.IGNORECASE)
ACCOUNT_KEYWORD_RE = re.compile(
    r"\b(?:account(?:\s+(?:number|no\.?|num|#))?|a/c(?:\s*(?:no\.?|number))?|acct\.?)\b",
    re.IGNORECASE,
)
EXPLICIT_KEYWORD_RE = re.compile(r"\b(?:pan|aadhaar|uidai)\b", re.IGNORECASE)
# A numeric value of at least 6 digits (optionally grouped with spaces/hyphens).
VALUE_NUMBER_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){5,}\d(?!\d)")
# An identifier-shaped alphanumeric value containing a digit, e.g. PAN-like.
VALUE_TOKEN_RE = re.compile(r"\b[A-Za-z0-9][A-Za-z0-9-]{3,}\b")

_WS_RE = re.compile(r"\s+")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_ACCOUNT_VALUE_RE = re.compile(
    r"(?i)(\b(?:account(?:\s+(?:number|no\.?|num|#))?|a/c(?:\s*(?:no\.?|number))?|acct\.?)\b"
    r"[^\d]{0,20}?)(\d(?:[\d\s-]{4,}\d))"
)
_OTP_VALUE_RE = re.compile(
    r"(?i)(\b(?:otp|one[-\s]?time\s+password|passcode)\b[^\d]{0,20}?)(\d(?:[\d\s-]{2,}\d))"
)
_DIGIT_RUN_RE = re.compile(r"\d(?:[\d\s-]{2,}\d)")
_EXPLICIT_VALUE_RE = re.compile(
    r"(?i)(\b(?:pan|aadhaar|uidai)\b[^\w]{0,20}?)([A-Za-z0-9][A-Za-z0-9-]{3,})"
)


@dataclass(frozen=True)
class PiiCheck:
    """Result of a PII check (truthy when identifiers were detected)."""

    pii_types: list[str] = field(default_factory=list)

    @property
    def detected(self) -> bool:
        return bool(self.pii_types)

    @property
    def has_pii(self) -> bool:
        return self.detected

    @property
    def types(self) -> list[str]:
        return list(self.pii_types)

    def __bool__(self) -> bool:
        return self.detected

    def to_log_dict(self) -> dict:
        return {"route": "pii_refusal", "pii_types": list(self.pii_types)}


def _window(text: str, start: int, end: int, radius: int = 42) -> str:
    return text[max(0, start - radius) : min(len(text), end + radius)]


def _has_nearby_number(text: str, start: int, end: int) -> bool:
    window = _window(text, start, end)
    return any(len(re.sub(r"\D", "", m.group())) >= 6 for m in VALUE_NUMBER_RE.finditer(window))


def _has_nearby_otp_value(text: str, start: int, end: int) -> bool:
    window = _window(text, start, end, radius=30)
    return bool(re.search(r"\d", window))


def _has_keyword_value(text: str, start: int, end: int) -> bool:
    window = _window(text, start, end, radius=36)
    for token in VALUE_TOKEN_RE.finditer(window):
        value = token.group()
        if any(ch.isdigit() for ch in value):
            return True
    return False


def detect_pii(text: str) -> list[str]:
    """Return PII type names found in ``text`` (never returns raw values)."""
    value = "" if text is None else str(text)
    if not value.strip():
        return []

    found: set[str] = set()

    if PAN_RE.search(value):
        found.add("pan")

    if AADHAAR_RE.search(value):
        found.add("aadhaar")
    # Keyword context also catches malformed/grouped Aadhaar or UID attempts.
    for kw in EXPLICIT_KEYWORD_RE.finditer(value):
        if kw.group().lower() in {"aadhaar", "uidai"} and _has_keyword_value(
            value, *kw.span()
        ):
            found.add("aadhaar")

    if OTP_KEYWORD_RE.search(value):
        # OTP keywords are refused outright (with or without a code value).
        found.add("otp")

    if EMAIL_RE.search(value):
        found.add("email")

    if PHONE_RE.search(value):
        found.add("phone")

    for kw in ACCOUNT_KEYWORD_RE.finditer(value):
        if _has_nearby_number(value, *kw.span()):
            found.add("account_number")
            break

    for kw in EXPLICIT_KEYWORD_RE.finditer(value):
        if kw.group().lower() == "pan" and _has_keyword_value(value, *kw.span()):
            found.add("pan")

    return [name for name in PII_TYPE_ORDER if name in found]


def check(text: str) -> PiiCheck:
    """Run the PII guard and return a :class:`PiiCheck`."""
    return PiiCheck(detect_pii(text))


# Common aliases used by callers/tests.
check_pii = check
detect = detect_pii
contains_pii = lambda text: check(text).detected  # noqa: E731


def _normalize_whitespace(text: str, collapse: bool) -> str:
    value = _CONTROL_RE.sub(" ", str(text))
    if collapse:
        return _WS_RE.sub(" ", value).strip()
    return value.strip()


def redact(text: str, *, collapse_whitespace: bool = True) -> str:
    """Mask identifier-shaped values in ``text`` without exposing originals."""
    value = _normalize_whitespace("" if text is None else text, collapse_whitespace)

    value = EMAIL_RE.sub("[REDACTED_EMAIL]", value)
    value = PAN_RE.sub("[REDACTED_PAN]", value)
    value = AADHAAR_RE.sub("[REDACTED_AADHAAR]", value)
    value = PHONE_RE.sub("[REDACTED_PHONE]", value)

    if OTP_KEYWORD_RE.search(value):
        # Mask OTP-like digit groups near the keyword, or the keyword itself if
        # no code is present (defensive only).
        def _otp_sub(match: re.Match[str]) -> str:
            prefix = match.group(1)
            digits = re.sub(r"\D", "", match.group(2))
            if 3 <= len(digits) <= 12:
                return prefix + "[REDACTED_OTP]"
            return match.group(0)

        value = _OTP_VALUE_RE.sub(_otp_sub, value)
        if re.search(r"\d", value) and OTP_KEYWORD_RE.search(value):
            # Also catch codes placed before the keyword ("123456 is my OTP").
            value = _DIGIT_RUN_RE.sub("[REDACTED_OTP]", value)

    # Mask account-number shaped values near account keywords.
    def _account_sub(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(2))
        if len(digits) >= 6:
            return match.group(1) + "[REDACTED_ACCOUNT]"
        return match.group(0)

    value = _ACCOUNT_VALUE_RE.sub(_account_sub, value)

    # Explicit keyword + unrecognised value (defensive; standard patterns above
    # already cover normal PAN/Aadhaar forms).
    def _explicit_sub(match: re.Match[str]) -> str:
        candidate = match.group(2)
        if any(ch.isdigit() for ch in candidate) and not candidate.startswith("["):
            return match.group(1) + "[REDACTED_PII]"
        return match.group(0)

    value = _EXPLICIT_VALUE_RE.sub(_explicit_sub, value)
    return _WS_RE.sub(" ", value).strip() if collapse_whitespace else value


redact_pii = redact
