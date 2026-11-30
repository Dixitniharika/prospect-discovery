"""Deterministic validation of contact info (no LLM, no guessing)."""
import re

import phonenumbers
from email_validator import EmailNotValidError, validate_email

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+|00)?\d[\d\s().\-]{7,}\d")
WA_RE = re.compile(r"https?://(?:www\.)?(?:wa\.me/|api\.whatsapp\.com/send/?\?)[A-Za-z0-9=?&+%._-]+", re.I)

_BAD_EMAIL_PARTS = ("example.", "domain.", "email.com", "sentry", "wixpress", ".png", ".jpg",
                    ".gif", ".webp", "yourname", "noreply", "no-reply")


def clean_email(raw: str) -> str | None:
    raw = raw.strip().strip(".").lower()
    if any(b in raw for b in _BAD_EMAIL_PARTS):
        return None
    try:
        return validate_email(raw, check_deliverability=False).normalized
    except EmailNotValidError:
        return None


def extract_emails(text: str) -> list[str]:
    out = []
    for m in EMAIL_RE.findall(text or ""):
        e = clean_email(m)
        if e and e not in out:
            out.append(e)
    return out


def clean_phone(raw: str, region: str | None = None) -> str | None:
    """Return E.164 if the number is a *valid* number, else None."""
    try:
        num = phonenumbers.parse(raw, None if raw.strip().startswith("+") else region)
    except phonenumbers.NumberParseException:
        return None
    if not phonenumbers.is_valid_number(num):
        return None
    return phonenumbers.format_number(num, phonenumbers.PhoneNumberFormat.E164)


def extract_phones(text: str, region: str | None = None) -> list[str]:
    out = []
    for m in PHONE_RE.findall(text or ""):
        digits = re.sub(r"\D", "", m)
        if not 8 <= len(digits) <= 15:
            continue
        # skip things that look like dates / years ranges
        if re.fullmatch(r"(19|20)\d{2}[\s\-–]+(19|20)\d{2}", m.strip()):
            continue
        p = clean_phone(m, region)
        if p and p not in out:
            out.append(p)
    return out


def normalize_whatsapp(link: str) -> str | None:
    """Canonicalise a click-to-chat link to https://wa.me/<E.164 digits> and validate the number.
    Group invites, business catalog links and malformed numbers are rejected."""
    m = re.match(r"^https?://(?:www\.)?wa\.me/\+?(\d{7,15})/?(?:\?.*)?$", link.strip(), re.I) or \
        re.match(r"^https?://api\.whatsapp\.com/send/?\?(?:.*&)?phone=\+?(\d{7,15})", link.strip(), re.I)
    if not m:
        return None
    e164 = clean_phone("+" + m.group(1))
    return f"https://wa.me/{e164.lstrip('+')}" if e164 else None


def extract_whatsapp(text: str) -> list[str]:
    out = []
    for m in WA_RE.findall(text or ""):
        n = normalize_whatsapp(m.rstrip(".,)"))
        if n and n not in out:
            out.append(n)
    return out


def whatsapp_from_phone(e164: str) -> str:
    """Only used when the source explicitly labels a number as WhatsApp."""
    return f"https://wa.me/{e164.lstrip('+')}"


COUNTRY_TO_REGION = {
    "usa": "US", "united states": "US", "us": "US", "america": "US",
    "uk": "GB", "united kingdom": "GB", "england": "GB", "britain": "GB",
    "india": "IN", "uae": "AE", "united arab emirates": "AE",
    "canada": "CA", "australia": "AU", "germany": "DE", "france": "FR",
    "singapore": "SG", "pakistan": "PK", "saudi arabia": "SA", "nigeria": "NG",
}


def region_for_country(country: str | None) -> str | None:
    if not country:
        return None
    return COUNTRY_TO_REGION.get(country.strip().lower())
