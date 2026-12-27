"""International (universal) plate-format validation.

ADDITIVE layer on top of `anpr/postprocess.is_valid_indian_plate` (untouched):
classifies normalised reads into "in" (Indian), "int" (international) or
"none".  Used for honest display of foreign-market reads; trust/caps remain a
demo-level decision.

Never rewrites text — confusable-char repair stays Indian-only (format-anchored).
"""
from __future__ import annotations

import re

from anpr.postprocess import is_valid_indian_plate, normalise

# Family patterns on normalised (uppercase, alnum-only) text.
# ES-2000+ "1234ABC"; ES old provincial e.g. "M1234AB"
ES = re.compile(r"^(\d{4}[A-Z]{3}|[A-Z]{1,2}\d{4}[A-Z]{1,2})$")
# FR "AA123AA"; IT/CH "AA123AA"-style
FR_IT = re.compile(r"^[A-Z]{2}\d{3}[A-Z]{2}$")
# DE: city letters + serial letters + digits e.g. "MABX123", "BAX1234"
DE = re.compile(r"^[A-Z]{1,3}[A-Z]{1,2}\d{1,4}[A-Z]{0,2}$")
# Mercosul "LRL4L85"; BR-old "AAA9999"
BR = re.compile(r"^[A-Z]{3}\d[A-Z]\d{2}$|^[A-Z]{3}\d{4}$")
# Indonesian "G9058EJ", "B1234XYZ", moto short "D1234A"
ID = re.compile(r"^[A-Z]\d{1,4}[A-Z]{1,3}$")
# CN mainland Latin suffix (province char dropped by normalise):
# city letter + 4-6 mostly-digit serial, e.g. "A12345", "AB1234"
CN = re.compile(r"^[A-Z][A-Z0-9]{5,6}$")
# Generic (US states, mixed markets, ...): 4-9 alnum,
# >=2 letters and >=1 digit. Kept last so family anchors win.
GENERIC = re.compile(r"^[A-Z0-9]{4,9}$")


def plate_region(text: str) -> str:
    """Return "in" | "int" | "none" for a normalised plate read."""
    t = normalise(text)
    if not t:
        return "none"
    if is_valid_indian_plate(t):
        return "in"
    # Indian custom/security-plate serials: doubled blocks e.g. KL01KLKL01
    # (strict 5-group shape: state + district + 4 running letters + 2 digits)
    if re.match(r"^[A-Z]{2}\d{2}[A-Z]{4}\d{2}$", t) and t[2:4].isdigit():
        return "in"
    if sum(c.isdigit() for c in t) and (
            ES.match(t) or FR_IT.match(t) or BR.match(t) or ID.match(t)):
        if sum(c.isdigit() for c in t) >= 1 and sum(c.isalpha() for c in t) >= 2:
            return "int"
    if DE.match(t) and sum(c.isdigit() for c in t) >= 1:
        return "int"
    if CN.match(t):
        d = sum(c.isdigit() for c in t)
        if d >= 4:
            return "int"
    if GENERIC.match(t):
        letters = sum(c.isalpha() for c in t)
        digits = sum(c.isdigit() for c in t)
        if letters >= 2 and digits >= 1:
            return "int"
    return "none"


def is_valid_intl_plate(text: str) -> bool:
    """True for Indian OR international reads — the universal gate."""
    return plate_region(text) in ("in", "int")
