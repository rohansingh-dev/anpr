"""Indian plate normalisation + validation + temporal voting.

Covers: standard `KA05MN1234`, BH `21BH2345AA`, trade-certificate /
dealer-temp `MH20TC744A`, T-series temp `T1026HR4321A`, military
`26A123456X` (broad-arrow stripped), diplomatic `77CD01`, old formats
via state-head + 4-digit-tail fallback, 2-row bike plates (whitespace
collapsed), common confusions 0/O, 1/I, 5/S, 8/B.
"""
from __future__ import annotations
import re
from collections import Counter

STATES = {"AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ",
          "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN",
          "MP", "MZ", "NL", "OD", "OR", "PB", "PY", "RJ", "SK", "TG", "TN",
          "TR", "TS", "UK", "UP", "WB", "AN", "BH"}

STD = re.compile(r"^[A-Z]{2}\d{2}[A-Z]{1,3}\d{4}$")
BH = re.compile(r"^\d{2}BH\d{4}[A-Z]{1,2}$")
# Trade-certificate / dealer temporary: MH20TC744A, PB20TC2168
# TC-series also allows short/fancy serials: TN19TC91, TN19TC9
TC = re.compile(r"^[A-Z]{2}\d{2}TC\d{1,4}[A-Z]?$")
# T-series temporary: T1026HR4321A = T + MMYY + state + serial + series
TEMP = re.compile(r"^T\d{4}[A-Z]{2}\d{3,4}[A-Z]{1,2}$")
# BH trade variant seen in training data: 25BH9465TC
BHTC = re.compile(r"^\d{2}BH\d{4}TC$")
# Kerala-style trade-temp with TEMP infix: KL39PTEMP7834
TEMP2 = re.compile(r"^[A-Z]{2}\d{2}[A-Z]TEMP\d{3,4}$")
# Military (broad-arrow stripped by normalise): 26A123456X
MIL = re.compile(r"^\d{2}[A-Z]\d{5,6}[A-Z]$")
# Diplomatic / consular / UN: 77CD01, 105UN123
DIPLO = re.compile(r"^\d{2,3}(CD|CC|UN)\d{1,4}[A-Z]?$")

# Regular numbers that a repair would turn into another car's number (I and O are not given out as series letters):
# one-digit district, with the category letter of Delhi (DL3SBS9880 is a scooter, not DL35BS9880) or old (GJ1AX3162) ...
ONE_DIGIT = re.compile(r"^(DL[1-9][A-HJ-NP-Z]{1,3}|[A-Z]{2}[1-9][A-HJ-NP-Z]{1,2})\d{4}$")
# ... a serial of three digits (MH04CZ862 is not MH04C2862; NL06AGZ623 is one digit short, not NL06AG2623) ...
THREE_DIGITS = re.compile(r"^([A-Z]{2}\d{2}[A-HJ-NP-Z]{2,3}|DL[1-9][A-HJ-NP-Z]{3})\d{3}$")
# ... and trade plates with a letter before the number or two behind it (MH14TCD204, MH14TC206AN).
# The last two groups are not valid here, so they are reported as uncertain.
TRADE = re.compile(r"^[A-Z]{2}\d{2}TC([A-HJ-NP-Z]\d{1,4}|\d{1,4}[A-Z]{2})$")

CONFUSE_DIGITS = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "T": "1",
                   "S": "5", "B": "8", "Z": "2", "A": "4"}


def normalise(raw: str) -> str:
    """Lossless: strip separators/whitespace, uppercase. NO character
    rewriting — the old global B->8 / O->0 map corrupted correct reads
    (HR26BR9044 -> HR268R9044). Corrections happen only in format_correct(),
    and only inside digit slots of an otherwise-valid format."""
    return re.sub(r"[^A-Za-z0-9]", "", raw.strip().upper())


def format_correct(text: str):
    """Try STD/BH patterns; fix confusable chars ONLY in digit slots.
    Returns (corrected_text, changed: bool). Never touches letter zones."""
    t = normalise(text)
    m = re.match(r"^([A-Z]{2})(\d{2})([A-Z]{1,3})(\d{4})$", t)
    if m and m.group(1) in STATES:
        return t, False  # already valid, nothing to fix
    m = re.match(r"^(\d{2})BH(\d{4})([A-Z]{1,2})$", t)
    if m:
        return t, False
    if TC.match(t) and t[:2] in STATES:
        return t, False  # already valid, nothing to fix
    if TEMP.match(t) and t[5:7] in STATES:
        return t, False
    if BHTC.match(t) or MIL.match(t) or DIPLO.match(t):
        return t, False
    u = t[:2] + "".join(CONFUSE_DIGITS.get(c, c) for c in t[2:4]) + t[4:]  # a slip in the district leaves the rest what it is
    if (ONE_DIGIT.match(t) or THREE_DIGITS.match(u) or TRADE.match(u)) and t[:2] in STATES:
        return t, False
    # STD with junk in digit zones: repair digits only
    m = re.match(r"^([A-Z]{2})([A-Z0-9]{2})([A-Z]{1,3})([A-Z0-9]{4})$", t)
    if m and m.group(1) in STATES and m.group(3) not in ("TC", "BH"):
        fixed = (m.group(1) + "".join(CONFUSE_DIGITS.get(c, c) for c in m.group(2)) +
                 m.group(3) + "".join(CONFUSE_DIGITS.get(c, c) for c in m.group(4)))
        if STD.match(fixed):
            return fixed, True
    m = re.match(r"^(\d{2})BH([A-Z0-9]{4})([A-Z]{1,2})$", t)
    if m:
        fixed = m.group(1) + "BH" + "".join(CONFUSE_DIGITS.get(c, c) for c in m.group(2)) + m.group(3)
        if BH.match(fixed):
            return fixed, True
    # TC trade-temp with junk in digit zones: repair digits only
    m = re.match(r"^([A-Z]{2})([A-Z0-9]{2})TC([A-Z0-9]{1,4}?)([A-Z]?)$", t)
    if m and m.group(1) in STATES:
        fixed = (m.group(1) + "".join(CONFUSE_DIGITS.get(c, c) for c in m.group(2)) +
                 "TC" + "".join(CONFUSE_DIGITS.get(c, c) for c in m.group(3)) + m.group(4))
        if TC.match(fixed):
            return fixed, True
    # T-series temp with junk in digit zones
    m = re.match(r"^T([A-Z0-9]{4})([A-Z]{2})([A-Z0-9]{3,4})([A-Z]{1,2})$", t)
    if m and m.group(2) in STATES:
        fixed = ("T" + "".join(CONFUSE_DIGITS.get(c, c) for c in m.group(1)) +
                 m.group(2) + "".join(CONFUSE_DIGITS.get(c, c) for c in m.group(3)) + m.group(4))
        if TEMP.match(fixed):
            return fixed, True
    return t, False


def is_valid_indian_plate(text: str) -> bool:
    t = normalise(text)
    if STD.match(t) and t[:2] in STATES:
        return True
    if BH.match(t):
        return True
    if TC.match(t) and t[:2] in STATES:
        return True
    if TEMP.match(t) and t[5:7] in STATES:
        return True
    if BHTC.match(t):
        return True
    if TEMP2.match(t) and t[:2] in STATES:
        return True
    if MIL.match(t):
        return True
    if DIPLO.match(t):
        return True
    # old / odd formats: still needs state head + 4-digit tail
    return t[:2] in STATES and t[-4:].isdigit()


def majority_vote(reads, min_agree: int = 2, use_regex: bool = True):
    """Return (best, votes). Prefers regex-valid strings on ties."""
    if not reads:
        return None, 0
    normed = [normalise(r) for r in reads if r and r.strip()]
    if not normed:
        return None, 0
    cnt = Counter(normed)
    best, votes = cnt.most_common(1)[0]
    if use_regex and votes < min_agree:
        for cand, v in cnt.most_common():
            if is_valid_indian_plate(cand):
                return cand, v
    return best, votes
