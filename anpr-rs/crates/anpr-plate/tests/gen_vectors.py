#!/usr/bin/env python3
"""Generate ``vectors.json``, the parity corpus of the ``anpr-plate`` crate.

The Rust crate ports ``anpr/postprocess.py``. This script imports that ORIGINAL module
from the repository root (``../../..`` from the crate, i.e. four levels above this file)
and records what it returns for

* EVERY OCR label from every label file found in the project (``datasets/ocr_plates/labels.txt``,
  ``datasets/ocr_data/``, the older lists in ``_archive/old_ocr_labels/``, review TSVs in
  ``_archive/old_reviews/``, ...): "path<TAB>label" lines, "path label" lines and TSVs with a header.
  They are stored compactly in ``labels`` (see below) so all of them fit in the file; a
  sample stratified per plate shape and format family is also recorded in ``single``
  and seeds the mutations below;
* real OCR mistakes: ``pred`` strings that differ from ``gt`` in the evaluation dumps,
  sampled the same way;
* mutated variants: confusable swaps (O/0, I/1, S/5, B/8, Z/2, G/6, D/0, A/4, T/7 ...),
  lower/mixed case, separators ("KA 05-MN 1234"), two-row layouts, truncation,
  duplicated / dropped / transposed characters, junk prefixes and suffixes, and Unicode
  that Python's ``str.upper`` / ``str.isspace`` treat specially;
* synthetic plates of every regex family (STD, BH, TC, TEMP, BHTC, TEMP2, MIL, DIPLO,
  legacy) with letters in digit slots, so each ``format_correct`` repair branch runs;
* grouped reads for ``majority_vote``: ties, quorum, regex preference, empty reads;
* every Unicode scalar value: ``normalise`` works one code point at a time (``str.upper``
  has no context-dependent uppercase rules, ``strip`` only removes whitespace, which never
  uppercases to ASCII), so its result on each single code point determines it on every
  string. ``chars`` lists the code points with a non-empty result, ``whitespace`` the
  ones ``str.strip`` removes (``majority_vote`` skips reads made only of those).

Output (``format`` 2), one case (or a short run of labels / code points) per line::

    {"format":2,
    "meta":{...},
    "single":[
    [input, normalise, is_valid, format_correct_text, format_correct_changed, is_valid(corrected)],
    ...],
    "vote":[
    [reads, min_agree, use_regex, text_or_null, votes],
    ...],
    "labels":{
    "valid":[label, ...],      # normalise(l) == l, valid, format_correct(l) == (l, False)
    "invalid":[label, ...],    # normalise(l) == l, invalid, format_correct(l) == (l, False)
    "other":[<single row>, ...]},
    "chars":[[code_point, normalise(chr(code_point))], ...],
    "whitespace":[code_point, ...]}

``single`` + ``vote`` stay within MAX_CASES; the label and code point sections are not
counted there (the project has more unique labels than that cap), only the total file
size is capped (MAX_BYTES).

Usage::

    python crates/anpr-plate/tests/gen_vectors.py           # rewrite tests/vectors.json
    python crates/anpr-plate/tests/gen_vectors.py --check   # exit 1 if it is out of date

Only the Python standard library is needed. The output is deterministic for a given seed,
reference module and set of label files.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import random
import string
import sys
import types
import unicodedata
from pathlib import Path
from typing import Callable, Iterable, Iterator

FORMAT_VERSION = 2
DEFAULT_SEED = 20261222
MAX_CASES = 20_000  # single + vote cases
MAX_BYTES = 3 * 1024 * 1024
MAX_LABEL_LEN = 64
MAX_CODE_POINT = 0x10FFFF
SURROGATES = range(0xD800, 0xE000)  # not Unicode scalar values (no Rust char, no UTF-8)
PER_LINE = 20  # labels / code points per line in the compact sections
# Top-level keys holding cases (``--check`` compares these; ``meta`` may differ).
CASE_SECTIONS = ("format", "single", "vote", "labels", "chars", "whitespace")

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "vectors.json"
REPO_ROOT = HERE.parents[3]  # tests -> anpr-plate -> crates -> anpr-rs -> repository root

# Label files (globs relative to the repository root).
LABEL_SOURCES = (
    "datasets/ocr_plates/labels.txt",
    "_archive/old_ocr_labels/ocr training dataset/*_labels.txt",
    "datasets/ocr_data/*.txt",
    "datasets/ocr_data/*/labels.txt",
    "_archive/old_ocr_labels/ocr_data2/*.txt",
    "_archive/old_ocr_labels/ocr_data3/*.txt",
    "_archive/old_ocr_labels/ocr_cycle*/*.txt",
    "_archive/old_ocr_labels/ocr_univ/*.txt",
    "_archive/old_ocr_labels/ocr_intl/*.txt",
    "_archive/old_reviews/review_data/*.tsv",
)
# Evaluation dumps holding {"gt": ..., "pred": ...} records (any nesting).
PREDICTION_SOURCES = (
    "_archive/results/ocr_eval_*.json",
    "_archive/old_reviews/review_data/eval_*.json",
    "_archive/old_reviews/review_data/ab_r*_results.json",
)
HEADER_PATH_COLUMNS = {"image", "path", "name", "file", "filename", "img"}
HEADER_LABEL_COLUMNS = ("label", "final_label", "gt", "pred", "text", "plate")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")

# Budgets (single cases + vote cases must stay <= MAX_CASES).
BUDGET_LABELS = 5_000
BUDGET_PREDICTIONS = 2_500
BUDGET_MUTATIONS = 7_000
BUDGET_SYNTHETIC = 1_800
BUDGET_VOTES = 2_600
PER_KEY = 12

# Characters whose Python str.upper() contains ASCII letters (Unicode 14 has exactly these).
UPPER_TO_ASCII = "ßıŉſǰẖẗẘẙẚﬀﬁﬂﬃﬄﬅﬆ"
# Python whitespace (str.isspace) incl. U+001C..U+001F, which Rust's is_whitespace lacks.
PY_WHITESPACE = (
    "\t\n\x0b\x0c\r\x1c\x1d\x1e\x1f \x85\xa0"
    "\u1680\u2000\u2007\u200a\u2028\u2029\u202f\u205f\u3000"
)
UNICODE_JUNK = (
    UPPER_TO_ASCII
    + "ＡＫ０５३٣éÉİǅ\u212a\u212b\u0301\u0331\u200b\u200d\ufeff\u00ad₹↑·•–—"
    + "\U0001f697\U0001f600\x00\x07\x7f\u00b2\u2460"
)
SEPARATORS = (" ", "-", ".", " - ", "  ", "\t", "\n", "\r\n", "/", "_", "·", "|", ":",
              "\u00a0", "\u3000", "\x1c", "\u2028", ",")
JUNK_AFFIXES = ("IND", "IND ", " IN", "|", "*", "#", "..", "(", ")", "[", "]", "'", '"', "~",
                "<", ">", "=", "!", "?", "@", "🇮🇳")
SWAPS = {
    "0": "ODQ", "O": "0DQ", "D": "0O", "Q": "0O",
    "1": "ILT", "I": "1L", "L": "1I", "T": "17",
    "2": "Z", "Z": "2", "5": "S", "S": "5", "6": "G", "G": "6",
    "8": "B", "B": "8", "4": "A", "A": "4", "7": "T",
}
FAMILIES = ("STD", "BH", "TC", "TEMP", "BHTC", "TEMP2", "MIL", "DIPLO")


def load_reference(root: Path):
    """Import ``anpr.postprocess`` from ``root`` without running ``anpr/__init__.py``.

    The package ``__init__`` pulls in the whole ML stack (OpenCV, ONNX Runtime, ...);
    ``postprocess.py`` itself only needs ``re`` and ``collections``.
    """
    source = root / "anpr" / "postprocess.py"
    if not source.is_file():
        raise SystemExit(f"reference implementation not found: {source}")
    sys.path.insert(0, str(root))
    if "anpr" not in sys.modules:
        package = types.ModuleType("anpr")
        package.__path__ = [str(root / "anpr")]  # namespace-style: __init__ is not executed
        sys.modules["anpr"] = package
    module = importlib.import_module("anpr.postprocess")
    loaded = Path(module.__file__).resolve()
    if loaded != source.resolve():
        raise SystemExit(f"imported {loaded}, expected {source}")
    return module, source


# ----------------------------------------------------------------------------- sources

def _files(root: Path, patterns: Iterable[str]) -> list[Path]:
    found: dict[Path, None] = {}
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            if path.is_file():
                found.setdefault(path, None)
    return list(found)


def read_label_file(path: Path) -> list[str]:
    """Labels of one file: "path<TAB>label", "path label" or a TSV with a header row."""
    labels: list[str] = []
    label_columns: list[int] | None = None
    with path.open(encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle):
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            fields = line.split("\t")
            if number == 0 and fields[0].strip().lower() in HEADER_PATH_COLUMNS:
                names = [f.strip().lower() for f in fields]
                label_columns = [i for i, n in enumerate(names) if n in HEADER_LABEL_COLUMNS]
                continue
            if label_columns is not None:
                labels.extend(fields[i] for i in label_columns if i < len(fields))
            elif len(fields) >= 2:
                labels.append(fields[1])
            else:
                parts = line.rsplit(None, 1)
                if len(parts) == 2 and parts[0].lower().endswith(IMAGE_SUFFIXES):
                    labels.append(parts[1])
    return [label for label in labels if label and len(label) <= MAX_LABEL_LEN]


def _gt_pred_pairs(node) -> Iterator[tuple[str, str]]:
    if isinstance(node, dict):
        gt, pred = node.get("gt"), node.get("pred")
        if isinstance(gt, str) and isinstance(pred, str):
            yield gt, pred
        else:
            for value in node.values():
                yield from _gt_pred_pairs(value)
    elif isinstance(node, list):
        for value in node:
            yield from _gt_pred_pairs(value)


def read_predictions(path: Path) -> list[tuple[str, str]]:
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as err:
        print(f"  skipping {path.name}: {err}", file=sys.stderr)
        return []
    return [(g, p) for g, p in _gt_pred_pairs(data)
            if g != p and len(g) <= MAX_LABEL_LEN and len(p) <= MAX_LABEL_LEN]


# --------------------------------------------------------------------------- sampling

def plate_key(pp, raw: str) -> tuple[str, str, bool]:
    """Stratification key: (shape of the normalised text, family, raw != normalised)."""
    text = pp.normalise(raw)
    shape = "".join("9" if c.isdigit() else "A" for c in text)
    family = next((name for name in FAMILIES if getattr(pp, name).match(text)), None)
    if family is None:
        family = "legacy" if pp.is_valid_indian_plate(text) else "none"
    return shape, family, text != raw


def stratified(items: list[str], key: Callable[[str], tuple], budget: int,
               rng: random.Random) -> list[str]:
    """Round-robin over keys (up to PER_KEY each), then fill the budget at random."""
    buckets: dict[tuple, list[str]] = {}
    for item in items:
        buckets.setdefault(key(item), []).append(item)
    keys = sorted(buckets)
    for k in keys:
        rng.shuffle(buckets[k])
    chosen: list[str] = []
    for round_ in range(PER_KEY):
        for k in keys:
            if round_ < len(buckets[k]) and len(chosen) < budget:
                chosen.append(buckets[k][round_])
    rest = [item for k in keys for item in buckets[k][PER_KEY:]]
    rng.shuffle(rest)
    chosen.extend(rest[: max(0, budget - len(chosen))])
    return chosen


# -------------------------------------------------------------------------- mutations

def m_confusable(s: str, rng: random.Random) -> str:
    slots = [i for i, c in enumerate(s) if c.upper() in SWAPS]
    if not slots:
        return s
    chars = list(s)
    for i in rng.sample(slots, k=min(len(slots), rng.choice((1, 1, 1, 2, 2, 3)))):
        chars[i] = rng.choice(SWAPS[chars[i].upper()])
    return "".join(chars)


def m_case(s: str, rng: random.Random) -> str:
    if rng.random() < 0.5:
        return s.lower()
    return "".join(c.lower() if rng.random() < 0.5 else c for c in s)


def m_separators(s: str, rng: random.Random) -> str:
    if len(s) < 2:
        return s + rng.choice(SEPARATORS)
    # Prefer letter/digit boundaries ("KA 05-MN 1234"), sometimes anywhere.
    bounds = [i for i in range(1, len(s)) if s[i - 1].isdigit() != s[i].isdigit()]
    if not bounds or rng.random() < 0.3:
        bounds = list(range(1, len(s)))
    picks = sorted(rng.sample(bounds, k=min(len(bounds), rng.randint(1, 3))), reverse=True)
    for i in picks:
        s = s[:i] + rng.choice(SEPARATORS) + s[i:]
    return s


def m_two_row(s: str, rng: random.Random) -> str:
    if len(s) < 4:
        return s
    k = rng.randint(2, len(s) - 2)
    return s[:k] + rng.choice(("\n", "\r\n", " \n", "\n\n", "\u2028")) + s[k:]


def m_truncate(s: str, rng: random.Random) -> str:
    n = rng.randint(1, min(3, max(1, len(s) - 1)))
    return s[n:] if rng.random() < 0.5 else s[:-n]


def m_duplicate(s: str, rng: random.Random) -> str:
    if not s:
        return s
    i = rng.randrange(len(s))
    return s[: i + 1] + s[i] + s[i + 1:]


def m_drop(s: str, rng: random.Random) -> str:
    if len(s) < 2:
        return s
    i = rng.randrange(len(s))
    return s[:i] + s[i + 1:]


def m_transpose(s: str, rng: random.Random) -> str:
    if len(s) < 2:
        return s
    i = rng.randrange(len(s) - 1)
    return s[:i] + s[i + 1] + s[i] + s[i + 2:]


def m_replace(s: str, rng: random.Random) -> str:
    if not s:
        return s
    i = rng.randrange(len(s))
    return s[:i] + rng.choice(string.ascii_uppercase + string.digits) + s[i + 1:]


def m_junk(s: str, rng: random.Random) -> str:
    affix = rng.choice(JUNK_AFFIXES + tuple(string.ascii_uppercase + string.digits))
    return affix + s if rng.random() < 0.5 else s + affix


def m_unicode(s: str, rng: random.Random) -> str:
    i = rng.randint(0, len(s))
    return s[:i] + rng.choice(UNICODE_JUNK) + s[i:]


def m_whitespace(s: str, rng: random.Random) -> str:
    pad = "".join(rng.choice(PY_WHITESPACE) for _ in range(rng.randint(1, 3)))
    return pad + s if rng.random() < 0.5 else s + pad


MUTATIONS = (
    m_confusable, m_confusable, m_confusable, m_case, m_separators, m_separators,
    m_two_row, m_truncate, m_duplicate, m_drop, m_transpose, m_replace, m_junk,
    m_unicode, m_whitespace,
)


def mutate(s: str, rng: random.Random) -> str:
    for op in rng.sample(MUTATIONS, k=rng.choice((1, 1, 2, 2, 3))):
        s = op(s, rng)
    return s


# -------------------------------------------------------------------------- synthesis

def synthetic(pp, rng: random.Random, budget: int) -> list[str]:
    """Random instances of every family, half of them with junk in digit slots."""
    states = sorted(pp.STATES)
    letters, digits = string.ascii_uppercase, string.digits

    def L(n: int) -> str:
        return "".join(rng.choice(letters) for _ in range(n))

    def D(n: int) -> str:
        return "".join(rng.choice(digits) for _ in range(n))

    def head() -> str:
        return rng.choice(states) if rng.random() < 0.9 else L(2)

    makers = {
        "std": lambda: head() + D(2) + L(rng.randint(1, 3)) + D(4),
        "std_tc_bh": lambda: head() + D(2) + rng.choice(("TC", "BH")) + D(4),
        "bh": lambda: D(2) + "BH" + D(4) + L(rng.randint(1, 2)),
        "tc": lambda: head() + D(2) + "TC" + D(rng.randint(1, 4)) + L(rng.randint(0, 1)),
        "temp": lambda: "T" + D(4) + head() + D(rng.randint(3, 4)) + L(rng.randint(1, 2)),
        "bhtc": lambda: D(2) + "BH" + D(4) + "TC",
        "temp2": lambda: head() + D(2) + L(1) + "TEMP" + D(rng.randint(3, 4)),
        "mil": lambda: D(2) + L(1) + D(rng.randint(5, 6)) + L(1),
        "diplo": lambda: D(rng.randint(2, 3)) + rng.choice(("CD", "CC", "UN")) + D(rng.randint(1, 4))
        + L(rng.randint(0, 1)),
        "legacy": lambda: head() + D(rng.randint(0, 2)) + L(rng.randint(0, 3)) + D(4),
        "short": lambda: head() + D(rng.randint(0, 4)),
    }
    confusable_letters = "OQDILTSBZA"
    out: list[str] = []
    names = sorted(makers)
    while len(out) < budget:
        name = names[len(out) % len(names)]
        text = makers[name]()
        roll = rng.random()
        if roll < 0.45:  # letters in digit slots: exercises the repair branches
            chars = list(text)
            slots = [i for i, c in enumerate(chars) if c.isdigit()]
            for i in rng.sample(slots, k=min(len(slots), rng.randint(1, 3))):
                chars[i] = rng.choice(confusable_letters if rng.random() < 0.85 else "EKXUW")
            text = "".join(chars)
        elif roll < 0.6:  # digits in letter slots: must never be repaired
            chars = list(text)
            slots = [i for i, c in enumerate(chars) if c.isalpha()]
            if slots:
                i = rng.choice(slots)
                chars[i] = rng.choice("0185264")
            text = "".join(chars)
        elif roll < 0.75:
            text = mutate(text, rng)
        out.append(text)
    return out


def handcrafted() -> list[str]:
    """Edge cases worth pinning explicitly."""
    cases = [
        "", " ", "\t\n", "\r\n", "\x1c\x1d\x1e\x1f", "\u3000", "\u200b", "\ufeff", "---", "...",
        "\x00", "IND", "TERRANO", "blur", "Devanagri",
        # reference docstring / comments
        "KA05MN1234", "21BH2345AA", "MH20TC744A", "PB20TC2168", "TN19TC91", "TN19TC9",
        "T1026HR4321A", "25BH9465TC", "KL39PTEMP7834", "26A123456X", "77CD01", "105UN123",
        "HR26BR9044", "HR268R9044", "KA 05 MN 1234", "KA\n05\nMN\n1234", "ka05mn1234",
        # overlapping and boundary layouts
        "MH20TC1234", "KA05BH1234", "BH01AB1234", "22BH1234AB", "25BH9465TX", "XX20TC1234",
        "KA1234", "KA123", "KA12", "K", "KA", "1234", "DL3CAB1234", "MH4705851", "LA020749",
        "T1026XX4321A", "T1026HR432AB", "T1026HR43AB", "TS07HM2684", "TG07HM2684",
        # repair branches and their regex group splits (lazy TC serial, greedy TEMP serial)
        "KAO5MN1234", "KA05MNI2S4", "KAO5MN12E4", "XXO5MN1234", "21BHZ345AA", "2IBHZ345AA",
        "MH2OTC744A", "MH20TCO7", "MH2OTC74AB", "MH2OTCO", "MH2OTCOA", "MH2OTC7O4AB",
        "MH20TCA", "MH20TCAB", "MH20TC12345", "T1O26HR4321A", "T1O26HR432AB", "T1O26HR432A",
        "T1O26HR43A", "TIO26HRS32A", "T1026HRB32", "KA05MNZ234", "KAOSMNI234", "DLO1CABI234",
        "MHI2ABI2E4", "MH12AB1234\n", "\nMH12AB1234", "MH12AB1234\x1c",
        # regular numbers that a repair would turn into another car's number, and their neighbours
        "DL3SBS9880", "DL3SBS988", "DL3SBS98B0", "DL3SG5928", "DL0SBS9880", "GJ1AX3162", "GJ1OX3162", "GJ1BKB1775",
        "MH04CZ862", "MH04OZ862", "MH04CZB62", "NL06AGZ623", "NLO6AGZ623", "MH0AZ1084", "KL1LS2629", "XX1AX3162",
        "MHO4CZ862", "MHI4TC206AN", "MHO4CZB62", "MH14TC206AN", "MH14TC2O6AN", "MH14TCD204", "MH14TCI204", "MH14TCDZ04", "MHI4TCD204", "MH14TC206ANX",
    ]
    for c in UPPER_TO_ASCII:  # Python full-case uppercasing
        cases += [c, "ka" + c + "05mn1234", c + c, "KA05MN" + c + "1234", "T1026" + c + "HR4321A"]
    for c in UNICODE_JUNK:
        cases.append("KA05" + c + "MN1234")
    for c in PY_WHITESPACE:
        cases += [c, c + "KA05MN1234" + c]
    return cases


# ------------------------------------------------------------------------------ votes

def vote_cases(rng: random.Random, labels: list[str], pairs: list[tuple[str, str]],
               budget: int) -> list[tuple[list[str], int, bool]]:
    empties = ["", " ", "\t", "\x1c", "\u3000", "---", "\u200b", ".", "\n\n"]
    cases: list[tuple[list[str], int, bool]] = [
        ([], 2, True), ([], 0, False), ([""], 1, True), (["   "], 2, False),
        (["---", "---", "KA05MN1234"], 2, True), (["\u200b", "KA05MN1234"], 1, True),
        (["\x1c", "KA05MN1234"], 2, True), (["XX1", "KA05MN1234"], 2, True),
        (["XX1", "KA05MN1234"], 2, False), (["B1", "A1"], 1, True), (["A1", "B1", "B1", "A1"], 1, False),
    ]
    while len(cases) < budget:
        if pairs and rng.random() < 0.5:
            truth, wrong = rng.choice(pairs)
        else:
            truth = rng.choice(labels)
            wrong = mutate(truth, rng)
        other = mutate(truth, rng)
        pattern = rng.randrange(12)
        if pattern == 0:
            reads = [truth]
        elif pattern == 1:
            reads = [truth, wrong]  # 1-1 tie: first seen
        elif pattern == 2:
            reads = [wrong, truth]
        elif pattern == 3:
            reads = [truth, truth, wrong]
        elif pattern == 4:
            reads = [wrong, wrong, truth]
        elif pattern == 5:
            reads = [wrong, other, truth]
        elif pattern == 6:
            reads = [truth, wrong, wrong, truth]  # 2-2 tie
        elif pattern == 7:
            reads = [rng.choice(empties), truth, rng.choice(empties), wrong]
        elif pattern == 8:
            reads = [rng.choice(empties) for _ in range(rng.randint(1, 3))]
        elif pattern == 9:
            reads = [mutate(truth, rng) for _ in range(rng.randint(2, 6))]
        elif pattern == 10:
            reads = [rng.choice((truth, wrong, other, rng.choice(empties))) for _ in range(rng.randint(1, 8))]
        else:
            reads = [rng.choice(labels) for _ in range(rng.randint(2, 4))]
        cases.append((reads, rng.choice((0, 1, 2, 2, 2, 3, 4)), rng.random() < 0.75))
    return cases


# ----------------------------------------------------------------------------- output

def record_single(pp, text: str) -> list:
    corrected, changed = pp.format_correct(text)
    return [text, pp.normalise(text), bool(pp.is_valid_indian_plate(text)), corrected,
            bool(changed), bool(pp.is_valid_indian_plate(corrected))]


def record_vote(pp, reads: list[str], min_agree: int, use_regex: bool) -> list:
    text, votes = pp.majority_vote(list(reads), min_agree, use_regex)
    return [list(reads), min_agree, use_regex, text, votes]


def label_cases(pp, labels: list[str]) -> dict[str, list]:
    """Every label, compactly: most labels are normalised text that ``format_correct``
    leaves alone, so only the label itself and its validity need storing."""
    valid: list[str] = []
    invalid: list[str] = []
    other: list[list] = []
    for label in labels:
        row = record_single(pp, label)
        _, normalised, is_valid, corrected, changed, _ = row
        if normalised == label and corrected == label and not changed:
            (valid if is_valid else invalid).append(label)
        else:
            other.append(row)
    return {"valid": valid, "invalid": invalid, "other": other}


def code_points() -> Iterator[int]:
    """Every Unicode scalar value."""
    return (cp for cp in range(MAX_CODE_POINT + 1) if cp not in SURROGATES)


def char_cases(pp) -> list[list]:
    """``[code point, normalise(chr(code point))]`` for every non-empty result."""
    return [[cp, out] for cp in code_points() if (out := pp.normalise(chr(cp)))]


def whitespace_cases() -> list[int]:
    """Code points that ``str.strip`` removes, i.e. that ``majority_vote`` treats as an
    empty read (``if r and r.strip()``)."""
    return [cp for cp in code_points() if not chr(cp).strip()]


def render(meta: dict, singles: list[list], votes: list[list], labels: dict[str, list],
           chars: list[list], whitespace: list[int]) -> str:
    def row(case) -> str:
        return json.dumps(case, ensure_ascii=False, separators=(",", ":"))

    def rows(cases: list) -> str:  # one case per line
        return ",\n".join(row(c) for c in cases)

    def runs(items: list) -> str:  # PER_LINE items per line
        return ",\n".join(",".join(row(x) for x in items[i:i + PER_LINE])
                          for i in range(0, len(items), PER_LINE))

    parts = [
        '{"format":%d,' % FORMAT_VERSION,
        '"meta":' + json.dumps(meta, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + ",",
        '"single":[', rows(singles), '],',
        '"vote":[', rows(votes), '],',
        '"labels":{',
        '"valid":[', runs(labels["valid"]), '],',
        '"invalid":[', runs(labels["invalid"]), '],',
        '"other":[', rows(labels["other"]), ']},',
        '"chars":[', runs(chars), '],',
        '"whitespace":[', runs(whitespace), ']}',
    ]
    return "\n".join(parts) + "\n"


def build(seed: int) -> str:
    pp, reference = load_reference(REPO_ROOT)
    rng = random.Random(seed)
    sources: dict[str, int] = {}

    labels: dict[str, None] = {}
    for path in _files(REPO_ROOT, LABEL_SOURCES):
        found = read_label_file(path)
        sources[path.relative_to(REPO_ROOT).as_posix()] = len(found)
        for label in found:
            labels.setdefault(label, None)
    pairs: dict[tuple[str, str], None] = {}
    for path in _files(REPO_ROOT, PREDICTION_SOURCES):
        found_pairs = read_predictions(path)
        sources[path.relative_to(REPO_ROOT).as_posix()] = len(found_pairs)
        for pair in found_pairs:
            pairs.setdefault(pair, None)
    if not labels:
        raise SystemExit(f"no OCR labels found under {REPO_ROOT}")

    unique_labels = sorted(labels)
    pair_list = sorted(pairs)
    predictions = sorted({p for _, p in pair_list})
    key = lambda s: plate_key(pp, s)  # noqa: E731

    inputs: dict[str, None] = {}
    for text in handcrafted():
        inputs.setdefault(text, None)
    for text in synthetic(pp, rng, BUDGET_SYNTHETIC):
        inputs.setdefault(text, None)
    base_labels = stratified(unique_labels, key, BUDGET_LABELS, rng)
    for text in base_labels:
        inputs.setdefault(text, None)
    base_predictions = stratified(predictions, key, BUDGET_PREDICTIONS, rng) if predictions else []
    for text in base_predictions:
        inputs.setdefault(text, None)
    seeds = base_labels + base_predictions
    target = len(inputs) + BUDGET_MUTATIONS
    attempts = 0
    while len(inputs) < target and attempts < BUDGET_MUTATIONS * 20:
        attempts += 1
        inputs.setdefault(mutate(rng.choice(seeds), rng), None)

    singles = [record_single(pp, text) for text in inputs]
    votes = [record_vote(pp, *case) for case in vote_cases(rng, unique_labels, pair_list, BUDGET_VOTES)]
    # Deterministic and RNG-free, so the sections above do not depend on them.
    labels_by_kind = label_cases(pp, unique_labels)
    chars = char_cases(pp)
    whitespace = whitespace_cases()

    meta = {
        "generator": "crates/anpr-plate/tests/gen_vectors.py",
        "reference": reference.relative_to(REPO_ROOT).as_posix(),
        "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
        "python": "%d.%d" % sys.version_info[:2],
        "unicodedata": unicodedata.unidata_version,
        "seed": seed,
        "counts": {"single": len(singles), "vote": len(votes), "labels_seen": len(unique_labels),
                   "labels": {kind: len(cases) for kind, cases in labels_by_kind.items()},
                   "chars": len(chars), "whitespace": len(whitespace),
                   "ocr_error_pairs_seen": len(pair_list)},
        "sources": sources,
    }
    text = render(meta, singles, votes, labels_by_kind, chars, whitespace)

    total = len(singles) + len(votes)
    size = len(text.encode("utf-8"))  # also proves the text is valid UTF-8 (no surrogates)
    if total > MAX_CASES:
        raise SystemExit(f"{total} single + vote cases exceed the cap of {MAX_CASES}")
    if size >= MAX_BYTES:
        raise SystemExit(f"{size} bytes exceed the cap of {MAX_BYTES} ({len(unique_labels)} "
                         f"labels); raise MAX_BYTES or trim the sampled budgets")
    json.loads(text)  # round-trip sanity check
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true",
                        help="do not write; exit 1 if the cases in --output differ")
    args = parser.parse_args()

    text = build(args.seed)
    fresh = json.loads(text)
    if args.check:
        try:
            current = json.loads(args.output.read_text(encoding="utf-8"))
        except (OSError, ValueError) as err:
            print(f"cannot read {args.output}: {err}", file=sys.stderr)
            return 1
        same = all(current.get(k) == fresh[k] for k in CASE_SECTIONS)
        print(f"{args.output}: {'up to date' if same else 'OUT OF DATE - rerun without --check'}")
        return 0 if same else 1

    args.output.write_text(text, encoding="utf-8", newline="\n")
    counts = fresh["meta"]["counts"]
    print(f"wrote {args.output} ({len(text.encode('utf-8'))} bytes): "
          f"{counts['single']} single + {counts['vote']} vote cases, "
          f"all {counts['labels_seen']} labels, {counts['ocr_error_pairs_seen']} OCR error pairs seen, "
          f"{counts['chars']} + {counts['whitespace']} code point cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
