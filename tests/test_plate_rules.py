"""anpr/postprocess.py: which readings are repaired and which are left alone. The Rust copy is compared with this module
by anpr-rs/crates/anpr-plate/tests (run gen_vectors.py there after a change here)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anpr.postprocess import format_correct, is_valid_indian_plate


@pytest.mark.parametrize("text, valid", [
    ("DL3SBS9880", True), ("DL8SNA6912", True), ("DL3SG5928", True), ("DL1LXZ0767", True),  # Delhi: S = two-wheeler, L = goods
    ("GJ1AX3162", True), ("GJ5BH7269", True), ("GJ1KL5960", True),  # old numbers with a one-digit district
    ("MH04CZ862", False), ("GJ01KD880", False),  # three digits: right, but reported as uncertain
    ("NL06AGZ623", False), ("DL3SBS988", False),  # one digit short: another car's number would be worse than none
    ("MHO4CZ862", False), ("MHI4TC206AN", False),  # the same with a slip in the district
    ("MH14TC206AN", False), ("MH14TCD204", False), ("MH20TC744A", True), ("PB20TC2168", True),  # trade plates
])
def test_regular_numbers_are_never_turned_into_other_ones(text, valid):
    assert format_correct(text) == (text, False) and is_valid_indian_plate(text) is valid


@pytest.mark.parametrize("read, repaired", [
    ("KAO5MN1Z34", "KA05MN1234"), ("KA0SMN1234", "KA05MN1234"), ("KA05MNO234", "KA05MN0234"), ("MP1OP3321", "MP10P3321"),
    ("GJ1BKB1775", "GJ18KB1775"), ("22BH12O4AA", "22BH1204AA"),
])
def test_slips_in_digit_places_are_repaired(read, repaired):
    assert format_correct(read) == (repaired, True) and is_valid_indian_plate(repaired)
