"""Unit tests for the deterministic parts (rules, parsing, masking). Run: make test"""
from core.masking import REDACTED, find_unmasked_aadhaar, redact
from core.rules import evaluate_rules, name_match_score, validate_id_format
from core.textparse import classify_text, extract_fields, parse_date

AS_OF = "2026-12-01T10:00:00+05:30"


def facts(**over):
    base = {
        "as_of": AS_OF, "case_id": "C1", "product_code": "PL", "emi_inr": 10000,
        "required_docs": ["id_card", "address_proof", "salary_slip"], "history": [],
        "docs": [
            {"doc_id": "D1", "doc_type": "id_card", "name": "Asha Rao", "dob": "1990-01-02", "name_score": 1.0},
            {"doc_id": "D2", "doc_type": "address_proof", "name": "Asha Rao", "doc_date": "2026-11-01", "name_score": 1.0},
            {"doc_id": "D3", "doc_type": "salary_slip", "name": "Asha Rao", "monthly_income_inr": 50000, "name_score": 1.0},
        ],
    }
    base.update(over)
    return base


def test_clean_case_is_approved():
    v = evaluate_rules(facts())
    assert v["decision"] == "approve" and v["reason_codes"] == []


def test_k01_missing_doc_escalates():
    f = facts()
    f["docs"] = f["docs"][:2]
    v = evaluate_rules(f)
    assert v["reason_codes"] == ["K01"] and v["decision"] == "escalate" and v["missing_docs"] == ["salary_slip"]


def test_k02_window_is_60_days():
    inside = facts(history=[{"case_id": "C0", "status": "rejected", "decided_at": "2026-10-05T12:00:00+05:30"}])
    outside = facts(history=[{"case_id": "C0", "status": "rejected", "decided_at": "2026-09-01T12:00:00+05:30"}])
    future = facts(history=[{"case_id": "C0", "status": "rejected", "decided_at": "2026-12-05T12:00:00+05:30"}])
    assert evaluate_rules(inside)["reason_codes"] == ["K02"]
    assert evaluate_rules(outside)["reason_codes"] == []
    assert evaluate_rules(future)["reason_codes"] == []  # decided after as_of: not counted


def test_k03_address_older_than_90_days():
    f = facts()
    f["docs"][1]["doc_date"] = "2026-08-01"  # 122 days before as_of
    assert evaluate_rules(f)["reason_codes"] == ["K03"]
    f["docs"][1]["doc_date"] = "2026-09-02"  # exactly 90 days: still fine
    assert evaluate_rules(f)["reason_codes"] == []


def test_k04_dob_mismatch_rejects():
    f = facts()
    f["docs"][2]["dob"] = "1990-02-01"
    v = evaluate_rules(f)
    assert v["reason_codes"] == ["K04"] and v["decision"] == "reject"


def test_k05_income_rule_only_for_personal_loan():
    assert evaluate_rules(facts(emi_inr=20000))["reason_codes"] == ["K05"]
    bl = facts(emi_inr=20000, product_code="BL", required_docs=["id_card", "address_proof"])
    assert evaluate_rules(bl)["reason_codes"] == []


def test_k06_and_k07_and_all_codes_listed():
    f = facts(emi_inr=20000)
    f["docs"][1]["name_score"] = 0.4
    f["docs"][0]["contains_unmasked_aadhaar"] = True
    f["docs"][1]["doc_date"] = "2026-01-01"
    v = evaluate_rules(f)
    assert v["reason_codes"] == ["K03", "K05", "K06", "K07"] and v["decision"] == "reject"


def test_name_match():
    assert name_match_score("Asha Rao", "ASHA RAO") == 1.0
    assert name_match_score("Asha Rao", "Smt. Asha Rao") == 1.0
    assert name_match_score("Asha Rao", "A. Rao") >= 0.85
    assert name_match_score("Asha Rao", "Vikram Joshi") < 0.85


def test_aadhaar_detection_and_redaction():
    text = "Aadhaar No: 2345 6789 0123\nBank A/c: 501002345678"
    assert len(find_unmasked_aadhaar(text)) == 1          # account number is not flagged
    assert find_unmasked_aadhaar("Aadhaar No: XXXX XXXX 0123") == []
    assert "2345" not in redact({"note": text})["note"] and REDACTED in redact(text)
    assert validate_id_format(text)["contains_unmasked_aadhaar"] is True
    assert "2345 6789 0123" not in str(validate_id_format(text))


def test_parsing_hindi_mixed_document():
    text = ("वेतन पर्ची / Salary Slip - November 2026\nकर्मचारी का नाम / Employee Name: Asha Rao\n"
            "शुद्ध वेतन / Net Pay: ₹ 1,25,000\nPay Date: 30/11/2026\n")
    assert classify_text(text)[0] == "salary_slip"
    f = extract_fields(text, "salary_slip")
    assert f["name"] == "Asha Rao" and f["monthly_income_inr"] == 125000 and f["doc_date"] == "2026-11-30"
    assert parse_date("05/11/2026").isoformat() == "2026-11-05"  # day first
