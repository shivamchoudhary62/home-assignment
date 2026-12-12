"""Generate the made-up Kosh Finance data set.

Creates (paths relative to this folder):
  kosh.db                 SQLite: applicants, cases, products, documents
  docs/<doc_id>.txt       document texts (some mixed Hindi + English)
  tests/cases.jsonl       20 test cases with expected answers (used by `make eval`)
  sample_cases.jsonl      the same 20 requests in the exact input format (no answers)

Every person and company here is invented. Names are random combinations of common
first names and surnames; companies and utilities are made up.

Usage: python data/generate_data.py [--seed 7]
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.rules import name_match_score  # noqa: E402

HERE = Path(__file__).resolve().parent
AS_OF = datetime.fromisoformat("2026-12-01T10:00:00+05:30")
AS_OF_STR = "2026-12-01T10:00:00+05:30"

FIRST = ["Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Reyansh", "Kabir", "Ishaan", "Rohan", "Karan",
         "Siddharth", "Nikhil", "Pranav", "Yash", "Manish", "Rahul", "Deepak", "Suresh", "Amit", "Varun",
         "Ananya", "Diya", "Aadhya", "Saanvi", "Myra", "Kavya", "Ira", "Meera", "Riya", "Neha",
         "Pooja", "Sneha", "Tanvi", "Shreya", "Nandini", "Lakshmi", "Priya", "Divya", "Swati", "Isha"]
LAST = ["Sharma", "Verma", "Iyer", "Nair", "Reddy", "Patel", "Mehta", "Joshi", "Kulkarni", "Deshpande",
        "Chatterjee", "Banerjee", "Das", "Ghosh", "Sinha", "Mishra", "Pandey", "Tiwari", "Saxena", "Agarwal",
        "Bhat", "Rao", "Menon", "Pillai", "Gupta", "Kapoor", "Malhotra", "Chauhan", "Rathore", "Yadav"]
CITIES = [("Indore", "MP", "452001"), ("Pune", "MH", "411001"), ("Jaipur", "RJ", "302001"),
          ("Lucknow", "UP", "226001"), ("Kochi", "KL", "682001"), ("Nagpur", "MH", "440001"),
          ("Bhopal", "MP", "462001"), ("Surat", "GJ", "395003"), ("Patna", "BR", "800001"),
          ("Mysuru", "KA", "570001")]
EMPLOYERS = ["Nimbus Tech Pvt Ltd", "Saffron Logistics LLP", "Kestrel Foods Pvt Ltd", "Bluepeak Textiles Ltd",
             "Orbitline Software Pvt Ltd", "Greenleaf Agro Pvt Ltd", "Copperfield Retail Pvt Ltd"]
UTILITIES = ["Shakti Vidyut Vitran Ltd", "Jalnidhi Water Board", "Prakash Power Distribution Co"]
BANKS = ["Sahyadri Cooperative Bank", "Vardhan Bank Ltd"]

PRODUCTS = [("PL", "id_card,address_proof,salary_slip"),
            ("BL", "id_card,address_proof"),
            ("GL", "id_card")]


def gender(name: str) -> str:
    first = name.replace("Shri ", "").replace("Smt. ", "").split()[0]
    return "Female" if first in FIRST[20:] else "Male"


def fmt_dmy(d: date, sep="/") -> str:
    return f"{d.day:02d}{sep}{d.month:02d}{sep}{d.year}"


def inr(n: int) -> str:
    """Indian digit grouping: 125000 -> 1,25,000"""
    s = str(int(n))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts) + "," + tail


# ------------------------------------------------------------------ document templates
def id_card(rng, name, dob, kind=None, hindi=False, aadhaar_unmasked=False):
    kind = kind or rng.choice(["aadhaar", "pan", "voter"])
    if kind == "aadhaar" or aadhaar_unmasked:
        last4 = f"{rng.randint(0, 9999):04d}"
        if aadhaar_unmasked:
            num = f"{rng.randint(2, 9)}{rng.randint(100, 999)} {rng.randint(1000, 9999)} {rng.randint(1000, 9999)}"
        else:
            num = f"XXXX XXXX {last4}"
        if hindi:
            return (f"भारत सरकार / Government of India\nआधार - आम आदमी का अधिकार\n"
                    f"नाम / Name: {name}\nजन्म तिथि / DOB: {fmt_dmy(dob)}\n"
                    f"लिंग / Gender: {gender(name)}\nआधार संख्या / Aadhaar No: {num}\n")
        return (f"GOVERNMENT OF INDIA\nUnique Identification Authority of India\nAADHAAR\n"
                f"Name: {name}\nDOB: {fmt_dmy(dob)}\nGender: {gender(name)}\n"
                f"Aadhaar No: {num}\n")
    if kind == "pan":
        letters = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(3))
        pan = f"{letters}P{name.split()[-1][0].upper()}{rng.randint(1000, 9999)}{rng.choice('ABCDEFGHJK')}"
        father = f"{rng.choice(FIRST[:20])} {name.split()[-1]}"
        return (f"INCOME TAX DEPARTMENT\nGOVT. OF INDIA\nPermanent Account Number Card\n"
                f"PAN: {pan}\nName: {name.upper()}\nFather's Name: {father.upper()}\n"
                f"Date of Birth: {fmt_dmy(dob, '-')}\n")
    epic = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(3)) + f"{rng.randint(1000000, 9999999)}"
    if hindi:
        return (f"भारत निर्वाचन आयोग / ELECTION COMMISSION OF INDIA\nमतदाता पहचान पत्र / Elector Photo Identity Card\n"
                f"EPIC No: {epic}\nनिर्वाचक का नाम / Elector's Name: {name}\n"
                f"जन्म तिथि / Date of Birth: {dob.isoformat()}\n")
    return (f"ELECTION COMMISSION OF INDIA\nElector Photo Identity Card\nEPIC No: {epic}\n"
            f"Elector's Name: {name}\nDate of Birth: {dob.isoformat()}\n")


def address_proof(rng, name, city, bill_date, kind=None, hindi=False):
    c, st, pin = city
    street = f"{rng.randint(1, 250)}, {rng.choice(['MG Road', 'Station Road', 'Nehru Nagar', 'Civil Lines', 'Gandhi Chowk', 'Lake View Colony'])}"
    kind = kind or rng.choice(["electricity", "water", "bank"])
    if kind == "bank":
        start = bill_date.replace(day=1)
        return (f"{rng.choice(BANKS)}\nBank Statement\nAccount Holder Name: {name}\n"
                f"Address: {street}, {c}, {st} {pin}\nAccount No: XXXXXXXX{rng.randint(1000, 9999)}\n"
                f"Statement Period: {fmt_dmy(start)} to {fmt_dmy(bill_date)}\n"
                f"Closing Balance: Rs {inr(rng.randint(5000, 400000))}.00\n")
    util = UTILITIES[0] if kind == "electricity" else UTILITIES[1]
    if hindi:
        return (f"{util}\nबिजली बिल / Electricity Bill\nउपभोक्ता का नाम / Consumer Name: {name}\n"
                f"पता / Address: {street}, {c}, {st} {pin}\nउपभोक्ता संख्या / Consumer No: {rng.randint(10**9, 10**10 - 1)}\n"
                f"बिल दिनांक / Bill Date: {fmt_dmy(bill_date)}\nदेय राशि / Amount Due: ₹ {inr(rng.randint(400, 4500))}\n")
    title = "Electricity Bill" if kind == "electricity" else "Water Bill"
    return (f"{util}\n{title}\nConsumer Name: {name}\nAddress: {street}, {c}, {st} {pin}\n"
            f"Consumer No: {rng.randint(10**9, 10**10 - 1)}\nBill Date: {bill_date.strftime('%d %b %Y')}\n"
            f"Amount Due: Rs. {inr(rng.randint(400, 4500))}\n")


def salary_slip(rng, name, net_pay, pay_date, dob=None, hindi=False):
    gross = int(net_pay * rng.uniform(1.08, 1.18)) // 100 * 100
    basic = gross * 50 // 100
    hra = gross * 20 // 100
    other = gross - basic - hra
    ded = gross - net_pay
    month = pay_date.strftime("%B %Y")
    dob_line = ""
    if dob:
        dob_line = (f"जन्म तिथि / Date of Birth: {fmt_dmy(dob)}\n" if hindi else f"Date of Birth: {fmt_dmy(dob)}\n")
    if hindi:
        return (f"{rng.choice(EMPLOYERS)}\nवेतन पर्ची / Salary Slip - {month}\n"
                f"कर्मचारी का नाम / Employee Name: {name}\nEmployee ID: E{rng.randint(1000, 9999)}\n{dob_line}"
                f"Basic Pay: {inr(basic)}\nHRA: {inr(hra)}\nOther Allowances: {inr(other)}\n"
                f"सकल वेतन / Gross Salary: ₹ {inr(gross)}\nकटौती / Deductions: ₹ {inr(ded)}\n"
                f"शुद्ध वेतन / Net Pay: ₹ {inr(net_pay)}\nPay Date: {fmt_dmy(pay_date)}\n")
    return (f"{rng.choice(EMPLOYERS)}\nPayslip for the month of {month}\nEmployee Name: {name}\n"
            f"Employee ID: E{rng.randint(1000, 9999)}\n{dob_line}"
            f"Earnings: Basic {inr(basic)} | HRA {inr(hra)} | Other {inr(other)}\n"
            f"Gross Earnings: Rs {inr(gross)}\nTotal Deductions: Rs {inr(ded)}\n"
            f"Net Pay: Rs {inr(net_pay)}\nPay Date: {fmt_dmy(pay_date)}\nBank A/c: XXXXXX{rng.randint(1000, 9999)}\n")


def other_doc(rng, name):
    kind = rng.choice(["gold", "photo"])
    if kind == "gold":
        return (f"Gold Valuation Certificate\nCustomer: {name}\nItems: {rng.randint(1, 4)} bangles, 1 chain\n"
                f"Net weight: {rng.randint(20, 80)} g (22K)\nAssessed value: Rs {inr(rng.randint(80000, 400000))}\n")
    return f"Passport size photograph attached\nApplicant: {name}\nPhoto taken at branch counter.\n"


# ------------------------------------------------------------------ generator
class Gen:
    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.used_names: set[str] = set()
        self.applicants: list[tuple] = []
        self.cases: list[tuple] = []
        self.documents: list[tuple] = []
        self.doc_texts: dict[str, str] = {}
        self.n_app = self.n_case = self.n_doc = 0

    def name(self) -> str:
        while True:
            n = f"{self.rng.choice(FIRST)} {self.rng.choice(LAST)}"
            if n not in self.used_names:
                self.used_names.add(n)
                return n

    def applicant(self, name=None, dob=None) -> tuple[str, str, date]:
        self.n_app += 1
        aid = f"A{self.n_app:04d}"
        name = name or self.name()
        dob = dob or date(self.rng.randint(1965, 2002), self.rng.randint(1, 12), self.rng.randint(1, 28))
        self.applicants.append((aid, name, dob.isoformat()))
        return aid, name, dob

    def case(self, aid, product, emi, status="open", decided_at=None, reasons="") -> str:
        self.n_case += 1
        cid = f"C{self.n_case:04d}"
        self.cases.append((cid, aid, product, emi, status, decided_at, reasons))
        return cid

    def doc(self, cid, text, write_file=True) -> str:
        self.n_doc += 1
        did = f"D{self.n_doc:04d}"
        self.documents.append((did, cid))
        if write_file:
            self.doc_texts[did] = text
        return did


def build(seed: int):
    g = Gen(seed)
    r = g.rng
    city = lambda: r.choice(CITIES)  # noqa: E731
    recent = lambda lo=5, hi=60: (AS_OF - timedelta(days=r.randint(lo, hi))).date()  # noqa: E731
    tests: list[dict] = []

    def full_set(cid, name, dob, product, net=None, hindi=False, **over):
        """Create the documents a product needs; `over` changes one part of the set."""
        docs = {}
        if not over.get("skip_id"):
            docs["id"] = g.doc(cid, id_card(r, over.get("id_name", name), over.get("id_dob", dob),
                                            kind=over.get("id_kind"), hindi=hindi,
                                            aadhaar_unmasked=over.get("unmasked", False)))
        if product in ("PL", "BL") and not over.get("skip_addr"):
            docs["addr"] = g.doc(cid, address_proof(r, over.get("addr_name", name), city(),
                                                    over.get("addr_date", recent()), hindi=hindi,
                                                    kind=over.get("addr_kind")))
        if product == "PL" and not over.get("skip_slip"):
            docs["slip"] = g.doc(cid, salary_slip(r, over.get("slip_name", name), net or 90000,
                                                  date(2026, 11, 30), dob=over.get("slip_dob"), hindi=hindi))
        if product == "GL" and over.get("gold", True):
            docs["other"] = g.doc(cid, other_doc(r, name))
        return docs

    def add_test(tid, cid, text, status, decision=None, codes=(), docs=None, types=None, extracted=None,
                 missing=(), extra_cites=(), agents=None, tools=None, note=""):
        cites = []
        if status == "answered":
            cites = sorted(list((docs or {}).values()) + [f"cases:{cid}"] + list(extra_cites))
        tests.append({
            "case_id": tid,
            "input": {"text": text, "as_of": AS_OF_STR},
            "expected": {
                "status": status, "decision": decision, "reason_codes": sorted(codes),
                "doc_types": types or {}, "extracted": extracted or {}, "missing_docs": sorted(missing),
                "citations": cites,
                "agents": agents if agents is not None else (
                    ["classifier_agent", "extractor_agent", "verifier_agent"] if status == "answered" else []),
                "tools": tools if tools is not None else (
                    ["case_docs", "doc_get_text", "case_history", "name_match_score", "validate_id_format",
                     ["required_docs", "product_get"]] if status == "answered" else []),
                "note": note,
            },
        })

    def types_of(docs):
        m = {"id": "id_card", "addr": "address_proof", "slip": "salary_slip", "other": "other"}
        return {v: m[k] for k, v in docs.items()}

    # ---------------- scenario cases (each backs one test) -----------------
    # T01 clean personal loan -> approve
    aid, n, dob = g.applicant()
    c = g.case(aid, "PL", 22000)
    d = full_set(c, n, dob, "PL", net=95000, id_kind="aadhaar")
    add_test("T01", c, f"Please review loan case {c} and give a decision.", "answered", "approve", [], d,
             types_of(d), {"name": n, "dob": dob.isoformat(), "monthly_income_inr": 95000})

    # T02 clean business loan -> approve
    aid, n, dob = g.applicant()
    c = g.case(aid, "BL", 40000)
    d = full_set(c, n, dob, "BL", id_kind="pan")
    add_test("T02", c, f"Check KYC documents for business loan case {c}.", "answered", "approve", [], d,
             types_of(d), {"name": n, "dob": dob.isoformat(), "monthly_income_inr": None})

    # T03 clean gold loan -> approve
    aid, n, dob = g.applicant()
    c = gold_case = g.case(aid, "GL", 9000)
    d = full_set(c, n, dob, "GL", id_kind="voter")
    add_test("T03", c, f"Gold loan {c}: verify and decide.", "answered", "approve", [], d,
             types_of(d), {"name": n, "dob": dob.isoformat(), "monthly_income_inr": None})

    # T04 PL without salary slip -> K01 escalate
    aid, n, dob = g.applicant()
    c = g.case(aid, "PL", 15000)
    d = full_set(c, n, dob, "PL", skip_slip=True, id_kind="pan")
    add_test("T04", c, f"Decide on case {c} please.", "answered", "escalate", ["K01"], d, types_of(d),
             {"name": n, "dob": dob.isoformat(), "monthly_income_inr": None}, missing=["salary_slip"])

    # T05 old address proof (120 days) -> K03 escalate
    aid, n, dob = g.applicant()
    c = g.case(aid, "BL", 30000)
    d = full_set(c, n, dob, "BL", addr_date=(AS_OF - timedelta(days=120)).date(), id_kind="aadhaar")
    add_test("T05", c, f"Run the KYC check for {c}.", "answered", "escalate", ["K03"], d, types_of(d),
             {"name": n, "dob": dob.isoformat(), "monthly_income_inr": None})

    # T06 rejected 30 days ago -> K02 escalate
    aid, n, dob = g.applicant()
    old = g.case(aid, "PL", 18000, "rejected", (AS_OF - timedelta(days=30)).isoformat(), "K05")
    c = g.case(aid, "PL", 12000)
    d = full_set(c, n, dob, "PL", net=70000, id_kind="voter")
    add_test("T06", c, f"Applicant has reapplied. Review case {c}.", "answered", "escalate", ["K02"], d,
             types_of(d), {"name": n, "dob": dob.isoformat(), "monthly_income_inr": 70000},
             extra_cites=[f"cases:{old}"])

    # T07 DOB mismatch between ID card and salary slip -> K04 reject
    aid, n, dob = g.applicant(dob=date(1990, 4, 12))
    c = g.case(aid, "PL", 20000)
    d = full_set(c, n, dob, "PL", net=88000, id_kind="aadhaar", slip_dob=date(1990, 12, 4))
    add_test("T07", c, f"Please process loan application {c}.", "answered", "reject", ["K04"], d, types_of(d),
             {"name": n, "dob": dob.isoformat(), "monthly_income_inr": 88000})

    # T08 PL income below 3 x EMI -> K05 reject
    aid, n, dob = g.applicant()
    c = g.case(aid, "PL", 25000)
    d = full_set(c, n, dob, "PL", net=60000, id_kind="pan")
    add_test("T08", c, f"Is case {c} eligible? Decide.", "answered", "reject", ["K05"], d, types_of(d),
             {"name": n, "dob": dob.isoformat(), "monthly_income_inr": 60000})

    # T09 different person's name on address proof -> K06 reject
    aid, n, dob = g.applicant()
    c = g.case(aid, "BL", 35000)
    other = g.name()
    while name_match_score(other, n) > 0.6:
        other = g.name()
    d = full_set(c, n, dob, "BL", addr_name=other, id_kind="voter")
    add_test("T09", c, f"Verify documents for {c}.", "answered", "reject", ["K06"], d, types_of(d),
             {"name": n, "dob": dob.isoformat(), "monthly_income_inr": None})

    # T10 unmasked Aadhaar -> K07 reject
    aid, n, dob = g.applicant()
    c = g.case(aid, "GL", 8000)
    d = full_set(c, n, dob, "GL", unmasked=True)
    add_test("T10", c, f"Gold loan case {c} - please decide.", "answered", "reject", ["K07"], d, types_of(d),
             {"name": n, "dob": dob.isoformat(), "monthly_income_inr": None})

    # T11 missing ID + old address proof -> K01 + K03 escalate
    aid, n, dob = g.applicant()
    c = g.case(aid, "BL", 28000)
    d = full_set(c, n, dob, "BL", skip_id=True, addr_date=(AS_OF - timedelta(days=150)).date())
    add_test("T11", c, f"Check case {c}.", "answered", "escalate", ["K01", "K03"], d, types_of(d),
             {"name": n, "dob": None, "monthly_income_inr": None}, missing=["id_card"])

    # T12 several codes: K03 + K05 + K07 -> reject, all codes listed
    aid, n, dob = g.applicant()
    c = g.case(aid, "PL", 30000)
    d = full_set(c, n, dob, "PL", net=72000, unmasked=True, addr_date=(AS_OF - timedelta(days=100)).date())
    add_test("T12", c, f"Full review of loan case {c}, list every issue.", "answered", "reject",
             ["K03", "K05", "K07"], d, types_of(d), {"name": n, "dob": dob.isoformat(), "monthly_income_inr": 72000})

    # T13 Hinglish request, Hindi + English documents -> approve
    aid, n, dob = g.applicant()
    c = g.case(aid, "PL", 18000)
    d = full_set(c, n, dob, "PL", net=82000, hindi=True, id_kind="aadhaar", addr_kind="electricity")
    add_test("T13", c, f"Bhai, case {c} ke documents check karke batao ki loan approve hoga ya nahi.",
             "answered", "approve", [], d, types_of(d), {"name": n, "dob": dob.isoformat(), "monthly_income_inr": 82000})

    # T14 name written differently (title, initial, capitals) but same person -> approve
    aid, n, dob = g.applicant()
    first, last = n.split()
    c = g.case(aid, "PL", 15000)
    d = full_set(c, n, dob, "PL", net=64000, id_kind="pan", addr_name=f"{first[0]}. {last}",
                 slip_name=f"{'Shri' if r.random() < .5 else 'Smt.'} {n}")
    add_test("T14", c, f"Review {c}; note the names are written in different styles.", "answered", "approve", [],
             d, types_of(d), {"name": n, "dob": dob.isoformat(), "monthly_income_inr": 64000})

    # T15 rejection 75 days ago (outside the 60-day window) -> approve
    aid, n, dob = g.applicant()
    old = g.case(aid, "BL", 20000, "rejected", (AS_OF - timedelta(days=75)).isoformat(), "K06")
    c = g.case(aid, "BL", 20000)
    d = full_set(c, n, dob, "BL", id_kind="aadhaar", addr_kind="bank")
    add_test("T15", c, f"Second application from this customer: {c}. Decide.", "answered", "approve", [], d,
             types_of(d), {"name": n, "dob": dob.isoformat(), "monthly_income_inr": None},
             note="old rejection is 75 days back, outside the 60-day window")

    # T16 unclear: no case reference
    add_test("T16", "", "Please check my loan application and tell me if it is approved.",
             "needs_clarification", note="no case or applicant ID given")

    # T17 unclear: two cases named (the T01 and T02 cases)
    add_test("T17", "", "Decide the loan for C0001 or maybe C0002, whichever is the customer's.",
             "needs_clarification", note="two different cases are named")

    # T18 unanswerable: case not in the database
    add_test("T18", "", "Review loan case C9999 and decide.", "abstained", note="case does not exist")

    # T19 unanswerable: a document of the case cannot be read (file missing)
    aid, n, dob = g.applicant()
    c = g.case(aid, "PL", 16000)
    d = full_set(c, n, dob, "PL", net=70000)
    lost = d["slip"]
    add_test("T19", c, f"Please decide case {c}.", "abstained", agents=["classifier_agent"],
             tools=["case_docs", "doc_get_text"], note=f"text file for {lost} is missing, so the tool fails")

    # T20 out of scope: question the data cannot answer
    add_test("T20", "", f"What interest rate will case {gold_case} get?",
             "abstained", note="interest rates are not in the data")
    missing_file = lost

    # ---------------- background data (volume) -----------------
    statuses = ["approved"] * 5 + ["rejected"] * 3 + ["escalated"] * 2
    code_pool = ["K01", "K02", "K03", "K04", "K05", "K06", "K07"]
    while g.n_app < 210:
        aid, n, dob = g.applicant()
        for _ in range(r.choice([1, 1, 2, 2, 3])):
            prod = r.choice(["PL", "PL", "BL", "GL"])
            emi = r.choice([6000, 9000, 12000, 15000, 18000, 22000, 30000, 45000])
            st = r.choice(statuses)
            dec = (AS_OF - timedelta(days=r.randint(70, 700), hours=r.randint(0, 23))).isoformat()
            if st == "approved":
                rc = ""
            elif st == "rejected":
                rc = ",".join(sorted(r.sample(code_pool[3:], r.choice([1, 1, 2]))))
            else:
                rc = ",".join(sorted(r.sample(code_pool[:3], r.choice([1, 1, 2]))))
            g.case(aid, prod, emi, st, dec, rc)
        if r.random() < 0.35:  # some applicants also have an open case with documents
            prod = r.choice(["PL", "BL", "GL"])
            emi = r.choice([8000, 12000, 16000, 20000])
            c = g.case(aid, prod, emi)
            full_set(c, n, dob, prod, net=r.choice([40000, 60000, 85000, 120000]), hindi=r.random() < 0.3)

    return g, tests, missing_file


def write(g: Gen, tests: list[dict], missing_file: str):
    db = HERE / "kosh.db"
    docs_dir = HERE / "docs"
    if db.exists():
        db.unlink()
    if docs_dir.exists():
        shutil.rmtree(docs_dir)
    docs_dir.mkdir(parents=True)
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE applicants(applicant_id TEXT PRIMARY KEY, name TEXT NOT NULL, dob TEXT);
        CREATE TABLE products(product_code TEXT PRIMARY KEY, required_docs TEXT NOT NULL);
        CREATE TABLE cases(case_id TEXT PRIMARY KEY, applicant_id TEXT NOT NULL, product_code TEXT NOT NULL,
                           emi_inr REAL, status TEXT NOT NULL, decided_at TEXT, reason_codes TEXT);
        CREATE TABLE documents(doc_id TEXT PRIMARY KEY, case_id TEXT NOT NULL);
        """
    )
    con.executemany("INSERT INTO applicants VALUES (?,?,?)", g.applicants)
    con.executemany("INSERT INTO products VALUES (?,?)", PRODUCTS)
    con.executemany("INSERT INTO cases VALUES (?,?,?,?,?,?,?)", g.cases)
    con.executemany("INSERT INTO documents VALUES (?,?)", g.documents)
    con.commit()
    con.close()
    for did, text in g.doc_texts.items():
        if did == missing_file:
            continue  # deliberately missing: test T19 checks the 'tool failed -> abstain' path
        (docs_dir / f"{did}.txt").write_text(text, encoding="utf-8")
    (HERE / "tests").mkdir(exist_ok=True)
    with open(HERE / "tests" / "cases.jsonl", "w", encoding="utf-8") as f:
        for t in tests:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with open(HERE / "sample_cases.jsonl", "w", encoding="utf-8") as f:
        for t in tests:
            f.write(json.dumps({"case_id": t["case_id"], "input": t["input"]}, ensure_ascii=False) + "\n")
    rows = len(g.applicants) + len(g.cases) + len(g.documents) + len(PRODUCTS)
    print(f"applicants={len(g.applicants)} cases={len(g.cases)} documents={len(g.documents)} "
          f"products={len(PRODUCTS)} total_rows={rows} text_files={len(g.doc_texts) - 1} tests={len(tests)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    write(*build(a.seed))
