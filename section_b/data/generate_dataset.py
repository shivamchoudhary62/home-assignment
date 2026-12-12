"""Synthetic Indian job posts for the job-post normalisation task.

Each row: {"id": "...", "input": "<80-200 word post>", "output": {role_category, work_mode, company,
location, min_experience_years, salary_lpa_max}}. Labels come from the same random choices that wrote the
text, so they are correct by construction. Then 100 rows are checked by hand (see review_sample.csv).

Companies are invented (random prefix + suffix); no real company names are used.

Usage: python data/generate_dataset.py [--seed 42]
Writes train.jsonl (1500), val.jsonl (200), test.jsonl (200) and review_sample.csv (100 rows from train).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent

ROLES = {
    "software_engineering": ["Backend Developer", "Software Engineer", "Full Stack Developer", "Android Developer",
                             "SDE-2", "Java Developer", "DevOps Engineer", "Frontend Engineer (React)", "QA Automation Engineer"],
    "data_ai": ["Data Scientist", "ML Engineer", "Data Analyst", "Data Engineer", "NLP Engineer",
                "Computer Vision Engineer", "Business Intelligence Analyst", "GenAI Engineer"],
    "product": ["Product Manager", "Associate Product Manager", "Senior Product Manager", "Product Owner",
                "Technical Product Manager", "Group Product Manager"],
    "design": ["UI/UX Designer", "Product Designer", "Graphic Designer", "Visual Designer", "UX Researcher",
               "Motion Designer"],
    "sales": ["Inside Sales Executive", "Business Development Manager", "Account Executive", "Sales Manager",
              "Key Account Manager", "Field Sales Officer"],
    "marketing": ["Digital Marketing Manager", "SEO Specialist", "Content Marketing Lead", "Performance Marketer",
                  "Social Media Manager", "Brand Manager"],
    "operations": ["Operations Manager", "Supply Chain Executive", "Warehouse Supervisor", "Customer Support Lead",
                   "Logistics Coordinator", "Operations Analyst"],
    "finance_hr": ["HR Business Partner", "Talent Acquisition Specialist", "Accountant", "Financial Analyst",
                   "Payroll Executive", "Finance Manager", "HR Generalist"],
}
SKILLS = {
    "software_engineering": ["Java", "Spring Boot", "Node.js", "React", "Kotlin", "Docker", "Kubernetes", "AWS", "SQL", "microservices", "Go"],
    "data_ai": ["Python", "SQL", "PyTorch", "scikit-learn", "Spark", "Airflow", "Power BI", "LLMs", "statistics", "Tableau"],
    "product": ["roadmaps", "user research", "PRDs", "A/B testing", "SQL", "stakeholder management", "Jira"],
    "design": ["Figma", "prototyping", "design systems", "user research", "Adobe XD", "Illustrator", "wireframes"],
    "sales": ["B2B sales", "CRM", "lead generation", "negotiation", "cold calling", "Salesforce", "SaaS sales"],
    "marketing": ["SEO", "Google Ads", "Meta Ads", "content strategy", "analytics", "email marketing", "branding"],
    "operations": ["vendor management", "inventory", "SLAs", "Excel", "process improvement", "last-mile delivery", "SOPs"],
    "finance_hr": ["Tally", "GST", "payroll", "recruitment", "Excel", "HRMS", "financial modelling", "compliance"],
}
CO_PREFIX = ["Nimbus", "Saffron", "Kestrel", "Bluepeak", "Orbitline", "Greenleaf", "Copperfield", "Tarang", "Vayu",
             "Prism", "Lotus Grid", "Indigo Byte", "Arka", "Northstar", "Zephyr", "Kalpa", "Monsoon", "Pixelpine",
             "Quantra", "Riverstone", "Suryoday", "Trikon", "Udaan Grid", "Vistara Labs", "Yantra", "Coralbay",
             "Deccan Arc", "Everfern", "Halcyon", "Jugnu"]
CO_SUFFIX = ["Technologies", "Labs", "Systems", "Fintech", "Analytics", "Solutions", "Software", "Retail",
             "Logistics", "Health", "Foods", "Ventures", "Digital", "Edtech", "Mobility"]
CO_FORM = ["", " Pvt Ltd", " Pvt. Ltd.", " Private Limited", " LLP", " Inc", ""]
CITIES = ["Bengaluru", "Bangalore", "Pune", "Hyderabad", "Mumbai", "Navi Mumbai", "Chennai", "Gurugram", "Gurgaon",
          "Noida", "New Delhi", "Delhi", "Kolkata", "Ahmedabad", "Jaipur", "Indore", "Kochi", "Coimbatore",
          "Chandigarh", "Lucknow", "Bhubaneswar", "Nagpur", "Vadodara", "Thiruvananthapuram", "Mysuru"]


def company_name(r):
    return f"{r.choice(CO_PREFIX)} {r.choice(CO_SUFFIX)}{r.choice(CO_FORM)}".strip()


def inr(n: int) -> str:
    """Indian digit grouping: 1200000 -> 12,00,000"""
    s = str(int(n))
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts + [tail]) if parts else tail


def fmt_num(x):
    return str(int(x)) if float(x).is_integer() else str(x)


def experience_phrase(r, years):
    if years is None:
        return None
    if years == 0:
        return r.choice(["Freshers welcome.", "0-1 years of experience is fine, freshers can apply.",
                         "Fresher candidates bhi apply kar sakte hain.", "Experience: 0 years (fresher)."])
    hi = years + r.choice([2, 3, 4, 5])
    return r.choice([
        f"Experience: {years}+ years.", f"You have {years}-{hi} years of relevant experience.",
        f"Minimum {years} years of experience required.", f"Kam se kam {years} saal ka experience chahiye.",
        f"{years} to {hi} yrs exp in a similar role.", f"At least {years} years of hands-on experience.",
        f"Exp: {years}-{hi} yrs.", f"{years}+ yrs experience zaroori hai.",
    ])


def salary_phrase(r, lo, hi):
    if hi is None:
        return r.choice(["Salary: best in industry.", "Compensation: as per industry standards.",
                         "CTC no bar for the right candidate.", "Salary discuss karenge interview ke baad.",
                         None, None])
    h, l_ = fmt_num(hi), fmt_num(lo)
    options = [
        f"CTC: {l_}-{h} LPA.", f"Salary range {l_} - {h} LPA.", f"Package up to {h} LPA.",
        f"Salary: Rs {l_} LPA to Rs {h} LPA.", f"₹{l_}-{h} LPA + variable.", f"{h} LPA tak ka package mil sakta hai.",
        f"Pay: {l_}L - {h}L per annum.", f"CTC upto ₹{h} LPA (fixed + bonus).",
    ]
    if float(hi).is_integer() and float(lo).is_integer():
        options.append(f"Salary: ₹{inr(int(lo) * 100000)} - ₹{inr(int(hi) * 100000)} per annum.")
        options.append(f"{l_} se {h} lakh per annum.")
    if lo == hi:
        options = [f"CTC: {h} LPA.", f"Fixed salary of {h} LPA.", f"{h} LPA fixed."]
    return r.choice(options)


MODE_PHRASES = {
    "onsite": ["This is a work-from-office role, 5 days a week.", "Onsite role.", "Full time, office se kaam (WFO).",
               "You will work from our office.", "Work mode: On-site.", "Daily office aana hoga."],
    "hybrid": ["Hybrid: 3 days office, 2 days WFH.", "Work mode: Hybrid.", "Hafte mein 2 din office, baaki ghar se.",
               "Hybrid working, office twice a week.", "Flexible hybrid setup."],
    "remote": ["Fully remote role.", "100% work from home.", "Remote-first team, work from anywhere in India.",
               "WFH permanently.", "Remote job hai, ghar se kaam kar sakte ho.", "Work mode: Remote."],
}
ABOUT = [
    "{co} is a fast-growing startup building products for small businesses across India.",
    "{co} helps lakhs of customers manage their money better.",
    "Founded in {year}, {co} has a team of {team}+ people.",
    "{co} is a profitable company with clients in India and the Middle East.",
    "At {co}, we are building the future of logistics for Bharat.",
    "{co} is hiring! Hamari team tezi se grow kar rahi hai.",
    "{co} works with D2C brands to scale their online business.",
]
ABOUT_ANON = [
    "We are a well-funded Series B startup in the fintech space.",
    "Our client, a leading consumer brand, is hiring.",
    "A reputed MNC is looking for a strong candidate.",
    "We are a bootstrapped team of {team} people solving real problems.",
]
DUTIES = ["Own end-to-end delivery of key projects.", "Work closely with cross-functional teams.",
          "Report weekly progress to the leadership team.", "Mentor junior team members.",
          "Improve processes and track metrics.", "Talk to customers and understand their pain points.",
          "Handle 2-3 projects at the same time.", "Team ke saath milke targets achieve karna.",
          "Prepare clear documentation and reports.", "Drive quality and timely execution."]
PERKS = ["Health insurance for family.", "Flexible leave policy.", "ESOPs for early team members.",
         "Free lunch and snacks.", "Annual learning budget of Rs 50,000.", "Notice period: 30 days or less preferred.",
         "Interview: 2 rounds.", "Joining bonus available.", "Laptop provided."]
ABOUT2 = ["Our products are used in more than 200 cities.", "We raised our last round from top investors.",
          "Culture is open, feedback-driven and fun.", "Hamari team chhoti hai par impact bada hai.",
          "We ship fast and learn from customers every week.", "Our customers include banks, retailers and D2C brands.",
          "We believe in ownership and clear writing.", "The team works in English and Hindi."]
REQS = ["Graduate in any stream.", "B.Tech/MCA preferred but not mandatory.", "Good communication in English and Hindi.",
        "Strong problem-solving skills.", "Comfortable with ambiguity and fast change.", "Attention to detail is a must.",
        "Bachelor's degree in a relevant field.", "Should be able to work with deadlines.",
        "Local language knowledge is a plus.", "Achhi communication skills honi chahiye."]
REPORT = ["You will report to the Head of {dept}.", "You will work with a team of {n} people.",
          "This role reports to our co-founder.", "You will join a pod of {n} engineers, designers and PMs."]
PROCESS = ["Hiring process: screening call, assignment, final interview.", "Selection: 2 technical rounds + HR round.",
           "Interview process mein 3 rounds honge.", "Walk-in interviews on Saturday, 10 AM to 1 PM."]
APPLY = ["Apply now!", "Interested? Send your CV.", "Apply karo aaj hi!", "Share your resume with us.",
         "Immediate joiners preferred.", "DM for referral."]


def make_post(r, idx):
    cat = r.choice(list(ROLES))
    role = r.choice(ROLES[cat])
    mode = r.choices(["onsite", "hybrid", "remote"], weights=[4, 4, 2])[0]
    co = company_name(r) if r.random() > 0.1 else None
    city = r.choice(CITIES)
    if mode == "remote":
        loc = city if r.random() < 0.3 else None
    else:
        loc = city if r.random() > 0.05 else None
    years = None if r.random() < 0.1 else r.choice([0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 10, 12])
    if r.random() < 0.15:
        lo = hi = None
    else:
        base = {"software_engineering": 8, "data_ai": 9, "product": 14, "design": 6, "sales": 4,
                "marketing": 5, "operations": 4, "finance_hr": 4}[cat] + (years or 0) * r.uniform(1.2, 2.2)
        lo = round(base * r.uniform(0.8, 1.0))
        hi = lo + r.choice([2, 3, 4, 5, 6, 8, 10])
        if r.random() < 0.12:  # decimal salaries like 4.5 LPA
            lo, hi = lo + 0.5, hi + 0.5
        if r.random() < 0.05:
            lo = hi

    team = r.choice([12, 25, 40, 60, 150, 300])
    year = r.randint(2009, 2023)
    hook = r.choice([
        f"Hiring: {role}" + (f" at {co}" if co else "") + ".",
        f"{co or 'We'} {'is' if co else 'are'} looking for a {role}.",
        f"Job opening - {role}" + (f" | {co}" if co else ""),
        f"{role} chahiye" + (f" {co} mein" if co else "") + "!",
        f"We're hiring a {role}" + (f" to join {co}" if co else "") + ".",
    ])
    about = r.choice(ABOUT).format(co=co, year=year, team=team) if co else r.choice(ABOUT_ANON).format(team=team)
    about += " " + " ".join(r.sample(ABOUT2, r.randint(0, 2)))
    where = []
    if loc:
        if mode == "remote":
            where.append(r.choice([f"Candidates must be based in {loc}.",
                                   f"Remote, but you should be in {loc} for monthly meetups."]))
        else:
            other_city = r.choice([c for c in CITIES if c != loc])
            where.append(r.choice([f"Location: {loc}.", f"Job location - {loc}.", f"Based out of our {loc} office.",
                                   f"Office {loc} mein hai.", f"HQ is in {other_city}; this role sits in our {loc} office."]))
    where.append(r.choice(MODE_PHRASES[mode]))
    duties = r.sample(DUTIES, r.randint(3, 6))
    skills = r.sample(SKILLS[cat], r.randint(2, 5))
    skill_line = r.choice(["Skills: ", "Must know: ", "Tech/skills: ", "Aapko aana chahiye: "]) + ", ".join(skills) + "."
    reqs = r.sample(REQS, r.randint(1, 3))
    exp = experience_phrase(r, years)
    sal = salary_phrase(r, lo, hi)
    perks = r.sample(PERKS, r.randint(1, 4))
    extra = []
    if r.random() < 0.6:
        extra.append(r.choice(REPORT).format(dept=cat.replace("_", " ").title(), n=r.choice([4, 6, 8, 12])))
    if r.random() < 0.5:
        extra.append(r.choice(PROCESS))
    if r.random() < 0.5:  # bullet layout
        sections = [hook, about, " ".join(where),
                    "Responsibilities:\n" + "\n".join("- " + d for d in duties),
                    "Requirements:\n" + "\n".join("- " + x for x in [skill_line] + reqs + ([exp] if exp else [])),
                    " ".join(([sal] if sal else []) + extra),
                    "Perks:\n" + "\n".join("- " + p for p in perks), r.choice(APPLY)]
        text = "\n".join(x for x in sections if x.strip())
    else:
        parts = [hook, about, *where, "What you'll do: " + " ".join(duties), skill_line, *reqs]
        parts += ([exp] if exp else []) + ([sal] if sal else []) + extra + perks + [r.choice(APPLY)]
        text = " ".join(parts)
    out = {
        "role_category": cat, "work_mode": mode, "company": co, "location": loc,
        "min_experience_years": years, "salary_lpa_max": (hi if hi is None or not float(hi).is_integer() else int(hi)),
    }
    return text, out


def generate(seed: int):
    r = random.Random(seed)
    rows, seen = [], set()
    i = 0
    while len(rows) < 1900:
        text, out = make_post(r, i)
        if not (80 <= len(text.split()) <= 200) or text in seen:
            continue
        seen.add(text)
        i += 1
        rows.append({"id": f"jp-{i:05d}", "input": text, "output": out})
    r.shuffle(rows)
    return rows[:1500], rows[1500:1700], rows[1700:1900]


def write_jsonl(path: Path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    train, val, test = generate(a.seed)
    write_jsonl(HERE / "train.jsonl", train)
    write_jsonl(HERE / "val.jsonl", val)
    write_jsonl(HERE / "test.jsonl", test)
    # 100 rows for the hand check: fill in 'ok' (yes/no) and 'comment' while reading each post.
    with open(HERE / "review_sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "input", "role_category", "work_mode", "company", "location",
                    "min_experience_years", "salary_lpa_max", "ok", "comment"])
        for row in random.Random(a.seed + 1).sample(train, 100):
            o = row["output"]
            w.writerow([row["id"], row["input"], o["role_category"], o["work_mode"], o["company"], o["location"],
                        o["min_experience_years"], o["salary_lpa_max"], "", ""])
    wc = [len(x["input"].split()) for x in train + val + test]
    print(f"train={len(train)} val={len(val)} test={len(test)} words min={min(wc)} max={max(wc)} "
          f"mean={sum(wc) / len(wc):.0f}")
