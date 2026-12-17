"""Generates the three fictional, text-based sample CVs (Member 1).

Run once:  python make_sample_cvs.py
Needs reportlab (development only, not needed by the app).
"""
import os
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

CVS = {
    "A": {
        "title": "Candidate A",
        "Education": ["BSc Data Science, Example University (expected 2027)"],
        "Skills": ["Python, SQL, Machine Learning, Pandas, Statistics, Jupyter, Git"],
        "Projects": [
            "Churn prediction: machine learning pipeline in Python with pandas data preprocessing",
            "Sales analysis: SQL queries and pandas cleaning with statistical analysis of 50k records",
            "House price regression: machine learning models and feature engineering",
        ],
        "Experience": [
            "Data Analyst Intern, Example Analytics: data analysis and preprocessing in Python and SQL",
            "Teaching Assistant, Statistics course: led weekly statistics practice sessions",
        ],
    },
    "B": {
        "title": "Candidate B",
        "Education": ["BSc Computer Science, Sample College (expected 2027)"],
        "Skills": ["Python, Pandas, ML, Statistics, Excel"],
        "Projects": [
            "Student grades analysis: pandas data cleaning and basic statistics",
            "Spam classifier: introductory ML model in Python",
        ],
        "Experience": [
            "Volunteer data assistant: spreadsheet data cleaning for a charity",
        ],
    },
    "C": {
        "title": "Candidate C",
        "Education": ["Diploma in Business Administration, Demo Institute"],
        "Skills": ["Excel, Word, basic Python"],
        "Projects": ["Personal website: simple HTML and CSS pages"],
        "Experience": ["Retail cashier, Sample Store: customer service and cash handling"],
    },
}


def build(path, cv):
    c = canvas.Canvas(path, pagesize=A4)
    y = 800
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y, cv["title"])
    y -= 22
    c.setFont("Helvetica", 9)
    c.drawString(50, y, "email: candidate@example.com  |  fictional CV for testing")
    y -= 30
    for section in ("Education", "Skills", "Projects", "Experience"):
        c.setFont("Helvetica-Bold", 12)
        c.drawString(50, y, section.upper())
        y -= 18
        c.setFont("Helvetica", 9)
        for line in cv[section]:
            c.drawString(60, y, "- " + line)
            y -= 14
        y -= 12
    c.save()


if __name__ == "__main__":
    os.makedirs("sample_cvs", exist_ok=True)
    for cid, cv in CVS.items():
        build(f"sample_cvs/candidate_{cid}.pdf", cv)
        print("created", f"sample_cvs/candidate_{cid}.pdf")
