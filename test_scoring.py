"""Tests for scoring.py.

They use a small bag-of-words embedder so they run without downloading the real model.
That checks the formula, aliases, boundaries and missing sections. It does NOT check
the quality of all-MiniLM-L6-v2 similarities; see notes.txt for that manual check.
"""
import re
import zlib
import numpy as np
import pytest

import scoring

JOB = ("We are seeking a Data Science Intern with knowledge of Python, SQL, Machine Learning, "
       "Pandas and Statistics. The ideal candidate has experience with data analysis, machine "
       "learning projects and data preprocessing.")
REQUIRED = ["Python", "SQL", "Machine Learning", "Pandas", "Statistics"]

CV_A = """Candidate A
email: candidate@example.com
EDUCATION
BSc Data Science, Example University
SKILLS
Python, SQL, Machine Learning, Pandas, Statistics
PROJECTS
- Churn prediction: machine learning pipeline in Python with pandas data preprocessing
- Sales analysis: SQL queries and pandas cleaning with statistical analysis
- House price regression: machine learning models and feature engineering
EXPERIENCE
- Data Analyst Intern: data analysis and preprocessing in Python and SQL
- Teaching Assistant: statistics practice sessions
"""

CV_B = """Candidate B
SKILLS
Python, Pandas, ML, Statistics, Excel
PROJECTS
- Student grades analysis: pandas data cleaning and basic statistics
- Spam classifier: introductory ML model in Python
EXPERIENCE
- Volunteer data assistant: spreadsheet data cleaning
"""

CV_C = """Candidate C
SKILLS
Excel, Word, basic Python
PROJECTS
- Personal website: simple HTML and CSS pages
EXPERIENCE
- Retail cashier: customer service and cash handling
"""

KEYS = {"candidate_id", "score", "semantic_similarity", "skill_coverage", "project_score",
        "experience_score", "matched_skills", "missing_skills", "evidence"}


def fake_embed(texts, dim=512):
    out = np.zeros((len(texts), dim))
    for i, t in enumerate(texts):
        for tok in re.findall(r"[a-z0-9]+", t.lower()):
            out[i, zlib.crc32(tok.encode()) % dim] += 1.0
    return out


@pytest.fixture(autouse=True)
def use_fake_embedder():
    scoring.set_embedder(fake_embed)
    yield
    scoring.set_embedder(None)


def test_interface_keys_and_types():
    r = scoring.score_candidate("A", CV_A, JOB, REQUIRED)
    assert set(r) == KEYS
    assert isinstance(r["candidate_id"], str)
    assert 0 <= r["score"] <= 100
    for k in ("semantic_similarity", "skill_coverage", "project_score", "experience_score"):
        assert 0 <= r[k] <= 1
    assert all(isinstance(s, str) for s in r["matched_skills"] + r["missing_skills"])
    assert isinstance(r["evidence"], str)


def test_formula_matches_components():
    r = scoring.score_candidate("A", CV_A, JOB, REQUIRED)
    expected = 100 * (0.40 * r["semantic_similarity"] + 0.35 * r["skill_coverage"]
                      + 0.15 * r["project_score"] + 0.10 * r["experience_score"])
    assert r["score"] == pytest.approx(expected, abs=0.1)


def test_alias_ml_counts_as_machine_learning():
    r = scoring.score_candidate("B", CV_B, JOB, REQUIRED)
    assert "Machine Learning" in r["matched_skills"]


def test_missing_skill_is_not_documented():
    r = scoring.score_candidate("B", CV_B, JOB, REQUIRED)
    assert r["missing_skills"] == ["SQL"]
    assert "Not documented: SQL" in r["evidence"]
    assert r["skill_coverage"] == pytest.approx(0.8)


def test_ranking_a_b_c():
    a, b, c = (scoring.score_candidate(i, t, JOB, REQUIRED) for i, t in (("A", CV_A), ("B", CV_B), ("C", CV_C)))
    assert a["score"] > b["score"] > c["score"]


def test_project_score_is_capped_at_one(monkeypatch):
    monkeypatch.setattr(scoring, "PROJECT_SIM_THRESHOLD", 0.01)
    many = "SKILLS\nPython\nPROJECTS\n" + "\n".join(f"- python data project {i}" for i in range(8))
    r = scoring.score_candidate("X", many, JOB, ["Python"])
    assert r["project_score"] == 1.0
    assert r["score"] <= 100


def test_zero_coverage_gives_low_but_valid_score():
    r = scoring.score_candidate("C", "SKILLS\nCooking\n", JOB, REQUIRED)
    assert r["skill_coverage"] == 0.0
    assert 0 <= r["score"] <= 100


def test_missing_sections_are_handled():
    r = scoring.score_candidate("N", "I know Python and SQL from coursework.", JOB, REQUIRED)
    assert set(r["matched_skills"]) == {"Python", "SQL"}
    assert r["project_score"] == 0.0 and r["experience_score"] == 0.0


def test_only_skills_section():
    r = scoring.score_candidate("S", "SKILLS\nPython, Pandas", JOB, REQUIRED)
    assert r["project_score"] == 0.0
    assert set(r["matched_skills"]) == {"Python", "Pandas"}


def test_personal_text_not_used_as_evidence():
    r = scoring.score_candidate("A", CV_A, JOB, REQUIRED)
    assert "candidate@example.com" not in r["evidence"]
    assert "Example University" not in r["evidence"]


def test_skill_word_boundaries():
    r = scoring.score_candidate("Z", "SKILLS\nHTML, JavaScript, mlops", JOB, ["ML"])
    assert r["matched_skills"] == []


@pytest.mark.parametrize("args", [
    ("", CV_A, JOB, REQUIRED),
    ("A", "   ", JOB, REQUIRED),
    ("A", CV_A, "", REQUIRED),
    ("A", CV_A, JOB, []),
    ("A", CV_A, JOB, ["Python", ""]),
])
def test_invalid_inputs_raise(args):
    with pytest.raises(ValueError):
        scoring.score_candidate(*args)


def test_duplicate_required_skills_counted_once():
    r = scoring.score_candidate("A", CV_A, JOB, ["Python", "python", "SQL"])
    assert r["skill_coverage"] == 1.0
