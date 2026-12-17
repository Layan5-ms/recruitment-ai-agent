"""Recruiter interface (Member 4). Run with:  streamlit run app.py"""
import os
import re

import streamlit as st

from extract import extract_cv
from scoring import score_candidate
from storage import save_results

st.set_page_config(page_title="Internship CV Screening", layout="wide")

DEFAULT_JOB = (
    "We are seeking a Data Science Intern with knowledge of Python, SQL, Machine Learning, "
    "Pandas and Statistics. The ideal candidate has experience with data analysis, machine "
    "learning projects and data preprocessing."
)
DEFAULT_SKILLS = "Python, SQL, Machine Learning, Pandas, Statistics"

for key, default in (("results", None), ("saved", False), ("errors", [])):
    st.session_state.setdefault(key, default)


def candidate_id_from(filename):
    match = re.match(r"candidate_([A-Za-z0-9]+)\.pdf$", filename, re.I)
    return match.group(1).upper() if match else os.path.splitext(filename)[0]


def parse_skills(text):
    skills, seen = [], set()
    for part in text.split(","):
        part = part.strip()
        if part and part.lower() not in seen:
            seen.add(part.lower())
            skills.append(part)
    return skills


def analyze(files, job_description, skills):
    """Returns (results, errors, saved). Never leaves stale results behind."""
    ids = [candidate_id_from(f.name) for f in files]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        return None, [f"Duplicate candidate IDs: {', '.join(duplicates)}. Rename the files."], False

    results, errors = [], []
    for f, cid in zip(files, ids):
        try:
            text = extract_cv(f.getvalue())
            results.append(score_candidate(cid, text, job_description, skills))
        except Exception as exc:
            errors.append(f"{f.name}: {exc}")
    if not results:
        return None, errors, False

    results.sort(key=lambda r: r["score"], reverse=True)
    try:
        save_results(results)
    except Exception as exc:
        errors.append(f"Saving to Google Sheets failed: {exc}")
        return results, errors, False
    return results, errors, True


st.title("Internship CV Screening Assistant")
st.caption("Scores support the recruiter's decision. No candidate is rejected automatically.")

with st.sidebar:
    chat_url = st.text_input("n8n chat URL", value=os.environ.get("N8N_CHAT_URL", ""))

job_description = st.text_area("Job description", value=DEFAULT_JOB, height=150)
skills_text = st.text_input("Required skills (comma separated)", value=DEFAULT_SKILLS)
uploaded = st.file_uploader("Upload CVs (PDF)", type=["pdf"], accept_multiple_files=True)

if st.button("Analyze Candidates", type="primary"):
    skills = parse_skills(skills_text)
    st.session_state.results, st.session_state.saved, st.session_state.errors = None, False, []
    if not job_description.strip():
        st.session_state.errors = ["Enter a job description."]
    elif not skills:
        st.session_state.errors = ["Enter at least one required skill."]
    elif not uploaded:
        st.session_state.errors = ["Upload at least one PDF CV."]
    else:
        with st.spinner("Analyzing CVs..."):
            res, errs, saved = analyze(uploaded, job_description, skills)
        st.session_state.results, st.session_state.errors, st.session_state.saved = res, errs, saved

for message in st.session_state.errors:
    st.error(message)

results = st.session_state.results
if results:
    if st.session_state.saved:
        st.success("Results saved to Google Sheets.")
        if chat_url.strip():
            st.link_button("Open the AI Agent chat", chat_url.strip())
        else:
            st.info("Enter the n8n chat URL in the sidebar to enable the agent link.")
    else:
        st.warning("These scores were not saved, so the agent cannot use them. Fix the error and run again.")

    st.subheader("Ranking")
    st.dataframe(
        [{"Rank": i + 1, "Candidate": r["candidate_id"], "Score": r["score"],
          "Skill coverage": r["skill_coverage"], "Similarity": r["semantic_similarity"]}
         for i, r in enumerate(results)],
        hide_index=True, use_container_width=True,
    )
    for i, r in enumerate(results, 1):
        with st.expander(f"#{i}  Candidate {r['candidate_id']}  -  {r['score']}/100"):
            st.write("**Matched skills:**", ", ".join(r["matched_skills"]) or "none")
            st.write("**Missing / not documented:**", ", ".join(r["missing_skills"]) or "none")
            st.text(r["evidence"])
