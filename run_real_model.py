from pathlib import Path
from extract import extract_cv
from scoring import score_candidate

job_description = """
We are seeking a Data Science Intern with knowledge
of Python, SQL, Machine Learning, Pandas and Statistics.
The ideal candidate has experience with data analysis,
machine learning projects and data preprocessing.
"""

required_skills = [
    "Python",
    "SQL",
    "Machine Learning",
    "Pandas",
    "Statistics"
]

results = []

for candidate_id in ["A", "B", "C"]:
    print(f"Processing Candidate {candidate_id}...")

    pdf_path = Path(f"sample_cvs/candidate_{candidate_id}.pdf")
    cv_text = extract_cv(pdf_path.read_bytes())

    result = score_candidate(
        candidate_id,
        cv_text,
        job_description,
        required_skills
    )

    results.append(result)

results.sort(key=lambda x: x["score"], reverse=True)

print("\n===== CANDIDATE RANKINGS =====")

for rank, result in enumerate(results, 1):
    print(f"\nRank {rank}: Candidate {result['candidate_id']}")
    print(f"Final Score: {result['score']:.2f}/100")
    print("Semantic Similarity:", result["semantic_similarity"])
    print("Skill Coverage:", result["skill_coverage"])
    print("Project Score:", result["project_score"])
    print("Experience Score:", result["experience_score"])
    print("Matched Skills:", result["matched_skills"])
    print("Undocumented Skills:", result["missing_skills"])
    print("Evidence:", result["evidence"])
