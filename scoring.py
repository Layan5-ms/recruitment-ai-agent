"""Semantic matching and scoring (Member 2).

Public function: score_candidate(candidate_id, cv_text, job_description, required_skills) -> dict

Score = 100 * (0.40*S + 0.35*K + 0.15*P + 0.10*E)

S  semantic similarity: cosine(job description, job-relevant CV text), clipped to [0, 1].
   Job-relevant text = the Skills, Projects and Experience sections only. Name, contact
   details, education and anything else are never used, so personal or protected traits
   cannot influence the score. (all-MiniLM-L6-v2 reads about 256 tokens, longer text is truncated.)
K  skill coverage: documented required skills / required skills. A skill that is not
   written in the CV counts as "not documented", never as assumed.
P  project score: projects whose similarity to the job is >= PROJECT_SIM_THRESHOLD,
   divided by 3, capped at 1.
E  experience score: experience entries whose similarity is >= EXPERIENCE_SIM_THRESHOLD,
   divided by 2, capped at 1.

If a CV has none of the three headings, K is searched in the whole text, S uses the
whole text, and P and E are 0 (no entries can be identified).

The thresholds are starting values and should be checked against real model output.
"""
import re
import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"

W_SIM, W_SKILL, W_PROJECT, W_EXP = 0.40, 0.35, 0.15, 0.10
PROJECT_SIM_THRESHOLD = 0.35
EXPERIENCE_SIM_THRESHOLD = 0.30
PROJECTS_FOR_FULL_SCORE = 3
EXPERIENCE_FOR_FULL_SCORE = 2
EXCERPT_LIMIT = 200

SKILL_ALIASES = {
    "python": ["python", "python3"],
    "sql": ["sql", "mysql", "postgresql", "sqlite", "t-sql"],
    "machine learning": ["machine learning", "machine-learning", "ml"],
    "pandas": ["pandas"],
    "statistics": ["statistics", "statistical", "stats"],
}

_SECTION_PATTERNS = {
    "skills": re.compile(r"^(technical\s+)?skills$", re.I),
    "projects": re.compile(r"^projects?$", re.I),
    "experience": re.compile(r"^(work\s+|internship\s+)?experience$", re.I),
}
_OTHER_HEADINGS = {
    "education", "summary", "profile", "contact", "languages", "certifications",
    "certificates", "interests", "references", "hobbies", "personal information",
}

_embedder = None


def set_embedder(fn):
    """Replace the embedding function (used by tests). fn(list[str]) -> 2D array."""
    global _embedder
    _embedder = fn


def _embed(texts):
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(MODEL_NAME)
        _embedder = lambda t: model.encode(t, normalize_embeddings=True)
    vecs = np.asarray(_embedder(list(texts)), dtype=float)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def _clip01(x):
    return float(min(1.0, max(0.0, x)))


def split_sections(text):
    """Return {'skills': [...], 'projects': [...], 'experience': [...]} of cleaned lines."""
    sections = {name: [] for name in _SECTION_PATTERNS}
    current = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        heading = line.rstrip(":").strip()
        found = next((n for n, p in _SECTION_PATTERNS.items() if p.match(heading)), None)
        if found:
            current = found
            continue
        if heading.lower() in _OTHER_HEADINGS:
            current = None
            continue
        if current:
            sections[current].append(line.lstrip("-*• ").strip())
    return sections


def _aliases(skill):
    key = skill.strip().lower()
    for canonical, names in SKILL_ALIASES.items():
        if key == canonical or key in names:
            return names
    return [key]


def _contains(line, alias):
    pattern = r"(?<![a-z0-9+#])" + re.escape(alias) + r"(?![a-z0-9+#])"
    return re.search(pattern, line.lower()) is not None


def _find_skill(skill, lines_by_source):
    for source, lines in lines_by_source:
        for line in lines:
            if any(_contains(line, a) for a in _aliases(skill)):
                return source, line
    return None


def _excerpt(line):
    return line if len(line) <= EXCERPT_LIMIT else line[: EXCERPT_LIMIT - 3] + "..."


def _validate(candidate_id, cv_text, job_description, required_skills):
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ValueError("candidate_id must be a non-empty string")
    if not isinstance(cv_text, str) or not cv_text.strip():
        raise ValueError("cv_text is empty")
    if not isinstance(job_description, str) or not job_description.strip():
        raise ValueError("job_description is empty")
    if not isinstance(required_skills, (list, tuple)) or not required_skills:
        raise ValueError("required_skills must be a non-empty list")
    cleaned, seen = [], set()
    for s in required_skills:
        if not isinstance(s, str) or not s.strip():
            raise ValueError("required_skills must contain non-empty strings")
        if s.strip().lower() not in seen:
            seen.add(s.strip().lower())
            cleaned.append(s.strip())
    return cleaned


def score_candidate(candidate_id, cv_text, job_description, required_skills):
    skills_required = _validate(candidate_id, cv_text, job_description, required_skills)
    sections = split_sections(cv_text)
    has_sections = any(sections.values())

    if has_sections:
        relevant = sections["skills"] + sections["projects"] + sections["experience"]
        lines_by_source = [(n.capitalize(), sections[n]) for n in ("skills", "projects", "experience")]
    else:
        relevant = [l.strip() for l in cv_text.splitlines() if l.strip()]
        lines_by_source = [("CV", relevant)]

    # K: documented skills
    matched, missing, skill_evidence = [], [], []
    for skill in skills_required:
        hit = _find_skill(skill, lines_by_source)
        if hit:
            matched.append(skill)
            skill_evidence.append(f'- {skill}: "{_excerpt(hit[1])}" ({hit[0]})')
        else:
            missing.append(skill)
    K = len(matched) / len(skills_required)

    # Embeddings in one call: job, joined relevant text, project lines, experience lines
    projects = sections["projects"] if has_sections else []
    experience = sections["experience"] if has_sections else []
    batch = [job_description, " ".join(relevant)] + projects + experience
    vecs = _embed(batch)
    job_vec = vecs[0]
    S = _clip01(float(vecs[1] @ job_vec)) if relevant else 0.0
    proj_sims = [_clip01(float(v @ job_vec)) for v in vecs[2:2 + len(projects)]]
    exp_sims = [_clip01(float(v @ job_vec)) for v in vecs[2 + len(projects):]]

    rel_projects = [(l, s) for l, s in zip(projects, proj_sims) if s >= PROJECT_SIM_THRESHOLD]
    rel_experience = [(l, s) for l, s in zip(experience, exp_sims) if s >= EXPERIENCE_SIM_THRESHOLD]
    P = min(1.0, len(rel_projects) / PROJECTS_FOR_FULL_SCORE)
    E = min(1.0, len(rel_experience) / EXPERIENCE_FOR_FULL_SCORE)

    score = 100 * (W_SIM * S + W_SKILL * K + W_PROJECT * P + W_EXP * E)
    score = round(min(100.0, max(0.0, score)), 2)

    parts = ["Matched skills:"] + (skill_evidence or ["- none documented"])
    parts.append(f"Relevant projects (similarity >= {PROJECT_SIM_THRESHOLD}):")
    parts += [f'- "{_excerpt(l)}" ({s:.2f})' for l, s in rel_projects] or ["- none found"]
    parts.append(f"Relevant experience (similarity >= {EXPERIENCE_SIM_THRESHOLD}):")
    parts += [f'- "{_excerpt(l)}" ({s:.2f})' for l, s in rel_experience] or ["- none found"]
    parts.append("Not documented: " + (", ".join(missing) if missing else "none"))

    return {
        "candidate_id": candidate_id.strip(),
        "score": score,
        "semantic_similarity": round(S, 4),
        "skill_coverage": round(K, 4),
        "project_score": round(P, 4),
        "experience_score": round(E, 4),
        "matched_skills": matched,
        "missing_skills": missing,
        "evidence": "\n".join(parts),
    }
