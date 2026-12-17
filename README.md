# AI Agent for Internship Recruitment and CV Screening (Phase 4 MVP)

Recruiters upload internship CVs (PDF). The system extracts text, computes transparent scores with
semantic matching, stores them in Google Sheets, and an n8n AI Agent explains scores, compares
candidates and drafts interview questions from the stored data. The recruiter makes every decision;
nothing is rejected automatically.

## Architecture
`app.py` (Streamlit) -> `extract.py` (PyMuPDF) -> `scoring.py` (all-MiniLM-L6-v2) -> `storage.py` (Google Sheets) -> n8n AI Agent (Candidate Retrieval + Gap Analysis tools)

Score = 100 x (0.40 S + 0.35 K + 0.15 P + 0.10 E). Details are at the top of `scoring.py`.

## Setup
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # fill in the values, never commit .env
export GOOGLE_SERVICE_ACCOUNT_FILE=/path/to/service_account.json
streamlit run app.py
```
The Google spreadsheet `Recruitment Results` (worksheet `Candidates`) must be shared with the service account.

## n8n
Import `candidate_retrieval.json`, `gap_analysis.json`, then `agent_workflow.json`. Reconnect Google Sheets and
Gemini/OpenAI credentials, and set the two tool workflow IDs inside the agent. The agent prompt is in `system_prompt.txt`.

## Tests
```
pytest -v
RUN_SHEETS_INTEGRATION=1 pytest test_storage.py -v   # real Google Sheets, needs credentials
```

## Sample data
`sample_cvs/` holds three fictional CVs (`make_sample_cvs.py` regenerates them).

## Known limitations
- Text-based PDFs only (no OCR).
- Scoring thresholds are starting values and need calibration on real model output.
- Skill matching is keyword/alias based; skills not written in the CV count as "not documented".
- Overwrites previous results on every analysis (one job at a time).
- Development MVP; no authentication on the Streamlit app.
