"""Google Sheets storage (Member 3).

Public function: save_results(results) -> None, raises on failure.

Configuration (environment variables, never put secrets in code):
  GOOGLE_SERVICE_ACCOUNT_FILE  path to the service account JSON key
  SPREADSHEET_NAME             default "Recruitment Results"
  WORKSHEET_NAME               default "Candidates"
The spreadsheet must be shared with the service account's e-mail (Editor).
"""
import json
import os
import time

COLUMNS = [
    "candidate_id", "score", "semantic_similarity", "skill_coverage",
    "project_score", "experience_score", "matched_skills", "missing_skills", "evidence",
]
_UNIT_FIELDS = ("semantic_similarity", "skill_coverage", "project_score", "experience_score")
_LIST_FIELDS = ("matched_skills", "missing_skills")


class StorageError(Exception):
    """Raised when results cannot be saved."""


def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validate_results(results):
    if not isinstance(results, list) or not results:
        raise ValueError("results must be a non-empty list")
    seen = set()
    for i, r in enumerate(results):
        if not isinstance(r, dict):
            raise ValueError(f"result {i} is not a dict")
        if set(r) != set(COLUMNS):
            raise ValueError(f"result {i} has wrong fields: missing={sorted(set(COLUMNS) - set(r))} "
                             f"extra={sorted(set(r) - set(COLUMNS))}")
        cid = r["candidate_id"]
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError(f"result {i}: candidate_id must be a non-empty string")
        if cid in seen:
            raise ValueError(f"duplicate candidate_id {cid}")
        seen.add(cid)
        if not _is_number(r["score"]) or not 0 <= r["score"] <= 100:
            raise ValueError(f"{cid}: score must be a number between 0 and 100")
        for f in _UNIT_FIELDS:
            if not _is_number(r[f]) or not 0 <= r[f] <= 1:
                raise ValueError(f"{cid}: {f} must be a number between 0 and 1")
        for f in _LIST_FIELDS:
            if not isinstance(r[f], list) or not all(isinstance(s, str) for s in r[f]):
                raise ValueError(f"{cid}: {f} must be a list of strings")
        if not isinstance(r["evidence"], str):
            raise ValueError(f"{cid}: evidence must be a string")


def build_rows(results):
    rows = [COLUMNS]
    for r in results:
        row = []
        for col in COLUMNS:
            v = r[col]
            row.append(json.dumps(v, ensure_ascii=False) if col in _LIST_FIELDS else v)
        rows.append(row)
    return rows


def _open_worksheet():
    key_file = os.environ.get("GOOGLE_SERVICE_ACCOUNT_FILE")
    if not key_file:
        raise StorageError("GOOGLE_SERVICE_ACCOUNT_FILE is not set")
    import gspread
    client = gspread.service_account(filename=key_file)
    sheet = client.open(os.environ.get("SPREADSHEET_NAME", "Recruitment Results"))
    return sheet.worksheet(os.environ.get("WORKSHEET_NAME", "Candidates"))


def _write(ws, rows):
    # RAW keeps evidence as plain text, so text starting with "=" is never a formula.
    # New data is written first and leftover old rows are cleared afterwards,
    # so a failed write never leaves an empty sheet that looks current.
    ws.update(values=rows, range_name="A1", value_input_option="RAW")
    if ws.row_count > len(rows):
        ws.batch_clear([f"A{len(rows) + 1}:{chr(64 + len(COLUMNS))}{ws.row_count}"])


def save_results(results, worksheet=None):
    validate_results(results)
    rows = build_rows(results)
    try:
        ws = worksheet if worksheet is not None else _open_worksheet()
        try:
            _write(ws, rows)
        except Exception:
            time.sleep(2)  # one retry for transient errors
            _write(ws, rows)
    except StorageError:
        raise
    except Exception as exc:
        raise StorageError(f"Could not save results to Google Sheets: {exc}") from exc
    return None
