import json
import os
import pytest

import storage
from storage import COLUMNS, StorageError, save_results


def make(cid="A", **over):
    r = {
        "candidate_id": cid, "score": 80.5, "semantic_similarity": 0.5, "skill_coverage": 1.0,
        "project_score": 0.67, "experience_score": 0.5,
        "matched_skills": ["Python", "SQL"], "missing_skills": [],
        "evidence": "Matched skills:\n- Python",
    }
    r.update(over)
    return r


class FakeWorksheet:
    def __init__(self, row_count=10, fail_times=0):
        self.row_count = row_count
        self.fail_times = fail_times
        self.updates, self.clears = [], []

    def update(self, values, range_name, value_input_option):
        if self.fail_times:
            self.fail_times -= 1
            raise RuntimeError("temporary error")
        self.updates.append((values, range_name, value_input_option))

    def batch_clear(self, ranges):
        self.clears.append(ranges)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(storage.time, "sleep", lambda s: None)


def test_writes_header_and_serialised_lists():
    ws = FakeWorksheet()
    assert save_results([make("A"), make("B", missing_skills=["SQL"])], worksheet=ws) is None
    values, rng, mode = ws.updates[0]
    assert values[0] == COLUMNS and rng == "A1" and mode == "RAW"
    assert json.loads(values[1][6]) == ["Python", "SQL"]
    assert json.loads(values[2][7]) == ["SQL"]


def test_old_rows_are_cleared_after_write():
    ws = FakeWorksheet(row_count=10)
    save_results([make("A")], worksheet=ws)
    assert ws.clears == [["A3:I10"]]


def test_formula_like_evidence_is_written_raw():
    ws = FakeWorksheet()
    save_results([make("A", evidence="=HYPERLINK('http://x')")], worksheet=ws)
    assert ws.updates[0][2] == "RAW"
    assert ws.updates[0][0][1][8] == "=HYPERLINK('http://x')"


def test_one_retry_then_success():
    ws = FakeWorksheet(fail_times=1)
    save_results([make()], worksheet=ws)
    assert len(ws.updates) == 1


def test_failure_after_retry_raises_storage_error():
    ws = FakeWorksheet(fail_times=5)
    with pytest.raises(StorageError):
        save_results([make()], worksheet=ws)
    assert ws.updates == []


@pytest.mark.parametrize("bad", [
    [], "x", [make(score=101)], [make(skill_coverage=1.5)], [make(matched_skills="Python")],
    [make(evidence=None)], [make("A"), make("A")], [make(candidate_id="")],
    [{k: v for k, v in make().items() if k != "evidence"}], [dict(make(), extra=1)],
    [make(score=True)],
])
def test_invalid_data_rejected_before_writing(bad):
    ws = FakeWorksheet()
    with pytest.raises(ValueError):
        save_results(bad, worksheet=ws)
    assert ws.updates == []


def test_missing_credentials_raise(monkeypatch):
    monkeypatch.delenv("GOOGLE_SERVICE_ACCOUNT_FILE", raising=False)
    with pytest.raises(StorageError):
        save_results([make()])


@pytest.mark.skipif(not os.environ.get("RUN_SHEETS_INTEGRATION"),
                    reason="set RUN_SHEETS_INTEGRATION=1 with real credentials to run")
def test_real_google_sheet_roundtrip():
    save_results([make("A"), make("B")])
    ws = storage._open_worksheet()
    rows = ws.get_all_values()
    assert rows[0] == COLUMNS
    assert [r[0] for r in rows[1:]] == ["A", "B"]
