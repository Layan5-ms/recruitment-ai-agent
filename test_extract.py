import os
import pytest

pytest.importorskip("fitz", reason="PyMuPDF is not installed")
from extract import extract_cv, CVExtractionError  # noqa: E402

SAMPLES = os.path.join(os.path.dirname(__file__), "sample_cvs")


def read(name):
    with open(os.path.join(SAMPLES, name), "rb") as f:
        return f.read()


@pytest.mark.parametrize("cid", ["A", "B", "C"])
def test_valid_cv_returns_text(cid):
    text = extract_cv(read(f"candidate_{cid}.pdf"))
    assert isinstance(text, str) and text.strip()
    assert "SKILLS" in text and "PROJECTS" in text and "EXPERIENCE" in text


def test_candidate_a_mentions_sql_and_b_does_not():
    assert "SQL" in extract_cv(read("candidate_A.pdf"))
    assert "SQL" not in extract_cv(read("candidate_B.pdf"))


def test_empty_bytes():
    with pytest.raises(CVExtractionError):
        extract_cv(b"")


def test_not_bytes():
    with pytest.raises(CVExtractionError):
        extract_cv("not bytes")


def test_invalid_pdf():
    with pytest.raises(CVExtractionError):
        extract_cv(b"this is not a pdf file at all")


def test_pdf_without_text():
    reportlab = pytest.importorskip("reportlab")
    import io
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.showPage()  # blank page, no text
    c.save()
    with pytest.raises(CVExtractionError):
        extract_cv(buf.getvalue())
