"""CV text extraction (Member 1).

Public function: extract_cv(pdf_bytes) -> str
"""
import fitz  # PyMuPDF


class CVExtractionError(Exception):
    """Raised when a PDF cannot be turned into usable text."""


def extract_cv(pdf_bytes) -> str:
    if not isinstance(pdf_bytes, (bytes, bytearray)) or len(pdf_bytes) == 0:
        raise CVExtractionError("The uploaded file is empty or not a byte string.")

    try:
        doc = fitz.open(stream=bytes(pdf_bytes), filetype="pdf")
    except Exception as exc:
        raise CVExtractionError("The file is not a valid PDF.") from exc

    with doc:
        if doc.needs_pass:
            raise CVExtractionError("The PDF is password protected.")
        try:
            pages = [page.get_text("text") for page in doc]
        except Exception as exc:
            raise CVExtractionError("The PDF could not be read.") from exc

    text = "\n".join(pages).strip()
    if not text:
        raise CVExtractionError(
            "No text found in the PDF (it may be a scanned image; OCR is not supported)."
        )
    return text
