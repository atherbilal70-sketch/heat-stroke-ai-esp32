"""Rebuild the two PDFs in deliverables/ from the documents (Windows, Microsoft Edge).

  deliverables/AI_work_summary.pdf          <- docs/summary_pdf.html (hand-written, edit it directly)
  deliverables/Heat_Stroke_AI_COMPLETE.pdf  <- summary + docs/REPORT.md + docs/DATA_SOURCE.md + docs/ESP32_GUIDE.md
                                               (via the generated docs/full_docs_pdf.html)

Needs:  pip install markdown pypdf   (not in requirements.txt: the model pipeline does not need them)
Run:    python tools/build_pdfs.py [path\\to\\msedge.exe]
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown
from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parent.parent
EDGE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
DOCS = [("docs/REPORT.md", "الجزء 2: التقرير الفني الكامل"),
        ("docs/DATA_SOURCE.md", "الجزء 3: توثيق مصدر البيانات"),
        ("docs/ESP32_GUIDE.md", "الجزء 4: دليل التشغيل على ESP32-C3")]
EXTRA_CSS = """
  pre { direction: ltr; text-align: left; background: #f2f4f8; border: 1px solid #dde3ec; border-radius: 4px; padding: 6px 8px; font-size: 8.5pt; white-space: pre-wrap; page-break-inside: avoid; }
  pre code { background: none; padding: 0; }
  code { direction: ltr; unicode-bidi: isolate; font-family: Consolas, "Courier New", monospace; font-size: 8.8pt; background: #f2f4f8; padding: 0 3px; border-radius: 3px; }
  h1 { font-size: 16pt; margin-top: 0; }
  .part { font-size: 9pt; color: #5a6478; margin-bottom: 4px; }
  .doc { page-break-before: always; }
  .doc:first-of-type { page-break-before: auto; }
  blockquote { border-right: 3px solid #c9d6e8; margin: 6px 0; padding: 2px 10px; color: #3b4660; }
  blockquote p { direction: ltr; text-align: left; }
  img { max-width: 100%; }
  .figs img { width: 48%; vertical-align: top; }
  .figs img.wide { width: 100%; }
"""
FIGURES = ('<h2>الصور</h2><div class="figs">'
           '<img class="wide" src="../artifacts/v3_confusion_matrices.png">'
           '<p class="small">فوگ: الإصدار 3 المسلَّم — Confusion Matrix على أشخاص PROSPIE ما شافهم النموذج (النموذج نفسه، ومستوى الإنذار)، وعلى بيانات المحاكاة.</p>'
           '<img src="../artifacts/confusion_matrix.png"> <img src="../artifacts/prospie_confusion_matrix.png">'
           '<img src="../artifacts/example_session.png"> <img src="../artifacts/prospie_stopped_trials.png"></div>'
           '<p class="small">الإصدار 2 (للمقارنة): Confusion Matrix على المحاكاة وعلى PROSPIE، ومثال جلسة كاملة، ومستوى الإنذار قبل كل توقف حقيقي.</p>')


def full_docs_html():
    summary = (ROOT / "docs/summary_pdf.html").read_text(encoding="utf-8")
    css = summary.split("<style>")[1].split("</style>")[0] + EXTRA_CSS
    body = []
    for path, part in DOCS:
        html = markdown.markdown((ROOT / path).read_text(encoding="utf-8"),
                                 extensions=["tables", "fenced_code", "sane_lists"])
        if path.endswith("REPORT.md"):
            html += FIGURES
        body.append(f'<section class="doc"><div class="part">{part}</div>{html}</section>')
    out = ROOT / "docs/full_docs_pdf.html"
    out.write_text('<!DOCTYPE html><html lang="ar" dir="rtl"><head><meta charset="utf-8"><title>Full documentation</title>'
                   f'<style>{css}</style></head><body>' + "".join(body) + "</body></html>", encoding="utf-8")
    return out


def print_pdf(html: Path, pdf: Path, profile: Path):
    if pdf.exists():
        pdf.unlink()
    subprocess.run([str(EDGE), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--user-data-dir={profile}", f"--print-to-pdf={pdf}", html.resolve().as_uri()],
                   check=True, capture_output=True)
    if not pdf.exists():
        sys.exit(f"Edge did not write {pdf}")


def main():
    if not EDGE.exists():
        sys.exit(f"Microsoft Edge not found at {EDGE}: pass its path as the first argument")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        summary_pdf = ROOT / "deliverables/AI_work_summary.pdf"
        print_pdf(ROOT / "docs/summary_pdf.html", summary_pdf, tmp / "edge")
        full_pdf = tmp / "full_docs.pdf"
        print_pdf(full_docs_html(), full_pdf, tmp / "edge")
        w = PdfWriter()
        for f, title in [(summary_pdf, "1. الملخص: شنو سويت، شنو تغيّر، شنو تحقق"),
                         (full_pdf, "2. التقرير الفني الكامل + توثيق البيانات + دليل ESP32")]:
            start = len(w.pages)
            for pg in PdfReader(f).pages:
                w.add_page(pg)
            w.add_outline_item(title=title, page_number=start)
        w.add_metadata({"/Title": "Heat Stroke Alert Device - AI part (complete)"})
        with open(ROOT / "deliverables/Heat_Stroke_AI_COMPLETE.pdf", "wb") as fh:
            w.write(fh)
        print("summary pages:", len(PdfReader(summary_pdf).pages), "| complete pages:", len(w.pages))


if __name__ == "__main__":
    main()
