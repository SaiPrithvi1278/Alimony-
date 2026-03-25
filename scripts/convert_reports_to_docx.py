from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.shared import Pt


REPORTS = [
    (
        Path("reports/professional_report.md"),
        Path("artifacts/reports/professional_report.docx"),
    ),
    (
        Path("reports/personal_pitch_report.md"),
        Path("artifacts/reports/personal_pitch_report.docx"),
    ),
]


def apply_base_style(document: Document) -> None:
    style = document.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)


def add_markdown_line(document: Document, line: str) -> None:
    stripped = line.strip()
    if not stripped:
        document.add_paragraph("")
        return

    if stripped.startswith("# "):
        document.add_heading(stripped[2:].strip(), level=1)
        return
    if stripped.startswith("## "):
        document.add_heading(stripped[3:].strip(), level=2)
        return
    if stripped.startswith("### "):
        document.add_heading(stripped[4:].strip(), level=3)
        return
    if stripped.startswith("- "):
        document.add_paragraph(stripped[2:].strip(), style="List Bullet")
        return
    if stripped.startswith("> "):
        para = document.add_paragraph()
        run = para.add_run(stripped[2:].strip())
        run.italic = True
        return

    document.add_paragraph(stripped)


def convert_markdown_to_docx(source: Path, target: Path) -> None:
    document = Document()
    apply_base_style(document)
    for line in source.read_text(encoding="utf-8").splitlines():
        add_markdown_line(document, line)
    target.parent.mkdir(parents=True, exist_ok=True)
    document.save(target)


def main() -> None:
    for source, target in REPORTS:
        convert_markdown_to_docx(source, target)
        print(f"Saved {target}")


if __name__ == "__main__":
    main()
